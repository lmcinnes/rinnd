//! One padded FP32 row per original ID. Publish the file and its checkpoint
//! together, so interrupted shard preparation can reuse the store safely.
use super::super::{build::GraphSnapshot, restore_primary_rows};
use super::*;
use crate::{rerank, OpenOptions};
use std::fs::File;

const DIRECTORY: &str = "shared";
const ROWS: &str = "rows.f32";
const PHYSICAL: &str = "physical.u64";

pub(super) fn bytes(c: &Identity) -> u64 {
    (c.rows * c.dim * 4).next_multiple_of(storage::ROW_ALIGNMENT) as u64
}

pub(super) fn open(root: &Path, c: &Identity, crc: u32, verify: bool) -> io::Result<File> {
    let dir = root.join(DIRECTORY);
    require(dir.symlink_metadata()?.is_dir(), "missing shared row store")?;
    let path = dir.join(ROWS);
    regular(&path)?;
    let file = File::open(&path)?;
    let len = bytes(c);
    require(
        file.metadata()?.len() == len,
        "incorrect shared rows.f32 length",
    )?;
    if verify {
        storage::verify_prefix(&path, &file, len, crc)?;
    }
    Ok(file)
}

pub(super) fn positions(
    root: &Path,
    n: usize,
    crc: u32,
    verify_all: bool,
) -> io::Result<Mapped<u64>> {
    let path = root.join(DIRECTORY).join(PHYSICAL);
    regular(&path)?;
    if verify_all {
        verify(&path, n as u64 * 8, crc, false)?;
    }
    Mapped::raw(File::open(path)?, n)
}

pub(super) struct Store {
    rows: rerank::Rows,
    physical: Option<Mapped<u64>>,
}

impl Store {
    pub(super) fn open(
        root: &Path,
        c: &Identity,
        crc: u32,
        physical_crc: Option<u32>,
        options: OpenOptions,
        pool: rerank::ReadPool,
    ) -> io::Result<Self> {
        let file = open(root, c, crc, options.verify)?;
        Ok(Self {
            rows: rerank::Rows::from_file(file, c.dim, options, pool)?,
            physical: physical_crc
                .map(|sum| positions(root, c.rows, sum, options.verify))
                .transpose()?,
        })
    }
}

pub(super) fn prepare(
    out: &Path,
    part: &Path,
    graphs: &Path,
    snapshot: &GraphSnapshot,
    c: &Identity,
    source: Option<&Rows<'_>>,
    published: bool,
) -> io::Result<(u32, Option<u32>)> {
    let state = &snapshot.partition;
    let chain = c.chain();
    let dir = out.join(DIRECTORY);
    if dir.try_exists()? {
        require(dir.symlink_metadata()?.is_dir(), "invalid shared row store")?;
        let (fingerprint, crc, map_crc) = if chain {
            let (key, rows, map): ([u8; 32], u32, u32) = load(&dir, ENTRY)?;
            (key, rows, Some(map))
        } else {
            let (key, rows): ([u8; 32], u32) = load(&dir, ENTRY)?;
            (key, rows, None)
        };
        require(
            fingerprint == c.graphs_sha256,
            "wrong shared row generation",
        )?;
        if let Some(src) = source {
            require(
                src.validate(8192)? == state.data_sha256,
                "original partition source changed",
            )?;
        }
        open(out, c, crc, true)?;
        if let Some(sum) = map_crc {
            positions(out, c.rows, sum, true)?;
        }
        return Ok((crc, map_crc));
    }
    require(!published, "missing published shared row store")?;
    let tmp = tempfile::Builder::new().prefix(".rows-").tempdir_in(out)?;
    let mut writer = storage::Writer::new(tmp.path(), ROWS)?;
    let mut map_crc = None;
    if chain {
        if let Some(src) = source {
            require(
                src.validate(8192)? == state.data_sha256,
                "original partition source changed",
            )?;
        }
        map_crc = Some(write_chains(
            tmp.path(),
            part,
            graphs,
            snapshot,
            source,
            &mut writer,
        )?);
    } else if let Some(src) = source {
        // B1 fingerprints the original bytes before normalizing cosine rows.
        let digest = src.scan(8192, |data| {
            src.normalize(data)?;
            writer.append(data)
        })?;
        require(
            digest == state.data_sha256,
            "original partition source changed",
        )?;
    } else {
        // B1 replicas have already been normalized. Reuse B4's file-backed
        // scatter by primary membership, without requiring a merged graph.
        let data = restore_primary_rows(part, Some(tmp.path()), state)?
            .ok_or_else(|| invalid("missing primary rows"))?;
        writer.append(&data[..])?;
    }
    writer.append(&vec![0u8; bytes(c) as usize - c.rows * c.dim * 4])?;
    let (len, crc) = writer.finish_checked()?;
    require(len == bytes(c), "incomplete shared rows")?;
    if let Some(sum) = map_crc {
        publish(tmp.path(), ENTRY, &(c.graphs_sha256, crc, sum))?;
    } else {
        publish(tmp.path(), ENTRY, &(c.graphs_sha256, crc))?;
    }
    fs::rename(tmp.path(), dir)?;
    sync_dir(out)?;
    Ok((crc, map_crc))
}

/// Follow B2 edges in distance order. The first shard to place an ID owns its
/// only FP32 copy. The inverse map doubles as a file-backed visited table.
fn write_chains(
    tmp: &Path,
    part: &Path,
    graphs: &Path,
    snapshot: &GraphSnapshot,
    source: Option<&Rows<'_>>,
    writer: &mut storage::Writer,
) -> io::Result<u32> {
    let state = &snapshot.partition;
    let (n, d, k) = (state.config.rows, state.config.dim, snapshot.k);
    let mut scratch = storage::scratch(tmp, 8 * n)?;
    let physical: &mut [u64] = bytemuck::cast_slice_mut(&mut scratch);
    physical.fill(u64::MAX);
    let mut written = 0;
    // Start with the largest candidate pools. Break size ties by cluster ID.
    let mut shards: Vec<_> = (0..state.shards.len()).collect();
    shards.sort_unstable_by_key(|&j| (std::cmp::Reverse(state.shards[j].size), j));
    for j in shards {
        let s = &state.shards[j];
        let [id_path, vec_path] = paths(part, j);
        let ids: Vec<i64> = read_checked(&id_path, s.size, s.ids_crc32)?;
        check_ids(&ids, n)?;
        // Retain the original B2 row offsets while gathering only new vectors.
        let mut offsets = Vec::new();
        let mut pending = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            if physical[id as usize] == u64::MAX {
                offsets.push(i);
                pending.push(id);
            }
        }
        if pending.is_empty() {
            continue;
        }
        let path = graphs.join(format!("c{j:05}.idx.i64"));
        verify(
            &path,
            (s.size * k * 8) as u64,
            snapshot.graphs[j].indices_crc32,
            false,
        )?;
        let edges = Mapped::<i64>::raw(File::open(path)?, s.size * k)?;
        let values = match source {
            Some(src) => src.load_sorted(&pending)?,
            None => read_checked(&vec_path, s.size * d, s.vecs_crc32)?,
        };
        for start in 0..pending.len() {
            let mut i = start;
            while physical[pending[i] as usize] == u64::MAX {
                let offset = offsets[i];
                let row = if source.is_some() { i } else { offset };
                writer.append(&values[row * d..(row + 1) * d])?;
                physical[pending[i] as usize] = written as u64;
                written += 1;
                let next = edges[offset * k..(offset + 1) * k]
                    .iter()
                    .take_while(|&&id| id >= 0)
                    .find(|&&id| physical.get(id as usize) == Some(&u64::MAX));
                let Some(id) = next else { break };
                i = pending
                    .binary_search(id)
                    .map_err(|_| invalid("B2 neighbor outside shard"))?;
            }
        }
    }
    require(written == n, "incomplete shared FP32 permutation")?;
    write_file(tmp, PHYSICAL, bytemuck::cast_slice(physical))
}

/// Reuse one exact scoring workspace across a block of routed queries.
pub(super) struct Scorer<'a> {
    reader: rerank::Reranker<'a>,
    physical: Option<&'a [u64]>,
    slots: Vec<usize>,
    metric: Metric,
    chunk: usize,
    exact: Vec<(i64, f32)>,
}

impl<'a> Scorer<'a> {
    pub(super) fn new(
        store: &'a Store,
        info: &PartitionedInfo,
        width: usize,
        available: usize,
    ) -> io::Result<Self> {
        let max_unique = width.min(info.rows());
        // One exact result array plus page buffers and read-run metadata.
        // Chunk wide unions instead of allocating probes * rw pages.
        let space = available
            .checked_sub(max_unique.saturating_mul(size_of::<(i64, f32)>()))
            .ok_or_else(|| invalid("exact scoring exceeds memory_budget_bytes"))?;
        let slot_bytes = if store.physical.is_some() {
            size_of::<usize>()
        } else {
            0
        };
        let chunk = max_unique.min(space / (store.rows.scratch_bytes(1)? + 64 + slot_bytes));
        require(chunk > 0, "rerank scratch exceeds memory_budget_bytes")?;
        Ok(Self {
            reader: store.rows.workspace(
                info.rows(),
                info.dim(),
                store.rows.scratch_bytes(chunk)?,
            )?,
            physical: store.physical.as_deref(),
            slots: Vec::with_capacity(if store.physical.is_some() { chunk } else { 0 }),
            metric: info.metric(),
            chunk,
            exact: Vec::with_capacity(max_unique),
        })
    }

    pub(super) fn score(
        &mut self,
        query: &[f32],
        ids: &mut Vec<usize>,
        stats: &mut PartitionedStats,
    ) -> io::Result<&[(i64, f32)]> {
        stats.shortlisted += ids.len();
        // Sort once for both per-query deduplication and coalesced FP32 I/O.
        if let Some(map) = self.physical {
            ids.sort_unstable_by_key(|&id| map[id]);
        } else {
            ids.sort_unstable();
        }
        ids.dedup();
        self.exact.clear();
        let mut previous = None;
        for run in ids.chunks(self.chunk) {
            let requests = if let Some(map) = self.physical {
                self.slots.clear();
                for &id in run {
                    let slot = map[id] as usize;
                    require(
                        slot < map.len() && previous != Some(slot),
                        "invalid shared FP32 position",
                    )?;
                    self.slots.push(slot);
                    previous = Some(slot);
                }
                &self.slots[..]
            } else {
                run
            };
            // Both readers visit in request order, including concurrent runs.
            // Use logical IDs for public results and exact distance tie breaks.
            self.reader.visit(requests, |_, vector| {
                let id = ids[self.exact.len()];
                let distance = self.metric.distance(query, vector);
                require(distance.is_finite(), "nonfinite exact distance")?;
                self.exact.push((id as i64, self.metric.public(distance)));
                Ok(())
            })?;
        }
        stats.reranked += self.exact.len();
        self.exact
            .sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        Ok(&self.exact)
    }
}
