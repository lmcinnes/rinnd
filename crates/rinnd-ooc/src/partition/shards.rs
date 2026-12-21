//! The manifest commits all shard prefixes together. A killed writer may
//! leave longer files, but it can never advance a prefix before syncing it.
pub(crate) mod build;
pub(crate) mod merge;
pub(crate) mod routed;
#[cfg(test)]
mod tests;
use super::{router::Router, Config, Rows};
use crate::{
    invalid, require,
    storage::{regular, sync_dir, verify, write_file},
};
use bytemuck::{cast_slice, cast_slice_mut};
use crc32fast::Hasher;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Layout {
    Replicated,
    Ids,
}

impl Layout {
    fn format(self) -> &'static str {
        match self {
            Self::Replicated => "rinnd-partition-v1-le",
            Self::Ids => "rinnd-partition-ids-v1-le",
        }
    }

    fn files(self, dir: &Path, j: usize) -> impl Iterator<Item = PathBuf> {
        paths(dir, j)
            .into_iter()
            .take(if self == Self::Replicated { 2 } else { 1 })
    }
}
pub(super) const MANIFEST: &str = "manifest.json";
const NEXT: &str = ".manifest.next";
const LOCK: &str = ".partition.lock";
const CENTERS: &str = "centroids.f32";
const OFFSETS: &str = "offsets.f32";
const LABELS: &str = "labels.u32";

#[derive(Clone, Default, Serialize, Deserialize)]
struct Shard {
    size: usize,
    written: usize,
    ids_crc32: u32,
    vecs_crc32: u32,
}

#[derive(Serialize, Deserialize)]
struct State {
    format: String,
    config: Config,
    data_sha256: String,
    router_crc32: Option<[u32; 2]>,
    labels_crc32: Option<u32>,
    rows_written: usize,
    shards: Vec<Shard>,
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    state: State,
    crc32: u32,
}

pub(super) struct Work<'a> {
    dir: &'a Path,
    layout: Layout,
    _lock: File,
    manifest: Manifest,
}

fn paths(dir: &Path, j: usize) -> [PathBuf; 2] {
    ["ids", "vecs"].map(|suffix| dir.join(format!("shards/c{j:05}.{suffix}.bin")))
}

impl<'a> Work<'a> {
    pub fn open(dir: &'a Path, cfg: &Config, hash: &str, layout: Layout) -> io::Result<Self> {
        fs::create_dir_all(dir)?;
        require(!dir.is_symlink(), "expected a private partition directory")?;
        let path = dir.join(MANIFEST);
        let lock = dir.join(LOCK);
        regular(&lock)?;
        regular(&path)?;
        if !lock.try_exists()? {
            require(
                fs::read_dir(dir)?.next().is_none(),
                "expected an empty partition directory",
            )?;
        }
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(lock)?;
        lock.try_lock()
            .map_err(|_| invalid("partition directory is busy"))?;
        let existing = path.try_exists()?;
        let manifest = if existing {
            require(
                fs::metadata(&path)?.len() <= (65536 + 256 * cfg.n_clusters) as u64,
                "invalid partition manifest size",
            )?;
            let manifest: Manifest = serde_json::from_slice(&fs::read(path)?)?;
            let state = &manifest.state;
            require(
                manifest.crc32 == crc32fast::hash(&serde_json::to_vec(state)?),
                "partition manifest checksum mismatch",
            )?;
            require(
                state.format == layout.format()
                    && state.config == *cfg
                    && state.data_sha256 == hash,
                "partition settings or data changed, use a new directory",
            )?;
            require(
                state.shards.len() == cfg.n_clusters
                    && state.rows_written <= cfg.rows
                    && (state.rows_written == 0 || state.labels_crc32.is_some())
                    && (state.labels_crc32.is_none() || state.router_crc32.is_some())
                    && state
                        .shards
                        .iter()
                        .all(|s| s.written <= s.size && s.size <= cfg.cap_rows),
                "inconsistent partition checkpoint",
            )?;
            manifest
        } else {
            for entry in fs::read_dir(dir)? {
                let name = entry?.file_name();
                require(
                    name == LOCK || name == NEXT,
                    "unrecognized partition directory",
                )?;
            }
            Manifest {
                state: State {
                    format: layout.format().into(),
                    config: cfg.clone(),
                    data_sha256: hash.into(),
                    router_crc32: None,
                    labels_crc32: None,
                    rows_written: 0,
                    shards: vec![Shard::default(); cfg.n_clusters],
                },
                crc32: 0,
            }
        };
        let mut work = Self {
            dir,
            layout,
            _lock: lock,
            manifest,
        };
        if !existing {
            work.commit()?;
        }
        let state = &work.manifest.state;
        if let Some([centers, offsets]) = state.router_crc32 {
            verify(
                &dir.join(CENTERS),
                (4 * cfg.dim * cfg.n_clusters) as u64,
                centers,
                false,
            )?;
            verify(
                &dir.join(OFFSETS),
                (4 * cfg.n_clusters) as u64,
                offsets,
                false,
            )?;
        }
        if let Some(crc) = state.labels_crc32 {
            verify(
                &dir.join(LABELS),
                (4 * cfg.rows * cfg.spill) as u64,
                crc,
                false,
            )?;
            require(
                dir.join("shards").symlink_metadata()?.is_dir(),
                "expected a shard directory",
            )?;
            let recover = state.rows_written < cfg.rows;
            for (j, shard) in state.shards.iter().enumerate() {
                let [ids, vecs] = paths(dir, j);
                verify(&ids, (8 * shard.written) as u64, shard.ids_crc32, recover)?;
                if layout == Layout::Replicated {
                    verify(
                        &vecs,
                        (4 * cfg.dim * shard.written) as u64,
                        shard.vecs_crc32,
                        recover,
                    )?;
                }
            }
        }
        Ok(work)
    }

    fn commit(&mut self) -> io::Result<()> {
        self.manifest.crc32 = crc32fast::hash(&serde_json::to_vec(&self.manifest.state)?);
        write_file(self.dir, NEXT, &serde_json::to_vec(&self.manifest)?)?;
        fs::rename(self.dir.join(NEXT), self.dir.join(MANIFEST))?;
        sync_dir(self.dir)
    }

    pub fn written(&self) -> usize {
        self.manifest.state.rows_written
    }

    pub fn assigned(&self) -> bool {
        self.manifest.state.labels_crc32.is_some()
    }

    #[cfg(feature = "python")]
    pub(super) fn verify_labels(&self, path: &Path) -> io::Result<()> {
        let state = &self.manifest.state;
        let len = state.config.rows * state.config.spill * 4;
        verify(
            path,
            len as u64,
            state
                .labels_crc32
                .ok_or_else(|| invalid("missing labels"))?,
            false,
        )
    }

    pub fn sizes(&self) -> Vec<usize> {
        self.manifest.state.shards.iter().map(|s| s.size).collect()
    }

    pub fn load_router(&self) -> io::Result<Option<Router>> {
        let state = &self.manifest.state;
        if state.router_crc32.is_none() {
            return Ok(None);
        }
        let k = state.config.n_clusters;
        let mut centers = vec![0.; k * state.config.dim];
        let mut offsets = vec![0.; k];
        File::open(self.dir.join(CENTERS))?.read_exact(cast_slice_mut(&mut centers))?;
        File::open(self.dir.join(OFFSETS))?.read_exact(cast_slice_mut(&mut offsets))?;
        Ok(Some(Router { centers, offsets }))
    }

    pub fn store_router(&mut self, router: &Router) -> io::Result<()> {
        self.manifest.state.router_crc32 = Some([
            write_file(self.dir, CENTERS, cast_slice(&router.centers))?,
            write_file(self.dir, OFFSETS, cast_slice(&router.offsets))?,
        ]);
        self.commit()
    }

    pub fn assign(
        &mut self,
        rows: &Rows<'_>,
        router: &Router,
        block: usize,
        prefix: &[u32],
    ) -> io::Result<()> {
        let c = &self.manifest.state.config;
        let mut buf = vec![0.; block * c.dim];
        let spill = c.spill;
        self.assign_with(block, prefix, |start, ids| {
            router.label_block(rows, start, spill, &mut buf, ids)
        })
    }

    pub(super) fn assign_with(
        &mut self,
        block: usize,
        prefix: &[u32],
        mut label: impl FnMut(usize, &mut [u32]) -> io::Result<()>,
    ) -> io::Result<()> {
        let state = &mut self.manifest.state;
        let c = &state.config;
        let mut hash = Hasher::new();
        regular(&self.dir.join(LABELS))?;
        let mut file = File::create(self.dir.join(LABELS))?;
        let mut record = |ids: &[u32]| -> io::Result<()> {
            for &j in ids {
                state.shards[j as usize].size += 1;
            }
            hash.update(cast_slice(ids));
            file.write_all(cast_slice(ids))
        };
        record(prefix)?;
        let done = prefix.len() / c.spill;
        if done < c.rows {
            let mut labels = vec![0; block * c.spill];
            for start in (done..c.rows).step_by(block) {
                let len = block.min(c.rows - start);
                let ids = &mut labels[..len * c.spill];
                label(start, ids)?;
                record(ids)?;
            }
        }
        if let Some((j, largest)) = state.shards.iter().enumerate().max_by_key(|(_, s)| s.size) {
            if largest.size > c.cap_rows {
                return Err(invalid(format!(
                    "shard {j} needs {} rows, exceeding cap_rows={}. Increase capacity or adjust routing in a new directory",
                    largest.size, c.cap_rows)));
            }
        }
        file.sync_all()?;
        let dir = self.dir.join("shards");
        fs::create_dir_all(&dir)?;
        require(
            dir.symlink_metadata()?.is_dir(),
            "expected a shard directory",
        )?;
        for j in 0..c.n_clusters {
            for path in self.layout.files(self.dir, j) {
                regular(&path)?;
                File::create(path)?;
            }
        }
        sync_dir(&dir)?;
        state.labels_crc32 = Some(hash.finalize());
        self.commit()
    }

    pub fn materialize(&mut self, rows: &Rows<'_>, block: usize) -> io::Result<()> {
        let c = self.manifest.state.config.clone();
        let mut start = self.written();
        if start == c.rows {
            return Ok(());
        }
        let mut labels_file = File::open(self.dir.join(LABELS))?;
        labels_file.seek(SeekFrom::Start((start * c.spill * 4) as u64))?;
        let mut labels = vec![0u32; block * c.spill];
        let replicated = self.layout == Layout::Replicated;
        let floats = if replicated { block * c.dim } else { 0 };
        let mut data = vec![0f32; floats];
        let mut ids = vec![0i64; block];
        let mut vectors = vec![0f32; floats];
        let mut order = vec![0usize; block * c.spill];
        let mut ends = vec![0usize; c.n_clusters];
        // Identical checkpoint positions for both layouts, based on the
        // equivalent replicated payload (~256 MiB).
        let interval = ((256 << 20) / (4 * c.dim + 8) / c.spill).max(1);
        while start < c.rows {
            let len = block.min(c.rows - start);
            let labels = &mut labels[..len * c.spill];
            labels_file.read_exact(cast_slice_mut(labels))?;
            if replicated {
                rows.read(start, &mut data[..len * c.dim])?;
            }
            // Stable counting sort groups each block in original row order.
            ends.fill(0);
            for &j in labels.iter() {
                ends[j as usize] += 1;
            }
            let mut cursor = 0;
            for end in &mut ends {
                let size = *end;
                *end = cursor;
                cursor += size;
            }
            for (pos, &j) in labels.iter().enumerate() {
                let next = &mut ends[j as usize];
                order[*next] = pos / c.spill;
                *next += 1;
            }
            let mut lo = 0;
            for (j, &hi) in ends.iter().enumerate() {
                let size = hi - lo;
                if size == 0 {
                    continue;
                }
                let shard = &mut self.manifest.state.shards[j];
                require(
                    size <= len && shard.written + size <= shard.size,
                    "invalid shard membership",
                )?;
                for (i, &r) in order[lo..hi].iter().enumerate() {
                    ids[i] = (start + r) as i64;
                    if replicated {
                        vectors[i * c.dim..(i + 1) * c.dim]
                            .copy_from_slice(&data[r * c.dim..(r + 1) * c.dim]);
                    }
                }
                let [id_path, vec_path] = paths(self.dir, j);
                append(id_path, cast_slice(&ids[..size]), &mut shard.ids_crc32)?;
                if replicated {
                    append(
                        vec_path,
                        cast_slice(&vectors[..size * c.dim]),
                        &mut shard.vecs_crc32,
                    )?;
                }
                shard.written += size;
                lo = hi;
            }
            start += len;
            if start == c.rows || start - self.written() >= interval {
                self.checkpoint(start)?;
            }
        }
        Ok(())
    }

    fn checkpoint(&mut self, start: usize) -> io::Result<()> {
        let state = &mut self.manifest.state;
        for (j, shard) in state.shards.iter().enumerate() {
            require(
                start < state.config.rows || shard.written == shard.size,
                "incomplete shard",
            )?;
            for path in self.layout.files(self.dir, j) {
                OpenOptions::new().write(true).open(path)?.sync_all()?;
            }
        }
        state.rows_written = start;
        self.commit()
    }
}

fn append(path: PathBuf, bytes: &[u8], crc: &mut u32) -> io::Result<()> {
    OpenOptions::new()
        .append(true)
        .open(path)?
        .write_all(bytes)?;
    let mut hash = Hasher::new_with_initial(*crc);
    hash.update(bytes);
    *crc = hash.finalize();
    Ok(())
}

/// Read each primary replica once, restoring global order in private disk
/// scratch. Check *all* replica CRCs, even if some rows are never primary.
pub(crate) fn primary_rows(
    dir: &Path,
    scratch_dir: Option<&Path>,
    graph: &merge::Merged,
    budget: usize,
) -> io::Result<Option<memmap2::MmapMut>> {
    require(
        fs::metadata(dir.join(MANIFEST))?.len() <= (budget / 12) as u64,
        "insufficient memory_budget_bytes for partition manifest",
    )?;
    let (_lock, state, _) = build::snapshot(dir, Some(false))?;
    let c = &state.config;
    require(
        c.rows == graph.rows
            && c.dim == graph.dim
            && c.metric == graph.metric
            && state.data_sha256 == graph.digest,
        "replicated partition does not match merged graph",
    )?;
    restore_primary_rows(dir, scratch_dir, &state)
}

// Also used by routed search with its already locked B1 snapshot.
fn restore_primary_rows(
    dir: &Path,
    scratch_dir: Option<&Path>,
    state: &State,
) -> io::Result<Option<memmap2::MmapMut>> {
    use crate::storage::{scratch, Mapped};
    let c = &state.config;
    let label_len = c
        .rows
        .checked_mul(c.spill)
        .filter(|&m| m <= isize::MAX as usize / 4)
        .ok_or_else(|| invalid("label file too large"))?;
    let labels = dir.join(LABELS);
    verify(
        &labels,
        (label_len * 4) as u64,
        state.labels_crc32.unwrap(),
        false,
    )?;
    let labels = Mapped::<u32>::raw(File::open(labels)?, label_len)?;
    // On resume the committed rows have already been verified. Recheck
    // the input files without allocating another full scratch generation.
    let mut data = scratch_dir
        .map(|dir| scratch(dir, c.rows * c.dim * 4))
        .transpose()?;
    let mut copied = 0;
    for (j, shard) in state.shards.iter().enumerate() {
        let [ids, vecs] = paths(dir, j);
        let n = shard.size;
        verify(&ids, (8 * n) as u64, shard.ids_crc32, false)?;
        verify(&vecs, (4 * n * c.dim) as u64, shard.vecs_crc32, false)?;
        let Some(copy) = &mut data else { continue };
        if n == 0 {
            continue;
        }
        let rows: &mut [f32] = cast_slice_mut(copy);
        let ids = Mapped::<i64>::raw(File::open(ids)?, n)?;
        let vectors = Mapped::<f32>::raw(File::open(vecs)?, n * c.dim)?;
        let mut previous = -1;
        for (&id, row) in ids.iter().zip(vectors.chunks_exact(c.dim)) {
            require(
                id > previous && (id as usize) < c.rows,
                "invalid replica ID",
            )?;
            previous = id;
            let i = id as usize;
            if labels[i * c.spill] as usize == j {
                rows[i * c.dim..(i + 1) * c.dim].copy_from_slice(row);
                copied += 1;
            }
        }
    }
    require(
        data.is_none() || copied == c.rows,
        "missing primary replicas",
    )?;
    Ok(data)
}
