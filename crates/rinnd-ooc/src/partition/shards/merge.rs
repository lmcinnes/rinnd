//! B3. Stream sorted B1 ID lists and B2 neighbor rows into disjoint global
//! row ranges. The two output prefixes and all source positions commit together.
use super::build::{graph_snapshot, GraphSnapshot};
use super::{paths, MANIFEST, NEXT};
use crate::storage::{lock_output, regular, verify, verify_prefix, write_file};
use crate::{
    invalid, require,
    storage::{read_at, sync_dir},
    Metric,
};
use bytemuck::{cast_slice, cast_slice_mut};
use crc32fast::Hasher;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

const LOCK: &str = ".merge.lock";
const OUTPUT: [&str; 2] = ["indices.i64", "distances.f32"];
const FORMAT: &str = "rinnd-merged-v1-le";
const ID_CHUNK: usize = 4096;

#[derive(Clone, Debug)]
pub struct MergeOptions {
    /// Bounds owned workspace, excluding worker stacks and the OS cache.
    pub memory_budget_bytes: usize,
    /// If supplied, limit the range and checkpoint after each range. Otherwise
    /// checkpoint after about 64 MiB of output, rounded up to a full range.
    pub range_rows: Option<usize>,
    pub threads: usize,
}

impl Default for MergeOptions {
    fn default() -> Self {
        Self {
            memory_budget_bytes: 64 << 20,
            range_rows: None,
            threads: 4,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct MergeInfo {
    pub rows: usize,
    pub dim: usize,
    pub metric: Metric,
    pub n_neighbors: usize,
    pub spill: usize,
    pub range_rows: usize,
    pub workspace_bytes: usize,
    pub resumed_rows: usize,
    pub rows_written: usize,
    pub ranges_written: usize,
    pub checkpoints_written: usize,
    pub missing_neighbors: u64,
}

#[derive(Serialize, Deserialize, PartialEq)]
struct Identity {
    format: String,
    graphs_sha256: [u8; 32],
    data_sha256: String,
    metric: Metric,
    rows: usize,
    dim: usize,
    n_neighbors: usize,
}

#[derive(Clone, Default, Serialize, Deserialize)]
struct Cursor {
    rows: usize,
    // B1 IDs, B2 neighbor IDs, B2 squared distances.
    crc32: [u32; 3],
}

#[derive(Serialize, Deserialize)]
struct State {
    identity: Identity,
    rows_written: usize,
    cursors: Vec<Cursor>,
    indices_crc32: u32,
    distances_crc32: u32,
    missing_neighbors: u64,
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    state: State,
    crc32: u32,
}

fn commit(dir: &Path, manifest: &mut Manifest) -> io::Result<()> {
    manifest.crc32 = crc32fast::hash(&serde_json::to_vec(&manifest.state)?);
    write_file(dir, NEXT, &serde_json::to_vec(manifest)?)?;
    fs::rename(dir.join(NEXT), dir.join(MANIFEST))?;
    sync_dir(dir)
}

fn checkpoint(dir: &Path, input: &GraphSnapshot) -> io::Result<Manifest> {
    let c = &input.partition.config;
    let identity = Identity {
        format: FORMAT.into(),
        graphs_sha256: input.fingerprint,
        data_sha256: input.partition.data_sha256.clone(),
        metric: c.metric,
        rows: c.rows,
        dim: c.dim,
        n_neighbors: input.k,
    };
    let path = dir.join(MANIFEST);
    regular(&path)?;
    if path.try_exists()? {
        require(
            fs::metadata(&path)?.len() <= 65536 + c.n_clusters as u64 * 256,
            "oversized merge manifest",
        )?;
        let m: Manifest = serde_json::from_slice(&fs::read(path)?)?;
        let state = &m.state;
        require(
            m.crc32 == crc32fast::hash(&serde_json::to_vec(state)?),
            "merge manifest checksum mismatch",
        )?;
        require(state.identity == identity, "merge inputs changed")?;
        require(
            state.rows_written <= c.rows
                && state.cursors.len() == c.n_clusters
                && state.missing_neighbors <= (state.rows_written * input.k) as u64
                && state.cursors.iter().map(|p| p.rows as u128).sum::<u128>()
                    == state.rows_written as u128 * c.spill as u128,
            "inconsistent merge checkpoint",
        )?;
        return Ok(m);
    }
    for entry in fs::read_dir(dir)? {
        let name = entry?.file_name();
        require(name == LOCK || name == NEXT, "unrecognized merge directory")?;
    }
    let mut m = Manifest {
        state: State {
            identity,
            rows_written: 0,
            cursors: vec![Cursor::default(); c.n_clusters],
            indices_crc32: 0,
            distances_crc32: 0,
            missing_neighbors: 0,
        },
        crc32: 0,
    };
    commit(dir, &mut m)?;
    Ok(m)
}

/// Validated, locked B3 snapshot. A B4 job needs only these two files,
/// their manifest and the original rows (or a matching B1 replica set).
pub(crate) struct Merged {
    _lock: File,
    pub rows: usize,
    pub dim: usize,
    pub k: usize,
    pub metric: Metric,
    pub digest: String,
    pub fingerprint: [u8; 32],
    pub ids: crate::storage::Mapped<i64>,
    pub distances: crate::storage::Mapped<f32>,
}

pub(crate) fn merged_snapshot(dir: &Path, budget: usize) -> io::Result<Merged> {
    use sha2::{Digest, Sha256};
    regular(&dir.join(LOCK))?;
    let lock = File::open(dir.join(LOCK))?;
    lock.try_lock_shared()
        .map_err(|_| invalid("merge directory is busy"))?;
    let path = dir.join(MANIFEST);
    regular(&path)?;
    require(
        fs::metadata(&path)?.len() <= (budget / 12) as u64,
        "insufficient memory_budget_bytes for merge manifest",
    )?;
    let bytes = fs::read(path)?;
    let m: Manifest = serde_json::from_slice(&bytes)?;
    let state = m.state;
    require(
        m.crc32 == crc32fast::hash(&serde_json::to_vec(&state)?),
        "merge manifest checksum mismatch",
    )?;
    let c = state.identity;
    let (rows, dim, k) = (c.rows, c.dim, c.n_neighbors);
    crate::check_native_shape(rows, dim, k)?;
    require(
        c.format == FORMAT
            && state.rows_written == rows
            && !state.cursors.is_empty()
            && state.cursors.iter().all(|p| p.rows <= rows)
            && state.missing_neighbors <= (rows * k) as u64
            && c.data_sha256.len() == 64,
        "incomplete or invalid merged graph",
    )?;
    let [ids, distances] = OUTPUT.map(|name| dir.join(name));
    verify(&ids, (rows * k * 8) as u64, state.indices_crc32, false)?;
    verify(
        &distances,
        (rows * k * 4) as u64,
        state.distances_crc32,
        false,
    )?;
    Ok(Merged {
        _lock: lock,
        rows,
        dim,
        k,
        metric: c.metric,
        digest: c.data_sha256,
        fingerprint: Sha256::digest(&bytes).into(),
        ids: crate::storage::Mapped::raw(File::open(ids)?, rows * k)?,
        distances: crate::storage::Mapped::raw(File::open(distances)?, rows * k)?,
    })
}

fn extend(crc: &mut u32, bytes: &[u8]) {
    let mut h = Hasher::new_with_initial(*crc);
    h.update(bytes);
    *crc = h.finalize();
}

struct Plan {
    range: usize,
    bytes: usize,
    table: usize,
}

impl Plan {
    fn new(
        rows: usize,
        k: usize,
        spill: usize,
        metadata: usize,
        opt: &MergeOptions,
    ) -> io::Result<Self> {
        require(
            rows <= isize::MAX as usize / 8 / k,
            "graph files exceed supported length",
        )?;
        let table = (2 * k).next_power_of_two();
        // One input row for each membership, one output row, spill offsets
        // per row, a single shared ID read buffer and one ID set per worker.
        let fixed =
            metadata as u128 + ID_CHUNK as u128 * 8 + opt.threads as u128 * table as u128 * 8;
        let per_row = 12 * k as u128 * (spill as u128 + 1) + 8 * spill as u128;
        let budget = opt.memory_budget_bytes.min(isize::MAX as usize) as u128;
        let range = ((budget.saturating_sub(fixed) / per_row) as usize)
            .min(rows)
            .min(opt.range_rows.unwrap_or(rows));
        require(
            range > 0,
            "insufficient memory_budget_bytes or zero range_rows",
        )?;
        Ok(Self {
            range,
            bytes: (fixed + per_row * range as u128) as usize,
            table,
        })
    }
}

struct Inputs<'a> {
    partition: &'a Path,
    graphs: &'a Path,
    snapshot: &'a GraphSnapshot,
}

impl Inputs<'_> {
    fn files(&self, j: usize) -> [PathBuf; 3] {
        let [ids, _] = paths(self.partition, j);
        [
            ids,
            self.graphs.join(format!("c{j:05}.idx.i64")),
            self.graphs.join(format!("c{j:05}.dist.f32")),
        ]
    }

    fn check_crc(&self, j: usize, cursor: &Cursor) -> io::Result<()> {
        let shard = &self.snapshot.graphs[j];
        require(
            cursor.crc32
                == [
                    self.snapshot.partition.shards[j].ids_crc32,
                    shard.indices_crc32,
                    shard.distances_crc32,
                ],
            "shard input checksum mismatch",
        )
    }

    fn verify(&self, state: &State) -> io::Result<()> {
        let k = self.snapshot.k;
        for (j, cursor) in state.cursors.iter().enumerate() {
            let n = self.snapshot.graphs[j].rows;
            require(
                cursor.rows <= n && cursor.rows <= state.rows_written,
                "invalid merge cursor",
            )?;
            for (i, path) in self.files(j).iter().enumerate() {
                regular(path)?;
                let f = File::open(path)?;
                let stride = [8, k * 8, k * 4][i];
                require(
                    f.metadata()?.len() == (n * stride) as u64,
                    "wrong merge input length",
                )?;
                if cursor.rows != 0 {
                    verify_prefix(path, &f, (cursor.rows * stride) as u64, cursor.crc32[i])?;
                }
            }
            if cursor.rows == n {
                self.check_crc(j, cursor)?;
            }
        }
        Ok(())
    }
}

struct Batch {
    // Each slot holds an offset into the two flat candidate buffers.
    positions: Vec<usize>,
    indices: Vec<i64>,
    distances: Vec<f32>,
    out_idx: Vec<i64>,
    out_dist: Vec<f32>,
    ids: Vec<i64>,
}

impl Batch {
    fn new(range: usize, spill: usize, k: usize) -> Self {
        Self {
            positions: vec![usize::MAX; range * spill],
            indices: vec![0; range * spill * k],
            distances: vec![0.; range * spill * k],
            out_idx: vec![-1; range * k],
            out_dist: vec![f32::INFINITY; range * k],
            ids: vec![0; ID_CHUNK],
        }
    }

    fn load(&mut self, src: &Inputs<'_>, state: &mut State, end: usize) -> io::Result<()> {
        let start = state.rows_written;
        let k = src.snapshot.k;
        let spill = src.snapshot.partition.config.spill;
        let positions = &mut self.positions[..(end - start) * spill];
        positions.fill(usize::MAX);
        let mut used = 0;
        // Open a constant number of files at a time. A chunk may contain IDs
        // for the next range. Advance and checksum only the consumed prefix.
        for (j, cursor) in state.cursors.iter_mut().enumerate() {
            let size = src.snapshot.graphs[j].rows;
            if cursor.rows == size {
                continue;
            }
            let [id_path, idx_path, dist_path] = src.files(j);
            let file = File::open(id_path)?;
            let first = cursor.rows;
            let base = used;
            let mut previous = None;
            while cursor.rows < size {
                let buf = &mut self.ids[..ID_CHUNK.min(size - cursor.rows)];
                read_at(&file, cast_slice_mut(buf), (cursor.rows * 8) as u64)?;
                let mut take = 0;
                for &id in buf.iter() {
                    require(
                        id >= start as i64
                            && id < state.identity.rows as i64
                            && previous.is_none_or(|x| id > x),
                        "invalid or unordered shard IDs",
                    )?;
                    if id >= end as i64 {
                        break;
                    }
                    previous = Some(id);
                    let row = (id as usize - start) * spill;
                    let slot = positions[row..row + spill]
                        .iter_mut()
                        .find(|p| **p == usize::MAX)
                        .ok_or_else(|| invalid("too many shard memberships"))?;
                    *slot = used;
                    used += k;
                    take += 1;
                }
                extend(&mut cursor.crc32[0], cast_slice(&buf[..take]));
                cursor.rows += take;
                if take < buf.len() {
                    break;
                }
            }
            if used > base {
                let ids = cast_slice_mut(&mut self.indices[base..used]);
                let ds = cast_slice_mut(&mut self.distances[base..used]);
                read_at(&File::open(idx_path)?, ids, (first * k * 8) as u64)?;
                read_at(&File::open(dist_path)?, ds, (first * k * 4) as u64)?;
                extend(&mut cursor.crc32[1], ids);
                extend(&mut cursor.crc32[2], ds);
            }
            if cursor.rows == size {
                src.check_crc(j, cursor)?;
            }
        }
        require(used == positions.len() * k, "incomplete shard membership")
    }

    fn merge(
        &mut self,
        rows: usize,
        start: usize,
        count: usize,
        k: usize,
        spill: usize,
        table: usize,
    ) -> io::Result<u64> {
        let chunk = count.div_ceil(rayon::current_num_threads());
        let indices = &self.indices;
        let distances = &self.distances;
        self.positions[..count * spill]
            .par_chunks_mut(chunk * spill)
            .zip(self.out_idx[..count * k].par_chunks_mut(chunk * k))
            .zip(self.out_dist[..count * k].par_chunks_mut(chunk * k))
            .enumerate()
            .map(|(group, ((slots, ids), ds))| {
                let mut seen = vec![-1; table];
                let mut missing = 0;
                for (i, ((heads, out), dist)) in slots
                    .chunks_exact_mut(spill)
                    .zip(ids.chunks_exact_mut(k))
                    .zip(ds.chunks_exact_mut(k))
                    .enumerate()
                {
                    let row = start + group * chunk + i;
                    for &pos in heads.iter() {
                        validate_row(row, rows, &indices[pos..pos + k], &distances[pos..pos + k])?;
                    }
                    missing += merge_row(heads, indices, distances, &mut seen, out, dist) as u64;
                }
                Ok(missing)
            })
            .try_reduce(|| 0, |a, b| Ok(a + b))
    }
}

pub(super) fn validate_row(row: usize, n: usize, ids: &[i64], distances: &[f32]) -> io::Result<()> {
    let mut last = (-1., -1);
    for (&id, &d) in ids.iter().zip(distances) {
        if id == -1 && d == f32::INFINITY {
            last = (d, id);
            continue;
        }
        require(
            (id as usize) < n && id != row as i64 && d.is_finite() && d >= 0. && (d, id) > last,
            "invalid shard neighbor or ordering",
        )?;
        last = (d, id);
    }
    Ok(())
}

// Each list is ordered by (squared L2, global ID). The first occurrence
// of a neighbor is its best score, even if different shards disagree.
fn merge_row(
    heads: &mut [usize],
    ids: &[i64],
    ds: &[f32],
    seen: &mut [i64],
    out: &mut [i64],
    dist: &mut [f32],
) -> usize {
    seen.fill(-1);
    let mask = seen.len() - 1;
    let mut written = 0;
    while written < out.len() {
        let mut best = (f32::INFINITY, -1);
        let mut winner = None;
        for (j, &pos) in heads.iter().enumerate() {
            if pos != usize::MAX && (ds[pos], ids[pos]) < best {
                best = (ds[pos], ids[pos]);
                winner = Some(j);
            }
        }
        let Some(j) = winner else { break };
        heads[j] += 1;
        if heads[j].is_multiple_of(out.len()) {
            heads[j] = usize::MAX;
        }
        let (d, id) = best;
        let mut bin = (id as usize).wrapping_mul(0x9e3779b9) & mask;
        while seen[bin] != -1 && seen[bin] != id {
            bin = (bin + 1) & mask;
        }
        if seen[bin] == id {
            continue;
        }
        seen[bin] = id;
        out[written] = id;
        dist[written] = d;
        written += 1;
    }
    out[written..].fill(-1);
    dist[written..].fill(f32::INFINITY);
    out.len() - written
}

/// Merge all committed B2 shards in B1 global row order. Input vectors are
/// not required. Use a new private output directory or resume the same job.
pub fn merge_shard_graphs(
    partition: impl AsRef<Path>,
    graphs: impl AsRef<Path>,
    output: impl AsRef<Path>,
    options: MergeOptions,
) -> io::Result<MergeInfo> {
    merge_shard_graphs_with_progress(partition, graphs, output, options, |_| Ok(()))
}

/// Call progress after each durable checkpoint. Returning an error interrupts the job.
/// The workspace and worker count may be changed when resuming.
pub fn merge_shard_graphs_with_progress(
    partition: impl AsRef<Path>,
    graphs: impl AsRef<Path>,
    output: impl AsRef<Path>,
    options: MergeOptions,
    mut progress: impl FnMut(&MergeInfo) -> io::Result<()>,
) -> io::Result<MergeInfo> {
    let (partition, graphs, out) = (partition.as_ref(), graphs.as_ref(), output.as_ref());
    require(
        (1..=256).contains(&options.threads),
        "threads must be in 1..=256",
    )?;
    // Reserve space for both input manifests, deserialized per-shard state,
    // output cursors, serialization during checkpoints and verification buffers.
    let mut metadata = 256 << 10;
    for dir in [partition, graphs] {
        let file = dir.join(MANIFEST);
        regular(&file)?;
        let len = fs::metadata(file)?.len() as usize;
        metadata = usize::saturating_add(metadata, len.saturating_mul(12));
    }
    require(
        metadata < options.memory_budget_bytes,
        "insufficient memory_budget_bytes for merge metadata",
    )?;
    let snapshot = graph_snapshot(partition, graphs)?;
    let c = &snapshot.partition.config;
    let k = snapshot.k;
    let plan = Plan::new(c.rows, k, c.spill, metadata, &options)?;
    let input = Inputs {
        partition,
        graphs,
        snapshot: &snapshot,
    };
    let _lock = lock_output(out, LOCK)?;
    let mut m = checkpoint(out, &snapshot)?;
    input.verify(&m.state)?;
    let resumed = m.state.rows_written;
    let mut info = MergeInfo {
        rows: c.rows,
        dim: c.dim,
        metric: c.metric,
        n_neighbors: k,
        spill: c.spill,
        range_rows: plan.range,
        workspace_bytes: plan.bytes,
        resumed_rows: resumed,
        rows_written: resumed,
        ranges_written: 0,
        checkpoints_written: 0,
        missing_neighbors: m.state.missing_neighbors,
    };
    let [idx_path, dist_path] = OUTPUT.map(|name| out.join(name));
    verify(
        &idx_path,
        (resumed * k * 8) as u64,
        m.state.indices_crc32,
        resumed < c.rows,
    )?;
    verify(
        &dist_path,
        (resumed * k * 4) as u64,
        m.state.distances_crc32,
        resumed < c.rows,
    )?;
    if resumed == c.rows {
        return Ok(info);
    }
    let mut indices = OpenOptions::new().append(true).open(idx_path)?;
    let mut distances = OpenOptions::new().append(true).open(dist_path)?;
    sync_dir(out)?;
    let mut batch = Batch::new(plan.range, c.spill, k);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(options.threads)
        .build()
        .map_err(io::Error::other)?;
    // Separate the memory limit from the sync frequency. Tiny buffers should
    // not force a file sync and manifest replacement every few thousand rows.
    let interval = options
        .range_rows
        .map_or_else(|| (64usize << 20).div_ceil(k * 12), |_| plan.range);
    let mut committed = resumed;
    while info.rows_written < c.rows {
        let count = plan.range.min(c.rows - info.rows_written);
        let end = info.rows_written + count;
        batch.load(&input, &mut m.state, end)?;
        let missing =
            pool.install(|| batch.merge(c.rows, info.rows_written, count, k, c.spill, plan.table))?;
        let ii = cast_slice(&batch.out_idx[..count * k]);
        let dd = cast_slice(&batch.out_dist[..count * k]);
        indices.write_all(ii)?;
        distances.write_all(dd)?;
        extend(&mut m.state.indices_crc32, ii);
        extend(&mut m.state.distances_crc32, dd);
        m.state.rows_written = end;
        m.state.missing_neighbors += missing;
        info.rows_written = end;
        info.missing_neighbors = m.state.missing_neighbors;
        info.ranges_written += 1;
        if end == c.rows || end - committed >= interval {
            indices.sync_all()?;
            distances.sync_all()?;
            commit(out, &mut m)?;
            committed = end;
            info.checkpoints_written += 1;
            progress(&info)?;
        }
    }
    Ok(info)
}

#[cfg(feature = "python")]
mod shuffle;
#[cfg(feature = "python")]
pub(crate) use shuffle::{merge_range, MergeWriter, Receipt};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_duplicate_score_ties_padding_and_64_bit_ids() {
        let big = i32::MAX as i64 + 4;
        // Shards rank the same neighbor differently. The two tied
        // candidates must remain ordered by global ID.
        let mut idx = [0; 5];
        let mut d = [0.; 5];
        let missing = merge_row(
            &mut [0, 5],
            &[big, 7, 8, -1, -1, 7, 8, 2, -1, -1],
            &[
                0.,
                1.,
                4.,
                f32::INFINITY,
                f32::INFINITY,
                0.5,
                0.5,
                2.,
                f32::INFINITY,
                f32::INFINITY,
            ],
            &mut [-1; 16],
            &mut idx,
            &mut d,
        );
        assert_eq!(missing, 1);
        assert_eq!(idx, [big, 7, 8, 2, -1]);
        assert_eq!(d, [0., 0.5, 0.5, 2., f32::INFINITY]);
    }

    #[test]
    fn reject_invalid_candidates_and_impossible_shapes() {
        for (id, d) in [
            (9, 1.),
            (3, 1.),
            (-2, f32::INFINITY),
            (-1, 0.),
            (0, f32::NAN),
            (0, -1.),
            (0, f32::INFINITY),
        ] {
            assert!(validate_row(3, 9, &[id], &[d]).is_err());
        }
        assert!(validate_row(0, 9, &[2, 1], &[1., 1.]).is_err());
        assert!(validate_row(0, 9, &[-1, 1], &[f32::INFINITY, 1.]).is_err());
        assert!(Plan::new(usize::MAX, 2, 1, 0, &MergeOptions::default()).is_err());
    }

    #[test]
    fn workspace_does_not_scale_with_global_rows() -> io::Result<()> {
        let opt = MergeOptions {
            memory_budget_bytes: 1 << 20,
            ..Default::default()
        };
        let small = Plan::new(100_000, 30, 3, 300_000, &opt)?;
        let large = Plan::new(10_000_000_000, 30, 3, 300_000, &opt)?;
        assert!(large.bytes <= opt.memory_budget_bytes);
        assert_eq!((small.range, small.bytes), (large.range, large.bytes));
        Ok(())
    }
}
