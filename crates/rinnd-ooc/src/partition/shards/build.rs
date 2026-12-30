//! Local and distributed shard scheduling share a parallel graph-only RINND kernel.
use super::Rows;
use super::{paths, regular, verify, write_file, Layout, Manifest, State, LOCK, MANIFEST, NEXT};
use crate::{invalid, require, storage::sync_dir, Metric, PartitionSource};
use bytemuck::{cast_slice, cast_slice_mut, Pod};
use rayon::prelude::*;
use rinnd_core::distance::{Distance, SquaredEuclidean};
use rinnd_core::NNDescentBuilder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

const GRAPH_LOCK: &str = ".graphs.lock";

#[derive(Clone, Debug)]
pub struct ShardBuildOptions {
    /// Number of non-self neighbors to persist, padding short rows.
    pub n_neighbors: usize,
    /// Width used internally by NN-Descent. Defaults to twice n_neighbors.
    pub build_width: Option<usize>,
    pub brute_force_threshold: usize,
    pub threads: usize,
    /// Optional additional limit on the B1 shard sizes accepted by this worker.
    pub max_shard_rows: Option<usize>,
}

impl Default for ShardBuildOptions {
    fn default() -> Self {
        Self {
            n_neighbors: 30,
            build_width: None,
            brute_force_threshold: 4096,
            threads: 4,
            max_shard_rows: None,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ShardGraphInfo {
    pub id: usize,
    pub rows: usize,
    pub exact: bool,
    pub resumed: bool,
    pub load_seconds: f64,
    pub build_seconds: f64,
    pub write_seconds: f64,
}

#[derive(Debug, Serialize)]
pub struct ShardBuildInfo {
    pub rows: usize,
    pub dim: usize,
    pub n_neighbors: usize,
    pub build_width: usize,
    pub resumed_shards: usize,
    pub validation_seconds: f64,
    pub shards: Vec<ShardGraphInfo>,
}

/// Emitted after input validation and after each durable shard checkpoint.
/// Returning an error from the callback interrupts the build at a safe boundary.
pub enum ShardBuildEvent<'a> {
    Ready,
    Committed(&'a ShardGraphInfo),
}

#[derive(Serialize, Deserialize, PartialEq)]
struct Settings {
    format: String,
    partition_sha256: [u8; 32],
    data_sha256: String,
    rows: usize,
    dim: usize,
    metric: Metric,
    seed: u64,
    n_neighbors: usize,
    build_width: usize,
    brute_force_threshold: usize,
    threads: usize,
}

fn settings(
    c: &super::Config,
    hash: &str,
    fingerprint: [u8; 32],
    options: &ShardBuildOptions,
) -> Settings {
    let k = options.n_neighbors;
    let width = options.build_width.unwrap_or(k.saturating_mul(2));
    Settings {
        format: "rinnd-shard-graphs-v1-le".into(),
        partition_sha256: fingerprint,
        data_sha256: hash.to_owned(),
        rows: c.rows,
        dim: c.dim,
        metric: c.metric,
        seed: c.seed,
        n_neighbors: k,
        build_width: width,
        brute_force_threshold: options.brute_force_threshold,
        threads: options.threads,
    }
}

#[derive(Serialize, Deserialize)]
pub(super) struct Checkpoint {
    pub rows: usize,
    pub indices_crc32: u32,
    pub distances_crc32: u32,
}

#[derive(Serialize, Deserialize)]
struct Progress {
    settings: Settings,
    shards: Vec<Option<Checkpoint>>,
}

#[derive(Serialize, Deserialize)]
struct GraphManifest {
    state: Progress,
    crc32: u32,
}

fn graph_bytes(manifest: &mut GraphManifest) -> io::Result<Vec<u8>> {
    manifest.crc32 = crc32fast::hash(&serde_json::to_vec(&manifest.state)?);
    Ok(serde_json::to_vec(manifest)?)
}

fn save(dir: &Path, manifest: &mut GraphManifest) -> io::Result<()> {
    write_file(dir, NEXT, &graph_bytes(manifest)?)?;
    fs::rename(dir.join(NEXT), dir.join(MANIFEST))?;
    sync_dir(dir)
}

fn graph_manifest(path: &Path, count: usize) -> io::Result<(GraphManifest, [u8; 32])> {
    require(
        fs::metadata(path)?.len() <= 65536 + count as u64 * 256,
        "invalid graph manifest size",
    )?;
    let bytes = fs::read(path)?;
    let m: GraphManifest = serde_json::from_slice(&bytes)?;
    require(
        m.crc32 == crc32fast::hash(&serde_json::to_vec(&m.state)?),
        "graph manifest checksum mismatch",
    )?;
    Ok((m, Sha256::digest(bytes).into()))
}

fn open_output(dir: &Path, settings: Settings, count: usize) -> io::Result<(File, GraphManifest)> {
    let lock = crate::storage::lock_output(dir, GRAPH_LOCK)?;
    let path = dir.join(MANIFEST);
    regular(&path)?;
    let manifest = if path.try_exists()? {
        let (m, _) = graph_manifest(&path, count)?;
        require(
            m.state.settings == settings && m.state.shards.len() == count,
            "graph settings or partition changed",
        )?;
        m
    } else {
        for entry in fs::read_dir(dir)? {
            let name = entry?.file_name();
            require(
                name == GRAPH_LOCK || name == NEXT,
                "unrecognized graph directory",
            )?;
        }
        let mut m = GraphManifest {
            state: Progress {
                settings,
                shards: (0..count).map(|_| None).collect(),
            },
            crc32: 0,
        };
        save(dir, &mut m)?;
        m
    };
    Ok((lock, manifest))
}

// Read only the committed B1 metadata here. Each shard is checked while it
// is loaded, avoiding an extra scan that would also preheat all replicas.
pub(super) fn snapshot(dir: &Path, ids_only: Option<bool>) -> io::Result<(File, State, [u8; 32])> {
    require(
        cfg!(all(target_endian = "little", target_pointer_width = "64")),
        "requires little-endian 64-bit host",
    )?;
    require(
        dir.symlink_metadata()?.is_dir() && dir.join("shards").symlink_metadata()?.is_dir(),
        "invalid partition directory",
    )?;
    regular(&dir.join(LOCK))?;
    let lock = File::open(dir.join(LOCK))?;
    lock.try_lock_shared()
        .map_err(|_| invalid("partition directory is busy"))?;
    let path = dir.join(MANIFEST);
    regular(&path)?;
    require(
        fs::metadata(&path)?.len() <= 64 << 20,
        "oversized partition manifest",
    )?;
    let bytes = fs::read(path)?;
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    let state = manifest.state;
    require(
        manifest.crc32 == crc32fast::hash(&serde_json::to_vec(&state)?),
        "partition manifest checksum mismatch",
    )?;
    let ids = state.format == Layout::Ids.format();
    require(
        ids || state.format == Layout::Replicated.format(),
        "unknown partition layout",
    )?;
    require(
        ids_only.is_none_or(|want| want == ids),
        "pass the original source only for an ID-only partition",
    )?;
    let c = &state.config;
    require(
        c.rows > 0
            && (1..=65536).contains(&c.dim)
            && c.spill > 0
            && c.spill < c.n_clusters
            && state.shards.len() == c.n_clusters
            && state.rows_written == c.rows
            && state.labels_crc32.is_some()
            && state.router_crc32.is_some()
            && state
                .shards
                .iter()
                .all(|s| s.written == s.size && s.size <= c.cap_rows.min(c.rows))
            && state.shards.iter().map(|s| s.size as u128).sum::<u128>()
                == c.rows as u128 * c.spill as u128,
        "incomplete or inconsistent partition",
    )?;
    Ok((lock, state, Sha256::digest(bytes).into()))
}

/// Hold both shared locks until the consumer has published its final range.
pub(super) struct GraphSnapshot {
    _partition_lock: File,
    _graph_lock: Option<File>,
    pub partition: State,
    pub graphs: Vec<Checkpoint>,
    pub k: usize,
    pub fingerprint: [u8; 32],
}

/// Reconstruct the canonical B2 identity from worker checksums. The graph
/// arrays live in the scheduler until the last merge range has committed.
#[cfg(feature = "python")]
pub(super) fn shuffled_snapshot(
    dir: &Path,
    opts: &ShardBuildOptions,
    digest: &str,
    receipts: &[(usize, u32, u32, u32)],
) -> io::Result<GraphSnapshot> {
    let (lock, state, partition_sha) = snapshot(dir, Some(true))?;
    let c = &state.config;
    let k = opts.n_neighbors;
    let settings = settings(c, &state.data_sha256, partition_sha, opts);
    require(
        digest == state.data_sha256
            && receipts.len() == c.n_clusters
            && (1..=256).contains(&opts.threads)
            && k > 0
            && k < c.rows
            && settings.build_width >= k
            && settings.build_width < i32::MAX as usize
            && c.rows <= isize::MAX as usize / 12 / k,
        "invalid distributed graph settings",
    )?;
    let mut shards = Vec::with_capacity(c.n_clusters);
    for (s, &(rows, ids_crc, indices_crc32, distances_crc32)) in state.shards.iter().zip(receipts) {
        require(
            rows == s.size && ids_crc == s.ids_crc32,
            "shuffled shard membership mismatch",
        )?;
        shards.push(Some(Checkpoint {
            rows,
            indices_crc32,
            distances_crc32,
        }));
    }
    let mut manifest = GraphManifest {
        state: Progress { settings, shards },
        crc32: 0,
    };
    let fingerprint = Sha256::digest(graph_bytes(&mut manifest)?).into();
    Ok(GraphSnapshot {
        _partition_lock: lock,
        _graph_lock: None,
        partition: state,
        graphs: manifest.state.shards.into_iter().flatten().collect(),
        k,
        fingerprint,
    })
}

pub(super) fn graph_snapshot(partition: &Path, graphs: &Path) -> io::Result<GraphSnapshot> {
    let (part_lock, state, digest) = snapshot(partition, None)?;
    require(
        graphs.symlink_metadata()?.is_dir(),
        "invalid graph directory",
    )?;
    let lock = graphs.join(GRAPH_LOCK);
    regular(&lock)?;
    let graph_lock = File::open(lock)?;
    graph_lock
        .try_lock_shared()
        .map_err(|_| invalid("graph directory is busy"))?;
    let path = graphs.join(MANIFEST);
    regular(&path)?;
    let c = &state.config;
    let (manifest, fingerprint) = graph_manifest(&path, c.n_clusters)?;
    let settings = manifest.state.settings;
    let k = settings.n_neighbors;
    require(
        settings.format == "rinnd-shard-graphs-v1-le"
            && settings.partition_sha256 == digest
            && settings.data_sha256 == state.data_sha256
            && settings.rows == c.rows
            && settings.dim == c.dim
            && settings.metric == c.metric
            && k > 0
            && k < c.rows
            && manifest.state.shards.len() == c.n_clusters,
        "shard graph and partition mismatch",
    )?;
    let graphs = manifest
        .state
        .shards
        .into_iter()
        .zip(&state.shards)
        .map(|(item, shard)| {
            item.filter(|g| g.rows == shard.size)
                .ok_or_else(|| invalid("incomplete shard graphs"))
        })
        .collect::<io::Result<_>>()?;
    Ok(GraphSnapshot {
        _partition_lock: part_lock,
        _graph_lock: Some(graph_lock),
        partition: state,
        graphs,
        k,
        fingerprint,
    })
}

pub(super) fn read_checked<T: Pod>(path: &Path, count: usize, crc: u32) -> io::Result<Vec<T>> {
    require(
        count <= isize::MAX as usize / size_of::<T>(),
        "shard too large",
    )?;
    regular(path)?;
    let mut f = File::open(path)?;
    require(
        f.metadata()?.len() == (count * size_of::<T>()) as u64,
        "invalid shard length",
    )?;
    let mut values = vec![T::zeroed(); count];
    f.read_exact(cast_slice_mut(&mut values))?;
    require(
        crc32fast::hash(cast_slice(&values)) == crc,
        "shard checksum mismatch",
    )?;
    Ok(values)
}

fn graph(
    ids: &[i64],
    values: &[f32],
    d: usize,
    k: usize,
    width: usize,
    seed: u64,
    exact: bool,
) -> (Vec<i64>, Vec<f32>) {
    let n = ids.len();
    let approx = (!exact).then(|| {
        NNDescentBuilder::new(values, n, d)
            .n_neighbors(width)
            .random_seed(seed)
            .build_graph_with_distance(SquaredEuclidean, None)
            .graph
    });
    let mut indices = vec![-1; n * k];
    let mut distances = vec![f32::INFINITY; n * k];
    let row = |i: usize| &values[i * d..(i + 1) * d];
    let cmp = |a: &(f32, i64), b: &(f32, i64)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    indices
        .par_chunks_mut(k)
        .zip(distances.par_chunks_mut(k))
        .enumerate()
        .for_each_init(Vec::new, |neighbors, (i, (idx, dist))| {
            neighbors.clear();
            if let Some(g) = &approx {
                for t in i * g.k..(i + 1) * g.k {
                    let r = g.indices[t] as usize;
                    let s = g.distances[t];
                    if r < n && r != i && s.is_finite() && s >= 0. {
                        neighbors.push((s, ids[r]));
                    }
                }
                neighbors.sort_unstable_by(cmp);
                neighbors.dedup_by_key(|p| p.1);
            }
            // Exact small shards, and repair any incomplete NN-Descent rows.
            if neighbors.len() < k {
                neighbors.clear();
                neighbors.extend(
                    (0..n)
                        .filter(|&r| r != i)
                        .map(|r| (SquaredEuclidean.distance(row(i), row(r)), ids[r])),
                );
                if neighbors.len() > k {
                    neighbors.select_nth_unstable_by(k, cmp);
                    neighbors.truncate(k);
                }
                neighbors.sort_unstable_by(cmp);
            }
            for (slot, &(s, id)) in neighbors.iter().take(k).enumerate() {
                idx[slot] = id;
                dist[slot] = s;
            }
        });
    (indices, distances)
}

/// Build durable per-shard graphs from a completed B1 partition.
/// Pass the original immutable source for ID-only shards, otherwise None.
pub fn build_shard_graphs(
    partition: impl AsRef<Path>,
    output: impl AsRef<Path>,
    source: Option<PartitionSource<'_>>,
    options: ShardBuildOptions,
) -> io::Result<ShardBuildInfo> {
    build_shard_graphs_with_progress(partition, output, source, options, |_| Ok(()))
}

/// As [build_shard_graphs], with a synchronous callback at shard boundaries.
pub fn build_shard_graphs_with_progress(
    partition: impl AsRef<Path>,
    output: impl AsRef<Path>,
    source: Option<PartitionSource<'_>>,
    options: ShardBuildOptions,
    mut progress: impl FnMut(ShardBuildEvent<'_>) -> io::Result<()>,
) -> io::Result<ShardBuildInfo> {
    let start = Instant::now();
    let (mut jobs, rows) = GraphJobs::open(partition.as_ref(), output.as_ref(), source, options)?;
    let c = &jobs.state.config;
    let k = jobs.manifest.state.settings.n_neighbors;
    let width = jobs.manifest.state.settings.build_width;
    let mut report = ShardBuildInfo {
        rows: c.rows,
        dim: c.dim,
        n_neighbors: k,
        build_width: width,
        resumed_shards: 0,
        validation_seconds: start.elapsed().as_secs_f64(),
        shards: Vec::with_capacity(c.n_clusters),
    };
    progress(ShardBuildEvent::Ready)?;
    for j in jobs.order() {
        let t = Instant::now();
        let n = jobs.state.shards[j].size;
        let exact = jobs.exact(j);
        let ids = jobs.ids(j)?;
        let mut info = ShardGraphInfo {
            id: j,
            rows: n,
            exact,
            resumed: false,
            load_seconds: 0.,
            build_seconds: 0.,
            write_seconds: 0.,
        };
        if jobs.verify_existing(j)? {
            info.resumed = true;
            report.resumed_shards += 1;
            info.load_seconds = t.elapsed().as_secs_f64();
        } else {
            let data = jobs.values(j, &ids, rows.as_ref())?;
            info.load_seconds = t.elapsed().as_secs_f64();
            let t = Instant::now();
            let (indices, distances) = jobs.pool.install(|| {
                graph(
                    &ids,
                    &data,
                    jobs.state.config.dim,
                    k,
                    width,
                    jobs.seed(j),
                    exact,
                )
            });
            drop(data);
            info.build_seconds = t.elapsed().as_secs_f64();
            let t = Instant::now();
            jobs.save_result(j, &indices, &distances)?;
            info.write_seconds = t.elapsed().as_secs_f64();
        }
        progress(ShardBuildEvent::Committed(&info))?;
        report.shards.push(info);
    }
    Ok(report)
}

/// Only the coordinator owns the B1 read lock and B2 write lock. The
/// distributed worker kernel never sees output paths or modifies a manifest.
pub(crate) struct GraphJobs {
    dir: PathBuf,
    out: PathBuf,
    state: State,
    manifest: GraphManifest,
    pool: rayon::ThreadPool,
    _input_lock: File,
    _output_lock: File,
}

impl GraphJobs {
    pub(crate) fn open<'a>(
        dir: &Path,
        out: &Path,
        source: Option<PartitionSource<'a>>,
        options: ShardBuildOptions,
    ) -> io::Result<(Self, Option<Rows<'a>>)> {
        let (_input_lock, state, fingerprint) = snapshot(dir, Some(source.is_some()))?;
        let c = &state.config;
        let k = options.n_neighbors;
        let width = options.build_width.unwrap_or(k.saturating_mul(2));
        require(
            (1..=256).contains(&options.threads)
                && k > 0
                && k < c.rows
                && k <= width
                && width < i32::MAX as usize,
            "invalid thread count, neighbor count or build width",
        )?;
        for s in &state.shards {
            let n = s.size;
            require(
                n < i32::MAX as usize
                    && n <= options.max_shard_rows.unwrap_or(c.cap_rows)
                    && n <= isize::MAX as usize / 4 / c.dim
                    && n <= isize::MAX as usize / 12 / width,
                "oversized shard or graph, reduce width or repartition",
            )?;
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(options.threads)
            .build()
            .map_err(io::Error::other)?;
        let rows = source.map(|src| Rows::open(src, c.metric)).transpose()?;
        if let Some(source) = &rows {
            require(
                source.len == c.rows
                    && source.dim == c.dim
                    && pool.install(|| source.validate(8192))? == state.data_sha256,
                "original partition source changed",
            )?;
        }
        let settings = settings(c, &state.data_sha256, fingerprint, &options);
        let (_output_lock, manifest) = open_output(out, settings, c.n_clusters)?;

        Ok((
            Self {
                dir: dir.to_owned(),
                out: out.to_owned(),
                state,
                manifest,
                pool,
                _input_lock,
                _output_lock,
            },
            rows,
        ))
    }

    fn order(&self) -> Vec<usize> {
        let mut order: Vec<_> = (0..self.state.shards.len()).collect();
        order.sort_by_key(|&j| std::cmp::Reverse(self.state.shards[j].size));
        order
    }

    fn seed(&self, j: usize) -> u64 {
        self.manifest.state.settings.seed.wrapping_add(j as u64)
    }

    fn exact(&self, j: usize) -> bool {
        let settings = &self.manifest.state.settings;
        self.state.shards[j].size <= settings.brute_force_threshold.max(settings.build_width + 1)
    }

    fn ids(&self, j: usize) -> io::Result<Vec<i64>> {
        let s = &self.state.shards[j];
        let ids: Vec<i64> = read_checked(&paths(&self.dir, j)[0], s.size, s.ids_crc32)?;
        require(
            ids.windows(2).all(|p| p[0] < p[1])
                && ids.iter().all(|&id| (id as usize) < self.state.config.rows),
            "invalid global shard IDs",
        )?;
        Ok(ids)
    }

    fn values(&self, j: usize, ids: &[i64], rows: Option<&Rows<'_>>) -> io::Result<Vec<f32>> {
        match rows {
            Some(src) => src.load_sorted(ids),
            None => read_checked(
                &paths(&self.dir, j)[1],
                ids.len() * self.state.config.dim,
                self.state.shards[j].vecs_crc32,
            ),
        }
    }

    fn verify_existing(&self, j: usize) -> io::Result<bool> {
        let Some(done) = &self.manifest.state.shards[j] else {
            return Ok(false);
        };
        let n = self.state.shards[j].size;
        let k = self.manifest.state.settings.n_neighbors;
        require(done.rows == n, "inconsistent graph shard size")?;
        verify(
            &self.out.join(format!("c{j:05}.idx.i64")),
            (n * k * 8) as u64,
            done.indices_crc32,
            false,
        )?;
        verify(
            &self.out.join(format!("c{j:05}.dist.f32")),
            (n * k * 4) as u64,
            done.distances_crc32,
            false,
        )?;
        Ok(true)
    }

    fn save_result(&mut self, j: usize, indices: &[i64], distances: &[f32]) -> io::Result<()> {
        let indices_crc32 =
            write_file(&self.out, &format!("c{j:05}.idx.i64"), cast_slice(indices))?;
        let distances_crc32 = write_file(
            &self.out,
            &format!("c{j:05}.dist.f32"),
            cast_slice(distances),
        )?;
        sync_dir(&self.out)?;
        self.manifest.state.shards[j] = Some(Checkpoint {
            rows: self.state.shards[j].size,
            indices_crc32,
            distances_crc32,
        });
        save(&self.out, &mut self.manifest)
    }
}

#[cfg(feature = "python")]
impl GraphJobs {
    pub(crate) fn pending(&self) -> io::Result<Vec<usize>> {
        let mut todo = Vec::new();
        for j in self.order() {
            if self.verify_existing(j)? {
                self.ids(j)?;
            } else {
                todo.push(j);
            }
        }
        Ok(todo)
    }

    fn check_job(&self, j: usize) -> io::Result<()> {
        require(
            self.manifest
                .state
                .shards
                .get(j)
                .is_some_and(Option::is_none),
            "invalid or already committed graph job",
        )
    }

    pub(crate) fn load(
        &self,
        j: usize,
        snapshot: &crate::StagedRows,
    ) -> io::Result<(Vec<f32>, u64, bool)> {
        self.check_job(j)?;
        let rows = Rows::open(snapshot.source(), self.state.config.metric)?;
        let ids = self.ids(j)?;
        Ok((
            self.values(j, &ids, Some(&rows))?,
            self.seed(j),
            self.exact(j),
        ))
    }

    /// B1 IDs are strictly ascending, so local ties have the same order as
    /// global ties. Validate worker results before publishing either file.
    pub(crate) fn commit(
        &mut self,
        j: usize,
        cols: usize,
        indices: &[i64],
        distances: &[f32],
    ) -> io::Result<()> {
        self.check_job(j)?;
        let ids = self.ids(j)?;
        let n = ids.len();
        let k = self.manifest.state.settings.n_neighbors;
        require(
            cols == k && indices.len() == n * k && distances.len() == n * k,
            "wrong graph job output shape",
        )?;
        let mut global = Vec::with_capacity(indices.len());
        let mut seen = vec![usize::MAX; n];
        for (i, (idx, dist)) in indices
            .chunks_exact(k)
            .zip(distances.chunks_exact(k))
            .enumerate()
        {
            super::merge::validate_row(i, n, idx, dist)?;
            let count = k.min(n.saturating_sub(1));
            require(count == 0 || idx[count - 1] >= 0, "incomplete graph job")?;
            for &id in idx {
                if id == -1 {
                    global.push(-1);
                } else {
                    let neighbor = id as usize;
                    require(seen[neighbor] != i, "duplicate graph job neighbor")?;
                    seen[neighbor] = i;
                    global.push(ids[neighbor]);
                }
            }
        }
        self.save_result(j, &global, distances)
    }
}

/// Worker-side pure computation. No coordinator state or file paths are needed.
#[cfg(feature = "python")]
pub(crate) fn worker_graph(
    data: &[f32],
    dim: usize,
    k: usize,
    width: usize,
    seed: u64,
    exact: bool,
    threads: usize,
) -> io::Result<(Vec<i64>, Vec<f32>)> {
    require(
        (1..=65536).contains(&dim) && data.len().is_multiple_of(dim),
        "invalid graph job shape",
    )?;
    let n = data.len() / dim;
    require(
        (1..=256).contains(&threads)
            && n < i32::MAX as usize
            && k > 0
            && k <= width
            && width < i32::MAX as usize
            && n <= isize::MAX as usize / 12 / width
            && (exact || n > width + 1),
        "invalid graph job settings",
    )?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(io::Error::other)?;
    let ids: Vec<_> = (0..n as i64).collect();
    Ok(pool.install(|| graph(&ids, data, dim, k, width, seed, exact)))
}
