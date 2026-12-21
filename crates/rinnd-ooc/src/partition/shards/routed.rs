//! Prepare one retained B2 graph at a time. Each directory is committed
//! independently. Only the final manifest makes the whole generation visible.
mod codes;
mod prewarm;
mod search;
mod shared;
pub use search::{PartitionedIndex, PartitionedStats};

use super::build::{graph_snapshot, read_checked};
use super::{paths, Layout, Router, Rows, CENTERS, MANIFEST, OFFSETS};
use crate::storage::{self, regular, sync_dir, verify, write_file, Mapped};
use crate::{
    graph, invalid, prepare, quantize, require, IndexInfo, Metric, PartitionSource, PrepareOptions,
    Quantization, RowOrder,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::Path;

const PER_SHARD: &str = "rinnd-routed-v1-le";
const SHARED: &str = "rinnd-routed-v2-le";
const SHARED_CHAIN: &str = "rinnd-routed-v3-le";
const COMPACT: &str = "rinnd-routed-v4-le";
const CONFIG: &str = "config.json";
const ENTRY: &str = "entry.json";
const IDS: &str = "ids.i64";
const ONE: &str = "one.f32";

/// Placement of exact FP32 rows in a partitioned serving generation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartitionRowStore {
    /// One global file, with shortlist union before exact scoring.
    #[default]
    Shared,
    /// One global file in neighbor-chain order, independent of local graph order.
    SharedNeighborChain,
    /// C1 format, with separate local reranking for each probed shard.
    PerShard,
}

/// Local quantizers retain shard-specific ranges. Shared codes fit once
/// in global logical order, then follow the shared FP32 placement.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PartitionCodeStore {
    #[default]
    PerShard,
    Shared,
}

/// Storage choices for a new compact routed index.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct PartitionLayout {
    pub row_store: PartitionRowStore,
    pub code_store: PartitionCodeStore,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct Identity {
    format: String,
    graphs_sha256: [u8; 32],
    rows: usize,
    dim: usize,
    neighbors: usize,
    spill: usize,
    clusters: usize,
    source_metric: Metric,
    router_crc32: [u32; 2],
    quantization: Quantization,
    unit_cosine: bool,
    row_order: RowOrder,
    routing_sample_size: usize,
    memory_budget_bytes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    layout: Option<PartitionLayout>,
}

impl Identity {
    fn row_store(&self) -> PartitionRowStore {
        self.layout
            .map(|l| l.row_store)
            .unwrap_or(match self.format.as_str() {
                SHARED => PartitionRowStore::Shared,
                SHARED_CHAIN => PartitionRowStore::SharedNeighborChain,
                _ => PartitionRowStore::PerShard,
            })
    }

    fn shared(&self) -> bool {
        self.row_store() != PartitionRowStore::PerShard
    }
    fn chain(&self) -> bool {
        self.row_store() == PartitionRowStore::SharedNeighborChain
    }
    fn shared_codes(&self) -> bool {
        self.layout
            .is_some_and(|l| l.code_store == PartitionCodeStore::Shared)
    }
    fn compact(&self) -> bool {
        self.format == COMPACT
    }

    fn metric(&self) -> Metric {
        if self.unit_cosine {
            Metric::Cosine
        } else {
            self.source_metric
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
struct Entry {
    rows: usize,
    ids_crc32: u32,
    // Local index manifest, or the only FP32 row for singleton shards.
    payload_crc32: u32,
    mapped_bytes: u64,
    row_bytes: u64,
}

/// A serving generation, independent of B1, B2 and the original source.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PartitionedInfo {
    identity: Identity,
    shards: Vec<Entry>,
    // Keep v1 manifest serialization (and therefore its checksum) unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    shared_crc32: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    physical_crc32: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    codes: Option<storage::Components>,
}

impl PartitionedInfo {
    pub fn rows(&self) -> usize {
        self.identity.rows
    }
    pub fn dim(&self) -> usize {
        self.identity.dim
    }
    pub fn spill(&self) -> usize {
        self.identity.spill
    }
    pub fn n_clusters(&self) -> usize {
        self.identity.clusters
    }
    pub fn metric(&self) -> Metric {
        self.identity.metric()
    }
    pub fn unit_cosine(&self) -> bool {
        self.identity.unit_cosine
    }
    pub fn quantization(&self) -> Quantization {
        self.identity.quantization
    }
    pub fn row_order(&self) -> RowOrder {
        self.identity.row_order
    }
    pub fn shard_sizes(&self) -> impl Iterator<Item = usize> + '_ {
        self.shards.iter().map(|s| s.rows)
    }
    /// Aggregate search bytes on disk, including router and local-to-global ID maps.
    pub fn search_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.mapped_bytes).sum::<u64>()
            + 4 * self.n_clusters() as u64 * (self.dim() + 1) as u64
            + self
                .codes
                .iter()
                .flat_map(|files| files.sizes())
                .map(|(_, bytes)| bytes)
                .sum::<u64>()
            + self.physical_crc32.map_or(0, |_| 8 * self.rows() as u64)
    }
    pub fn row_bytes(&self) -> u64 {
        if self.identity.shared() {
            shared::bytes(&self.identity)
        } else {
            self.shards.iter().map(|s| s.row_bytes).sum()
        }
    }
    pub fn row_store(&self) -> PartitionRowStore {
        self.identity.row_store()
    }
    pub fn code_store(&self) -> PartitionCodeStore {
        self.identity.layout.unwrap_or_default().code_store
    }
    pub fn compact_graph(&self) -> bool {
        self.identity.compact()
    }
}

// The checksum covers the serialized value, including order and shard count.
#[derive(Serialize, Deserialize)]
struct Checked<T> {
    state: T,
    crc32: u32,
}

fn publish<T: Serialize>(dir: &Path, name: &str, state: &T) -> io::Result<()> {
    let crc32 = crc32fast::hash(&serde_json::to_vec(state)?);
    let bytes = serde_json::to_vec(&Checked { state, crc32 })?;
    require(bytes.len() <= 64 << 20, "routed manifest too large")?;
    let tmp = ".routed.next";
    write_file(dir, tmp, &bytes)?;
    fs::rename(dir.join(tmp), dir.join(name))?;
    sync_dir(dir)
}

fn load<T: serde::de::DeserializeOwned + Serialize>(dir: &Path, name: &str) -> io::Result<T> {
    let path = dir.join(name);
    regular(&path)?;
    require(
        fs::metadata(&path)?.len() <= 64 << 20,
        "routed manifest too large",
    )?;
    let saved: Checked<T> = serde_json::from_slice(&fs::read(path)?)?;
    require(
        saved.crc32 == crc32fast::hash(&serde_json::to_vec(&saved.state)?),
        "routed manifest checksum mismatch",
    )?;
    Ok(saved.state)
}

fn router(path: &Path, c: &Identity) -> io::Result<Router> {
    let [centers, offsets] = c.router_crc32;
    let router = Router {
        centers: read_checked(&path.join(CENTERS), c.clusters * c.dim, centers)?,
        offsets: read_checked(&path.join(OFFSETS), c.clusters, offsets)?,
    };
    require(
        router
            .centers
            .iter()
            .chain(&router.offsets)
            .all(|x| x.is_finite()),
        "nonfinite router",
    )?;
    Ok(router)
}

fn check_ids(ids: &[i64], rows: usize) -> io::Result<()> {
    require(
        ids.windows(2).all(|p| p[0] < p[1]) && ids.iter().all(|&id| (id as usize) < rows),
        "invalid global shard IDs",
    )
}

/// Convert global B2 destinations to slots in this shard's ordered ID list.
/// Short rows have a padded suffix when B2's requested width exceeds n-1.
fn localize(
    ids: &[i64],
    k: usize,
    edges: &mut Vec<i64>,
    distances: &mut Vec<f32>,
) -> io::Result<()> {
    let width = k.min(ids.len().saturating_sub(1));
    edges
        .par_chunks_mut(k)
        .zip(distances.par_chunks(k))
        .try_for_each(|(row, d)| {
            for value in &mut row[..width] {
                *value = ids
                    .binary_search(value)
                    .map_err(|_| invalid("B2 neighbor outside shard"))?
                    as i64;
            }
            require(
                row[width..].iter().all(|&i| i == -1)
                    && d[width..].iter().all(|&x| x == f32::INFINITY),
                "invalid B2 padding",
            )
        })?;
    if width < k {
        for i in 0..ids.len() {
            edges.copy_within(i * k..i * k + width, i * width);
            distances.copy_within(i * k..i * k + width, i * width);
        }
        edges.truncate(ids.len() * width);
        distances.truncate(ids.len() * width);
    }
    Ok(())
}

#[test]
fn localize_wide_ids_and_reject_foreign_neighbors() -> io::Result<()> {
    let ids = [11, 1i64 << 33];
    let mut edges = vec![ids[1], -1, ids[0], -1];
    let mut d = vec![1., f32::INFINITY, 1., f32::INFINITY];
    localize(&ids, 2, &mut edges, &mut d)?;
    assert_eq!(edges, [1, 0]);
    assert_eq!(d, [1., 1.]);
    assert!(localize(&ids, 1, &mut edges, &mut d).is_err());
    Ok(())
}

fn prepare_local(
    dir: &Path,
    identity: &Identity,
    options: &PrepareOptions,
    data: &[f32],
    ids: &[i64],
    distances: &[f32],
    slots: Option<codes::Slots<'_>>,
) -> io::Result<IndexInfo> {
    let d = identity.dim;
    let n = data.len() / d;
    let k = ids.len() / n;
    let mut info = IndexInfo {
        format: options.row_order.format().into(),
        rows: n,
        dim: d,
        neighbors: k,
        edges: 0,
        tree_nodes: 0,
        routing_rows: prepare::routing_size(n, d, k, options)?,
        quantization: options.quantization,
        code_stride: options.quantization.stride(d),
        metric: identity.metric(),
        unit_cosine: options.unit_cosine,
        source_graph: "shard".into(),
        source_metric: identity.source_metric,
        data_digest: None,
        min_distance: 0.,
        files: Default::default(),
    };
    graph::validate(&info, ids, distances)?;
    fs::create_dir(dir)?;
    let chain = options.row_order == RowOrder::NeighborChain;
    let logical = if chain {
        prepare::write_chain(dir, &mut info, ids)?;
        Some(info.map::<u64>(dir, "original.u64", n, false)?)
    } else {
        None
    };
    let mut inverse = chain.then(|| storage::scratch(dir, n * 8)).transpose()?;
    let order = if let (Some(map), Some(inv)) = (&logical, &mut inverse) {
        let physical: &mut [usize] = bytemuck::cast_slice_mut(inv);
        for (p, &id) in map.iter().enumerate() {
            physical[id as usize] = p;
        }
        graph::Order::Chain {
            logical: map,
            physical,
        }
    } else {
        graph::Order::Original
    };
    prepare::routing_tree(dir, &mut info, ids, data, order)?;
    {
        let mut scratch = storage::scratch(dir, ids.len() * 8)?;
        let forward = bytemuck::cast_slice_mut(&mut scratch);
        graph::diversify(&info, ids, distances, data, 0, forward);
        graph::finish(
            dir,
            &mut info,
            ids,
            distances,
            forward,
            order,
            identity.compact(),
        )?;
    }
    if let Some(slots) = slots {
        slots.write(dir, &mut info.files, logical.as_deref())?;
    } else {
        quantize::encode_ordered(dir, &mut info, data, logical.as_deref(), !identity.shared())?;
    }
    info.publish(dir)?;
    Ok(info)
}

fn validate_local(
    path: &Path,
    entry: &Entry,
    config: &Identity,
    verify_all: bool,
) -> io::Result<Option<IndexInfo>> {
    require(path.symlink_metadata()?.is_dir(), "missing prepared shard")?;
    if verify_all {
        verify(
            &path.join(IDS),
            entry.rows as u64 * 8,
            entry.ids_crc32,
            false,
        )?;
    }
    match entry.rows {
        0 => Ok(None),
        1 => {
            if verify_all && !config.shared() {
                verify(
                    &path.join(ONE),
                    config.dim as u64 * 4,
                    entry.payload_crc32,
                    false,
                )?;
            }
            Ok(None)
        }
        n => {
            let dir = path.join("index");
            let info = IndexInfo::load_expected(&dir, Some(entry.payload_crc32))?;
            require(
                info.rows == n
                    && info.dim == config.dim
                    && info.metric == config.metric()
                    && info.quantization == config.quantization
                    && info.unit_cosine == config.unit_cosine
                    && info.format == config.row_order.format()
                    && info.source_graph == "shard"
                    && info.files.contains("neighbors.u32") == config.compact()
                    && info.files.contains("neighbors.u64") != config.compact()
                    && info.files.contains("codes.u8") != config.shared_codes()
                    && info.files.contains("affine.f32") != config.shared_codes()
                    && info.files.contains("norms.f32")
                        == (!config.shared_codes() && config.metric() != Metric::Cosine)
                    && info.files.contains("slots.u32")
                        == (config.shared_codes() && config.rows <= u32::MAX as usize)
                    && info.files.contains("slots.u64")
                        == (config.shared_codes() && config.rows > u32::MAX as usize)
                    && info.files.contains("rows.f32") != config.shared()
                    && info.neighbors == config.neighbors.min(n - 1),
                "inconsistent prepared shard",
            )?;
            if verify_all {
                info.files.verify(&dir)?;
            }
            Ok(Some(info))
        }
    }
}

/// Prepare the B1 router and B2 graphs without merging or running NN-Descent.
/// Supply the original source for ID-only partitions and None for replicas.
pub fn prepare_partitions(
    partition: impl AsRef<Path>,
    graphs: impl AsRef<Path>,
    output: impl AsRef<Path>,
    source: Option<PartitionSource<'_>>,
    options: PrepareOptions,
) -> io::Result<PartitionedInfo> {
    prepare_partitions_with_progress(partition, graphs, output, source, options, |_, _| Ok(()))
}

/// Progress is called after each newly committed shard. A retry validates
/// and reuses committed directories. The top-level manifest is published last.
pub fn prepare_partitions_with_progress(
    partition: impl AsRef<Path>,
    graphs: impl AsRef<Path>,
    output: impl AsRef<Path>,
    source: Option<PartitionSource<'_>>,
    options: PrepareOptions,
    progress: impl FnMut(usize, usize) -> io::Result<()>,
) -> io::Result<PartitionedInfo> {
    prepare_partitions_with_store(
        partition,
        graphs,
        output,
        source,
        options,
        PartitionRowStore::Shared,
        progress,
    )
}

/// Select the FP32 layout independently of the local graph and code order.
pub fn prepare_partitions_with_store(
    partition: impl AsRef<Path>,
    graphs: impl AsRef<Path>,
    output: impl AsRef<Path>,
    source: Option<PartitionSource<'_>>,
    options: PrepareOptions,
    store: PartitionRowStore,
    progress: impl FnMut(usize, usize) -> io::Result<()>,
) -> io::Result<PartitionedInfo> {
    prepare_partitions_with_layout(
        partition,
        graphs,
        output,
        source,
        options,
        PartitionLayout {
            row_store: store,
            ..PartitionLayout::default()
        },
        progress,
    )
}

/// Prepare compact local graphs, optionally sharing one scalar table.
/// A retry of a pre-v4 local-code generation keeps its original format.
pub fn prepare_partitions_with_layout(
    partition: impl AsRef<Path>,
    graphs: impl AsRef<Path>,
    output: impl AsRef<Path>,
    source: Option<PartitionSource<'_>>,
    options: PrepareOptions,
    layout: PartitionLayout,
    mut progress: impl FnMut(usize, usize) -> io::Result<()>,
) -> io::Result<PartitionedInfo> {
    require(
        options.quantization.parts().is_none(),
        "product quantization requires a global index",
    )?;
    require(
        layout.row_store != PartitionRowStore::PerShard
            || layout.code_store == PartitionCodeStore::PerShard,
        "shared code_store requires a shared row_store",
    )?;
    let (part, graphs, out) = (partition.as_ref(), graphs.as_ref(), output.as_ref());
    let snap = graph_snapshot(part, graphs)?;
    let p = &snap.partition;
    let c = &p.config;
    let k = snap.k;
    crate::check_native_shape(c.rows, c.dim, k)?;
    require(
        (p.format == Layout::Ids.format()) == source.is_some(),
        "pass the original source only for an ID-only partition",
    )?;
    require(c.n_clusters <= i32::MAX as usize, "invalid cluster count")?;
    let mut config = Identity {
        format: COMPACT.into(),
        layout: Some(layout),
        graphs_sha256: snap.fingerprint,
        rows: c.rows,
        dim: c.dim,
        neighbors: k,
        spill: c.spill,
        clusters: c.n_clusters,
        source_metric: c.metric,
        router_crc32: p.router_crc32.unwrap(),
        quantization: options.quantization,
        unit_cosine: options.unit_cosine,
        row_order: options.row_order,
        routing_sample_size: options.routing_sample_size,
        memory_budget_bytes: options.memory_budget_bytes,
    };
    for shard in &p.shards {
        require(shard.size < i32::MAX as usize, "oversized shard")?;
        prepare::routing_size(shard.size, c.dim, k, &options)?;
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(options.threads)
        .build()
        .map_err(io::Error::other)?;
    let rows = source.map(|s| Rows::open(s, c.metric)).transpose()?;
    if let Some(src) = &rows {
        require(
            src.len == c.rows
                && src.dim == c.dim
                && (config.shared() || pool.install(|| src.validate(8192))? == p.data_sha256),
            "original partition source changed",
        )?;
    }
    let routing = router(part, &config)?;
    let _lock = storage::lock_output(out, ".routed.lock")?;
    let done = out.join(MANIFEST).try_exists()?;
    if out.join(CONFIG).try_exists()? {
        let saved = load::<Identity>(out, CONFIG)?;
        if matches!(saved.format.as_str(), PER_SHARD | SHARED | SHARED_CHAIN)
            && saved.layout.is_none()
            && saved.row_store() == layout.row_store
            && layout.code_store == PartitionCodeStore::PerShard
        {
            config.format.clone_from(&saved.format);
            config.layout = None;
        }
        require(saved == config, "partition graphs or settings changed")?;
        router(out, &config)?;
    } else {
        require(!done, "missing partition configuration")?;
        for entry in fs::read_dir(out)? {
            let name = entry?.file_name();
            require(
                name == ".routed.lock"
                    || name == ".routed.next"
                    || name == CENTERS
                    || name == OFFSETS,
                "missing configuration for existing shard directory",
            )?;
        }
        write_file(out, CENTERS, bytemuck::cast_slice(&routing.centers))?;
        write_file(out, OFFSETS, bytemuck::cast_slice(&routing.offsets))?;
        publish(out, CONFIG, &config)?;
    }
    drop(routing);
    let (shared_crc32, physical_crc32) = if config.shared() {
        let (crc, map) = pool
            .install(|| shared::prepare(out, part, graphs, &snap, &config, rows.as_ref(), done))?;
        (Some(crc), map)
    } else {
        (None, None)
    };
    let common = if config.shared_codes() {
        Some(codes::prepare(
            out,
            &config,
            shared_crc32.unwrap(),
            physical_crc32,
            done,
        )?)
    } else {
        None
    };
    let mut shards = Vec::with_capacity(c.n_clusters);
    for (j, (s, g)) in p.shards.iter().zip(&snap.graphs).enumerate() {
        let n = s.size;
        let [id_path, vec_path] = paths(part, j);
        let idx = graphs.join(format!("c{j:05}.idx.i64"));
        let dist = graphs.join(format!("c{j:05}.dist.f32"));
        let dst = out.join(format!("c{j:05}"));
        if dst.try_exists()? {
            let entry: Entry = load(&dst, ENTRY)?;
            require(
                entry.rows == n && entry.ids_crc32 == s.ids_crc32,
                "shard identity changed",
            )?;
            verify(&id_path, (n * 8) as u64, s.ids_crc32, false)?;
            verify(&idx, (n * k * 8) as u64, g.indices_crc32, false)?;
            verify(&dist, (n * k * 4) as u64, g.distances_crc32, false)?;
            if rows.is_none() {
                verify(&vec_path, (n * c.dim * 4) as u64, s.vecs_crc32, false)?;
            }
            validate_local(&dst, &entry, &config, true)?;
            shards.push(entry);
            continue;
        }
        require(!done, "missing published shard")?;
        let ids: Vec<i64> = read_checked(&id_path, n, s.ids_crc32)?;
        check_ids(&ids, c.rows)?;
        let mut edges: Vec<i64> = read_checked(&idx, n * k, g.indices_crc32)?;
        let mut distances: Vec<f32> = read_checked(&dist, n * k, g.distances_crc32)?;
        pool.install(|| localize(&ids, k, &mut edges, &mut distances))?;
        let data = match &rows {
            Some(src) => src.load_sorted(&ids)?,
            None => read_checked(&vec_path, n * c.dim, s.vecs_crc32)?,
        };
        if options.unit_cosine {
            for row in data.chunks_exact(c.dim) {
                crate::check_unit(row)?;
            }
        }
        let tmp = tempfile::Builder::new().prefix(".shard-").tempdir_in(out)?;
        let mut entry = Entry {
            rows: n,
            ids_crc32: write_file(tmp.path(), IDS, bytemuck::cast_slice(&ids))?,
            payload_crc32: 0,
            mapped_bytes: (n * 8) as u64,
            row_bytes: 0,
        };
        if n == 1 && !config.shared() {
            entry.payload_crc32 = write_file(tmp.path(), ONE, bytemuck::cast_slice(&data))?;
            entry.row_bytes = (4 * c.dim) as u64;
        } else if n > 1 {
            let dir = tmp.path().join("index");
            let slots = common.as_ref().map(|table| table.slots(&ids, c.rows));
            let info = pool.install(|| {
                prepare_local(&dir, &config, &options, &data, &edges, &distances, slots)
            })?;
            entry.payload_crc32 = crc32fast::hash(&storage::metadata(&dir.join("manifest.json"))?);
            entry.mapped_bytes += info.mapped_bytes();
            if !config.shared() {
                entry.row_bytes = info.row_bytes();
            }
        }
        publish(tmp.path(), ENTRY, &entry)?;
        fs::rename(tmp.path(), &dst)?;
        sync_dir(out)?;
        shards.push(entry);
        progress(j + 1, c.n_clusters)?;
    }
    let info = PartitionedInfo {
        identity: config,
        shards,
        shared_crc32,
        physical_crc32,
        codes: common.map(|table| table.files),
    };
    if done {
        require(
            load::<PartitionedInfo>(out, MANIFEST)? == info,
            "published partition index changed",
        )?;
    } else {
        publish(out, MANIFEST, &info)?;
    }
    Ok(info)
}
