//! Native B3 → immutable search generation. Only the bounded routing
//! sample uses local i32 labels. Both native row orders use wide IDs.

use crate::partition::{
    shards::{
        self,
        merge::{merged_snapshot, Merged},
    },
    Rows,
};
use crate::storage::{self, metadata, sync_dir, Mapped, Writer, CHAIN, NATIVE, ROW_ALIGNMENT};
use crate::{
    graph, invalid, quantize, require, IndexInfo, MergeOptions, Metric, PartitionOptions,
    PartitionSource, Quantization, ShardBuildOptions,
};
use rinnd_core::tree::build_hub_tree;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

const LOCK: &str = ".prepare.lock";
const STATE: &str = "checkpoint.json";
const NEXT: &str = ".checkpoint.next";
const STAGING: &str = ".building";
const FORWARD: &str = ".forward";
const LOGICAL: &str = "logical.f32";
const ORIGINAL: &str = "original.u64";
const MAX_VOTES: usize = 256;
const LEAF_SIZE: usize = 48;

/// Placement of native search rows. Routing always samples original ID bands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RowOrder {
    #[default]
    Original,
    /// Follow the nearest unused B3 neighbor, restarting at the lowest unused ID.
    NeighborChain,
}

impl RowOrder {
    pub(crate) fn format(self) -> &'static str {
        match self {
            Self::Original => NATIVE,
            Self::NeighborChain => CHAIN,
        }
    }
}

#[derive(Clone, Copy)]
pub enum PrepareSource<'a> {
    Original(PartitionSource<'a>),
    /// A complete replicated B1 partition for the same dataset and metric.
    Replicas(&'a Path),
}

#[derive(Clone, Debug)]
pub struct PrepareOptions {
    pub quantization: Quantization,
    pub row_order: RowOrder,
    /// Require unit vectors and queries and serve cosine distances.
    pub unit_cosine: bool,
    /// Upper limit on seed rows, further restricted by the workspace budget.
    pub routing_sample_size: usize,
    /// Owned preparation workspace. Excludes mapped files, cache and thread stacks.
    pub memory_budget_bytes: usize,
    pub threads: usize,
}

impl Default for PrepareOptions {
    fn default() -> Self {
        Self {
            quantization: Quantization::Sq4,
            row_order: RowOrder::Original,
            unit_cosine: false,
            routing_sample_size: 65_536,
            memory_budget_bytes: 512 << 20,
            threads: 4,
        }
    }
}

/// Logical file sizes for a fresh B4 run. Excludes existing inputs,
/// checkpoints, manifests, allocation rounding and filesystem overhead.
#[derive(Clone, Copy, Debug)]
pub struct PreparationEstimate {
    pub routing_rows: usize,
    pub row_bytes: u64,
    pub max_mapped_bytes: u64,
    /// Upper bound for the service cache allowance on this host.
    pub max_cache_bytes: u64,
    /// Maximum additional disk space across all preparation stages.
    pub max_disk_bytes: u64,
}

impl PrepareOptions {
    /// Plan a native build from its shape without opening or creating files.
    /// Use the B3 width and metric. Set replicas for PrepareSource::Replicas.
    pub fn estimate(
        &self,
        rows: usize,
        dim: usize,
        neighbors: usize,
        metric: Metric,
        replicas: bool,
    ) -> io::Result<PreparationEstimate> {
        crate::check_native_shape(rows, dim, neighbors)?;
        let routing_rows = routing_size(rows, dim, neighbors, self)?;
        // The 10% minimum split of a node with >48 points leaves at least
        // five seeds per leaf. A binary tree with L leaves has 2L-1 nodes.
        let leaves = if routing_rows <= LEAF_SIZE {
            1
        } else {
            routing_rows / 5
        };
        let nodes = (2 * leaves - 1) as u128;
        let (n, d, k) = (rows as u128, dim as u128, neighbors as u128);
        let chain = self.row_order == RowOrder::NeighborChain;
        let mapping = if chain { 8 * n } else { 0 };
        let raw = 4 * n * d;
        let padded = raw.next_multiple_of(ROW_ALIGNMENT as u128);
        let csr = [
            8 * (n + 1),
            8 * n * graph::degree_cap(neighbors).min(rows - 1) as u128,
        ];
        let routing = [
            8 * routing_rows as u128,
            4 * nodes * d,
            4 * nodes,
            8 * nodes,
        ];
        let codes = if self.quantization.parts().is_some() {
            [n * self.quantization.stride(dim) as u128, 4 * 256 * d, 0]
        } else {
            [
                n * self.quantization.stride(dim) as u128,
                4 * (2 * d + self.quantization.width(dim) as u128),
                if self.unit_cosine || metric == Metric::Cosine {
                    0
                } else {
                    4 * n
                },
            ]
        };
        let page = storage::page_size()? as u128;
        let shared = csr.iter().chain(&routing).sum::<u128>() + mapping;
        let mapped = shared + codes.iter().sum::<u128>();
        let cached = csr
            .iter()
            .chain(&routing)
            .chain(&codes)
            .chain([&mapping])
            .map(|bytes| bytes.next_multiple_of(page))
            .sum::<u128>();
        // Replica reconstruction, CSR transpose and encoding do not overlap.
        // Chain construction's bitset is smaller than the inverse permutation.
        let copy = padded + if replicas { raw } else { 0 };
        let graph = padded + shared + mapping + 16 * n * k + 8 * (n + 1);
        let encode = mapped + padded + if chain { padded } else { 0 };
        let disk = copy.max(graph).max(encode);
        require(
            disk.max(cached) <= u64::MAX as u128,
            "preparation size overflow",
        )?;
        Ok(PreparationEstimate {
            routing_rows,
            row_bytes: padded as u64,
            max_mapped_bytes: mapped as u64,
            max_cache_bytes: cached as u64,
            max_disk_bytes: disk as u64,
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct BuildOptions {
    pub partition: PartitionOptions,
    pub shards: ShardBuildOptions,
    pub merge: MergeOptions,
    pub prepare: PrepareOptions,
    pub ids_only: bool,
}

/// Build or resume B1–B4. Reuse the same work directory with a different
/// output directory to encode another precision without rebuilding the graph.
pub fn build(
    source: PartitionSource<'_>,
    work: impl AsRef<Path>,
    output: impl AsRef<Path>,
    options: BuildOptions,
) -> io::Result<IndexInfo> {
    let work = work.as_ref();
    let (part, graphs, global) = (
        work.join("partition"),
        work.join("graphs"),
        work.join("global"),
    );
    let rows = Rows::open(source, options.partition.metric)?;
    crate::check_native_shape(rows.len, rows.dim, options.shards.n_neighbors)?;
    routing_size(
        rows.len,
        rows.dim,
        options.shards.n_neighbors,
        &options.prepare,
    )?;
    if options.ids_only {
        crate::partition_ids_only(source, &part, options.partition)?;
    } else {
        crate::partition(source, &part, options.partition)?;
    }
    crate::build_shard_graphs(
        &part,
        &graphs,
        options.ids_only.then_some(source),
        options.shards,
    )?;
    crate::merge_shard_graphs(&part, &graphs, &global, options.merge)?;
    prepare_index(
        PrepareSource::Original(source),
        global,
        output,
        options.prepare,
    )
}

#[derive(Clone, Copy, Debug)]
pub struct PrepareProgress {
    pub stage: &'static str,
    pub rows_written: usize,
    pub rows: usize,
}

#[derive(Serialize, Deserialize)]
struct State {
    merge_sha256: [u8; 32],
    info: IndexInfo,
    forward_rows: usize,
    forward_crc32: u32,
}

#[derive(Serialize, Deserialize)]
struct Checkpoint<T> {
    state: T,
    crc32: u32,
}

impl State {
    fn commit(&self, root: &Path) -> io::Result<()> {
        sync_dir(&root.join(STAGING))?;
        let crc = crc32fast::hash(&serde_json::to_vec(self)?);
        let bytes = serde_json::to_vec(&Checkpoint {
            state: self,
            crc32: crc,
        })?;
        storage::write_file(root, NEXT, &bytes)?;
        fs::rename(root.join(NEXT), root.join(STATE))?;
        sync_dir(root)
    }

    fn open(root: &Path, src: &Merged, opt: &PrepareOptions, sample: usize) -> io::Result<Self> {
        let path = root.join(STATE);
        storage::regular(&path)?;
        if path.try_exists()? {
            let saved: Checkpoint<State> = serde_json::from_slice(&metadata(&path)?)?;
            let state = saved.state;
            require(
                saved.crc32 == crc32fast::hash(&serde_json::to_vec(&state)?),
                "preparation checkpoint checksum mismatch",
            )?;
            let info = &state.info;
            require(
                state.merge_sha256 == src.fingerprint
                    && info.format == opt.row_order.format()
                    && info.rows == src.rows
                    && info.dim == src.dim
                    && info.neighbors == src.k
                    && info.unit_cosine == opt.unit_cosine
                    && info.quantization == opt.quantization
                    && info.routing_rows == sample
                    && state.forward_rows <= src.rows,
                "merged graph, row order, routing sample or preparation settings changed",
            )?;
            return Ok(state);
        }
        for entry in fs::read_dir(root)? {
            let name = entry?.file_name();
            require(
                name == LOCK || name == NEXT || name == STAGING,
                "unrecognized preparation directory",
            )?;
        }
        let dir = root.join(STAGING);
        if !dir.try_exists()? {
            fs::create_dir(&dir)?;
        }
        require(
            dir.symlink_metadata()?.is_dir() && fs::read_dir(&dir)?.next().is_none(),
            "expected empty staging directory",
        )?;
        let state = Self {
            merge_sha256: src.fingerprint,
            info: IndexInfo {
                format: opt.row_order.format().into(),
                rows: src.rows,
                dim: src.dim,
                neighbors: src.k,
                edges: 0,
                tree_nodes: 0,
                routing_rows: sample,
                quantization: opt.quantization,
                code_stride: opt.quantization.stride(src.dim),
                metric: if opt.unit_cosine {
                    Metric::Cosine
                } else {
                    src.metric
                },
                unit_cosine: opt.unit_cosine,
                source_graph: "native".into(),
                source_metric: src.metric,
                data_digest: Some(src.digest.clone()),
                min_distance: 0.,
                files: Default::default(),
            },
            forward_rows: 0,
            forward_crc32: 0,
        };
        state.commit(root)?;
        Ok(state)
    }
}

// Peak allocations for one stage at a time. A hub split above 48 rows
// has at least five rows on each side. Bound nested and flattened planes,
// sample vectors, votes, labels, margins, writer buffers and quantile columns.
pub(crate) fn routing_size(
    n: usize,
    d: usize,
    k: usize,
    opt: &PrepareOptions,
) -> io::Result<usize> {
    require(
        (1..=256).contains(&opt.threads) && opt.routing_sample_size > 0,
        "invalid threads or routing_sample_size",
    )?;
    let fixed = (3usize << 20) + 64 * d;
    let encoding = if let Some(m) = opt.quantization.parts() {
        quantize::pq::workspace(n, d, m, opt.threads)?
    } else if opt.quantization == Quantization::Sq4 {
        4 * n.min(100_000) * d.min(16)
    } else {
        0
    };
    let per = 12 * d + 4 * MAX_VOTES + 512;
    let available = opt
        .memory_budget_bytes
        .min(isize::MAX as usize)
        .saturating_sub(fixed);
    let requested = n.min(opt.routing_sample_size).min(i32::MAX as usize - 1);
    let sample = requested.min(available / per);
    require(
        sample >= requested.min(LEAF_SIZE)
            && available >= encoding
            && available >= k.saturating_mul(128),
        "insufficient memory_budget_bytes for search preparation",
    )?;
    Ok(sample)
}

/// Prepare one completed merged graph. Repeating an identical call verifies
/// and reuses durable progress. Never modify an already published generation.
pub fn prepare_index(
    source: PrepareSource<'_>,
    merged: impl AsRef<Path>,
    output: impl AsRef<Path>,
    options: PrepareOptions,
) -> io::Result<IndexInfo> {
    prepare_index_with_progress(source, merged, output, options, |_| Ok(()))
}

/// Progress runs on the calling thread after each durable checkpoint.
/// Return an error to pause safely, including midway through diversification.
pub fn prepare_index_with_progress(
    source: PrepareSource<'_>,
    merged: impl AsRef<Path>,
    output: impl AsRef<Path>,
    options: PrepareOptions,
    mut progress: impl FnMut(PrepareProgress) -> io::Result<()>,
) -> io::Result<IndexInfo> {
    let root = output.as_ref();
    let src = merged_snapshot(merged.as_ref(), options.memory_budget_bytes)?;
    let sample = routing_size(src.rows, src.dim, src.k, &options)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(options.threads)
        .build()
        .map_err(io::Error::other)?;
    let _lock = storage::lock_output(root, LOCK)?;
    let mut state = State::open(root, &src, &options, sample)?;
    let published = root.join("index");
    let done = published.try_exists()?;
    let dir = if done {
        published.clone()
    } else {
        root.join(STAGING)
    };
    recover(&dir, &state, done)?;
    let mut commit = |state: &State, stage, rows_written| {
        state.commit(root)?;
        progress(PrepareProgress {
            stage,
            rows_written,
            rows: src.rows,
        })
    };
    let chain = options.row_order == RowOrder::NeighborChain;
    let fresh = !state.info.files.contains("rows.f32") && !state.info.files.contains(LOGICAL);
    pool.install(|| {
        copy_rows(
            source,
            &src,
            &dir,
            &mut state.info,
            options.memory_budget_bytes,
            fresh,
        )
    })?;
    if done {
        return Ok(state.info);
    }
    if fresh {
        commit(&state, "rows", src.rows)?;
    }
    // Reordered generations keep a durable logical copy until codes and
    // physical rows have been committed together. Never rewrite a live map.
    if !state.info.files.contains("codes.u8") {
        build_components(root, &dir, &src, &options, &pool, &mut state, &mut commit)?;
        if chain {
            state.info.files.remove(LOGICAL);
        }
        commit(&state, "codes", src.rows)?;
        if chain {
            fs::remove_file(dir.join(LOGICAL))?;
        }
    }
    state.info.publish(&dir)?;
    fs::rename(dir, published)?;
    sync_dir(root)?;
    Ok(state.info)
}

fn build_components(
    root: &Path,
    dir: &Path,
    src: &Merged,
    options: &PrepareOptions,
    pool: &rayon::ThreadPool,
    state: &mut State,
    commit: &mut impl FnMut(&State, &'static str, usize) -> io::Result<()>,
) -> io::Result<()> {
    let chain = options.row_order == RowOrder::NeighborChain;
    let mapped = state.info.map::<f32>(
        dir,
        if chain { LOGICAL } else { "rows.f32" },
        (src.rows * src.dim * 4).next_multiple_of(ROW_ALIGNMENT) / 4,
        false,
    )?;
    let data = &mapped[..src.rows * src.dim];
    if state.info.tree_nodes == 0 {
        graph::validate(&state.info, &src.ids, &src.distances)?;
    }
    if chain && !state.info.files.contains(ORIGINAL) {
        write_chain(dir, &mut state.info, &src.ids)?;
        commit(state, "order", src.rows)?;
    }
    let logical = chain
        .then(|| state.info.map::<u64>(dir, ORIGINAL, src.rows, false))
        .transpose()?;
    let path = root.join(FORWARD);
    if state.info.edges == 0 {
        let mut scratch = chain
            .then(|| storage::scratch(dir, src.rows * 8))
            .transpose()?;
        let order = if let (Some(ids), Some(map)) = (&logical, &mut scratch) {
            let physical: &mut [usize] = bytemuck::cast_slice_mut(map);
            for (p, &id) in ids.iter().enumerate() {
                require((id as usize) < src.rows, "invalid permutation ID")?;
                physical[id as usize] = p;
            }
            graph::Order::Chain {
                logical: ids,
                physical,
            }
        } else {
            graph::Order::Original
        };
        if state.info.tree_nodes == 0 {
            pool.install(|| routing_tree(dir, &mut state.info, &src.ids, data, order))?;
            commit(state, "routing", src.rows)?;
        }
        diversify(
            state,
            src,
            data,
            &path,
            options.memory_budget_bytes,
            pool,
            commit,
        )?;
        let forward = Mapped::<usize>::raw(File::open(&path)?, src.rows * src.k)?;
        graph::finish(
            dir,
            &mut state.info,
            &src.ids,
            &src.distances,
            &forward,
            order,
            false,
        )?;
        commit(state, "graph", src.rows)?;
    }
    if path.try_exists()? {
        storage::regular(&path)?;
        fs::remove_file(path)?;
    }
    pool.install(|| quantize::encode(dir, &mut state.info, data, logical.as_deref()))
}

pub(crate) fn write_chain(dir: &Path, info: &mut IndexInfo, ids: &[i64]) -> io::Result<()> {
    // File-backed bitset, sequential permutation output and no resident ID list.
    // graph::validate checked the IDs and the ordering of any -1 padding.
    let mut seen = storage::scratch(dir, info.rows.div_ceil(8))?;
    let used = |bits: &[u8], i: usize| bits[i / 8] & (1 << (i % 8)) != 0;
    let mut writer = Writer::new(dir, ORIGINAL)?;
    let k = info.neighbors;
    for start in 0..info.rows {
        let mut i = start;
        while !used(&seen, i) {
            seen[i / 8] |= 1 << (i % 8);
            writer.append(&[i as u64])?;
            let Some(&next) = ids[i * k..(i + 1) * k]
                .iter()
                .take_while(|&&id| id >= 0)
                .find(|&&id| !used(&seen, id as usize))
            else {
                break;
            };
            i = next as usize;
        }
    }
    writer.finish(&mut info.files)
}

fn diversify(
    state: &mut State,
    src: &Merged,
    data: &[f32],
    path: &Path,
    budget: usize,
    pool: &rayon::ThreadPool,
    commit: &mut impl FnMut(&State, &'static str, usize) -> io::Result<()>,
) -> io::Result<()> {
    let stride = src.k * 8;
    storage::verify(
        path,
        (state.forward_rows * stride) as u64,
        state.forward_crc32,
        true,
    )?;
    let mut file = OpenOptions::new().append(true).open(path)?;
    let block = ((budget / 2).min(16 << 20) / stride).max(1).min(src.rows);
    let mut buf = vec![0usize; block * src.k];
    let mut crc = crc32fast::Hasher::new_with_initial(state.forward_crc32);
    while state.forward_rows < src.rows {
        let first = state.forward_rows;
        let count = block.min(src.rows - first);
        let out = &mut buf[..count * src.k];
        pool.install(|| graph::diversify(&state.info, &src.ids, &src.distances, data, first, out));
        let bytes = bytemuck::cast_slice(out);
        file.write_all(bytes)?;
        file.sync_all()?;
        crc.update(bytes);
        state.forward_crc32 = crc.clone().finalize();
        state.forward_rows += count;
        commit(state, "diversify", state.forward_rows)?;
    }
    drop((buf, file));
    Ok(())
}

fn recover(dir: &Path, state: &State, done: bool) -> io::Result<()> {
    require(
        dir.symlink_metadata()?.is_dir(),
        "invalid preparation directory",
    )?;
    state.info.files.verify(dir)?;
    if done {
        let info = IndexInfo::load(dir)?;
        require(
            serde_json::to_vec(&info)? == serde_json::to_vec(&state.info)?,
            "published generation changed",
        )?;
    } else {
        // A crash may leave incomplete files from the first uncommitted stage.
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name
                .to_str()
                .ok_or_else(|| invalid("unexpected staging file"))?;
            if !state.info.files.contains(name) {
                require(
                    matches!(
                        name,
                        "rows.f32"
                            | LOGICAL
                            | ORIGINAL
                            | "planes.f32"
                            | "bias.f32"
                            | "children.i32"
                            | "seeds.u64"
                            | "indptr.u64"
                            | "neighbors.u64"
                            | "codes.u8"
                            | "norms.f32"
                            | "affine.f32"
                            | "centroids.f32"
                            | "manifest.json"
                            | "manifest.crc32"
                    ) && entry.file_type()?.is_file(),
                    "unexpected staging file",
                )?;
                fs::remove_file(entry.path())?;
            }
        }
    }
    Ok(())
}

fn copy_rows(
    source: PrepareSource<'_>,
    src: &Merged,
    dir: &Path,
    info: &mut IndexInfo,
    budget: usize,
    fresh: bool,
) -> io::Result<()> {
    let name = if info.format == CHAIN {
        LOGICAL
    } else {
        "rows.f32"
    };
    let mut out = fresh.then(|| Writer::new(dir, name)).transpose()?;
    let mut append = |block: &[f32]| {
        if info.unit_cosine {
            for row in block.chunks_exact(src.dim) {
                crate::check_unit(row)?;
            }
        }
        if let Some(writer) = out.as_mut() {
            writer.append(block)?;
        }
        Ok::<_, io::Error>(())
    };
    match source {
        PrepareSource::Original(input) => {
            let rows = Rows::open(input, src.metric)?;
            require(
                (rows.len, rows.dim) == (src.rows, src.dim),
                "source shape does not match merged graph",
            )?;
            let digest = rows.scan(8192, |block| {
                if fresh {
                    rows.normalize(block)?;
                    append(block)?;
                }
                Ok(())
            })?;
            require(digest == src.digest, "original partition source changed")?;
        }
        PrepareSource::Replicas(part) => {
            if let Some(data) = shards::primary_rows(part, fresh.then_some(dir), src, budget)? {
                append(bytemuck::cast_slice(&data))?;
            }
        }
    }
    if let Some(mut writer) = out {
        let size = src.rows * src.dim * 4;
        writer.append(&vec![0u8; size.next_multiple_of(ROW_ALIGNMENT) - size])?;
        writer.finish(&mut info.files)?;
    }
    Ok(())
}

pub(crate) fn routing_tree(
    dir: &Path,
    info: &mut IndexInfo,
    ids: &[i64],
    data: &[f32],
    order: graph::Order<'_>,
) -> io::Result<()> {
    let (n, d, s) = (info.rows, info.dim, info.routing_rows);
    let mut counts = storage::scratch(dir, n * 8)?;
    let degrees: &mut [u64] = bytemuck::cast_slice_mut(&mut counts);
    for &id in ids {
        if id >= 0 {
            degrees[id as usize] += 1;
        }
    }
    // Keep the strongest hub in each equal-sized interval. This avoids
    // concentrating seeds in a single dense cluster. Tie-break by original ID.
    let mut seeds = Vec::with_capacity(s);
    let mut sample = Vec::with_capacity(s * d);
    let mut votes = Vec::with_capacity(s * MAX_VOTES);
    let boundary = |i: usize| (i as u128 * n as u128 / s as u128) as usize;
    for j in 0..s {
        let id = (boundary(j)..boundary(j + 1))
            .max_by_key(|&i| (degrees[i], std::cmp::Reverse(i)))
            .unwrap();
        seeds.push(match order {
            graph::Order::Chain { physical, .. } => physical[id] as u64,
            _ => id as u64,
        });
        sample.extend_from_slice(&data[id * d..(id + 1) * d]);
        // The core tree only uses the histogram of incoming IDs. Bound the
        // histogram expansion even if nearly every edge points to one hub.
        votes.extend(std::iter::repeat_n(
            j as i32,
            (degrees[id] as usize).min(MAX_VOTES),
        ));
    }
    drop(counts);
    let tree = build_hub_tree(
        &sample,
        s,
        d,
        &votes,
        LEAF_SIZE,
        200,
        info.metric == Metric::Cosine,
    );
    let order: Vec<_> = tree.indices.iter().map(|&i| seeds[i as usize]).collect();
    info.tree_nodes = tree.n_nodes;
    storage::write(dir, &mut info.files, "planes.f32", &tree.hyperplanes)?;
    storage::write(dir, &mut info.files, "bias.f32", &tree.offsets)?;
    storage::write(dir, &mut info.files, "children.i32", &tree.children)?;
    storage::write(dir, &mut info.files, "seeds.u64", &order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preparation_estimate_accounts_for_staging_and_rejects_overflow() -> io::Result<()> {
        let options = PrepareOptions::default();
        let estimate =
            |opt: &PrepareOptions, replicas| opt.estimate(4096, 768, 30, Metric::Cosine, replicas);
        let plain = estimate(&options, false)?;
        let replica = estimate(&options, true)?;
        assert_eq!(plain.row_bytes, 4096 * 768 * 4);
        assert_eq!(replica.max_disk_bytes, 2 * plain.row_bytes);
        assert!(plain.max_disk_bytes < replica.max_disk_bytes);
        let chain = estimate(
            &PrepareOptions {
                row_order: RowOrder::NeighborChain,
                ..options.clone()
            },
            false,
        )?;
        assert_eq!(chain.max_mapped_bytes, plain.max_mapped_bytes + 4096 * 8);
        assert_eq!(
            chain.max_disk_bytes,
            2 * plain.row_bytes + chain.max_mapped_bytes
        );
        assert!(chain.max_cache_bytes >= chain.max_mapped_bytes);
        assert!(options
            .estimate(usize::MAX, 768, 30, Metric::Cosine, false)
            .is_err());
        // Each file individually fits. The aggregate exceeds u64.
        let huge = PrepareOptions {
            row_order: RowOrder::NeighborChain,
            ..options
        };
        assert!(huge
            .estimate(1 << 56, 31, 1, Metric::Cosine, false)
            .is_err());
        Ok(())
    }

    #[test]
    fn routing_workspace_plateaus_and_labels_stay_local() -> io::Result<()> {
        let options = PrepareOptions {
            memory_budget_bytes: 64 << 20,
            ..Default::default()
        };
        let sample = routing_size(500_000, 768, 30, &options)?;
        assert!((48..65_536).contains(&sample));
        let n = 10_000_000_000;
        crate::check_native_shape(n, 768, 30)?;
        assert!(crate::check_shape(n, 768, 30).is_err());
        assert_eq!(routing_size(n, 768, 30, &options)?, sample);
        assert!(crate::check_native_shape(usize::MAX, 768, 30).is_err());
        assert!(routing_size(
            n,
            768,
            30,
            &PrepareOptions {
                memory_budget_bytes: 1 << 20,
                ..options
            }
        )
        .is_err());
        Ok(())
    }
}
