use crate::storage::{self, metadata, scratch, Mapped, Writer, FORMAT, ROW_ALIGNMENT};
use crate::{
    check_shape, check_unit, graph, invalid, quantize, require, IndexInfo, Metric, Quantization,
};
use memmap2::MmapMut;
use rinnd_core::tree::build_hub_tree;
use serde::Deserialize;
use std::fs::{self, File};
use std::io;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct ImportOptions {
    pub quantization: Quantization,
    /// Use direct cosine for already unit-normalized vectors and queries.
    /// This also permits importing a squared L2 graph of normalized rows.
    pub unit_cosine: bool,
    /// Admission budget for the hub tree and working arrays, excluding mappings.
    pub memory_budget_bytes: usize,
    pub threads: usize,
}

impl Default for ImportOptions {
    fn default() -> Self {
        Self {
            quantization: Quantization::Sq4,
            unit_cosine: false,
            memory_budget_bytes: 8 << 30,
            threads: 4,
        }
    }
}

#[derive(Deserialize)]
struct Config {
    n_rows: usize,
    n_features: usize,
    n_neighbors: usize,
    n_clusters: usize,
    spill: usize,
    metric: Metric,
    data_digest: Option<String>,
    #[serde(default)]
    preflight_queries: usize,
}

#[derive(Deserialize)]
struct Final {
    graph: String,
}

/// Import a completed PyNNDescent local work directory. The destination must
/// be new. Keep the source immutable until this function returns. No source
/// paths are needed to serve the resulting generation.
pub fn import_pynndescent(
    source: impl AsRef<Path>,
    output: impl AsRef<Path>,
    options: ImportOptions,
) -> io::Result<IndexInfo> {
    let (source, output) = (source.as_ref(), output.as_ref());
    let cfg: Config = serde_json::from_slice(&metadata(&source.join("config.json"))?)?;
    let last: Final = serde_json::from_slice(&metadata(&source.join("final.json"))?)?;
    let (rows, dim, neighbors) = (cfg.n_rows, cfg.n_features, cfg.n_neighbors);
    check_shape(rows, dim, neighbors)?;
    require(
        cfg.n_clusters <= rows && cfg.spill > 0 && cfg.spill <= cfg.n_clusters,
        "invalid shard configuration",
    )?;
    require(
        matches!(last.graph.as_str(), "merged" | "refined"),
        "unknown PyNNDescent graph",
    )?;
    for phase in ["phase1", "phase2a", "phase2b", "phase3", "phase4", "final"]
        .into_iter()
        .chain((cfg.preflight_queries > 0).then_some("phase0"))
        .chain((last.graph == "refined").then_some("phase5"))
    {
        if !source.join(format!("{phase}.done")).is_file() {
            return Err(invalid(format!(
                "incomplete PyNNDescent build, missing {phase}.done"
            )));
        }
    }
    require(
        (1..=256).contains(&options.threads),
        "threads must be in 1..=256",
    )?;
    // A split above 48 rows has at least five rows on each side. Budget
    // the nested and flattened trees, temporary margins, permutation, and
    // per-worker row buffers. Graph edges and source rows are file backed.
    let nodes = 2 * (rows / 5).max(1);
    let estimate = nodes * (12 * dim + 128)
        + rows * 96
        + options.threads * (neighbors * 32 + dim * 48)
        + (16 << 20);
    let estimate = if let Some(m) = options.quantization.parts() {
        estimate.max(quantize::pq::workspace(rows, dim, m, options.threads)? + (3 << 20))
    } else {
        estimate
    };
    if estimate > options.memory_budget_bytes {
        return Err(invalid(format!(
            "estimated import workspace {estimate} bytes exceeds memory_budget_bytes"
        )));
    }

    let info = IndexInfo {
        format: FORMAT.into(),
        rows,
        dim,
        neighbors,
        edges: 0,
        tree_nodes: 0,
        routing_rows: 0,
        metric: if options.unit_cosine {
            Metric::Cosine
        } else {
            cfg.metric
        },
        unit_cosine: options.unit_cosine,
        source_metric: cfg.metric,
        source_graph: last.graph,
        data_digest: cfg.data_digest.clone(),
        quantization: options.quantization,
        code_stride: options.quantization.stride(dim),
        min_distance: 0.,
        files: Default::default(),
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(options.threads)
        .build()
        .map_err(io::Error::other)?;
    // Reserve the output name without replacing any directory, even an empty
    // one. Only a complete generation becomes visible under "index".
    fs::create_dir(output)?;
    let result = (|| {
        let staging = tempfile::Builder::new()
            .prefix(".import-")
            .tempdir_in(output)?;
        let info = pool.install(|| prepare(source, staging.path(), &cfg, info))?;
        info.publish(staging.path())?;
        fs::rename(staging.path(), output.join("index"))?;
        storage::sync_dir(output)?;
        Ok(info)
    })();
    if result.is_err() {
        // Only removes the empty directory reserved above.
        let _ = fs::remove_dir(output);
    }
    result
}

fn prepare(source: &Path, dir: &Path, cfg: &Config, mut info: IndexInfo) -> io::Result<IndexInfo> {
    let (n, d) = (info.rows, info.dim);
    let shape = [n as u64, info.neighbors as u64];
    // Internal graphs have neither public self entries nor distance corrections.
    let ids = Mapped::<i32>::npy(
        &source.join(format!("{}_idx.npy", info.source_graph)),
        &shape,
    )?;
    let distances = Mapped::<f32>::npy(
        &source.join(format!("{}_dist.npy", info.source_graph)),
        &shape,
    )?;
    graph::validate(&info, &ids, &distances)?;
    let data = reconstruct(source, dir, cfg, info.metric)?;
    let rows: &[f32] = bytemuck::cast_slice(&data);
    let tree = build_hub_tree(rows, n, d, &ids, 48, 200, info.metric == Metric::Cosine);
    info.tree_nodes = tree.n_nodes;
    storage::write(dir, &mut info.files, "planes.f32", &tree.hyperplanes)?;
    storage::write(dir, &mut info.files, "bias.f32", &tree.offsets)?;
    storage::write(dir, &mut info.files, "children.i32", &tree.children)?;
    // In tree order, every leaf is a contiguous range of physical IDs.
    let order = tree.indices;
    drop((tree.hyperplanes, tree.offsets, tree.children));
    storage::write(dir, &mut info.files, "original.i32", &order)?;
    graph::prepare(dir, &mut info, &ids, &distances, rows, &order)?;
    drop((ids, distances));

    let mut out = Writer::new(dir, "rows.f32")?;
    for &id in &order {
        let offset = id as usize * d;
        out.append(&rows[offset..offset + d])?;
    }
    drop((data, order));
    let size = n * d * 4;
    let padded = size.next_multiple_of(ROW_ALIGNMENT);
    out.append(&vec![0u8; padded - size])?;
    out.finish(&mut info.files)?;
    let sorted = Mapped::<f32>::raw(File::open(dir.join("rows.f32"))?, padded / 4)?;
    quantize::encode(dir, &mut info, &sorted[..n * d], None)?;
    Ok(info)
}

/// Shards overlap. Select exactly the primary copy designated by labels[:, 0].
/// Strictly increasing shard IDs and a primary count of N prove full coverage.
fn reconstruct(source: &Path, dir: &Path, cfg: &Config, metric: Metric) -> io::Result<MmapMut> {
    let (n, d) = (cfg.n_rows, cfg.n_features);
    let sizes = Mapped::<i64>::npy(&source.join("cluster_sizes.npy"), &[cfg.n_clusters as u64])?;
    let labels = Mapped::<i32>::npy(&source.join("labels.npy"), &[n as u64, cfg.spill as u64])?;
    let mut data = scratch(dir, n * d * 4)?;
    let rows: &mut [f32] = bytemuck::cast_slice_mut(&mut data);
    let mut copied = 0;
    for (cluster, &size) in sizes.iter().enumerate() {
        require((size as usize) <= n, "invalid cluster size")?;
        if size == 0 {
            continue;
        }
        let open = |kind| File::open(source.join(format!("shards/c{cluster:05}.{kind}.bin")));
        let ids = Mapped::<i64>::raw(open("ids")?, size as usize)?;
        let vectors = Mapped::<f32>::raw(open("vecs")?, size as usize * d)?;
        let mut previous = -1;
        for (&id, row) in ids.iter().zip(vectors.chunks_exact(d)) {
            require(
                id > previous && (id as usize) < n,
                "invalid or unsorted shard IDs",
            )?;
            previous = id;
            let i = id as usize;
            let memberships = &labels[i * cfg.spill..(i + 1) * cfg.spill];
            require(
                memberships.contains(&(cluster as i32)),
                "shard ID does not match labels",
            )?;
            if memberships[0] != cluster as i32 {
                continue;
            }
            if metric == Metric::Cosine {
                check_unit(row)?;
            } else {
                require(
                    row.iter().all(|x| x.is_finite()),
                    "nonfinite training vector",
                )?;
            }
            rows[i * d..(i + 1) * d].copy_from_slice(row);
            copied += 1;
        }
    }
    require(copied == n, "missing primary shard rows")?;
    Ok(data)
}
