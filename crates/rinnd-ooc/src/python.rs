use crate::{
    GlobalIndex, ImportOptions, IndexInfo, MergeOptions, Metric, OpenOptions, PartitionOptions,
    PartitionSource, Prewarm, Quantization, SearchOptions, ShardBuildOptions,
};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::io;
use std::path::PathBuf;
mod distributed;
mod routed;
mod shuffle;
mod staging;

fn error(e: io::Error) -> PyErr {
    match e.kind() {
        io::ErrorKind::InvalidData | io::ErrorKind::InvalidInput => {
            PyValueError::new_err(e.to_string())
        }
        _ => e.into(),
    }
}

fn with_source<T: Send>(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    dim: Option<usize>,
    f: impl FnOnce(PartitionSource<'_>) -> io::Result<T> + Send,
) -> PyResult<T> {
    if let Ok(staged) = data.extract::<PyRef<'_, staging::PyStagedRows>>() {
        if dim.is_some() {
            return Err(PyValueError::new_err("dim requires a raw source"));
        }
        let source = staged.0.source();
        py.detach(|| f(source)).map_err(error)
    } else if let Ok(path) = data.extract::<PathBuf>() {
        let source = match dim {
            Some(dim) => PartitionSource::Raw { path: &path, dim },
            None => PartitionSource::Npy(&path),
        };
        py.detach(|| f(source)).map_err(error)
    } else {
        let array = data.extract::<PyReadonlyArray2<'_, f32>>()?;
        if !array.is_c_contiguous() || dim.is_some() {
            return Err(PyValueError::new_err(
                "use a C-order float32 array without dim",
            ));
        }
        // Hold the GIL for borrowed array storage.
        f(PartitionSource::Slice {
            values: array.as_slice()?,
            dim: array.shape()[1],
        })
        .map_err(error)
    }
}

fn quant_name(quantization: Quantization) -> &'static str {
    match quantization {
        Quantization::Sq4 => "sq4",
        Quantization::Sq8 => "sq8",
        Quantization::Pq32 => "pq32",
        Quantization::Pq64 => "pq64",
        Quantization::Pq96 => "pq96",
    }
}

fn parse_quant(quantization: &str) -> PyResult<Quantization> {
    match quantization {
        "sq4" => Ok(Quantization::Sq4),
        "sq8" => Ok(Quantization::Sq8),
        "pq32" => Ok(Quantization::Pq32),
        "pq64" => Ok(Quantization::Pq64),
        "pq96" => Ok(Quantization::Pq96),
        _ => Err(PyValueError::new_err(
            "quantization must be 'sq4', 'sq8', 'pq32', 'pq64' or 'pq96'",
        )),
    }
}

fn parse_order(order: &str) -> PyResult<crate::RowOrder> {
    match order {
        "original" => Ok(crate::RowOrder::Original),
        "neighbor_chain" => Ok(crate::RowOrder::NeighborChain),
        _ => Err(PyValueError::new_err(
            "row_order must be 'original' or 'neighbor_chain'",
        )),
    }
}

fn parse_metric(metric: &str) -> PyResult<Metric> {
    match metric {
        "cosine" => Ok(Metric::Cosine),
        "euclidean" | "l2" => Ok(Metric::Euclidean),
        "sqeuclidean" => Ok(Metric::SquaredEuclidean),
        _ => Err(PyValueError::new_err("unsupported partition metric")),
    }
}

/// Plan a fresh B4 run from its shape without reading or creating files.
/// Use the merged graph's metric and neighbor count. Set replicas=True
/// when restoring rows from the partition directory.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (rows, dim, *, n_neighbors=30, metric="sqeuclidean", replicas=false,
    quantization="sq4", unit_cosine=false, routing_sample_size=65536, row_order="original",
    memory_budget_bytes=536_870_912, threads=4))]
fn estimate_preparation<'py>(
    py: Python<'py>,
    rows: usize,
    dim: usize,
    n_neighbors: usize,
    metric: &str,
    replicas: bool,
    quantization: &str,
    unit_cosine: bool,
    routing_sample_size: usize,
    row_order: &str,
    memory_budget_bytes: usize,
    threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let estimate = crate::PrepareOptions {
        row_order: parse_order(row_order)?,
        quantization: parse_quant(quantization)?,
        unit_cosine,
        routing_sample_size,
        memory_budget_bytes,
        threads,
    }
    .estimate(rows, dim, n_neighbors, parse_metric(metric)?, replicas)
    .map_err(error)?;
    let result = PyDict::new(py);
    result.set_item("routing_rows", estimate.routing_rows)?;
    result.set_item("row_bytes", estimate.row_bytes)?;
    result.set_item("max_mapped_bytes", estimate.max_mapped_bytes)?;
    result.set_item("max_cache_bytes", estimate.max_cache_bytes)?;
    result.set_item("max_disk_bytes", estimate.max_disk_bytes)?;
    Ok(result)
}

/// Build or resume a native index from a float32 array, NPY or raw file.
/// Use separate work and output directories. B2 fits one shard in RAM.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (data, work, output, *, dim=None, metric="sqeuclidean", n_clusters=None,
    cap_rows=None, cap_headroom=0.1, spill=3, sample_size=1_000_000, epochs=2, seed=42,
    ids_only=false, n_neighbors=30, build_width=None, brute_force_threshold=4096,
    quantization="sq4", unit_cosine=false, routing_sample_size=65536, row_order="original",
    memory_budget_bytes=536_870_912, threads=4))]
fn build<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    work: PathBuf,
    output: PathBuf,
    dim: Option<usize>,
    metric: &str,
    n_clusters: Option<usize>,
    cap_rows: Option<usize>,
    cap_headroom: f64,
    spill: usize,
    sample_size: usize,
    epochs: usize,
    seed: u64,
    ids_only: bool,
    n_neighbors: usize,
    build_width: Option<usize>,
    brute_force_threshold: usize,
    quantization: &str,
    unit_cosine: bool,
    routing_sample_size: usize,
    row_order: &str,
    memory_budget_bytes: usize,
    threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let options = crate::BuildOptions {
        partition: PartitionOptions {
            metric: parse_metric(metric)?,
            n_clusters,
            cap_rows,
            cap_headroom,
            spill,
            sample_size,
            epochs,
            seed,
            memory_budget_bytes,
            threads,
        },
        shards: ShardBuildOptions {
            n_neighbors,
            build_width,
            brute_force_threshold,
            threads,
            max_shard_rows: cap_rows,
        },
        merge: MergeOptions {
            memory_budget_bytes: memory_budget_bytes.min(64 << 20),
            threads,
            range_rows: None,
        },
        prepare: crate::PrepareOptions {
            row_order: parse_order(row_order)?,
            quantization: parse_quant(quantization)?,
            unit_cosine,
            routing_sample_size,
            memory_budget_bytes,
            threads,
        },
        ids_only,
    };
    let info = with_source(py, data, dim, |src| {
        crate::build(src, work, output, options)
    })?;
    describe(py, &info)
}

/// Prepare a B3 graph with its original data or a replicated B1 directory.
/// progress(stage, rows_written, rows) can raise to pause after a checkpoint.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (data, merged, output, *, dim=None, quantization="sq4", unit_cosine=false,
    routing_sample_size=65536, row_order="original", memory_budget_bytes=536_870_912,
    threads=4, progress=None))]
fn prepare_index<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    merged: PathBuf,
    output: PathBuf,
    dim: Option<usize>,
    quantization: &str,
    unit_cosine: bool,
    routing_sample_size: usize,
    row_order: &str,
    memory_budget_bytes: usize,
    threads: usize,
    progress: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = crate::PrepareOptions {
        row_order: parse_order(row_order)?,
        quantization: parse_quant(quantization)?,
        unit_cosine,
        routing_sample_size,
        memory_budget_bytes,
        threads,
    };
    let mut interrupted = None;
    let run = |src: crate::PrepareSource<'_>| {
        crate::prepare_index_with_progress(src, merged, output, options, |p| {
            Python::attach(|py| {
                py.check_signals()?;
                if let Some(callback) = &progress {
                    callback.call1(py, (p.stage, p.rows_written, p.rows))?;
                }
                Ok(())
            })
            .map_err(|e| {
                interrupted = Some(e);
                io::Error::other("preparation interrupted")
            })
        })
    };
    let replicas = data.extract::<PathBuf>().ok().filter(|p| p.is_dir());
    let result = if let Some(path) = replicas {
        if dim.is_some() {
            return Err(PyValueError::new_err("dim requires a raw source"));
        }
        py.detach(|| run(crate::PrepareSource::Replicas(&path)))
            .map_err(error)
    } else {
        with_source(py, data, dim, |src| {
            run(crate::PrepareSource::Original(src))
        })
    };
    if let Some(e) = interrupted {
        return Err(e);
    }
    describe(py, &result?)
}

/// Partition a C-order FP32 array, .npy path, or raw file (supply dim).
/// Use a new directory or resume with the same immutable input and settings.
/// With ids_only=True, keep the original input for build_shard_graphs.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (data, output, *, dim=None, metric="sqeuclidean", n_clusters=None, cap_rows=None,
    cap_headroom=0.1, spill=3, sample_size=1_000_000, epochs=2, seed=42,
    memory_budget_bytes=536_870_912, threads=4, ids_only=false))]
fn partition<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    output: PathBuf,
    dim: Option<usize>,
    metric: &str,
    n_clusters: Option<usize>,
    cap_rows: Option<usize>,
    cap_headroom: f64,
    spill: usize,
    sample_size: usize,
    epochs: usize,
    seed: u64,
    memory_budget_bytes: usize,
    threads: usize,
    ids_only: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let metric = parse_metric(metric)?;
    let options = PartitionOptions {
        metric,
        n_clusters,
        cap_rows,
        cap_headroom,
        spill,
        sample_size,
        epochs,
        seed,
        memory_budget_bytes,
        threads,
    };
    let info = with_source(py, data, dim, |source| {
        if ids_only {
            crate::partition_ids_only(source, output, options)
        } else {
            crate::partition(source, output, options)
        }
    })?;
    let result = PyDict::new(py);
    macro_rules! fields {
        ($($name:ident),+) => { $(result.set_item(stringify!($name), info.$name)?;)+ };
    }
    fields!(
        rows,
        dim,
        n_clusters,
        spill,
        cap_rows,
        sample_size,
        balance_size,
        block_rows,
        workspace_bytes,
        data_sha256,
        cluster_sizes,
        resumed_rows,
        validation_seconds,
        training_seconds,
        balancing_seconds,
        assignment_seconds,
        writing_seconds
    );
    Ok(result)
}

/// Build or resume the local k-NN graphs of a completed partition.
/// Supply source only for ID-only shards. Use dim for a raw FP32 path.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (partition, output, *, source=None, dim=None, n_neighbors=30,
    build_width=None, brute_force_threshold=4096, threads=4, max_shard_rows=None))]
fn build_shard_graphs<'py>(
    py: Python<'py>,
    partition: PathBuf,
    output: PathBuf,
    source: Option<&Bound<'py, PyAny>>,
    dim: Option<usize>,
    n_neighbors: usize,
    build_width: Option<usize>,
    brute_force_threshold: usize,
    threads: usize,
    max_shard_rows: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = ShardBuildOptions {
        n_neighbors,
        build_width,
        brute_force_threshold,
        threads,
        max_shard_rows,
    };
    let info = if let Some(input) = source {
        with_source(py, input, dim, |src| {
            crate::build_shard_graphs(partition, output, Some(src), options)
        })?
    } else {
        if dim.is_some() {
            return Err(PyValueError::new_err("dim requires a raw source"));
        }
        py.detach(|| crate::build_shard_graphs(partition, output, None, options))
            .map_err(error)?
    };
    let result = PyDict::new(py);
    result.set_item("rows", info.rows)?;
    result.set_item("dim", info.dim)?;
    result.set_item("n_neighbors", info.n_neighbors)?;
    result.set_item("build_width", info.build_width)?;
    result.set_item("resumed_shards", info.resumed_shards)?;
    result.set_item("validation_seconds", info.validation_seconds)?;
    let shards = PyList::empty(py);
    for s in info.shards {
        let row = PyDict::new(py);
        row.set_item("id", s.id)?;
        row.set_item("rows", s.rows)?;
        row.set_item("exact", s.exact)?;
        row.set_item("resumed", s.resumed)?;
        row.set_item("load_seconds", s.load_seconds)?;
        row.set_item("build_seconds", s.build_seconds)?;
        row.set_item("write_seconds", s.write_seconds)?;
        shards.append(row)?;
    }
    result.set_item("shards", shards)?;
    Ok(result)
}

/// Merge B2 shard graphs to self-free global IDs and squared L2 distances.
/// The optional progress(rows_written, rows) callback runs after each checkpoint.
/// A callback exception pauses the merge. Repeat the call to resume.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (partition, graphs, output, *, memory_budget_bytes=67108864,
    range_rows=None, threads=4, progress=None))]
fn merge_shard_graphs<'py>(
    py: Python<'py>,
    partition: PathBuf,
    graphs: PathBuf,
    output: PathBuf,
    memory_budget_bytes: usize,
    range_rows: Option<usize>,
    threads: usize,
    progress: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = MergeOptions {
        memory_budget_bytes,
        range_rows,
        threads,
    };
    let mut interrupted = None;
    let result = py.detach(|| {
        crate::merge_shard_graphs_with_progress(partition, graphs, output, options, |info| {
            Python::attach(|py| {
                py.check_signals()?;
                if let Some(callback) = &progress {
                    callback.call1(py, (info.rows_written, info.rows))?;
                }
                Ok(())
            })
            .map_err(|e| {
                interrupted = Some(e);
                io::Error::other("merge interrupted")
            })
        })
    });
    if let Some(e) = interrupted {
        return Err(e);
    }
    let info = result.map_err(error)?;
    let out = PyDict::new(py);
    out.set_item("rows", info.rows)?;
    out.set_item("dim", info.dim)?;
    out.set_item(
        "metric",
        match info.metric {
            Metric::SquaredEuclidean => "sqeuclidean",
            Metric::Cosine => "cosine",
            Metric::Euclidean => "euclidean",
        },
    )?;
    out.set_item("n_neighbors", info.n_neighbors)?;
    out.set_item("spill", info.spill)?;
    out.set_item("range_rows", info.range_rows)?;
    out.set_item("workspace_bytes", info.workspace_bytes)?;
    out.set_item("resumed_rows", info.resumed_rows)?;
    out.set_item("rows_written", info.rows_written)?;
    out.set_item("ranges_written", info.ranges_written)?;
    out.set_item("checkpoints_written", info.checkpoints_written)?;
    out.set_item("missing_neighbors", info.missing_neighbors)?;
    Ok(out)
}

fn describe<'py>(py: Python<'py>, info: &IndexInfo) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("rows", info.rows)?;
    result.set_item("dim", info.dim)?;
    result.set_item("edges", info.edges)?;
    result.set_item(
        "routing_rows",
        if info.routing_rows == 0 {
            info.rows
        } else {
            info.routing_rows
        },
    )?;
    result.set_item("tree_nodes", info.tree_nodes)?;
    result.set_item("data_digest", &info.data_digest)?;
    result.set_item("n_neighbors", info.neighbors)?;
    result.set_item(
        "metric",
        match info.metric {
            Metric::Euclidean => "euclidean",
            Metric::SquaredEuclidean => "sqeuclidean",
            Metric::Cosine => "cosine",
        },
    )?;
    result.set_item("unit_cosine", info.unit_cosine)?;
    result.set_item("source_graph", &info.source_graph)?;
    result.set_item("row_order", info.row_order())?;
    result.set_item("quantization", quant_name(info.quantization))?;
    result.set_item("mapped_bytes", info.mapped_bytes())?;
    result.set_item("row_bytes", info.row_bytes())?;
    Ok(result)
}

/// Import one completed, immutable local PyNNDescent build into a new directory.
/// Set unit_cosine=True only for pre-normalized training and query vectors.
#[pyfunction]
#[pyo3(signature = (source, output, *, quantization="sq4", unit_cosine=false, memory_budget_bytes=8589934592, threads=4))]
fn import_pynndescent<'py>(
    py: Python<'py>,
    source: PathBuf,
    output: PathBuf,
    quantization: &str,
    unit_cosine: bool,
    memory_budget_bytes: usize,
    threads: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let quantization = parse_quant(quantization)?;
    let options = ImportOptions {
        quantization,
        unit_cosine,
        memory_budget_bytes,
        threads,
    };
    let info = py
        .detach(|| crate::import_pynndescent(source, output, options))
        .map_err(error)?;
    describe(py, &info)
}

#[pyclass(name = "GlobalIndex", module = "rinnd.ooc")]
struct PyIndex(Option<GlobalIndex>);

impl PyIndex {
    fn index(&self) -> PyResult<&GlobalIndex> {
        self.0
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("index is closed"))
    }
}

type Batch<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f32>>);

fn open_prewarm(
    prewarm: Option<&Bound<'_, PyAny>>,
    service_cache_bytes: Option<u64>,
) -> PyResult<Prewarm> {
    Ok(match service_cache_bytes {
        Some(_) if prewarm.is_some() => {
            return Err(PyValueError::new_err(
                "service_cache_bytes and prewarm are mutually exclusive",
            ));
        }
        Some(cache_bytes) => Prewarm::Service { cache_bytes },
        None => parse_prewarm(prewarm)?,
    })
}

fn describe_prewarm<'py>(
    py: Python<'py>,
    report: crate::PrewarmReport,
) -> PyResult<Bound<'py, PyDict>> {
    use crate::PrewarmStatus;
    let result = PyDict::new(py);
    let status = match report.status {
        PrewarmStatus::Lazy => "lazy",
        PrewarmStatus::OverBudget => "over_budget",
        PrewarmStatus::AlreadyWarm => "already_warm",
        PrewarmStatus::Prewarmed => "prewarmed",
        PrewarmStatus::Verified => "verified",
        PrewarmStatus::ProbeUnavailable => "probe_unavailable",
    };
    result.set_item("status", status)?;
    result.set_item("required_cache_bytes", report.required_cache_bytes)?;
    result.set_item("read_bytes", report.read_bytes)?;
    Ok(result)
}

fn parse_prewarm(value: Option<&Bound<'_, PyAny>>) -> PyResult<Prewarm> {
    let Some(value) = value else {
        return Ok(Prewarm::None);
    };
    if let Ok(enabled) = value.extract::<bool>() {
        return Ok(if enabled { Prewarm::All } else { Prewarm::None });
    }
    match value.extract::<&str>() {
        Ok("none") => Ok(Prewarm::None),
        Ok("graph") => Ok(Prewarm::Graph),
        Ok("codes") => Ok(Prewarm::Codes),
        Ok("all") => Ok(Prewarm::All),
        _ => Err(PyValueError::new_err(
            "prewarm must be a boolean, 'none', 'graph', 'codes' or 'all'",
        )),
    }
}

#[pymethods]
impl PyIndex {
    /// Open an immutable generation. verify=True scans all files including FP32 rows.
    /// mmap_rows=True scores from a read-only mapping and excludes direct_io.
    /// prewarm=True warms the graph, codes, routing and ID maps.
    /// Use 'graph' or 'codes' for a subset. The default is lazy.
    /// For a long-lived service, supply service_cache_bytes instead of prewarm.
    /// Warm cold search files only if the entire search footprint fits.
    /// graph_cache_bytes enables paged native u64 neighbor lists. The limit
    /// is shared across queries and applies only to retained adjacency pages.
    /// graph_read_depth=2 batches one demand read with a likely next page.
    /// Default 1 is serial. read_depth independently controls FP32 reads.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (path, *, read_depth=4, memory_budget_bytes=67108864, verify=false, direct_io=false, mmap_rows=false, prewarm=None, service_cache_bytes=None, graph_cache_bytes=None, graph_read_depth=1))]
    fn open(
        py: Python<'_>,
        path: PathBuf,
        read_depth: usize,
        memory_budget_bytes: usize,
        verify: bool,
        direct_io: bool,
        mmap_rows: bool,
        prewarm: Option<&Bound<'_, PyAny>>,
        service_cache_bytes: Option<u64>,
        graph_cache_bytes: Option<usize>,
        graph_read_depth: usize,
    ) -> PyResult<Self> {
        if graph_read_depth != 1 && graph_cache_bytes.is_none() {
            return Err(PyValueError::new_err(
                "graph_read_depth requires graph_cache_bytes",
            ));
        }
        let prewarm = open_prewarm(prewarm, service_cache_bytes)?;
        let options = OpenOptions {
            read_depth,
            memory_budget_bytes,
            verify,
            prewarm,
            direct_io,
            mmap_rows,
        };
        Ok(Self(Some(
            py.detach(|| match graph_cache_bytes {
                Some(bytes) => {
                    GlobalIndex::open_paged_with_depth(path, options, bytes, graph_read_depth)
                }
                None => GlobalIndex::open(path, options),
            })
            .map_err(error)?,
        )))
    }

    #[getter]
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        describe(py, self.index()?.info())
    }

    /// Shared graph page counts since open, including prefill, or None for mmap.
    #[getter]
    fn graph_cache_stats<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(stats) = self.index()?.graph_cache_stats() else {
            return Ok(None);
        };
        let out = PyDict::new(py);
        out.set_item("page_bytes", stats.page_bytes)?;
        out.set_item("capacity_pages", stats.capacity_pages)?;
        out.set_item("resident_pages", stats.resident_pages)?;
        out.set_item("requests", stats.requests)?;
        out.set_item("misses", stats.misses)?;
        out.set_item("prefetched", stats.prefetched)?;
        out.set_item("prefetch_hits", stats.prefetch_hits)?;
        out.set_item("peak_reads", stats.peak_reads)?;
        out.set_item("bytes", stats.bytes)?;
        Ok(Some(out))
    }

    /// Page-cache footprint, decision and explicit prewarm bytes at open.
    #[getter]
    fn prewarm_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        describe_prewarm(py, self.index()?.prewarm_report())
    }

    /// Return original IDs (int64) and exact distances (float32) for 2-D float32 queries.
    #[pyo3(signature = (queries, k=10, *, candidate_width=None, rerank_width=None, epsilon=0.1))]
    fn query<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f32>,
        k: usize,
        candidate_width: Option<usize>,
        rerank_width: Option<usize>,
        epsilon: f32,
    ) -> PyResult<Batch<'py>> {
        let index = self.index()?;
        let n = queries.shape()[0];
        let dim = index.info().dim;
        if queries.shape()[1] != dim {
            return Err(PyValueError::new_err(
                "query dimension does not match the index",
            ));
        }
        let options = SearchOptions {
            k,
            candidate_width,
            rerank_width,
            epsilon,
        };
        let mut workspace = index.searcher(options).map_err(error)?;
        let mut ids = Vec::new();
        let mut distances = Vec::new();
        // Copy bounded blocks before releasing the GIL. Strided NumPy inputs
        // are accepted, and even a large memmap need not be cloned in full.
        for block in queries
            .as_array()
            .axis_chunks_iter(numpy::ndarray::Axis(0), 256)
        {
            let rows: Vec<f32> = block.iter().copied().collect();
            py.detach(|| -> io::Result<()> {
                for row in rows.chunks_exact(dim) {
                    for (id, distance) in workspace.query(row)? {
                        ids.push(id);
                        distances.push(distance);
                    }
                }
                Ok(())
            })
            .map_err(error)?;
        }
        Ok((
            PyArray1::from_vec(py, ids).reshape([n, k])?,
            PyArray1::from_vec(py, distances).reshape([n, k])?,
        ))
    }

    fn close(&mut self) {
        self.0 = None;
    }

    fn __enter__(slf: PyRef<'_, Self>) -> PyResult<PyRef<'_, Self>> {
        slf.index()?;
        Ok(slf)
    }

    fn __exit__(
        &mut self,
        _kind: &Bound<'_, PyAny>,
        _value: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) {
        self.close();
    }
}

/// Add the out-of-core classes and functions to `m` (the native module
/// behind `rinnd.ooc`).
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<shuffle::PyRoutingPlan>()?;
    m.add_class::<shuffle::PyMergeWriter>()?;
    m.add_function(wrap_pyfunction!(shuffle::_worker_route, m)?)?;
    m.add_function(wrap_pyfunction!(shuffle::_worker_merge, m)?)?;
    m.add_class::<distributed::PyGraphJobs>()?;
    m.add_function(wrap_pyfunction!(distributed::_worker_graph, m)?)?;
    m.add_class::<staging::PyStagedRows>()?;
    m.add_function(wrap_pyfunction!(staging::_stage_rows, m)?)?;
    m.add_function(wrap_pyfunction!(routed::prepare_partitions, m)?)?;
    m.add_class::<routed::PyPartitioned>()?;
    m.add_function(wrap_pyfunction!(estimate_preparation, m)?)?;
    m.add_function(wrap_pyfunction!(build, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_index, m)?)?;
    m.add_function(wrap_pyfunction!(partition, m)?)?;
    m.add_function(wrap_pyfunction!(build_shard_graphs, m)?)?;
    m.add_function(wrap_pyfunction!(merge_shard_graphs, m)?)?;
    m.add_class::<PyIndex>()?;
    m.add_function(wrap_pyfunction!(import_pynndescent, m)?)?;
    Ok(())
}
