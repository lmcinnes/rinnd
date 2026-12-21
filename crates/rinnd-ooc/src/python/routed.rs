use super::*;
use crate::{
    PartitionCodeStore, PartitionLayout, PartitionRowStore, PartitionedIndex, PartitionedInfo,
    PartitionedStats, PrepareOptions, RowOrder,
};

fn describe_partitions<'py>(
    py: Python<'py>,
    info: &PartitionedInfo,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("rows", info.rows())?;
    out.set_item("dim", info.dim())?;
    out.set_item("n_clusters", info.n_clusters())?;
    out.set_item("spill", info.spill())?;
    out.set_item("cluster_sizes", info.shard_sizes().collect::<Vec<_>>())?;
    out.set_item(
        "metric",
        match info.metric() {
            Metric::Euclidean => "euclidean",
            Metric::SquaredEuclidean => "sqeuclidean",
            Metric::Cosine => "cosine",
        },
    )?;
    out.set_item("unit_cosine", info.unit_cosine())?;
    out.set_item("quantization", quant_name(info.quantization()))?;
    out.set_item(
        "row_order",
        match info.row_order() {
            RowOrder::Original => "original",
            RowOrder::NeighborChain => "neighbor_chain",
        },
    )?;
    out.set_item("compact_graph", info.compact_graph())?;
    out.set_item(
        "code_store",
        match info.code_store() {
            PartitionCodeStore::PerShard => "per_shard",
            PartitionCodeStore::Shared => "shared",
        },
    )?;
    out.set_item("search_bytes", info.search_bytes())?;
    out.set_item("row_bytes", info.row_bytes())?;
    out.set_item(
        "row_store",
        match info.row_store() {
            PartitionRowStore::Shared | PartitionRowStore::SharedNeighborChain => "shared",
            PartitionRowStore::PerShard => "per_shard",
        },
    )?;
    out.set_item(
        "shared_row_order",
        match info.row_store() {
            PartitionRowStore::Shared => Some("original"),
            PartitionRowStore::SharedNeighborChain => Some("neighbor_chain"),
            PartitionRowStore::PerShard => None,
        },
    )?;
    Ok(out)
}

/// Prepare retained B2 graphs for partition-routed search. Pass source only
/// for ID-only B1 partitions. Repeat with identical settings to resume.
/// row_store="shared" uses one exact row per ID. "per_shard" reranks locally.
/// code_store="shared" fits one quantizer and requires shared FP32 rows.
/// shared_row_order independently selects original or neighbor_chain FP32 order.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature=(partition, graphs, output, *, source=None, dim=None, quantization="sq4",
    unit_cosine=false,routing_sample_size=65536,row_order="original",memory_budget_bytes=536870912,
    threads=4,progress=None,row_store="shared",shared_row_order="original",code_store="per_shard"))]
pub(super) fn prepare_partitions<'py>(
    py: Python<'py>,
    partition: PathBuf,
    graphs: PathBuf,
    output: PathBuf,
    source: Option<&Bound<'py, PyAny>>,
    dim: Option<usize>,
    quantization: &str,
    unit_cosine: bool,
    routing_sample_size: usize,
    row_order: &str,
    memory_budget_bytes: usize,
    threads: usize,
    progress: Option<Py<PyAny>>,
    row_store: &str,
    shared_row_order: &str,
    code_store: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let store =
        match (row_store, shared_row_order) {
            ("shared", "original") => PartitionRowStore::Shared,
            ("shared", "neighbor_chain") => PartitionRowStore::SharedNeighborChain,
            ("per_shard", "original") => PartitionRowStore::PerShard,
            ("shared" | "per_shard", _) => return Err(PyValueError::new_err(
                "shared_row_order must be 'original', or 'neighbor_chain' with row_store='shared'",
            )),
            _ => {
                return Err(PyValueError::new_err(
                    "row_store must be 'shared' or 'per_shard'",
                ))
            }
        };
    let code_store = match code_store {
        "per_shard" => PartitionCodeStore::PerShard,
        "shared" => PartitionCodeStore::Shared,
        _ => {
            return Err(PyValueError::new_err(
                "code_store must be 'shared' or 'per_shard'",
            ))
        }
    };
    let options = PrepareOptions {
        quantization: parse_quant(quantization)?,
        unit_cosine,
        routing_sample_size,
        row_order: parse_order(row_order)?,
        memory_budget_bytes,
        threads,
    };
    let mut interrupted = None;
    let run = |src: Option<PartitionSource<'_>>| {
        crate::prepare_partitions_with_layout(
            partition,
            graphs,
            output,
            src,
            options,
            PartitionLayout {
                row_store: store,
                code_store,
            },
            |done, count| {
                Python::attach(|py| {
                    py.check_signals()?;
                    if let Some(callback) = &progress {
                        callback.call1(py, (done, count))?;
                    }
                    Ok(())
                })
                .map_err(|e| {
                    interrupted = Some(e);
                    io::Error::other("partition preparation interrupted")
                })
            },
        )
    };
    let result = if let Some(input) = source {
        with_source(py, input, dim, |src| run(Some(src)))
    } else {
        if dim.is_some() {
            return Err(PyValueError::new_err("dim requires a raw source"));
        }
        py.detach(|| run(None)).map_err(error)
    };
    if let Some(e) = interrupted {
        return Err(e);
    }
    describe_partitions(py, &result?)
}

#[pyclass(name = "PartitionedIndex", module = "rinnd_ooc")]
pub(super) struct PyPartitioned(Option<PartitionedIndex>);

impl PyPartitioned {
    fn index(&self) -> PyResult<&PartitionedIndex> {
        self.0
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("index is closed"))
    }
}

#[pymethods]
impl PyPartitioned {
    /// Private CCNews fixtures only. Standard indexes always use open().
    #[cfg(feature = "bench-cold")]
    #[staticmethod]
    #[pyo3(signature=(path, *, compact=false, code_layout="local", mmap_rows=false))]
    fn _open_experiment(
        py: Python<'_>,
        path: PathBuf,
        compact: bool,
        code_layout: &str,
        mmap_rows: bool,
    ) -> PyResult<Self> {
        Ok(Self(Some(
            py.detach(|| PartitionedIndex::open_experiment(&path, compact, code_layout, mmap_rows))
                .map_err(error)?,
        )))
    }

    /// Open the router and lazily cache at most cache_shards prepared shards.
    /// prewarm=True reads graph and code files before returning. Use
    /// service_cache_bytes for budgeted, residency-aware combined prewarming.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(path, *, cache_shards=1, read_depth=4, memory_budget_bytes=67108864,
        verify=false, direct_io=false, mmap_rows=false, prewarm=None, service_cache_bytes=None))]
    fn open(
        py: Python<'_>,
        path: PathBuf,
        cache_shards: usize,
        read_depth: usize,
        memory_budget_bytes: usize,
        verify: bool,
        direct_io: bool,
        mmap_rows: bool,
        prewarm: Option<&Bound<'_, PyAny>>,
        service_cache_bytes: Option<u64>,
    ) -> PyResult<Self> {
        let options = OpenOptions {
            read_depth,
            memory_budget_bytes,
            verify,
            direct_io,
            mmap_rows,
            prewarm: open_prewarm(prewarm, service_cache_bytes)?,
        };
        Ok(Self(Some(
            py.detach(|| PartitionedIndex::open(path, options, cache_shards))
                .map_err(error)?,
        )))
    }

    #[getter]
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        describe_partitions(py, self.index()?.info())
    }

    #[getter]
    fn prewarm_report<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let index = self.index()?;
        describe_prewarm(py, py.detach(|| index.prewarm_report()).map_err(error)?)
    }

    #[getter]
    fn cached_shards(&self) -> PyResult<usize> {
        Ok(self.index()?.cached_shards())
    }

    /// Return B1 cluster IDs in increasing offset-adjusted distance order.
    #[pyo3(signature=(queries, *, probes=2))]
    fn route<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f32>,
        probes: usize,
    ) -> PyResult<Bound<'py, PyArray2<u32>>> {
        let index = self.index()?;
        let n = queries.shape()[0];
        let dim = index.info().dim();
        if queries.shape()[1] != dim || probes == 0 || probes > index.info().n_clusters() {
            return Err(PyValueError::new_err("invalid query dimension or probes"));
        }
        let mut ids = Vec::new();
        for block in queries
            .as_array()
            .axis_chunks_iter(numpy::ndarray::Axis(0), 256)
        {
            let input: Vec<_> = block.iter().copied().collect();
            py.detach(|| -> io::Result<()> {
                for q in input.chunks_exact(dim) {
                    ids.extend(index.route(q, probes)?);
                }
                Ok(())
            })
            .map_err(error)?;
        }
        PyArray1::from_vec(py, ids).reshape([n, probes])
    }

    /// Return distinct original IDs with exact distances. Widths apply per shard.
    /// With return_stats=True, also return counts of shortlisted and reranked rows.
    #[pyo3(signature=(queries, k=10, *, probes=2, candidate_width=None, rerank_width=None, epsilon=0.1, return_stats=false))]
    #[allow(clippy::too_many_arguments)]
    fn query<'py>(
        &self,
        py: Python<'py>,
        queries: PyReadonlyArray2<'py, f32>,
        k: usize,
        probes: usize,
        candidate_width: Option<usize>,
        rerank_width: Option<usize>,
        epsilon: f32,
        return_stats: bool,
    ) -> PyResult<Bound<'py, pyo3::types::PyTuple>> {
        let index = self.index()?;
        let n = queries.shape()[0];
        if queries.shape()[1] != index.info().dim() {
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
        if n == 0 {
            index.query_batch(&[], probes, options).map_err(error)?;
        }
        let mut ids = Vec::new();
        let mut distances = Vec::new();
        let mut stats = PartitionedStats::default();
        for block in queries
            .as_array()
            .axis_chunks_iter(numpy::ndarray::Axis(0), 256)
        {
            let input: Vec<_> = block.iter().copied().collect();
            py.detach(|| -> io::Result<()> {
                for row in index.query_batch_with_stats(&input, probes, options, &mut stats)? {
                    for (id, d) in row {
                        ids.push(id);
                        distances.push(d);
                    }
                }
                Ok(())
            })
            .map_err(error)?;
        }
        let ids = PyArray1::from_vec(py, ids).reshape([n, k])?;
        let distances = PyArray1::from_vec(py, distances).reshape([n, k])?;
        if return_stats {
            let counts = PyDict::new(py);
            counts.set_item("shortlisted", stats.shortlisted)?;
            counts.set_item("reranked", stats.reranked)?;
            (ids, distances, counts).into_pyobject(py)
        } else {
            (ids, distances).into_pyobject(py)
        }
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
