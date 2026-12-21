//! Worker routing, range merging and coordinator publication for D2.
use super::*;
use crate::partition::{
    shards::merge::{merge_range, MergeWriter, Receipt},
    shuffle::{route, RoutingPlan},
};
use numpy::PyReadonlyArray1;

type Pair<'py, T, U> = (Bound<'py, PyArray1<T>>, Bound<'py, PyArray1<U>>);
type Routed<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<u32>>);

#[pyclass(name = "_RoutingPlan", module = "rinnd_ooc")]
pub(super) struct PyRoutingPlan(RoutingPlan);

#[pymethods]
impl PyRoutingPlan {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(source, metric, n_clusters, cap_rows, cap_headroom, spill, sample_size, epochs, seed, memory_budget_bytes, threads))]
    fn new(
        py: Python<'_>,
        source: &staging::PyStagedRows,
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
    ) -> PyResult<Self> {
        let opts = PartitionOptions {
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
        };
        let source = source.0.clone();
        py.detach(|| RoutingPlan::fit(source, opts))
            .map(Self)
            .map_err(error)
    }

    fn model<'py>(&self, py: Python<'py>) -> Pair<'py, f32, f32> {
        let (centers, offsets) = self.0.model();
        (
            PyArray1::from_slice(py, centers),
            PyArray1::from_slice(py, offsets),
        )
    }

    fn publish(&self, py: Python<'_>, dir: PathBuf, labels: PathBuf) -> PyResult<Vec<usize>> {
        py.detach(|| self.0.publish(&dir, &labels)).map_err(error)
    }
}

#[pyfunction]
pub(super) fn _worker_route<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f32>,
    centers: PyReadonlyArray1<'py, f32>,
    offsets: PyReadonlyArray1<'py, f32>,
    spill: usize,
    metric: &str,
    threads: usize,
) -> PyResult<Routed<'py>> {
    if !values.is_c_contiguous() {
        return Err(PyValueError::new_err("expected C-order worker input"));
    }
    let (n, d) = (values.shape()[0], values.shape()[1]);
    let data = values.as_slice()?.to_vec();
    let centers = centers.as_slice()?.to_vec();
    let offsets = offsets.as_slice()?.to_vec();
    let metric = parse_metric(metric)?;
    let (x, labels) = py
        .detach(|| route(data, d, centers, offsets, spill, metric, threads))
        .map_err(error)?;
    Ok((
        PyArray1::from_vec(py, x).reshape([n, d])?,
        PyArray1::from_vec(py, labels).reshape([n, spill])?,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(super) fn _worker_merge<'py>(
    py: Python<'py>,
    rows: usize,
    start: usize,
    count: usize,
    threads: usize,
    source: PyReadonlyArray1<'py, i64>,
    ids: PyReadonlyArray2<'py, i64>,
    ds: PyReadonlyArray2<'py, f32>,
) -> PyResult<Batch<'py>> {
    if !ids.is_c_contiguous() || !ds.is_c_contiguous() || ids.shape() != ds.shape() {
        return Err(PyValueError::new_err("invalid candidate arrays"));
    }
    let src = source.as_slice()?;
    let k = ids.shape()[1];
    let candidates = (ids.as_slice()?.to_vec(), ds.as_slice()?.to_vec());
    let (idx, dist) = py
        .detach(|| merge_range(rows, start, count, k, threads, src, candidates))
        .map_err(error)?;
    Ok((
        PyArray1::from_vec(py, idx).reshape([count, k])?,
        PyArray1::from_vec(py, dist).reshape([count, k])?,
    ))
}

#[pyclass(name = "_MergeWriter", module = "rinnd_ooc")]
pub(super) struct PyMergeWriter(Option<MergeWriter>);

#[pymethods]
impl PyMergeWriter {
    #[staticmethod]
    fn completed(py: Python<'_>, dir: PathBuf) -> PyResult<Option<Vec<Receipt>>> {
        py.detach(|| MergeWriter::completed(&dir)).map_err(error)
    }

    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        partition: PathBuf,
        output: PathBuf,
        digest: String,
        k: usize,
        width: usize,
        threshold: usize,
        threads: usize,
        receipts: Vec<Receipt>,
    ) -> PyResult<Self> {
        let opts = ShardBuildOptions {
            n_neighbors: k,
            build_width: Some(width),
            brute_force_threshold: threshold,
            threads,
            max_shard_rows: None,
        };
        let writer = py
            .detach(|| MergeWriter::open(&partition, &output, &opts, &digest, &receipts))
            .map_err(error)?;
        Ok(Self(Some(writer)))
    }

    fn written(&self) -> PyResult<usize> {
        self.0
            .as_ref()
            .map(MergeWriter::written)
            .ok_or_else(|| PyRuntimeError::new_err("merge writer closed"))
    }

    fn append(
        &mut self,
        py: Python<'_>,
        start: usize,
        ids: PyReadonlyArray2<'_, i64>,
        ds: PyReadonlyArray2<'_, f32>,
        parts: Vec<Receipt>,
    ) -> PyResult<()> {
        let w = self
            .0
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("merge writer closed"))?;
        if !ids.is_c_contiguous() || !ds.is_c_contiguous() || ids.shape() != ds.shape() {
            return Err(PyValueError::new_err("invalid merge arrays"));
        }
        let (cols, ids, ds) = (ids.shape()[1], ids.as_slice()?, ds.as_slice()?);
        py.detach(|| w.append(start, cols, ids, ds, &parts))
            .map_err(error)
    }

    fn close(&mut self) {
        self.0 = None;
    }
}
