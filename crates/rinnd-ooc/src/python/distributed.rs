//! Coarse-grained scheduler hooks. Only the coordinator publishes B2 results.
use super::*;
use crate::partition::shards::build::{worker_graph, GraphJobs};
use crate::StagedRows;

#[pyclass(name = "_GraphJobs", module = "rinnd_ooc")]
pub(super) struct PyGraphJobs {
    jobs: Option<GraphJobs>,
    source: StagedRows,
}

impl PyGraphJobs {
    fn jobs(&self) -> PyResult<&GraphJobs> {
        self.jobs
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("graph writer closed"))
    }
}

#[pymethods]
impl PyGraphJobs {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        partition: PathBuf,
        output: PathBuf,
        source: &staging::PyStagedRows,
        n_neighbors: usize,
        build_width: usize,
        brute_force_threshold: usize,
        threads: usize,
    ) -> PyResult<Self> {
        let source = source.0.clone();
        let opts = ShardBuildOptions {
            n_neighbors,
            build_width: Some(build_width),
            brute_force_threshold,
            threads,
            max_shard_rows: None,
        };
        let (jobs, _) = py
            .detach(|| GraphJobs::open(&partition, &output, Some(source.source()), opts))
            .map_err(error)?;
        Ok(Self {
            jobs: Some(jobs),
            source,
        })
    }

    fn pending(&self, py: Python<'_>) -> PyResult<Vec<usize>> {
        let jobs = self.jobs()?;
        py.detach(|| jobs.pending()).map_err(error)
    }

    fn load<'py>(
        &self,
        py: Python<'py>,
        j: usize,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, u64, bool)> {
        let jobs = self.jobs()?;
        let (data, seed, exact) = py.detach(|| jobs.load(j, &self.source)).map_err(error)?;
        let d = self.source.dim();
        let n = data.len() / d;
        Ok((PyArray1::from_vec(py, data).reshape([n, d])?, seed, exact))
    }

    fn commit(
        &mut self,
        py: Python<'_>,
        j: usize,
        ids: PyReadonlyArray2<'_, i64>,
        distances: PyReadonlyArray2<'_, f32>,
    ) -> PyResult<()> {
        let jobs = self
            .jobs
            .as_mut()
            .ok_or_else(|| PyRuntimeError::new_err("graph writer closed"))?;
        if !ids.is_c_contiguous()
            || !distances.is_c_contiguous()
            || ids.shape() != distances.shape()
        {
            return Err(PyValueError::new_err("invalid graph job result"));
        }
        let (idx, dist) = (ids.as_slice()?, distances.as_slice()?);
        let cols = ids.shape()[1];
        py.detach(|| jobs.commit(j, cols, idx, dist)).map_err(error)
    }

    fn close(&mut self) {
        self.jobs = None;
    }
}

#[pyfunction]
pub(super) fn _worker_graph<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<'py, f32>,
    k: usize,
    width: usize,
    seed: u64,
    exact: bool,
    threads: usize,
) -> PyResult<Batch<'py>> {
    if !data.is_c_contiguous() {
        return Err(PyValueError::new_err("expected C-order graph job input"));
    }
    let (n, d) = (data.shape()[0], data.shape()[1]);
    // The scheduler owns an immutable block for the lifetime of the task.
    let values = data.as_slice()?;
    let (ids, distances) = py
        .detach(|| worker_graph(values, d, k, width, seed, exact, threads))
        .map_err(error)?;
    Ok((
        PyArray1::from_vec(py, ids).reshape([n, k])?,
        PyArray1::from_vec(py, distances).reshape([n, k])?,
    ))
}
