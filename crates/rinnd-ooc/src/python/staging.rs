use super::*;
use std::collections::BTreeMap;

/// Immutable local FP32 snapshot, accepted directly by all build stages.
#[pyclass(name = "StagedRows", module = "rinnd_ooc", frozen)]
pub(super) struct PyStagedRows(pub(super) crate::StagedRows);

#[pymethods]
impl PyStagedRows {
    /// Reopen and verify a committed snapshot without loading its original backend.
    #[staticmethod]
    fn open(py: Python<'_>, output: PathBuf) -> PyResult<Self> {
        Ok(Self(
            py.detach(|| crate::StagedRows::open(output))
                .map_err(error)?,
        ))
    }

    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.0.rows(), self.0.dim())
    }

    fn __len__(&self) -> usize {
        self.0.rows()
    }

    /// Local, headerless little-endian FP32 file. Never modify it in place.
    #[getter]
    fn path(&self) -> PathBuf {
        self.0.path()
    }

    #[getter]
    fn data_sha256(&self) -> &str {
        self.0.data_sha256()
    }

    #[getter]
    fn origin(&self) -> BTreeMap<String, String> {
        self.0.origin().clone()
    }
}

#[pyfunction]
#[pyo3(signature=(output, blocks, dim, rows, origin))]
pub(super) fn _stage_rows(
    py: Python<'_>,
    output: PathBuf,
    blocks: &Bound<'_, PyAny>,
    dim: usize,
    rows: Option<usize>,
    origin: BTreeMap<String, String>,
) -> PyResult<PyStagedRows> {
    let mut writer = py
        .detach(|| crate::RowStager::new(output, dim, rows, origin))
        .map_err(error)?;
    for block in blocks.try_iter()? {
        let block = block?;
        let array = block.extract::<PyReadonlyArray2<'_, f32>>()?;
        if !array.is_c_contiguous() || array.shape()[1] != dim {
            return Err(PyValueError::new_err(
                "expected a C-order FP32 block of the declared width",
            ));
        }
        // Keep the GIL while borrowing storage owned by the producer.
        writer.append(array.as_slice()?).map_err(error)?;
        py.check_signals()?;
    }
    Ok(PyStagedRows(py.detach(|| writer.finish()).map_err(error)?))
}
