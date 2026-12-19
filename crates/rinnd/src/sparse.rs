//! Sparse (scipy) input: conversion to canonical CSR, the sparse distance
//! table, and the `AnyIndex` of indexes built from sparse data.

use super::{
    corrupt, put, AnyIndex, Correction, DistanceKind, GraphOnlyIndex, StateReader, StoredIndex,
};
use numpy::{PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use rayon::ThreadPool;
use rinnd_core::distance::{correct_alternative_cosine, correct_alternative_inner_product, Metric};
use rinnd_core::graph::SearchGraph;
use rinnd_core::index::{BuildStats, VertexOrder};
use rinnd_core::search::SearchWorkspace;
use rinnd_core::sparse::distance::*;
use rinnd_core::sparse::{CsrMatrix, SparseNNDescentBuilder, SparseNNDescentIndex};
use rinnd_core::tree::FlatTree;
use serde::Serialize;
use std::sync::{Mutex, PoisonError, RwLock};

/// Whether `object` is a scipy sparse matrix or array (duck typed, so scipy
/// is never imported).
pub(crate) fn is_sparse(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(object.hasattr("tocsr")? && object.hasattr("nnz")? && object.hasattr("shape")?)
}

/// A 1-D numpy array as a contiguous array of `T`, converting with
/// `astype(dtype)` when it holds another type.
fn array_as<'py, T: numpy::Element>(
    array: &Bound<'py, PyAny>,
    dtype: &str,
) -> PyResult<PyReadonlyArray1<'py, T>> {
    let converted = match array.extract::<PyReadonlyArray1<'py, T>>() {
        Ok(typed) if typed.is_contiguous() => return Ok(typed),
        Ok(_) => array.call_method0("copy")?,
        Err(_) => array.call_method1("astype", (dtype,))?,
    };
    Ok(converted.extract::<PyReadonlyArray1<'py, T>>()?)
}

/// An index array: int32 kept as is, anything else as int64.
enum IndexArray<'py> {
    I32(PyReadonlyArray1<'py, i32>),
    I64(PyReadonlyArray1<'py, i64>),
}

impl<'py> IndexArray<'py> {
    fn of(array: &Bound<'py, PyAny>) -> PyResult<Self> {
        match array.extract::<PyReadonlyArray1<'py, i32>>() {
            Ok(typed) if typed.is_contiguous() => Ok(Self::I32(typed)),
            _ => Ok(Self::I64(array_as::<i64>(array, "int64")?)),
        }
    }
}

/// The canonical CSR form of a scipy sparse matrix or array: float32 values,
/// sorted column indices, duplicates summed and zeros dropped. The caller's
/// object is only read (`tocsr()` and `astype` copy where they convert).
pub(crate) fn to_csr(object: &Bound<'_, PyAny>, pool: Option<&ThreadPool>) -> PyResult<CsrMatrix> {
    let shape: Vec<usize> = object.getattr("shape")?.extract()?;
    if shape.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "sparse input must be 2-dimensional, got shape {shape:?}"
        )));
    }
    let csr = object.call_method0("tocsr")?;
    let (n_rows, n_cols) = (shape[0], shape[1]);
    let values = array_as::<f32>(&csr.getattr("data")?, "float32")?;
    let indptr = IndexArray::of(&csr.getattr("indptr")?)?;
    let indices = IndexArray::of(&csr.getattr("indices")?)?;
    let values = values.as_slice()?;
    let canonical = |indptr: &IndexArray<'_>, indices: &IndexArray<'_>| -> PyResult<_> {
        use IndexArray::*;
        let result = match (indptr, indices) {
            (I32(p), I32(i)) => from_parts(n_rows, n_cols, p.as_slice()?, i.as_slice()?, values, pool),
            (I32(p), I64(i)) => from_parts(n_rows, n_cols, p.as_slice()?, i.as_slice()?, values, pool),
            (I64(p), I32(i)) => from_parts(n_rows, n_cols, p.as_slice()?, i.as_slice()?, values, pool),
            (I64(p), I64(i)) => from_parts(n_rows, n_cols, p.as_slice()?, i.as_slice()?, values, pool),
        };
        result.map_err(|error| PyValueError::new_err(format!("invalid sparse input: {error}")))
    };
    canonical(&indptr, &indices)
}

fn from_parts<P: rinnd_core::sparse::CsrIndex, I: rinnd_core::sparse::CsrIndex>(
    n_rows: usize,
    n_cols: usize,
    indptr: &[P],
    indices: &[I],
    values: &[f32],
    pool: Option<&ThreadPool>,
) -> Result<CsrMatrix, rinnd_core::sparse::CsrError> {
    super::install_in_pool(pool, || CsrMatrix::from_parts(n_rows, n_cols, indptr, indices, values))
}

/// Call `$func::<D>(args..., correction)` with the sparse distance type `D`
/// of a [`DistanceKind`], or evaluate `$unsupported` for kinds without one.
/// The kinds are those of the dense table (`dispatch_distance`), so a sparse
/// index reports the distances a dense one would.
macro_rules! dispatch_sparse_distance {
    ($distance:expr, $func:ident($($arg:expr),* $(,)?), $unsupported:expr) => {{
        let sqrt: Correction = Some(super::sqrt_correction);
        let cosine: Correction = Some(correct_alternative_cosine);
        let inner_product: Correction = Some(correct_alternative_inner_product);
        match $distance {
            DistanceKind::Euclidean => $func::<SparseSquaredEuclidean>($($arg,)* sqrt),
            DistanceKind::SquaredEuclidean => $func::<SparseSquaredEuclidean>($($arg,)* None),
            DistanceKind::Manhattan => $func::<SparseManhattan>($($arg,)* None),
            DistanceKind::Chebyshev => $func::<SparseChebyshev>($($arg,)* None),
            DistanceKind::Canberra => $func::<SparseCanberra>($($arg,)* None),
            DistanceKind::BrayCurtis => $func::<SparseBrayCurtis>($($arg,)* None),
            DistanceKind::AlternativeCosine => $func::<SparseAlternativeCosine>($($arg,)* cosine),
            DistanceKind::AlternativeInnerProduct => {
                $func::<SparseAlternativeInnerProduct>($($arg,)* inner_product)
            }
            DistanceKind::Correlation => $func::<SparseCorrelation>($($arg,)* None),
            DistanceKind::Hamming => $func::<SparseHamming>($($arg,)* None),
            DistanceKind::Jaccard => $func::<SparseJaccard>($($arg,)* None),
            DistanceKind::Dice => $func::<SparseDice>($($arg,)* None),
            DistanceKind::Matching => $func::<SparseMatching>($($arg,)* None),
            DistanceKind::Kulsinski => $func::<SparseKulsinski>($($arg,)* None),
            DistanceKind::RogersTanimoto => $func::<SparseRogersTanimoto>($($arg,)* None),
            DistanceKind::RussellRao => $func::<SparseRussellRao>($($arg,)* None),
            DistanceKind::SokalMichener => $func::<SparseSokalMichener>($($arg,)* None),
            DistanceKind::SokalSneath => $func::<SparseSokalSneath>($($arg,)* None),
            DistanceKind::Yule => $func::<SparseYule>($($arg,)* None),
            DistanceKind::Hellinger => $func::<SparseHellinger>($($arg,)* None),
            DistanceKind::JensenShannon => $func::<SparseJensenShannon>($($arg,)* None),
            DistanceKind::SymmetricKL => $func::<SparseSymmetricKL>($($arg,)* None),
            DistanceKind::DirectNormalizedCosine
            | DistanceKind::AlternativeDot
            | DistanceKind::TrueAngular
            | DistanceKind::TSSS => $unsupported,
        }
    }};
}

/// The sparse distance kind of `metric`, or `None` if sparse input does not
/// support it.
pub(crate) fn sparse_distance_kind(metric: Metric) -> Option<DistanceKind> {
    fn supported<D>(_correction: Correction) -> bool {
        true
    }
    let kind = DistanceKind::for_metric(metric, false, false);
    dispatch_sparse_distance!(kind, supported(), false).then_some(kind)
}

/// The metric names sparse input accepts, for error messages.
pub(crate) fn supported_metric_names() -> Vec<&'static str> {
    Metric::NAMED_DISTANCES
        .iter()
        .filter(|(_, metric)| sparse_distance_kind(*metric).is_some())
        .map(|(name, _)| *name)
        .collect()
}

/// Build options for a sparse index (the `RINND` constructor's, resolved).
pub(crate) struct SparseBuild {
    pub metric: Metric,
    pub n_neighbors: usize,
    pub n_trees: Option<usize>,
    pub search_tree_leaf_budget: usize,
    pub leaf_size: Option<usize>,
    pub max_candidates: Option<usize>,
    pub n_iters: Option<usize>,
    pub delta: f32,
    pub candidate_cap_multiplier: f32,
    pub random_seed: u64,
    pub diversify_prob: f32,
    pub diversify_relax: f32,
    pub pruning_degree_multiplier: f32,
    pub verbose: bool,
    pub vertex_order: VertexOrder,
    pub search_tree_leaf_size: Option<usize>,
    pub graph_only: bool,
}

impl SparseBuild {
    fn builder(&self, data: CsrMatrix) -> SparseNNDescentBuilder {
        let n_trees = self.n_trees.unwrap_or_else(|| super::default_n_trees(data.n_rows()));
        let mut builder = SparseNNDescentBuilder::new(data)
            .metric(self.metric)
            .n_neighbors(self.n_neighbors)
            .n_trees(n_trees)
            .search_tree_leaf_budget(self.search_tree_leaf_budget)
            .delta(self.delta)
            .candidate_cap_multiplier(self.candidate_cap_multiplier)
            .random_seed(self.random_seed)
            .diversify_prob(self.diversify_prob)
            .diversify_relax(self.diversify_relax)
            .pruning_degree_multiplier(self.pruning_degree_multiplier)
            .vertex_order(self.vertex_order)
            .verbose(self.verbose);
        if let Some(size) = self.leaf_size {
            builder = builder.leaf_size(size);
        }
        if let Some(n) = self.max_candidates {
            builder = builder.max_candidates(n);
        }
        if let Some(n) = self.n_iters {
            builder = builder.n_iters(n);
        }
        if let Some(size) = self.search_tree_leaf_size {
            builder = builder.search_tree_leaf_size(size);
        }
        builder
    }

    /// Build the index of `data` (a supported `kind`).
    pub fn build(&self, data: CsrMatrix, kind: DistanceKind) -> Box<dyn AnyIndex> {
        fn index<D: SparseDistance + Serialize>(
            options: &SparseBuild,
            data: CsrMatrix,
            kind: DistanceKind,
            correction: Correction,
        ) -> Box<dyn AnyIndex> {
            let distance = D::new(data.n_cols);
            let builder = options.builder(data);
            if options.graph_only {
                Box::new(GraphOnlyIndex::new(builder.build_graph(distance, correction)))
            } else {
                Box::new(SparseIndex::new(builder.build_unprepared(distance, correction), kind))
            }
        }
        dispatch_sparse_distance!(kind, index(self, data, kind), unreachable!("unsupported sparse distance"))
    }
}

/// A search index over sparse rows. Dense queries are converted to CSR.
pub(crate) struct SparseIndex<D: SparseDistance> {
    index: RwLock<SparseNNDescentIndex<D>>,
    workspace: Mutex<SearchWorkspace>,
    distance: DistanceKind,
}

impl<D: SparseDistance + Serialize> SparseIndex<D> {
    fn new(index: SparseNNDescentIndex<D>, distance: DistanceKind) -> Self {
        let workspace = SearchWorkspace::new(index.n_points, index.n_neighbors.max(1));
        Self { index: RwLock::new(index), workspace: Mutex::new(workspace), distance }
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, SparseNNDescentIndex<D>> {
        self.index.read().expect("index lock poisoned")
    }

    fn query_one_dense(&self, query: &[f32], k: usize, epsilon: f32) -> (Vec<i32>, Vec<f32>) {
        self.prepare();
        let index = self.read();
        let row = CsrMatrix::from_dense(query, 1, index.n_cols());
        let mut workspace = self.workspace.lock().unwrap_or_else(PoisonError::into_inner);
        index.query_one_with_workspace(row.row(0), 0, k, epsilon, &mut workspace)
    }
}

impl<D: SparseDistance + Serialize> AnyIndex for SparseIndex<D> {
    fn shape(&self) -> (usize, Option<usize>) {
        let index = self.index.read().unwrap_or_else(|poisoned| poisoned.into_inner());
        (index.n_points, Some(index.data.n_cols))
    }

    fn prepare(&self) {
        if !self.is_prepared() {
            self.index.write().expect("index lock poisoned").prepare();
        }
    }

    fn is_prepared(&self) -> bool {
        self.read().is_prepared()
    }

    fn search_enabled(&self) -> bool {
        true
    }

    fn is_sparse(&self) -> bool {
        true
    }

    fn query(&self, queries: &[f32], n_queries: usize, k: usize, epsilon: f32) -> (Vec<i32>, Vec<f32>) {
        self.prepare();
        let index = self.read();
        index.query(&CsrMatrix::from_dense(queries, n_queries, index.n_cols()), k, epsilon)
    }

    fn query_sparse(&self, queries: &CsrMatrix, k: usize, epsilon: f32) -> PyResult<(Vec<i32>, Vec<f32>)> {
        self.prepare();
        Ok(self.read().query(queries, k, epsilon))
    }

    fn query_one(&self, query: &[f32], k: usize, epsilon: f32) -> (Vec<i32>, Vec<f32>) {
        self.query_one_dense(query, k, epsilon)
    }

    fn query_one_indices(&self, query: &[f32], k: usize, epsilon: f32) -> Vec<i32> {
        self.query_one_dense(query, k, epsilon).0
    }

    fn neighbor_graph(&self) -> (Vec<i32>, Vec<f32>) {
        let index = self.read();
        (index.neighbor_indices.clone(), index.neighbor_distances.clone())
    }

    fn build_stats(&self) -> BuildStats {
        self.read().build_stats.clone()
    }

    fn search_graph_original_order(&self) -> SearchGraph {
        self.prepare();
        self.read().search_graph_original_order()
    }

    fn search_graph_min_distance(&self) -> f32 {
        self.prepare();
        self.read().min_distance
    }

    fn export_search_tree(&self) -> Option<FlatTree> {
        // The search tree has sparse hyperplanes, which a FlatTree cannot hold.
        None
    }

    fn storage_info(&self) -> (&'static str, usize, usize, usize, f64) {
        let index = self.read();
        let data = &index.data;
        let bytes = data.indptr.len() * std::mem::size_of::<u64>()
            + data.indices.len() * std::mem::size_of::<u32>()
            + data.values.len() * std::mem::size_of::<f32>();
        ("sparse_fp32", bytes, 0, 0, 0.0)
    }

    fn save_state(&self, out: &mut Vec<u8>) -> PyResult<()> {
        put(out, &StoredIndex::Sparse(self.distance))?;
        put(out, &*self.read())
    }
}

fn load<D: SparseDistance + Serialize + serde::de::DeserializeOwned>(
    reader: &mut StateReader<'_>,
    kind: DistanceKind,
    correction: Correction,
) -> PyResult<Box<dyn AnyIndex>> {
    let mut index: SparseNNDescentIndex<D> = reader.get()?;
    let n_points = index.n_points;
    let Some(graph_len) = n_points.checked_mul(index.n_neighbors) else {
        return Err(corrupt("sparse index shape is out of range"));
    };
    let consistent = n_points <= i32::MAX as usize
        && index.data.validate().is_ok()
        && index.data.n_rows() == n_points
        && index.aux.len() == n_points
        && index.vertex_order.len() == n_points
        && index.vertex_order.iter().all(|&i| i < n_points)
        && index.neighbor_indices.len() == graph_len
        && index.neighbor_distances.len() == graph_len
        && index.neighbor_indices.iter().all(|&i| i < n_points as i32)
        && (!index.is_prepared() || index.search_graph.n_vertices == n_points)
        && index.search_tree.as_ref().is_none_or(|tree| {
            tree.indices.iter().all(|&i| i >= 0 && (i as usize) < n_points)
                && tree.hyperplanes.validate().is_ok()
                && tree.hyperplanes.n_rows() == tree.children.len()
                && tree.offsets.len() == tree.children.len()
                && rinnd_core::tree::validate_tree_topology(&tree.children, tree.indices.len()).is_ok()
        });
    if !consistent {
        return Err(corrupt("sparse index arrays do not match its shape"));
    }
    index.distance_correction = correction;
    Ok(Box::new(SparseIndex::new(index, kind)))
}

/// Read a sparse index written by `SparseIndex::save_state`.
pub(crate) fn load_index(reader: &mut StateReader<'_>, kind: DistanceKind) -> PyResult<Box<dyn AnyIndex>> {
    dispatch_sparse_distance!(kind, load(reader, kind), Err(corrupt("unsupported sparse distance")))
}

/// The error for sparse queries to an index built from dense data.
pub(crate) fn dense_index_error() -> PyErr {
    PyTypeError::new_err(
        "sparse queries need an index built from sparse data; convert them with .toarray() \
         to query this index",
    )
}
