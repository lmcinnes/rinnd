//! Python bindings for RINND using PyO3.
//!
//! This crate provides Python-compatible classes that mirror the PyNNDescent API.

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::impl_::extract_argument::argument_extraction_error;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyType};
use serde::{Deserialize, Serialize};
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::num::NonZeroUsize;
use std::sync::{Mutex, PoisonError, RwLock};
use std::time::Instant;

use rinnd_core::distance::affine::{
    AffineCodes, AffineKind, AffineQuery, HadamardRotation, HalfQuery, HalfRows, PcaProjection, ProjectionDims,
    DEFAULT_SQ4_CLIP_QUANTILE,
};
use rinnd_core::distance::quantized::{
    quantized_i8_alternative_dot, quantized_i8_dot, quantized_u8_sq_euclidean,
};
use rinnd_core::distance::*;
#[cfg(feature = "bench-internals")]
use rinnd_core::distance::affine::mips_fit::Pair as MipsPair;
use rinnd_core::distance::affine::mips_fit::Fit as MipsFit;
use rinnd_core::graph::{NeighborGraph, SearchGraph};
use rinnd_core::index::{BuildStats, GraphBuildResult, NNDescentBuilder, NNDescentIndex, VertexOrder};
use rinnd_core::ProgressiveBuild;
use rinnd_core::query_sample::{QuerySample, QuerySampleOptions};
use rinnd_core::search::SearchWorkspace;
use rinnd_core::tree::{FlatTree, QuantizedFlatTree};
use rinnd_core::sparse::CsrMatrix;

mod sparse;

/// The most threads `n_jobs` may ask for (it also bounds unpickled values).
const MAX_N_JOBS: isize = 4096;

fn thread_pool_for_n_jobs(n_jobs: Option<isize>) -> PyResult<Option<ThreadPool>> {
    let Some(n_jobs) = n_jobs else {
        return Ok(None);
    };
    let num_threads = match n_jobs {
        -1 => std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1),
        1..=MAX_N_JOBS => n_jobs as usize,
        n if n > MAX_N_JOBS => {
            return Err(PyValueError::new_err(format!(
                "n_jobs must be at most {MAX_N_JOBS}"
            )))
        }
        _ => {
            return Err(PyValueError::new_err(
                "n_jobs must be -1 or a positive integer",
            ))
        }
    };
    ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
        .map(Some)
        .map_err(|error| PyRuntimeError::new_err(format!("failed to create thread pool: {error}")))
}

fn install_in_pool<R: Send>(
    thread_pool: Option<&ThreadPool>,
    operation: impl FnOnce() -> R + Send,
) -> R {
    match thread_pool {
        Some(thread_pool) => thread_pool.install(operation),
        None => operation(),
    }
}

/// Approximate nearest neighbor index built with nearest neighbor descent.
///
/// Constructing a ``RINND`` builds an approximate k-nearest neighbor graph of
/// ``data`` (available as :attr:`neighbor_graph`). Unless ``graph_only=True``
/// the index can also be searched for the nearest neighbors of new points with
/// :meth:`query`; the extra search structures are built by :meth:`prepare`,
/// or automatically by the first query.
///
/// Parameters
/// ----------
/// data : numpy.ndarray of float32 or scipy sparse matrix, shape (n_samples, n_features)
///     The data to index: a float32 numpy array, or any scipy sparse matrix
///     or array (see the notes on sparse input below). It is copied, so the
///     array can be modified or freed afterwards.
/// metric : str, default='euclidean'
///     The distance to use. Any key of :data:`rinnd.named_distances` is
///     accepted, such as 'euclidean', 'manhattan', 'cosine', 'dot',
///     'correlation', 'hamming', 'jaccard' or 'hellinger'. 'mips' gives
///     maximum inner product search: it finds the points with the largest
///     inner product with each query, and returns negative inner products as
///     distances. 'mips' indexes do not support ``graph_only`` or
///     ``quantization_dims``, and have no ``neighbor_graph``.
/// n_neighbors : int, default=30
///     The number of neighbors of each point in the k-nearest neighbor
///     graph. Larger values give a more accurate graph and search index, at
///     the cost of longer build times and slower queries.
/// n_trees : int, optional
///     The number of random projection trees used to initialize the graph.
///     By default ``max(3, min(12, round(2 * log10(n_samples))))``.
/// leaf_size : int, optional
///     The largest random projection tree leaf. By default
///     ``max(60, min(256, 5 * n_neighbors))``.
/// max_candidates : int, optional
///     The number of candidate neighbors of each point considered in an
///     iteration of nearest neighbor descent, used as given. By default
///     ``min(60, n_neighbors)``, as in PyNNDescent.
/// n_iters : int, optional
///     The maximum number of nearest neighbor descent iterations. By default
///     ``max(5, round(log2(n_samples)))``, as in PyNNDescent.
/// delta : float, default=0.001
///     Nearest neighbor descent stops early once an iteration changes fewer
///     than ``delta * n_neighbors * n_samples`` graph entries.
/// random_state : int, optional
///     Seed for the random number generator, for reproducible results.
/// diversify_prob : float, default=1.0
///     Accepted for compatibility with PyNNDescent. Below 1.0 each edge that
///     diversification would prune is kept with probability
///     ``1 - diversify_prob``; this is not seeded by ``random_state``. Use
///     ``diversify_alpha`` to keep more edges instead.
/// pruning_degree_multiplier : float, default=1.5
///     The search graph keeps at most ``pruning_degree_multiplier *
///     n_neighbors`` edges per point. Larger values give more accurate but
///     slower searches.
/// diversify_alpha : float, default=1.0
///     How strongly the search graph is diversified. An edge to a neighbor is
///     dropped when a closer, already retained neighbor is nearer to it by a
///     factor of ``diversify_alpha``. Values above 1.0 keep more long edges,
///     giving a denser graph that can help harder (for example
///     out-of-distribution) queries. Must be at least 1.0.
/// verbose : bool, default=False
///     Whether to print progress information during the build.
/// normalize : bool, default=False
///     With ``metric='cosine'``, normalize the data (and queries) to unit
///     length, so that cosine distances can be computed with dot products.
///     This is faster, and is required for quantization and progressive
///     builds with cosine distance. Distances are unchanged, except between
///     two all-zero vectors: 0 without normalizing (as in PyNNDescent), but 1
///     with it. A zero vector is at distance 1 from any other vector either
///     way.
/// input_normalized : bool, default=False
///     With ``metric='cosine'`` and ``normalize=True``, declare that ``data``
///     already has unit length rows, so it is not normalized again. Queries
///     are still normalized.
/// graph_only : bool, default=False
///     Build only the k-nearest neighbor graph. The data and search structures
///     are not kept, which saves memory, but the index cannot be queried.
/// n_jobs : int, optional
///     The number of threads to use for this index's build, preparation and
///     queries; -1 uses all available cores. By default RINND uses the global
///     thread pool, whose size can be set with the ``RAYON_NUM_THREADS``
///     environment variable.
/// quantization : {None, 'sq8', 'sq4', 'sq4_rotated'}, optional
///     Search with compact 8-bit ('sq8') or 4-bit ('sq4') codes of the data
///     instead of the full float32 vectors, then rerank the best candidates
///     with exact distances. Quantized searches are usually much faster.
///     Supported with euclidean metrics, 'mips', and 'cosine' with
///     ``normalize=True``. See :meth:`query_quantized` for the search widths.
///     'sq4_rotated' applies a seeded orthogonal transform to SQ4 search
///     codes and queries only. It supports cosine and Euclidean metrics
///     without PCA. Exact reranking still uses the original coordinates.
/// quantization_dims : int or float, optional
///     With ``quantization``, code a PCA projection of the data rather than
///     every feature: an integer gives the number of components, a float in
///     (0, 1) the fraction of variance to keep. Reranking still uses every
///     feature.
/// rerank_precision : {'float32', 'float16'}, default='float32'
///     With ``quantization``, the precision of the copy of the data used to
///     rerank candidates. 'float16' halves the memory reranking reads.
/// quantization_clip : float, optional
///     With ``quantization``, each feature's codes span its
///     ``quantization_clip`` to ``1 - quantization_clip`` quantiles. Must be
///     in [0, 0.5). By default 0.003 for 'sq4' and 'sq4_rotated', and 0
///     (the full range) for 'sq8'.
/// query_sample : numpy.ndarray of float32, shape (n_sample_queries, n_features), optional
///     A sample of the queries the index will be searched with. When queries
///     are distributed differently from the data, the search index adapts to
///     the sample. Requires ``query_neighbors``.
/// query_neighbors : numpy.ndarray of int32, shape (n_sample_queries, n_query_neighbors), optional
///     For each query in ``query_sample``, the indices (into ``data``) of its
///     nearest neighbors, nearest first.
/// progressive_build : {'auto', 'sq8', 'sq4', True, False}, optional
///     Whether the early phases of the build use compact codes of the data
///     (8-bit, or packed 4-bit for 'sq4') before every neighbor is re-scored
///     with exact distances. This speeds up builds with little effect on
///     accuracy. ``None`` or 'auto' uses 8-bit codes for euclidean metrics
///     and 'cosine' with ``normalize=True`` at any dimension, and for 'mips'
///     from 512 features (counting its extra coordinate) up. ``True`` or
///     'sq8' forces 8-bit codes on those metrics; 'sq4' is experimental.
///     ``False`` uses float32 distances throughout. No build is progressive
///     above 65,793 features. This is independent of ``quantization``.
/// vertex_order : {'tree', 'rcm'}, default='tree'
///     How the search index numbers (and lays out) the points: in the leaf
///     order of the search tree, or by reverse Cuthill-McKee on the search
///     graph, which places graph neighbors close together in memory.
/// search_tree_leaf_size : int, optional
///     The number of points in each leaf of the search tree, from which a
///     search starts (default 48). :meth:`prepare` builds the tree from the
///     k-nearest neighbor graph.
/// search_tree_leaf_budget : int, default=1
///     The number of search tree leaves visited to start a search.
/// mips_entry_points : int, default=0
///     For quantized ``metric='mips'`` searches, also start each search from
///     the best of this many points on the periphery of the data, in
///     addition to the search tree leaf. 0 starts from the tree alone.
/// query_aware_sq4 : bool, default=False
///     With ``metric='mips'`` and ``quantization='sq4'``, fit the rounding of
///     the 4-bit codes to ``query_sample``. Supply ``query_neighbors`` as
///     well to also adapt the search graph and tree to the sample.
///
/// Other Parameters
/// ----------------
/// single_pass_candidates : bool, default=False
///     Sample each new edge for one iteration only, favoring reverse
///     candidates. Below 512 features both progressive modes then switch to
///     float32 after at most two iterations. Experimental; may change recall.
/// adaptive_handoff : bool, optional
///     In a progressive build of data with fewer than 512 features, sample
///     each new edge once for two rounds, then adapt the switch to float32
///     and the exact refinement. The default for ``graph_only`` 8-bit
///     builds below 512 features with at least three iterations; ``False``
///     disables it.
/// initial_single_pass_rounds : int, optional
///     Give each new edge one sampling round for this many initial
///     iterations, then resume retries. By default 2 for ``graph_only``
///     'sq4' progressive builds below 512 features with at least three
///     iterations, and 0 otherwise; 0 disables it. Not with
///     ``single_pass_candidates``.
/// degree_weighting : bool, default=False
///     Favor candidates with fewer sampled incoming edges throughout the
///     build, and filter overlapping old candidates in rounds two and three.
///     This can improve graph recall at the cost of more sampling work.
/// candidate_cap_multiplier : float, default=1.5
///     Limit the expected number of new candidate lists containing a point
///     to this multiple of ``max_candidates``. 0 disables the cap.
///
/// Attributes
/// ----------
/// dim : int
///     The number of features of the indexed data.
///
/// Notes
/// -----
/// Every parameter except ``data``, ``query_sample`` and ``query_neighbors``
/// is also a read-only attribute holding the value given, as in PyNNDescent:
/// ``n_trees`` and ``n_iters`` hold the values the build used when they were
/// left as None, and ``pruning_degree_multiplier`` is also available as
/// ``prune_degree_multiplier``. Pickles keep them.
///
/// **Sparse input.** ``data`` may be any scipy sparse matrix or array (CSR,
/// CSC, COO, ...; scipy itself is not required for dense input). It is
/// converted to CSR with float32 values, sorted column indices, duplicate
/// entries summed and zeros dropped; the caller's object is not modified.
/// Distances are those of the dense index on the densified data, with the
/// same conventions: binary metrics count any nonzero value as set, 'cosine'
/// is 0 between two all-zero rows and 1 between an all-zero row and any
/// other, and negatively correlated rows have cosine distance 1 (scipy
/// reports up to 2). 'russellrao' is ``(n_features - n_shared) / n_features``
/// for all rows, as for dense data; PyNNDescent's sparse version instead
/// returns 0 for two rows with the same nonzero columns.
///
/// Sparse input supports the metrics 'euclidean'/'l2', 'sqeuclidean',
/// 'manhattan', 'chebyshev', 'canberra', 'braycurtis', 'cosine',
/// 'correlation', 'inner_product', 'hellinger', 'jensen-shannon',
/// 'symmetric-kl', 'hamming', 'jaccard', 'matching', 'dice', 'kulsinski',
/// 'rogerstanimoto', 'russellrao', 'sokalmichener', 'sokalsneath' and
/// 'yule' (other metrics raise ``ValueError``), and the options
/// ``n_neighbors``, ``n_trees``, ``leaf_size``, ``max_candidates``,
/// ``n_iters``, ``delta``, ``random_state``, ``verbose``, ``n_jobs``,
/// ``graph_only``, ``diversify_prob``, ``diversify_alpha``,
/// ``pruning_degree_multiplier``, ``vertex_order``, ``search_tree_leaf_size``
/// and ``search_tree_leaf_budget``. Quantization, normalization, query
/// samples, progressive builds and breadth-first tree builds raise
/// ``ValueError``. As in PyNNDescent, searches start from a hub search tree
/// and expand while candidates are within ``(1 + epsilon)`` times the
/// current k-th distance. ``export_search_tree`` raises ``ValueError``. A
/// sparse index takes sparse or dense queries (dense ones are converted); a
/// dense index raises ``TypeError`` for sparse queries.
///
/// Examples
/// --------
/// >>> import numpy as np
/// >>> from rinnd import RINND
/// >>> data = np.random.randn(1000, 128).astype(np.float32)
/// >>> index = RINND(data, n_neighbors=15)
/// >>> indices, distances = index.query(data[:10], k=5)
#[pyclass(name = "RINND", module = "rinnd")]
pub struct PyNNDescent {
    n_points: usize,
    dim: usize,
    /// Whether queries should be L2-normalized before search.
    normalize: bool,
    /// Whether this is a `metric="mips"` index (see `MipsIndex`).
    mips: bool,
    /// Index parameters
    n_neighbors: usize,
    /// The internal index (type-erased)
    index_data: Box<dyn AnyIndex>,
    /// Reusable scratch space for single-query normalization.
    query_scratch: Mutex<Vec<f32>>,
    /// Optional per-index pool for explicit Python thread limits.
    thread_pool: Option<ThreadPool>,
    /// The `n_jobs` the pool was made for, kept for pickling.
    n_jobs: Option<isize>,
    /// The other constructor arguments, exposed as attributes.
    args: ConstructorArgs,
}

/// The constructor arguments an index keeps as read-only attributes and in
/// its pickles, as pynndescent's `NNDescent` keeps its own: each as given,
/// except `n_trees` and `n_iters`, which [`Self::resolve`] sets to the values
/// the build uses before the index is made.
/// `n_neighbors` and `n_jobs` are fields of the index itself; the arrays
/// (`data`, `query_sample`, `query_neighbors`) are not kept.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct ConstructorArgs {
    metric: String,
    n_trees: Option<usize>,
    search_tree_leaf_budget: usize,
    leaf_size: Option<usize>,
    max_candidates: Option<usize>,
    n_iters: Option<usize>,
    delta: f64,
    random_state: Option<u64>,
    diversify_prob: f64,
    /// pynndescent's attribute name for `pruning_degree_multiplier`.
    prune_degree_multiplier: f64,
    verbose: bool,
    normalize: bool,
    cosine_distance_mode: String,
    quantized_candidate_width: usize,
    quantized_rerank_width: usize,
    tree_quantization: String,
    retain_fp32_data: Option<bool>,
    input_normalized: bool,
    graph_only: bool,
    tree_build_strategy: String,
    tree_batch_width: usize,
    quantization: Option<String>,
    quantization_dims: Option<QuantizationDims>,
    rerank_precision: String,
    quantization_clip: Option<f64>,
    /// In the order given.
    query_sample_options: Option<Vec<(String, usize)>>,
    diversify_alpha: f64,
    vertex_order: String,
    progressive_build: Option<ProgressiveBuildArg>,
    search_tree_leaf_size: Option<usize>,
    single_pass_candidates: bool,
    candidate_cap_multiplier: f64,
    initial_single_pass_rounds: Option<usize>,
    adaptive_handoff: Option<bool>,
    mips_entry_points: usize,
    degree_weighting: bool,
    query_aware_sq4: bool,
}

impl ConstructorArgs {
    /// Fill in the `n_trees` and `n_iters` a build of `n_points` points uses
    /// when they were not given.
    fn resolve(&mut self, n_points: usize) {
        self.n_trees.get_or_insert_with(|| default_n_trees(n_points));
        self.n_iters.get_or_insert_with(|| NNDescentBuilder::default_n_iters(n_points));
    }
}

/// `quantization_dims` as the constructor reads it: a whole number of
/// dimensions, or a fraction of variance in (0, 1).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum QuantizationDims {
    Count(usize),
    Fraction(f64),
}

impl QuantizationDims {
    fn new(value: f64) -> Self {
        if value >= 1.0 && value.fract() == 0.0 && value <= usize::MAX as f64 {
            Self::Count(value as usize)
        } else {
            Self::Fraction(value)
        }
    }
}

/// `progressive_build` as given: a flag or a name.
#[derive(Clone, Debug, Serialize, Deserialize)]
enum ProgressiveBuildArg {
    Flag(bool),
    Name(String),
}

impl ProgressiveBuildArg {
    /// `None` for a value the constructor rejects, which is never kept.
    fn new(value: &Bound<'_, PyAny>) -> Option<Self> {
        if let Ok(flag) = value.extract::<bool>() {
            Some(Self::Flag(flag))
        } else {
            value.extract::<String>().ok().map(Self::Name)
        }
    }
}

/// The number of random projection trees a build of `n_points` points uses
/// when none is given: `max(3, min(12, round(2 * log10(n))))`, as in pynndescent.
fn default_n_trees(n_points: usize) -> usize {
    ((2.0 * (n_points as f64).log10()).round() as usize).clamp(3, 12)
}

/// Trait for type-erased index operations.
trait AnyIndex: Send + Sync {
    /// The number of indexed points, and the number of features a query has
    /// (`None` when the index cannot be queried).
    fn shape(&self) -> (usize, Option<usize>);
    /// Whether this is a maximum inner product search index.
    fn is_mips(&self) -> bool {
        false
    }
    /// The dispatch choice stored on the fitted SQ search codes.
    fn sq_kernel(&self) -> Option<rinnd_core::distance::int_dot::Kernel> {
        None
    }
    /// Whether query scoring requires a saved SQ4 transform.
    fn has_rotation(&self) -> bool {
        false
    }
    fn prepare(&self);
    fn is_prepared(&self) -> bool;
    fn search_enabled(&self) -> bool;
    fn query(
        &self,
        queries: &[f32],
        n_queries: usize,
        k: usize,
        epsilon: f32,
    ) -> (Vec<i32>, Vec<f32>);
    /// The candidate and rerank widths `query()` uses for `k` neighbors, for
    /// quantized searches given no widths. `(0, 0)` selects the legacy widths.
    fn default_quantized_widths(&self, _k: usize) -> (usize, usize) {
        (0, 0)
    }
    fn query_quantized_widths(
        &self,
        _queries: &[f32],
        _n_queries: usize,
        _k: usize,
        _epsilon: f32,
        _candidate_width: usize,
        _rerank_width: usize,
        _expansion_budget: Option<NonZeroUsize>,
    ) -> PyResult<(Vec<i32>, Vec<f32>)> {
        Err(PyValueError::new_err(
            "query-time quantized widths require an index built with quantization='sq8', 'sq4' or 'sq4_rotated'",
        ))
    }
    /// Whether this index was built from sparse data and takes sparse queries.
    fn is_sparse(&self) -> bool {
        false
    }
    /// Query rows of sparse data; only indexes built from sparse data can.
    fn query_sparse(
        &self,
        _queries: &CsrMatrix,
        _k: usize,
        _epsilon: f32,
    ) -> PyResult<(Vec<i32>, Vec<f32>)> {
        Err(sparse::dense_index_error())
    }
    fn query_one(&self, query: &[f32], k: usize, epsilon: f32) -> (Vec<i32>, Vec<f32>);
    fn query_one_indices(&self, query: &[f32], k: usize, epsilon: f32) -> Vec<i32>;
    fn query_one_quantized_widths(
        &self,
        _query: &[f32],
        _k: usize,
        _epsilon: f32,
        _candidate_width: usize,
        _rerank_width: usize,
        _expansion_budget: Option<NonZeroUsize>,
    ) -> PyResult<(Vec<i32>, Vec<f32>)> {
        Err(PyValueError::new_err(
            "query-time quantized widths require an index built with quantization='sq8', 'sq4' or 'sq4_rotated'",
        ))
    }
    fn query_one_quantized_indices(
        &self, query: &[f32], k: usize, epsilon: f32, candidate_width: usize, rerank_width: usize,
        expansion_budget: Option<NonZeroUsize>,
    ) -> PyResult<Vec<i32>> {
        self.query_one_quantized_widths(query, k, epsilon, candidate_width, rerank_width, expansion_budget)
            .map(|result| result.0)
    }
    fn query_one_unordered_fp16(
        &self, _query: &[f32], _k: usize, _epsilon: f32, _candidate_width: usize,
        _keep_approximate: usize, _expansion_budget: Option<NonZeroUsize>,
    ) -> PyResult<Vec<i32>> {
        Err(PyValueError::new_err(
            "unordered FP16 reranking requires a dense index built with \
             quantization='sq8', 'sq4' or 'sq4_rotated' and rerank_precision='float16'; \
             it does not support metric='mips'",
        ))
    }
    fn neighbor_graph(&self) -> (Vec<i32>, Vec<f32>);
    fn build_stats(&self) -> BuildStats;
    fn search_graph_original_order(&self) -> SearchGraph;
    fn search_graph_min_distance(&self) -> f32;
    fn export_search_tree(&self) -> Option<FlatTree>;
    fn storage_info(&self) -> (&'static str, usize, usize, usize, f64);
    #[cfg(feature = "bench-internals")]
    fn replay_mips_search(&mut self, _bits: u32, _entries: usize) -> PyResult<(f64, f64)> {
        Err(PyValueError::new_err("requires a quantized MIPS index"))
    }
    #[cfg(feature = "bench-internals")]
    fn refit_mips_sq4(&mut self, _fit: &MipsFit, _stable: bool) -> PyResult<(f64, MipsPair)> {
        Err(PyValueError::new_err("requires a quantized MIPS index"))
    }
    #[cfg(feature = "bench-internals")]
    fn mips_bound(&self, _config: Option<(&str, f32)>) -> PyResult<(usize, usize, bool)> {
        Err(PyValueError::new_err("requires a quantized MIPS index"))
    }
    #[cfg(feature = "bench-internals")]
    fn mips_visits(&self, _limit: usize, _batch: usize) -> PyResult<()> {
        Err(PyValueError::new_err("requires a quantized MIPS index"))
    }
    fn quantized_tree_storage_info(&self) -> (usize, usize, usize, usize, usize, usize) {
        (0, 0, 0, 0, 0, 0)
    }
    fn retained_fp32_tree_topology_bytes(&self) -> usize {
        0
    }
    fn released_fp32_data_bytes(&self) -> usize {
        0
    }
    /// Append this index's pickle state (see `load_index`).
    fn save_state(&self, out: &mut Vec<u8>) -> PyResult<()>;
}

/// A distance correction: maps the distance an index searches by to the
/// distance it reports.
type Correction = Option<fn(f32) -> f32>;

fn sqrt_correction(distance: f32) -> f32 {
    distance.sqrt()
}

/// The concrete distance (and correction) an index searches by. Pickles store
/// it by variant position: append new variants, never reorder them.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
enum DistanceKind {
    /// Squared euclidean distance, reported after a square root.
    Euclidean,
    SquaredEuclidean,
    Manhattan,
    Chebyshev,
    Canberra,
    BrayCurtis,
    DirectNormalizedCosine,
    AlternativeDot,
    AlternativeCosine,
    AlternativeInnerProduct,
    Correlation,
    TrueAngular,
    TSSS,
    Hamming,
    Jaccard,
    Dice,
    Matching,
    Kulsinski,
    RogersTanimoto,
    RussellRao,
    SokalMichener,
    SokalSneath,
    Yule,
    Hellinger,
    JensenShannon,
    SymmetricKL,
}

impl DistanceKind {
    /// The distance a full-precision index of `metric` searches by.
    fn for_metric(metric: Metric, normalize_cosine: bool, direct_cosine: bool) -> Self {
        match metric {
            Metric::Euclidean | Metric::L2 => Self::Euclidean,
            Metric::SquaredEuclidean => Self::SquaredEuclidean,
            Metric::Manhattan => Self::Manhattan,
            Metric::Chebyshev => Self::Chebyshev,
            Metric::Canberra => Self::Canberra,
            Metric::BrayCurtis => Self::BrayCurtis,
            Metric::Cosine if normalize_cosine && direct_cosine => Self::DirectNormalizedCosine,
            Metric::Cosine if normalize_cosine => Self::AlternativeDot,
            Metric::Cosine => Self::AlternativeCosine,
            Metric::Dot => Self::AlternativeDot,
            Metric::InnerProduct => Self::AlternativeInnerProduct,
            Metric::Correlation => Self::Correlation,
            Metric::TrueAngular => Self::TrueAngular,
            Metric::TSSS => Self::TSSS,
            Metric::Hamming => Self::Hamming,
            Metric::Jaccard => Self::Jaccard,
            Metric::Dice => Self::Dice,
            Metric::Matching => Self::Matching,
            Metric::Kulsinski => Self::Kulsinski,
            Metric::RogersTanimoto => Self::RogersTanimoto,
            Metric::RussellRao => Self::RussellRao,
            Metric::SokalMichener => Self::SokalMichener,
            Metric::SokalSneath => Self::SokalSneath,
            Metric::Yule => Self::Yule,
            Metric::Hellinger => Self::Hellinger,
            Metric::JensenShannon => Self::JensenShannon,
            Metric::SymmetricKL => Self::SymmetricKL,
        }
    }
}

/// Call the generic function `$func::<D>(args..., correction)` with the
/// concrete distance type `D` and correction of a [`DistanceKind`]. This is
/// the one table from kinds to types, shared by building and unpickling.
macro_rules! dispatch_distance {
    ($distance:expr, $func:ident($($arg:expr),* $(,)?)) => {{
        let sqrt: Correction = Some(sqrt_correction);
        let cosine: Correction = Some(correct_alternative_cosine);
        let inner_product: Correction = Some(correct_alternative_inner_product);
        match $distance {
            DistanceKind::Euclidean => $func::<SquaredEuclidean>($($arg,)* sqrt),
            DistanceKind::SquaredEuclidean => $func::<SquaredEuclidean>($($arg,)* None),
            DistanceKind::Manhattan => $func::<Manhattan>($($arg,)* None),
            DistanceKind::Chebyshev => $func::<Chebyshev>($($arg,)* None),
            DistanceKind::Canberra => $func::<Canberra>($($arg,)* None),
            DistanceKind::BrayCurtis => $func::<BrayCurtis>($($arg,)* None),
            DistanceKind::DirectNormalizedCosine => $func::<DirectNormalizedCosine>($($arg,)* None),
            DistanceKind::AlternativeDot => $func::<AlternativeDot>($($arg,)* cosine),
            DistanceKind::AlternativeCosine => $func::<AlternativeCosine>($($arg,)* cosine),
            DistanceKind::AlternativeInnerProduct => {
                $func::<AlternativeInnerProduct>($($arg,)* inner_product)
            }
            DistanceKind::Correlation => $func::<Correlation>($($arg,)* None),
            DistanceKind::TrueAngular => $func::<TrueAngular>($($arg,)* None),
            DistanceKind::TSSS => $func::<TSSS>($($arg,)* None),
            DistanceKind::Hamming => $func::<Hamming>($($arg,)* None),
            DistanceKind::Jaccard => $func::<Jaccard>($($arg,)* None),
            DistanceKind::Dice => $func::<Dice>($($arg,)* None),
            DistanceKind::Matching => $func::<Matching>($($arg,)* None),
            DistanceKind::Kulsinski => $func::<Kulsinski>($($arg,)* None),
            DistanceKind::RogersTanimoto => $func::<RogersTanimoto>($($arg,)* None),
            DistanceKind::RussellRao => $func::<RussellRao>($($arg,)* None),
            DistanceKind::SokalMichener => $func::<SokalMichener>($($arg,)* None),
            DistanceKind::SokalSneath => $func::<SokalSneath>($($arg,)* None),
            DistanceKind::Yule => $func::<Yule>($($arg,)* None),
            DistanceKind::Hellinger => $func::<Hellinger>($($arg,)* None),
            DistanceKind::JensenShannon => $func::<JensenShannon>($($arg,)* None),
            DistanceKind::SymmetricKL => $func::<SymmetricKL>($($arg,)* None),
        }
    }};
}

struct AnyIndexWithWorkspace<D: Distance<f32> + Send + Sync> {
    index: RwLock<NNDescentIndex<D>>,
    workspace: Mutex<SearchWorkspace>,
    distance: DistanceKind,
}

struct GraphOnlyIndex {
    graph: NeighborGraph,
    stats: BuildStats,
}

impl GraphOnlyIndex {
    fn new(result: GraphBuildResult) -> Self {
        Self {
            graph: result.graph,
            stats: result.stats,
        }
    }
}

struct QuantizedI8Index {
    index: NNDescentIndex<DirectNormalizedCosine>,
    quantized_data: Vec<i8>,
    inv_norms: Vec<f32>,
    workspace: Mutex<SearchWorkspace>,
    query_scratch: Mutex<Vec<i8>>,
    candidate_width: usize,
    rerank_width: usize,
    encoding: QuantizedI8Encoding,
    global_multiplier: f32,
    global_dequant_scale: f32,
    quantized_trees: Vec<QuantizedFlatTree>,
    released_fp32_tree_bytes: usize,
    released_fp32_data_bytes: usize,
    exact_rerank_available: bool,
    encode_seconds: f64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
enum QuantizedI8Encoding {
    PerVectorCosine,
    GlobalSymmetric,
    PerVectorSymmetric,
}

impl QuantizedI8Index {
    fn new(
        mut index: NNDescentIndex<DirectNormalizedCosine>,
        candidate_width: usize,
        rerank_width: usize,
        encoding: QuantizedI8Encoding,
        quantize_trees: bool,
        retain_fp32_data: bool,
    ) -> Self {
        let encode_start = Instant::now();
        let dim = index.dim;
        let mut quantized_data = Vec::with_capacity(index.data.len());
        let mut inv_norms = Vec::with_capacity(index.n_points);
        let global_max_abs = index
            .data
            .iter()
            .fold(0.0f32, |value, &x| value.max(x.abs()));
        let global_multiplier = if global_max_abs > 0.0 {
            127.0 / global_max_abs
        } else {
            0.0
        };
        let global_dequant_scale = if global_multiplier > 0.0 {
            global_multiplier.recip()
        } else {
            0.0
        };

        for row in index.data.chunks_exact(dim) {
            let multiplier = match encoding {
                QuantizedI8Encoding::PerVectorCosine | QuantizedI8Encoding::PerVectorSymmetric => {
                    let max_abs = row.iter().fold(0.0f32, |value, &x| value.max(x.abs()));
                    if max_abs > 0.0 {
                        127.0 / max_abs
                    } else {
                        0.0
                    }
                }
                QuantizedI8Encoding::GlobalSymmetric => global_multiplier,
            };
            let start = quantized_data.len();
            quantized_data.extend(
                row.iter()
                    .map(|&x| (x * multiplier).round().clamp(-127.0, 127.0) as i8),
            );
            match encoding {
                QuantizedI8Encoding::PerVectorCosine => {
                    let norm_sq: i32 = quantized_data[start..]
                        .iter()
                        .map(|&x| i32::from(x) * i32::from(x))
                        .sum();
                    inv_norms.push(if norm_sq > 0 {
                        (norm_sq as f32).sqrt().recip()
                    } else {
                        0.0
                    });
                }
                QuantizedI8Encoding::PerVectorSymmetric => {
                    inv_norms.push(if multiplier > 0.0 {
                        multiplier.recip()
                    } else {
                        0.0
                    });
                }
                QuantizedI8Encoding::GlobalSymmetric => inv_norms.push(global_dequant_scale),
            }
        }

        let n_points = index.n_points;
        let initial_k = index.n_neighbors.max(1);
        let released_fp32_tree_bytes = if quantize_trees {
            index
                .search_tree
                .iter()
                .map(|tree| {
                    tree.hyperplanes.len() * std::mem::size_of::<f32>()
                        + tree.offsets.len() * std::mem::size_of::<f32>()
                        + tree.children.len() * std::mem::size_of::<[i32; 2]>()
                        + tree.indices.len() * std::mem::size_of::<i32>()
                })
                .sum()
        } else {
            0
        };
        let quantized_trees = if quantize_trees {
            index
                .search_tree
                .take()
                .into_iter()
                .map(QuantizedFlatTree::from_owned_flat_tree)
                .collect()
        } else {
            Vec::new()
        };
        let release_fp32_data = !retain_fp32_data;
        let released_fp32_data_bytes = if release_fp32_data {
            index.data.len() * std::mem::size_of::<f32>()
        } else {
            0
        };
        if release_fp32_data {
            drop(std::mem::take(&mut index.data));
        }
        Self {
            index,
            quantized_data,
            inv_norms,
            workspace: Mutex::new(SearchWorkspace::new(n_points, initial_k)),
            query_scratch: Mutex::new(vec![0; dim]),
            candidate_width,
            rerank_width,
            encoding,
            global_multiplier,
            global_dequant_scale,
            quantized_trees,
            released_fp32_tree_bytes,
            released_fp32_data_bytes,
            exact_rerank_available: retain_fp32_data,
            encode_seconds: encode_start.elapsed().as_secs_f64(),
        }
    }

    #[inline]
    fn exact_rerank_requested(_k: usize, _candidate_width: usize, rerank_width: usize) -> bool {
        // Matches the core's width resolution: any positive rerank width reranks.
        rerank_width > 0
    }

    fn ensure_rerank_available(
        &self,
        k: usize,
        candidate_width: usize,
        rerank_width: usize,
    ) -> PyResult<()> {
        if !self.exact_rerank_available
            && Self::exact_rerank_requested(k, candidate_width, rerank_width)
        {
            return Err(PyValueError::new_err(
                "exact reranking is unavailable because FP32 vector data was released",
            ));
        }
        Ok(())
    }

    fn tree_query_scale(&self, query: &[f32]) -> f32 {
        match self.encoding {
            QuantizedI8Encoding::PerVectorCosine | QuantizedI8Encoding::PerVectorSymmetric => {
                let max_abs = query.iter().fold(0.0f32, |value, &x| value.max(x.abs()));
                if max_abs > 0.0 {
                    max_abs / 127.0
                } else {
                    0.0
                }
            }
            QuantizedI8Encoding::GlobalSymmetric => self.global_dequant_scale,
        }
    }

    fn routed_trees(&self) -> Option<&[QuantizedFlatTree]> {
        if self.quantized_trees.is_empty() {
            None
        } else {
            Some(&self.quantized_trees)
        }
    }

    fn quantize_query(&self, query: &[f32], quantized_query: &mut Vec<i8>) -> f32 {
        let multiplier = match self.encoding {
            QuantizedI8Encoding::PerVectorCosine | QuantizedI8Encoding::PerVectorSymmetric => {
                let max_abs = query.iter().fold(0.0f32, |value, &x| value.max(x.abs()));
                if max_abs > 0.0 {
                    127.0 / max_abs
                } else {
                    0.0
                }
            }
            QuantizedI8Encoding::GlobalSymmetric => self.global_multiplier,
        };
        quantized_query.resize(query.len(), 0);
        for (output, &value) in quantized_query.iter_mut().zip(query) {
            *output = (value * multiplier).round().clamp(-127.0, 127.0) as i8;
        }
        let norm_sq: i32 = quantized_query
            .iter()
            .map(|&x| i32::from(x) * i32::from(x))
            .sum();
        let query_inv_norm = match self.encoding {
            QuantizedI8Encoding::PerVectorCosine if norm_sq > 0 => (norm_sq as f32).sqrt().recip(),
            QuantizedI8Encoding::PerVectorCosine => 0.0,
            QuantizedI8Encoding::GlobalSymmetric => self.global_dequant_scale,
            QuantizedI8Encoding::PerVectorSymmetric => {
                if multiplier > 0.0 {
                    multiplier.recip()
                } else {
                    0.0
                }
            }
        };
        query_inv_norm
    }

    fn query_one_quantized(&self, query: &[f32], k: usize, epsilon: f32) -> (Vec<i32>, Vec<f32>) {
        self.query_one_quantized_widths(query, k, epsilon, self.candidate_width, self.rerank_width)
    }

    fn query_one_quantized_widths(
        &self,
        query: &[f32],
        k: usize,
        epsilon: f32,
        candidate_width: usize,
        rerank_width: usize,
    ) -> (Vec<i32>, Vec<f32>) {
        // Always acquire these mutexes in scratch-then-workspace order. The
        // scratch guard stays alive because the traversal borrows its buffer.
        let mut quantized_query = self
            .query_scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let query_inv_norm = self.quantize_query(query, &mut quantized_query);
        let mut workspace = self
            .workspace
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        self.index.query_one_quantized_i8_with_workspace(
            query,
            &quantized_query,
            query_inv_norm,
            &self.quantized_data,
            &self.inv_norms,
            self.routed_trees(),
            self.tree_query_scale(query),
            k,
            candidate_width,
            rerank_width,
            epsilon,
            &mut workspace,
        )
    }
}

impl AnyIndex for QuantizedI8Index {
    fn shape(&self) -> (usize, Option<usize>) {
        (self.index.n_points, Some(self.index.dim))
    }

    fn default_quantized_widths(&self, _k: usize) -> (usize, usize) {
        (self.candidate_width, self.rerank_width)
    }

    fn prepare(&self) {}

    fn is_prepared(&self) -> bool {
        true
    }

    fn search_enabled(&self) -> bool {
        true
    }

    fn query(
        &self,
        queries: &[f32],
        n_queries: usize,
        k: usize,
        epsilon: f32,
    ) -> (Vec<i32>, Vec<f32>) {
        let mut all_indices = Vec::with_capacity(n_queries * k);
        let mut all_distances = Vec::with_capacity(n_queries * k);
        for query in queries.chunks_exact(self.index.dim).take(n_queries) {
            let (indices, distances) = self.query_one_quantized(query, k, epsilon);
            all_indices.extend(indices);
            all_distances.extend(distances);
        }
        (all_indices, all_distances)
    }

    fn query_quantized_widths(
        &self,
        queries: &[f32],
        n_queries: usize,
        k: usize,
        epsilon: f32,
        candidate_width: usize,
        rerank_width: usize,
        _expansion_budget: Option<NonZeroUsize>,
    ) -> PyResult<(Vec<i32>, Vec<f32>)> {
        self.ensure_rerank_available(k, candidate_width, rerank_width)?;
        let mut all_indices = Vec::with_capacity(n_queries * k);
        let mut all_distances = Vec::with_capacity(n_queries * k);
        for query in queries.chunks_exact(self.index.dim).take(n_queries) {
            let (indices, distances) =
                self.query_one_quantized_widths(query, k, epsilon, candidate_width, rerank_width);
            all_indices.extend(indices);
            all_distances.extend(distances);
        }
        Ok((all_indices, all_distances))
    }

    fn query_one(&self, query: &[f32], k: usize, epsilon: f32) -> (Vec<i32>, Vec<f32>) {
        self.query_one_quantized(query, k, epsilon)
    }

    fn query_one_indices(&self, query: &[f32], k: usize, epsilon: f32) -> Vec<i32> {
        self.query_one_quantized(query, k, epsilon).0
    }

    fn query_one_quantized_widths(
        &self,
        query: &[f32],
        k: usize,
        epsilon: f32,
        candidate_width: usize,
        rerank_width: usize,
        _expansion_budget: Option<NonZeroUsize>,
    ) -> PyResult<(Vec<i32>, Vec<f32>)> {
        self.ensure_rerank_available(k, candidate_width, rerank_width)?;
        Ok(self.query_one_quantized_widths(query, k, epsilon, candidate_width, rerank_width))
    }

    fn neighbor_graph(&self) -> (Vec<i32>, Vec<f32>) {
        (
            self.index.neighbor_indices.clone(),
            self.index.neighbor_distances.clone(),
        )
    }
    fn build_stats(&self) -> BuildStats {
        self.index.build_stats.clone()
    }
    fn search_graph_original_order(&self) -> SearchGraph {
        self.index.search_graph_original_order()
    }
    fn search_graph_min_distance(&self) -> f32 {
        self.index.min_distance
    }
    fn export_search_tree(&self) -> Option<FlatTree> {
        self.index.export_search_tree()
    }
    fn storage_info(&self) -> (&'static str, usize, usize, usize, f64) {
        let encoding = match self.encoding {
            QuantizedI8Encoding::PerVectorCosine => "int8_per_vector_cosine",
            QuantizedI8Encoding::GlobalSymmetric => "sq8u_global_symmetric",
            QuantizedI8Encoding::PerVectorSymmetric => "sq8p_per_vector_symmetric",
        };
        let code_bytes = self.quantized_data.len();
        let metadata_bytes = match self.encoding {
            QuantizedI8Encoding::PerVectorCosine | QuantizedI8Encoding::PerVectorSymmetric => {
                self.inv_norms.len() * std::mem::size_of::<f32>()
            }
            QuantizedI8Encoding::GlobalSymmetric => {
                self.inv_norms.len() * std::mem::size_of::<f32>()
            }
        };
        (
            encoding,
            code_bytes,
            metadata_bytes,
            self.index.retained_fp32_bytes(),
            self.encode_seconds,
        )
    }

    fn quantized_tree_storage_info(&self) -> (usize, usize, usize, usize, usize, usize) {
        let code_bytes = self
            .quantized_trees
            .iter()
            .map(QuantizedFlatTree::code_bytes)
            .sum();
        let scale_bytes = self
            .quantized_trees
            .iter()
            .map(QuantizedFlatTree::scale_bytes)
            .sum();
        let offset_bytes = self
            .quantized_trees
            .iter()
            .map(QuantizedFlatTree::offset_bytes)
            .sum();
        let topology_bytes = self
            .quantized_trees
            .iter()
            .map(|tree| {
                tree.children.len() * std::mem::size_of::<[i32; 2]>()
                    + tree.indices.len() * std::mem::size_of::<i32>()
            })
            .sum();
        (
            code_bytes,
            scale_bytes,
            offset_bytes,
            topology_bytes,
            0,
            self.released_fp32_tree_bytes,
        )
    }

    fn retained_fp32_tree_topology_bytes(&self) -> usize {
        self.index
            .search_tree
            .iter()
            .map(|tree| {
                tree.children.len() * std::mem::size_of::<[i32; 2]>()
                    + tree.indices.len() * std::mem::size_of::<i32>()
            })
            .sum()
    }

    fn released_fp32_data_bytes(&self) -> usize {
        self.released_fp32_data_bytes
    }

    fn save_state(&self, out: &mut Vec<u8>) -> PyResult<()> {
        put(out, &StoredIndex::QuantizedI8)?;
        put(out, &self.index)?;
        put(
            out,
            &QuantizedI8Saved {
                quantized_data: &self.quantized_data,
                inv_norms: &self.inv_norms,
                candidate_width: &self.candidate_width,
                rerank_width: &self.rerank_width,
                encoding: &self.encoding,
                global_multiplier: &self.global_multiplier,
                global_dequant_scale: &self.global_dequant_scale,
                quantized_trees: &self.quantized_trees,
                released_fp32_tree_bytes: &self.released_fp32_tree_bytes,
                released_fp32_data_bytes: &self.released_fp32_data_bytes,
                exact_rerank_available: &self.exact_rerank_available,
                encode_seconds: &self.encode_seconds,
            },
        )
    }
}

/// Sample queries and their nearest data points (`query_sample=...`), owned.
struct OwnedQuerySample {
    query_aware_sq4: bool,
    sq4_rank: Option<usize>,
    queries: Vec<f32>,
    neighbors: Vec<i32>,
    n_queries: usize,
    width: usize,
    options: QuerySampleOptions,
}

impl OwnedQuerySample {
    fn sample(&self) -> QuerySample<'_> {
        QuerySample {
            queries: &self.queries,
            neighbors: &self.neighbors,
            n_queries: self.n_queries,
            width: self.width,
        }
    }
}

/// Prepare `index` for search, adapted to `sample` when given.
fn prepare_index<D: Distance<f32>>(index: &mut NNDescentIndex<D>, sample: Option<&OwnedQuerySample>) {
    match sample {
        Some(sample) if sample.width > 0 => index.prepare_with_query_sample(&sample.sample(), &sample.options),
        _ => index.prepare(),
    }
}

/// Encoding options for affine scalar quantization.
#[derive(Clone, Copy, Debug)]
struct SqOptions {
    bits: u32,
    clip_quantile: Option<f32>,
    rerank_half: bool,
    rotated: bool,
    dims: Option<ProjectionDims>,
    mips_entry_points: usize,
}

/// Search over per-feature affine 8-bit or 4-bit codes with an int8-weighted
/// query, reranking the best candidates with the exact distance (from a
/// float16 copy with `rerank_precision="float16"`).
/// Per-search state of a quantized index: the search workspace and the
/// prepared (projected, float16) forms of the query.
struct SqScratch {
    workspace: SearchWorkspace,
    prepared: AffineQuery,
    projected: Vec<f32>,
    half_query: HalfQuery,
}

impl SqScratch {
    fn new(n_points: usize, k: usize) -> Self {
        Self {
            workspace: SearchWorkspace::new(n_points, k),
            prepared: AffineQuery::default(),
            projected: Vec::new(),
            half_query: HalfQuery::default(),
        }
    }
}

struct QuantizedSqIndex<D: Distance<f32> + Send + Sync> {
    index: NNDescentIndex<D>,
    distance: DistanceKind,
    codes: AffineCodes,
    /// When set, the codes are of the data projected onto its top principal
    /// axes (`quantization_dims`); reranking still uses every feature.
    projection: Option<PcaProjection>,
    rotation: Option<HadamardRotation>,
    /// Float16 rows for reranking.
    half: Option<HalfRows>,
    /// Leading features of each indexed point that are coded (all but the
    /// augmenting one for mips).
    features: usize,
    /// Traversal and query preparation use the same lifetime. Lock once.
    /// Single queries share this; batches give each worker its own.
    scratch: Mutex<SqScratch>,
    candidate_width: usize,
    rerank_width: usize,
    encode_seconds: f64,
}

impl<D: Distance<f32> + Send + Sync> QuantizedSqIndex<D> {
    fn new(
        index: NNDescentIndex<D>,
        distance: DistanceKind,
        kind: AffineKind,
        options: SqOptions,
        candidate_width: usize,
        rerank_width: usize,
        seed: u64,
        sample: Option<&OwnedQuerySample>,
    ) -> PyResult<Self> {
        let encode_start = Instant::now();
        let mips = matches!(kind, AffineKind::Mips { .. });
        let features = if mips { index.dim - 1 } else { index.dim };
        // The index is prepared, so its data is already in search order.
        let projection = options
            .dims
            .filter(|_| !mips)
            .and_then(|dims| PcaProjection::fit(&index.data, index.dim, dims, 20_000, seed));
        let rotation = options.rotated.then(|| HadamardRotation::new(features, seed));
        let mut codes = match (&projection, &rotation) {
            (_, Some(rotation)) => rotation.encode(&index.data, kind, options.clip_quantile),
            (Some(projection), None) => {
                let projected = projection.project_rows(&index.data);
                AffineCodes::encode_bits(
                    &projected,
                    projection.n_components,
                    kind,
                    options.bits,
                    options.clip_quantile,
                )
            }
            (None, None) => {
                let ordinary = || AffineCodes::encode_columns(
                    &index.data, index.dim, features, kind, options.bits, options.clip_quantile,
                );
                if let Some(s) = sample.filter(|s| s.query_aware_sq4) {
                    let fit = MipsFit::query_aware(
                        &s.queries, index.dim, options.clip_quantile.unwrap_or(0.0), s.sq4_rank,
                    ).map_err(PyValueError::new_err)?;
                    fit.encode(&index.data, index.dim, features, kind, Some(&index.vertex_order))
                        .map_err(PyValueError::new_err)?.0
                } else {
                    #[cfg(feature = "bench-internals")]
                    if mips && options.bits == 4 && std::env::var("RINND_MIPS_SQ4_FIT").as_deref() == Ok("1") {
                        sample.and_then(|s| MipsFit::from_queries(
                            &s.queries, index.dim, options.clip_quantile.unwrap_or(0.0),
                        )).and_then(|fit| fit.encode(
                            &index.data, index.dim, features, kind, Some(&index.vertex_order),
                        ).ok()).map(|(codes, _)| codes).unwrap_or_else(ordinary)
                    } else {
                        ordinary()
                    }
                    #[cfg(not(feature = "bench-internals"))]
                    ordinary()
                }
            }
        };
        if options.mips_entry_points > 0 {
            codes.set_mips_entry_points(&index.data, index.dim, options.mips_entry_points);
        }
        let half = options
            .rerank_half
            .then(|| HalfRows::encode_columns(&index.data, index.dim, features, kind));
        let n_points = index.n_points;
        let initial_k = index.n_neighbors.max(1);
        Ok(Self {
            index,
            distance,
            codes,
            projection,
            rotation,
            half,
            features,
            scratch: Mutex::new(SqScratch::new(n_points, initial_k)),
            candidate_width,
            rerank_width,
            encode_seconds: encode_start.elapsed().as_secs_f64(),
        })
    }

    fn default_widths(&self, k: usize) -> (usize, usize) {
        // Without explicit widths, keep twice k candidates and rerank them all.
        let candidate_width = if self.candidate_width > 0 { self.candidate_width } else { 2 * k };
        let rerank_width = if self.rerank_width > 0 { self.rerank_width } else { candidate_width };
        (candidate_width.max(k), rerank_width.min(candidate_width.max(k)))
    }

    fn query_one_widths<const DISTANCES: bool>(
        &self,
        query: &[f32],
        k: usize,
        epsilon: f32,
        candidate_width: usize,
        rerank_width: usize,
        expansion_budget: Option<NonZeroUsize>,
    ) -> (Vec<i32>, Vec<f32>) {
        let mut scratch = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        self.query_one_with_scratch::<DISTANCES>(
            &mut scratch, query, k, epsilon, candidate_width, rerank_width, expansion_budget,
        )
    }

    /// Search a batch of queries in parallel, each worker with its own scratch.
    fn query_batch(
        &self,
        queries: &[f32],
        n_queries: usize,
        k: usize,
        epsilon: f32,
        candidate_width: usize,
        rerank_width: usize,
        expansion_budget: Option<NonZeroUsize>,
    ) -> (Vec<i32>, Vec<f32>) {
        use rayon::prelude::*;
        let dim = self.index.dim;
        let queries = &queries[..n_queries * dim];
        let results: Vec<(Vec<i32>, Vec<f32>)> = if n_queries <= 4 {
            queries
                .chunks_exact(dim)
                .map(|query| {
                    self.query_one_widths::<true>(query, k, epsilon, candidate_width, rerank_width, expansion_budget)
                })
                .collect()
        } else {
            let initial_k = self.index.n_neighbors.max(1);
            queries
                .par_chunks_exact(dim)
                .map_init(
                    || SqScratch::new(self.index.n_points, initial_k),
                    |scratch, query| {
                        self.query_one_with_scratch::<true>(
                            scratch, query, k, epsilon, candidate_width, rerank_width, expansion_budget,
                        )
                    },
                )
                .collect()
        };
        let mut all_indices = Vec::with_capacity(n_queries * k);
        let mut all_distances = Vec::with_capacity(n_queries * k);
        for (indices, distances) in results {
            all_indices.extend(indices);
            all_distances.extend(distances);
        }
        (all_indices, all_distances)
    }

    #[inline]
    fn prepare_sq_query(
        &self, scratch: &mut SqScratch, query: &[f32], expansion_budget: Option<NonZeroUsize>,
    ) {
        let SqScratch { workspace, prepared, projected, half_query } = scratch;
        // Always set the option under the same lock as the search. No
        // budget carries over to a subsequent caller, including query().
        workspace.set_expansion_budget(expansion_budget);
        let features = &query[..self.features];
        match &self.projection {
            Some(projection) => {
                let shift = projection.project_query(self.codes.kind(), query, projected);
                self.codes.prepare_query(projected, prepared);
                prepared.add_to_dot(shift);
            }
            None => {
                if let Some(rotation) = &self.rotation {
                    projected.resize(features.len(), 0.0);
                    rotation.apply(features, projected);
                    self.codes.prepare_query(projected, prepared);
                } else {
                    self.codes.prepare_query(features, prepared);
                }
            }
        }
        if let Some(rows) = &self.half {
            rows.prepare_query(features, half_query);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn query_one_with_scratch<const DISTANCES: bool>(
        &self,
        scratch: &mut SqScratch,
        query: &[f32],
        k: usize,
        epsilon: f32,
        candidate_width: usize,
        rerank_width: usize,
        expansion_budget: Option<NonZeroUsize>,
    ) -> (Vec<i32>, Vec<f32>) {
        self.prepare_sq_query(scratch, query, expansion_budget);
        let SqScratch { workspace, prepared, half_query, .. } = scratch;
        let half = self.half.as_ref().map(|rows| (rows, &*half_query));
        if DISTANCES {
            self.index.query_one_codes(
                query, prepared, &self.codes, half, k, candidate_width, rerank_width, epsilon, workspace,
            )
        } else {
            let ids = self.index.query_one_code_indices(
                query, prepared, &self.codes, half, k, candidate_width, rerank_width, epsilon, workspace,
            );
            (ids, Vec::new())
        }
    }
}

impl<D: Distance<f32> + Send + Sync> AnyIndex for QuantizedSqIndex<D> {
    fn shape(&self) -> (usize, Option<usize>) {
        (self.index.n_points, Some(self.index.dim))
    }

    fn default_quantized_widths(&self, k: usize) -> (usize, usize) {
        self.default_widths(k)
    }

    fn prepare(&self) {}

    fn is_prepared(&self) -> bool {
        true
    }

    fn search_enabled(&self) -> bool {
        true
    }

    fn query(
        &self,
        queries: &[f32],
        n_queries: usize,
        k: usize,
        epsilon: f32,
    ) -> (Vec<i32>, Vec<f32>) {
        let (candidate_width, rerank_width) = self.default_widths(k);
        self.query_batch(queries, n_queries, k, epsilon, candidate_width, rerank_width, None)
    }

    fn query_quantized_widths(
        &self,
        queries: &[f32],
        n_queries: usize,
        k: usize,
        epsilon: f32,
        candidate_width: usize,
        rerank_width: usize,
        expansion_budget: Option<NonZeroUsize>,
    ) -> PyResult<(Vec<i32>, Vec<f32>)> {
        Ok(self.query_batch(queries, n_queries, k, epsilon, candidate_width, rerank_width, expansion_budget))
    }

    fn query_one(&self, query: &[f32], k: usize, epsilon: f32) -> (Vec<i32>, Vec<f32>) {
        let (candidate_width, rerank_width) = self.default_widths(k);
        self.query_one_widths::<true>(query, k, epsilon, candidate_width, rerank_width, None)
    }

    fn query_one_indices(&self, query: &[f32], k: usize, epsilon: f32) -> Vec<i32> {
        let (cw, rw) = self.default_widths(k);
        self.query_one_widths::<false>(query, k, epsilon, cw, rw, None).0
    }

    fn query_one_quantized_widths(
        &self,
        query: &[f32],
        k: usize,
        epsilon: f32,
        candidate_width: usize,
        rerank_width: usize,
        expansion_budget: Option<NonZeroUsize>,
    ) -> PyResult<(Vec<i32>, Vec<f32>)> {
        Ok(self.query_one_widths::<true>(query, k, epsilon, candidate_width, rerank_width, expansion_budget))
    }

    fn query_one_quantized_indices(
        &self, query: &[f32], k: usize, epsilon: f32, candidate_width: usize, rerank_width: usize,
        expansion_budget: Option<NonZeroUsize>,
    ) -> PyResult<Vec<i32>> {
        Ok(self.query_one_widths::<false>(query, k, epsilon, candidate_width, rerank_width, expansion_budget).0)
    }

    fn query_one_unordered_fp16(
        &self, query: &[f32], k: usize, epsilon: f32, candidate_width: usize,
        keep_approximate: usize, expansion_budget: Option<NonZeroUsize>,
    ) -> PyResult<Vec<i32>> {
        let rows = self.half.as_ref().ok_or_else(|| {
            PyValueError::new_err("unordered FP16 reranking requires rerank_precision='float16'")
        })?;
        let mut scratch = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        self.prepare_sq_query(&mut scratch, query, expansion_budget);
        let SqScratch { workspace, prepared, half_query, .. } = &mut *scratch;
        Ok(self.index.query_one_unordered_fp16(
            query, prepared, &self.codes, (rows, half_query), k, candidate_width,
            keep_approximate, epsilon, workspace,
        ))
    }

    fn neighbor_graph(&self) -> (Vec<i32>, Vec<f32>) {
        (
            self.index.neighbor_indices.clone(),
            self.index.neighbor_distances.clone(),
        )
    }
    fn build_stats(&self) -> BuildStats {
        self.index.build_stats.clone()
    }
    fn search_graph_original_order(&self) -> SearchGraph {
        self.index.search_graph_original_order()
    }
    fn search_graph_min_distance(&self) -> f32 {
        self.index.min_distance
    }
    fn export_search_tree(&self) -> Option<FlatTree> {
        self.index.export_search_tree()
    }
    #[cfg(feature = "bench-internals")]
    fn mips_visits(&self, limit: usize, batch: usize) -> PyResult<()> {
        if !matches!(self.codes.kind(), AffineKind::Mips { .. }) {
            return Err(PyValueError::new_err("requires a quantized MIPS index"));
        }
        let mut scratch = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        if !scratch.workspace.mips_visits(limit, batch) {
            return Err(PyValueError::new_err("expected positive limit and batch in 1..=32"));
        }
        Ok(())
    }
    #[cfg(feature = "bench-internals")]
    fn mips_bound(&self, config: Option<(&str, f32)>) -> PyResult<(usize, usize, bool)> {
        if !matches!(self.codes.kind(), AffineKind::Mips { .. }) {
            return Err(PyValueError::new_err("requires a quantized MIPS index"));
        }
        let mut scratch = self.scratch.lock().unwrap_or_else(PoisonError::into_inner);
        scratch.workspace.mips_bound(config).ok_or_else(|| {
            PyValueError::new_err("expected graph, norm or spread and a finite nonnegative rate")
        })
    }
    #[cfg(feature = "bench-internals")]
    fn refit_mips_sq4(&mut self, fit: &MipsFit, stable: bool) -> PyResult<(f64, MipsPair)> {
        if !matches!(self.codes.kind(), AffineKind::Mips { .. }) || !self.codes.mips_entry_points().is_empty() {
            return Err(PyValueError::new_err("requires quantized MIPS with zero extra entries"));
        }
        let start = Instant::now();
        let (codes, ranges) = fit.encode(
            &self.index.data, self.index.dim, self.features, self.codes.kind(),
            stable.then_some(self.index.vertex_order.as_slice()),
        ).map_err(PyValueError::new_err)?;
        self.codes = codes;
        Ok((start.elapsed().as_secs_f64(), ranges))
    }
    #[cfg(feature = "bench-internals")]
    fn replay_mips_search(&mut self, bits: u32, entries: usize) -> PyResult<(f64, f64)> {
        let kind = self.codes.kind();
        if !matches!(kind, AffineKind::Mips { .. }) || !matches!(bits, 4 | 8)
            || entries > self.index.n_points
        {
            return Err(PyValueError::new_err("expected MIPS, 4 or 8 bits and entries <= n_points"));
        }
        let index = &self.index;
        let mut encode = 0.0;
        if bits != self.codes.bits {
            let started = Instant::now();
            let codes = AffineCodes::encode_columns(
                &index.data, index.dim, self.features, kind, bits,
                (bits == 4).then_some(DEFAULT_SQ4_CLIP_QUANTILE),
            );
            encode = started.elapsed().as_secs_f64();
            self.codes = codes;
        }
        let started = Instant::now();
        self.codes.set_mips_entry_points(&index.data, index.dim, entries);
        Ok((encode, started.elapsed().as_secs_f64()))
    }
    fn sq_kernel(&self) -> Option<rinnd_core::distance::int_dot::Kernel> {
        Some(self.codes.kernel())
    }

    fn has_rotation(&self) -> bool {
        self.rotation.is_some()
    }

    fn storage_info(&self) -> (&'static str, usize, usize, usize, f64) {
        let projection_bytes = self.projection.as_ref().map_or(0, |projection| {
            projection.projection8.len()
                + (projection.mean.len() + projection.column_scale.len()) * std::mem::size_of::<f32>()
        });
        let encoding = match (self.codes.bits, self.projection.is_some()) {
            (8, false) => "sq8_affine",
            (8, true) => "sq8_affine_pca",
            (4, false) if self.rotation.is_some() => "sq4_affine_rotated",
            (_, false) => "sq4_affine",
            (_, true) => "sq4_affine_pca",
        };
        (
            encoding,
            self.codes.storage_bytes(),
            (self.codes.offsets.len() + self.codes.scales.len()) * std::mem::size_of::<f32>()
                + std::mem::size_of_val(self.codes.mips_entry_points())
                + projection_bytes
                + self.rotation.as_ref().map_or(0, HadamardRotation::storage_bytes)
                + self.half.as_ref().map_or(0, HalfRows::storage_bytes),
            self.index.retained_fp32_bytes(),
            self.encode_seconds,
        )
    }

    fn save_state(&self, out: &mut Vec<u8>) -> PyResult<()> {
        put(out, &StoredIndex::QuantizedSq(self.distance))?;
        put(out, &self.index)?;
        put(
            out,
            &QuantizedSqSaved {
                codes: &self.codes,
                projection: &self.projection,
                rotated: &self.rotation.is_some(),
                half: &self.half,
                features: &self.features,
                candidate_width: &self.candidate_width,
                rerank_width: &self.rerank_width,
                encode_seconds: &self.encode_seconds,
            },
        )?;
        // A separate required record makes older readers reject rotated
        // indexes as trailing data rather than silently skipping the signs.
        if let Some(rotation) = &self.rotation {
            put(out, rotation)?;
        }
        Ok(())
    }
}

/// `metric="mips"`: the wrapped index searches points augmented with
/// `sqrt(norm2 - |x|^2)` (so all have norm `sqrt(norm2)`, the largest data
/// norm) by squared euclidean distance, for which zero-padded queries find the
/// largest inner products: `|q' - x'|^2 = |q|^2 + norm2 - 2 <q, x>`. Returned
/// distances are negative inner products.
struct MipsIndex {
    inner: Box<dyn AnyIndex>,
    /// Features per (unaugmented) point.
    dim: usize,
    norm2: f32,
}

impl MipsIndex {
    /// Zero-pad each query; also returns the squared query norms.
    fn pad(&self, queries: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let n_queries = queries.len() / self.dim;
        let mut padded = Vec::with_capacity(n_queries * (self.dim + 1));
        let mut norms = Vec::with_capacity(n_queries);
        for query in queries.chunks_exact(self.dim) {
            padded.extend_from_slice(query);
            padded.push(0.0);
            norms.push(query.iter().map(|&q| q * q).sum());
        }
        (padded, norms)
    }

    /// Turn squared euclidean distances (`k` per query) into negative inner products.
    fn to_inner_products(&self, distances: &mut [f32], k: usize, query_norms: &[f32]) {
        if k == 0 {
            return;
        }
        for (row, &query_norm) in distances.chunks_mut(k).zip(query_norms) {
            for distance in row.iter_mut().filter(|d| d.is_finite()) {
                *distance = 0.5 * (*distance - query_norm - self.norm2);
            }
        }
    }
}

impl AnyIndex for MipsIndex {
    fn shape(&self) -> (usize, Option<usize>) {
        (self.inner.shape().0, Some(self.dim))
    }

    fn sq_kernel(&self) -> Option<rinnd_core::distance::int_dot::Kernel> {
        self.inner.sq_kernel()
    }
    fn is_mips(&self) -> bool {
        true
    }

    fn default_quantized_widths(&self, k: usize) -> (usize, usize) {
        self.inner.default_quantized_widths(k)
    }

    fn prepare(&self) {
        self.inner.prepare()
    }

    fn is_prepared(&self) -> bool {
        self.inner.is_prepared()
    }

    fn search_enabled(&self) -> bool {
        self.inner.search_enabled()
    }

    fn query(&self, queries: &[f32], n_queries: usize, k: usize, epsilon: f32) -> (Vec<i32>, Vec<f32>) {
        let (padded, norms) = self.pad(&queries[..n_queries * self.dim]);
        let (indices, mut distances) = self.inner.query(&padded, n_queries, k, epsilon);
        self.to_inner_products(&mut distances, k, &norms);
        (indices, distances)
    }

    fn query_quantized_widths(
        &self,
        queries: &[f32],
        n_queries: usize,
        k: usize,
        epsilon: f32,
        candidate_width: usize,
        rerank_width: usize,
        expansion_budget: Option<NonZeroUsize>,
    ) -> PyResult<(Vec<i32>, Vec<f32>)> {
        let (padded, norms) = self.pad(&queries[..n_queries * self.dim]);
        let (indices, mut distances) =
            self.inner
                .query_quantized_widths(&padded, n_queries, k, epsilon, candidate_width, rerank_width, expansion_budget)?;
        self.to_inner_products(&mut distances, k, &norms);
        Ok((indices, distances))
    }

    fn query_one(&self, query: &[f32], k: usize, epsilon: f32) -> (Vec<i32>, Vec<f32>) {
        let (padded, norms) = self.pad(query);
        let (indices, mut distances) = self.inner.query_one(&padded, k, epsilon);
        self.to_inner_products(&mut distances, k, &norms);
        (indices, distances)
    }

    fn query_one_indices(&self, query: &[f32], k: usize, epsilon: f32) -> Vec<i32> {
        self.inner.query_one_indices(&self.pad(query).0, k, epsilon)
    }

    fn query_one_quantized_widths(
        &self,
        query: &[f32],
        k: usize,
        epsilon: f32,
        candidate_width: usize,
        rerank_width: usize,
        expansion_budget: Option<NonZeroUsize>,
    ) -> PyResult<(Vec<i32>, Vec<f32>)> {
        let (padded, norms) = self.pad(query);
        let (indices, mut distances) =
            self.inner
                .query_one_quantized_widths(&padded, k, epsilon, candidate_width, rerank_width, expansion_budget)?;
        self.to_inner_products(&mut distances, k, &norms);
        Ok((indices, distances))
    }

    fn query_one_quantized_indices(
        &self, query: &[f32], k: usize, epsilon: f32, candidate_width: usize, rerank_width: usize,
        expansion_budget: Option<NonZeroUsize>,
    ) -> PyResult<Vec<i32>> {
        let mut padded = Vec::with_capacity(query.len() + 1);
        padded.extend_from_slice(query);
        padded.push(0.0);
        self.inner.query_one_quantized_indices(&padded, k, epsilon, candidate_width, rerank_width, expansion_budget)
    }

    /// The euclidean k-NN graph of the augmented points.
    fn neighbor_graph(&self) -> (Vec<i32>, Vec<f32>) {
        self.inner.neighbor_graph()
    }
    fn build_stats(&self) -> BuildStats {
        self.inner.build_stats()
    }
    fn search_graph_original_order(&self) -> SearchGraph {
        self.inner.search_graph_original_order()
    }
    fn search_graph_min_distance(&self) -> f32 {
        self.inner.search_graph_min_distance()
    }
    fn export_search_tree(&self) -> Option<FlatTree> {
        self.inner.export_search_tree()
    }
    fn storage_info(&self) -> (&'static str, usize, usize, usize, f64) {
        self.inner.storage_info()
    }
    #[cfg(feature = "bench-internals")]
    fn replay_mips_search(&mut self, bits: u32, entries: usize) -> PyResult<(f64, f64)> {
        self.inner.replay_mips_search(bits, entries)
    }
    #[cfg(feature = "bench-internals")]
    fn refit_mips_sq4(&mut self, fit: &MipsFit, stable: bool) -> PyResult<(f64, MipsPair)> {
        self.inner.refit_mips_sq4(fit, stable)
    }
    #[cfg(feature = "bench-internals")]
    fn mips_visits(&self, limit: usize, batch: usize) -> PyResult<()> {
        self.inner.mips_visits(limit, batch)
    }
    #[cfg(feature = "bench-internals")]
    fn mips_bound(&self, config: Option<(&str, f32)>) -> PyResult<(usize, usize, bool)> {
        self.inner.mips_bound(config)
    }
    fn save_state(&self, out: &mut Vec<u8>) -> PyResult<()> {
        put(out, &StoredIndex::Mips)?;
        put(out, &MipsSaved { dim: &self.dim, norm2: &self.norm2 })?;
        self.inner.save_state(out)
    }
}

/// Points augmented for [`MipsIndex`], and the squared norm they all have.
fn mips_augment(data: numpy::ndarray::ArrayView2<'_, f32>) -> (Vec<f32>, f32) {
    use rayon::prelude::*;
    let (n_points, dim) = data.dim();
    let mut augmented = vec![0.0f32; n_points * (dim + 1)];
    let norms: Vec<f32> = augmented
        .par_chunks_mut(dim + 1)
        .enumerate()
        .map(|(index, out)| {
            let mut norm = 0.0f32;
            for (o, &x) in out.iter_mut().zip(data.row(index).iter()) {
                *o = x;
                norm += x * x;
            }
            norm
        })
        .collect();
    let norm2 = norms.iter().fold(0.0f32, |m, &v| m.max(v));
    augmented
        .par_chunks_mut(dim + 1)
        .zip(norms.par_iter())
        .for_each(|(row, &norm)| row[dim] = (norm2 - norm).max(0.0).sqrt());
    (augmented, norm2)
}

impl AnyIndex for GraphOnlyIndex {
    fn shape(&self) -> (usize, Option<usize>) {
        (self.graph.n_points, None)
    }

    fn prepare(&self) {}

    fn is_prepared(&self) -> bool {
        false
    }

    fn search_enabled(&self) -> bool {
        false
    }

    fn query(
        &self,
        _queries: &[f32],
        _n_queries: usize,
        _k: usize,
        _epsilon: f32,
    ) -> (Vec<i32>, Vec<f32>) {
        unreachable!("graph-only query must be rejected by the Python API")
    }

    fn query_one(&self, _query: &[f32], _k: usize, _epsilon: f32) -> (Vec<i32>, Vec<f32>) {
        unreachable!("graph-only query must be rejected by the Python API")
    }

    fn query_one_indices(&self, _query: &[f32], _k: usize, _epsilon: f32) -> Vec<i32> {
        unreachable!("graph-only query must be rejected by the Python API")
    }

    fn neighbor_graph(&self) -> (Vec<i32>, Vec<f32>) {
        (self.graph.indices.clone(), self.graph.distances.clone())
    }

    fn build_stats(&self) -> BuildStats {
        self.stats.clone()
    }

    fn search_graph_original_order(&self) -> SearchGraph {
        unreachable!("graph-only search graph must be rejected by the Python API")
    }

    fn search_graph_min_distance(&self) -> f32 {
        unreachable!("graph-only search graph must be rejected by the Python API")
    }

    fn export_search_tree(&self) -> Option<FlatTree> {
        None
    }

    fn storage_info(&self) -> (&'static str, usize, usize, usize, f64) {
        (
            "graph_only",
            self.graph.indices.len() * std::mem::size_of::<i32>(),
            self.graph.distances.len() * std::mem::size_of::<f32>(),
            0,
            0.0,
        )
    }

    fn save_state(&self, out: &mut Vec<u8>) -> PyResult<()> {
        put(out, &StoredIndex::GraphOnly)?;
        put(out, &GraphOnlySaved { graph: &self.graph, stats: &self.stats })
    }
}

impl<D: Distance<f32> + Send + Sync> AnyIndexWithWorkspace<D> {
    fn new(
        mut index: NNDescentIndex<D>,
        distance: DistanceKind,
        min_distance_override: Option<f32>,
    ) -> Self {
        if let Some(v) = min_distance_override {
            index.min_distance = v;
        }
        let initial_k = index.n_neighbors.max(1);
        Self {
            workspace: Mutex::new(SearchWorkspace::new(index.n_points, initial_k)),
            index: RwLock::new(index),
            distance,
        }
    }
}

impl<D: Distance<f32> + Send + Sync> AnyIndex for AnyIndexWithWorkspace<D> {
    fn shape(&self) -> (usize, Option<usize>) {
        let index = self.index.read().unwrap_or_else(|poisoned| poisoned.into_inner());
        (index.n_points, Some(index.dim))
    }

    fn prepare(&self) {
        if !self.is_prepared() {
            self.index.write().expect("index lock poisoned").prepare();
        }
    }

    fn is_prepared(&self) -> bool {
        self.index
            .read()
            .expect("index lock poisoned")
            .is_prepared()
    }

    fn search_enabled(&self) -> bool {
        true
    }

    fn query(
        &self,
        queries: &[f32],
        n_queries: usize,
        k: usize,
        epsilon: f32,
    ) -> (Vec<i32>, Vec<f32>) {
        self.prepare();
        self.index
            .read()
            .expect("index lock poisoned")
            .query(queries, n_queries, k, epsilon)
    }
    fn query_one(&self, query: &[f32], k: usize, epsilon: f32) -> (Vec<i32>, Vec<f32>) {
        self.prepare();
        let index = self.index.read().expect("index lock poisoned");
        let mut workspace = self
            .workspace
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        index.query_one_with_workspace(query, k, epsilon, &mut workspace)
    }
    fn query_one_indices(&self, query: &[f32], k: usize, epsilon: f32) -> Vec<i32> {
        self.prepare();
        let index = self.index.read().expect("index lock poisoned");
        let mut workspace = self
            .workspace
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        index.query_one_indices_with_workspace(query, k, epsilon, &mut workspace)
    }
    fn neighbor_graph(&self) -> (Vec<i32>, Vec<f32>) {
        let index = self.index.read().expect("index lock poisoned");
        (
            index.neighbor_indices.clone(),
            index.neighbor_distances.clone(),
        )
    }
    fn build_stats(&self) -> BuildStats {
        self.index
            .read()
            .expect("index lock poisoned")
            .build_stats
            .clone()
    }
    fn search_graph_original_order(&self) -> SearchGraph {
        self.prepare();
        self.index
            .read()
            .expect("index lock poisoned")
            .search_graph_original_order()
    }
    fn search_graph_min_distance(&self) -> f32 {
        self.prepare();
        self.index.read().expect("index lock poisoned").min_distance
    }
    fn export_search_tree(&self) -> Option<FlatTree> {
        self.prepare();
        self.index
            .read()
            .expect("index lock poisoned")
            .export_search_tree()
    }
    fn storage_info(&self) -> (&'static str, usize, usize, usize, f64) {
        let index = self.index.read().expect("index lock poisoned");
        (
            "fp32",
            index.data.len() * std::mem::size_of::<f32>(),
            0,
            0,
            0.0,
        )
    }

    fn save_state(&self, out: &mut Vec<u8>) -> PyResult<()> {
        put(out, &StoredIndex::Fp32(self.distance))?;
        put(out, &*self.index.read().expect("index lock poisoned"))
    }
}

#[pymethods]
impl PyNNDescent {
    #[new]
    #[pyo3(signature = (data, metric="euclidean", n_neighbors=30, n_trees=None, search_tree_leaf_budget=1, leaf_size=None, max_candidates=None, n_iters=None, delta=0.001, random_state=None, diversify_prob=1.0, pruning_degree_multiplier=1.5, verbose=false, normalize=false, cosine_distance_mode="log", quantized_candidate_width=0, quantized_rerank_width=0, tree_quantization="none", retain_fp32_data=None, input_normalized=false, graph_only=false, tree_build_strategy="auto", tree_batch_width=6, n_jobs=None, quantization=None, quantization_dims=None, rerank_precision="float32", quantization_clip=None, query_sample=None, query_neighbors=None, query_sample_options=None, diversify_alpha=1.0, vertex_order="tree", progressive_build=None, search_tree_leaf_size=None, single_pass_candidates=false, candidate_cap_multiplier=1.5, initial_single_pass_rounds=None, adaptive_handoff=None, mips_entry_points=0, degree_weighting=false, query_aware_sq4=false))]
    fn new(
        data: &Bound<'_, PyAny>,
        metric: &str,
        n_neighbors: usize,
        n_trees: Option<usize>,
        search_tree_leaf_budget: usize,
        leaf_size: Option<usize>,
        max_candidates: Option<usize>,
        n_iters: Option<usize>,
        delta: f64,
        random_state: Option<u64>,
        diversify_prob: f64,
        pruning_degree_multiplier: f64,
        verbose: bool,
        normalize: bool,
        cosine_distance_mode: &str,
        quantized_candidate_width: usize,
        quantized_rerank_width: usize,
        tree_quantization: &str,
        retain_fp32_data: Option<bool>,
        input_normalized: bool,
        graph_only: bool,
        tree_build_strategy: &str,
        tree_batch_width: usize,
        n_jobs: Option<isize>,
        quantization: Option<&str>,
        quantization_dims: Option<f64>,
        rerank_precision: &str,
        quantization_clip: Option<f64>,
        query_sample: Option<PyReadonlyArray2<f32>>,
        query_neighbors: Option<PyReadonlyArray2<i32>>,
        query_sample_options: Option<&Bound<'_, PyDict>>,
        diversify_alpha: f64,
        vertex_order: &str,
        progressive_build: Option<&Bound<'_, PyAny>>,
        search_tree_leaf_size: Option<usize>,
        single_pass_candidates: bool,
        candidate_cap_multiplier: f64,
        initial_single_pass_rounds: Option<usize>,
        adaptive_handoff: Option<bool>,
        mips_entry_points: usize,
        degree_weighting: bool,
        query_aware_sq4: bool,
    ) -> PyResult<Self> {
        let mut args = ConstructorArgs {
            metric: metric.to_owned(),
            n_trees,
            search_tree_leaf_budget,
            leaf_size,
            max_candidates,
            n_iters,
            delta,
            random_state,
            diversify_prob,
            prune_degree_multiplier: pruning_degree_multiplier,
            verbose,
            normalize,
            cosine_distance_mode: cosine_distance_mode.to_owned(),
            quantized_candidate_width,
            quantized_rerank_width,
            tree_quantization: tree_quantization.to_owned(),
            retain_fp32_data,
            input_normalized,
            graph_only,
            tree_build_strategy: tree_build_strategy.to_owned(),
            tree_batch_width,
            quantization: quantization.map(str::to_owned),
            quantization_dims: quantization_dims.map(QuantizationDims::new),
            rerank_precision: rerank_precision.to_owned(),
            quantization_clip,
            // Options that do not parse are rejected below, so never kept.
            query_sample_options: query_sample_options.and_then(|options| {
                options.iter().map(|(key, value)| Some((key.extract().ok()?, value.extract().ok()?))).collect()
            }),
            diversify_alpha,
            vertex_order: vertex_order.to_owned(),
            progressive_build: progressive_build.and_then(ProgressiveBuildArg::new),
            search_tree_leaf_size,
            single_pass_candidates,
            candidate_cap_multiplier,
            initial_single_pass_rounds,
            adaptive_handoff,
            mips_entry_points,
            degree_weighting,
            query_aware_sq4,
        };
        // Kept as given above; the build works in f32.
        let (delta, diversify_prob, pruning_degree_multiplier, diversify_alpha, candidate_cap_multiplier) = (
            delta as f32,
            diversify_prob as f32,
            pruning_degree_multiplier as f32,
            diversify_alpha as f32,
            candidate_cap_multiplier as f32,
        );
        if adaptive_handoff == Some(true) && (single_pass_candidates || initial_single_pass_rounds.unwrap_or(0) > 0) {
            return Err(PyValueError::new_err(
                "adaptive_handoff controls initial sampling and cannot be combined with single_pass_candidates or initial_single_pass_rounds",
            ));
        }
        if single_pass_candidates && initial_single_pass_rounds.unwrap_or(0) > 0 {
            return Err(PyValueError::new_err(
                "choose either single_pass_candidates or initial_single_pass_rounds",
            ));
        }
        if !candidate_cap_multiplier.is_finite() || candidate_cap_multiplier < 0.0 {
            return Err(PyValueError::new_err("candidate_cap_multiplier must be finite and nonnegative"));
        }
        let sparse_input = sparse::is_sparse(data)?;
        let dense_input: Option<PyReadonlyArray2<f32>> = if sparse_input {
            None
        } else {
            Some(data.extract().map_err(|error| argument_extraction_error(data.py(), "data", error))?)
        };
        let thread_pool = thread_pool_for_n_jobs(n_jobs)?;
        if n_neighbors == 0 {
            return Err(PyValueError::new_err("n_neighbors must be at least 1"));
        }

        if quantized_candidate_width > 0 && quantized_rerank_width > quantized_candidate_width {
            return Err(PyValueError::new_err(
                "quantized_rerank_width must not exceed quantized_candidate_width when candidate width is explicit",
            ));
        }

        // Parse metric. "mips" searches augmented points by squared euclidean
        // distance (see MipsIndex).
        let mips = metric == "mips";
        let parsed_metric = if mips {
            Metric::SquaredEuclidean
        } else {
            Metric::from_str(metric)
                .ok_or_else(|| PyValueError::new_err(format!("Unknown metric: {}", metric)))?
        };
        if mips && graph_only {
            return Err(PyValueError::new_err("graph_only=True is not supported with metric='mips'"));
        }
        if !(diversify_alpha >= 1.0 && diversify_alpha.is_finite()) {
            return Err(PyValueError::new_err(format!(
                "diversify_alpha must be at least 1, got {diversify_alpha}"
            )));
        }
        // The euclidean and cosine search distances behave like squared
        // distances, so relaxing the (unsquared) distance by alpha is alpha^2.
        let squared_distances = mips
            || matches!(
                parsed_metric,
                Metric::Euclidean | Metric::L2 | Metric::SquaredEuclidean | Metric::Cosine
            );
        let diversify_relax = if squared_distances { diversify_alpha * diversify_alpha } else { diversify_alpha };
        let vertex_order = match vertex_order {
            "tree" => VertexOrder::Tree,
            "rcm" => VertexOrder::Rcm,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown vertex_order: {other}; expected 'tree' or 'rcm'"
                )))
            }
        };
        if search_tree_leaf_size == Some(0) {
            return Err(PyValueError::new_err("search_tree_leaf_size must be at least 1"));
        }
        let progressive = match progressive_build {
            None => ProgressiveBuild::Auto,
            Some(value) => {
                if let Ok(flag) = value.extract::<bool>() {
                    if flag {
                        ProgressiveBuild::Always
                    } else {
                        ProgressiveBuild::Never
                    }
                } else {
                    match value.extract::<String>().as_deref() {
                        Ok("auto") => ProgressiveBuild::Auto,
                        Ok("sq8") => ProgressiveBuild::Always,
                        Ok("sq4") => ProgressiveBuild::Sq4,
                        _ => return Err(PyValueError::new_err(
                            "progressive_build must be 'auto', 'sq8', 'sq4', True or False",
                        )),
                    }
                }
            }
        };

        if sparse_input {
            let unsupported = [
                (mips, "metric='mips'"),
                (normalize, "normalize=True"),
                (input_normalized, "input_normalized=True"),
                (cosine_distance_mode != "log", "cosine_distance_mode other than 'log'"),
                (tree_quantization != "none", "tree_quantization"),
                (retain_fp32_data.is_some(), "retain_fp32_data"),
                (
                    quantized_candidate_width != 0 || quantized_rerank_width != 0,
                    "quantized_candidate_width and quantized_rerank_width",
                ),
                (quantization.is_some(), "quantization"),
                (quantization_dims.is_some(), "quantization_dims"),
                (rerank_precision != "float32", "rerank_precision"),
                (quantization_clip.is_some(), "quantization_clip"),
                (
                    query_sample.is_some() || query_neighbors.is_some() || query_sample_options.is_some(),
                    "query_sample",
                ),
                (progressive == ProgressiveBuild::Always, "progressive_build=True"),
                (progressive == ProgressiveBuild::Sq4, "progressive_build='sq4'"),
                (tree_build_strategy == "breadth_first", "tree_build_strategy='breadth_first'"),
                (single_pass_candidates, "single_pass_candidates=True"),
                (initial_single_pass_rounds.unwrap_or(0) > 0, "initial_single_pass_rounds"),
                (degree_weighting, "degree_weighting=True"),
                (adaptive_handoff == Some(true), "adaptive_handoff=True"),
                (mips_entry_points != 0, "mips_entry_points"),
                (query_aware_sq4, "query_aware_sq4=True"),
            ];
            if let Some((_, option)) = unsupported.iter().find(|(set, _)| *set) {
                return Err(PyValueError::new_err(format!("{option} is not supported for sparse input")));
            }
            if !matches!(tree_build_strategy, "auto" | "depth_first") {
                return Err(PyValueError::new_err(format!(
                    "Unknown tree_build_strategy: {tree_build_strategy}; expected 'auto', 'depth_first', or 'breadth_first'"
                )));
            }
            let kind = sparse::sparse_distance_kind(parsed_metric).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "metric '{metric}' is not supported for sparse input; supported metrics: {}",
                    sparse::supported_metric_names().join(", ")
                ))
            })?;
            let matrix = sparse::to_csr(data, thread_pool.as_ref())?;
            let (n_points, dim) = (matrix.n_rows(), matrix.n_cols);
            if n_points == 0 {
                return Err(PyValueError::new_err("sparse input has no rows"));
            }
            if dim == 0 {
                return Err(PyValueError::new_err("sparse input has no columns"));
            }
            args.resolve(n_points);
            let options = sparse::SparseBuild {
                metric: parsed_metric,
                n_neighbors,
                n_trees,
                search_tree_leaf_budget,
                leaf_size,
                max_candidates,
                n_iters,
                delta,
                candidate_cap_multiplier,
                random_seed: random_state.unwrap_or(42),
                diversify_prob,
                diversify_relax,
                pruning_degree_multiplier,
                verbose,
                vertex_order,
                search_tree_leaf_size,
                graph_only,
            };
            let index_data = data.py().detach(|| install_in_pool(thread_pool.as_ref(), || options.build(matrix, kind)));
            return Ok(Self {
                n_points,
                dim,
                normalize: false,
                mips: false,
                n_neighbors,
                index_data,
                query_scratch: Mutex::new(Vec::new()),
                thread_pool,
                n_jobs,
                args,
            });
        }
        let data = dense_input.expect("dense input when not sparse");
        let shape = data.shape();
        let n_points = shape[0];
        let dim = shape[1];
        if n_points == 0 {
            return Err(PyValueError::new_err("data has no rows"));
        }
        if dim == 0 {
            return Err(PyValueError::new_err("data has no features"));
        }
        args.resolve(n_points);

        // For cosine, optional pre-normalization lets query-time distance use a dot-only path.
        let normalize_cosine = normalize && matches!(parsed_metric, Metric::Cosine);
        if progressive == ProgressiveBuild::Sq4
            && !normalize_cosine
            && !matches!(parsed_metric, Metric::Euclidean | Metric::SquaredEuclidean | Metric::L2)
        {
            return Err(PyValueError::new_err(
                "progressive_build='sq4' requires euclidean, normalized cosine or mips",
            ));
        }
        if input_normalized && !normalize_cosine {
            return Err(PyValueError::new_err(
                "input_normalized=True requires metric='cosine' and normalize=True",
            ));
        }
        let (direct_cosine, quantized_encoding) = match cosine_distance_mode {
            "log" => (false, None),
            "direct" => (true, None),
            "int8" => (true, Some(QuantizedI8Encoding::PerVectorCosine)),
            "sq8u" => (true, Some(QuantizedI8Encoding::GlobalSymmetric)),
            "sq8p" => (true, Some(QuantizedI8Encoding::PerVectorSymmetric)),
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown cosine_distance_mode: {other}; expected 'log', 'direct', 'int8', 'sq8u', or 'sq8p'"
                )))
            }
        };
        let quantize_trees = match tree_quantization {
            "none" => false,
            "int8" => true,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown tree_quantization: {other}; expected 'none' or 'int8'"
                )))
            }
        };
        if quantize_trees && quantized_encoding.is_none() {
            return Err(PyValueError::new_err(
                "tree_quantization='int8' is available only with a quantized cosine_distance_mode",
            ));
        }
        if quantize_trees
            && matches!(
                quantized_encoding,
                Some(QuantizedI8Encoding::GlobalSymmetric)
            )
        {
            return Err(PyValueError::new_err(
                "tree_quantization='int8' is incompatible with cosine_distance_mode='sq8u'; use tree_quantization='none'",
            ));
        }
        if direct_cosine && !normalize_cosine {
            return Err(PyValueError::new_err(
                "direct and quantized cosine modes require metric='cosine' and normalize=True",
            ));
        }

        if graph_only && quantized_encoding.is_some() {
            return Err(PyValueError::new_err(
                "graph_only=True is incompatible with quantized cosine modes",
            ));
        }
        let bits = match quantization {
            None => None,
            Some("sq8") => Some(8),
            Some("sq4" | "sq4_rotated") => Some(4),
            Some(other) => {
                return Err(PyValueError::new_err(format!(
                    "Unknown quantization: {other}; expected None, 'sq8', 'sq4' or 'sq4_rotated'"
                )))
            }
        };
        let rotated = quantization == Some("sq4_rotated");
        if rotated && (mips || quantization_dims.is_some()) {
            return Err(PyValueError::new_err(
                "sq4_rotated requires cosine or Euclidean search without quantization_dims",
            ));
        }
        let sq = bits.is_some();
        let rerank_half = match rerank_precision {
            "float32" => false,
            "float16" => true,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown rerank_precision: {other}; expected 'float32' or 'float16'"
                )))
            }
        };
        if rerank_half && !sq {
            return Err(PyValueError::new_err(
                "rerank_precision='float16' requires quantization='sq8', 'sq4' or 'sq4_rotated'",
            ));
        }
        let clip_quantile = match (bits, quantization_clip) {
            (None, Some(_)) => {
                return Err(PyValueError::new_err(
                    "quantization_clip requires quantization='sq8', 'sq4' or 'sq4_rotated'",
                ))
            }
            (_, Some(value)) if !(0.0..0.5).contains(&value) => {
                return Err(PyValueError::new_err(format!(
                    "quantization_clip must be in [0, 0.5), got {value}"
                )))
            }
            (_, Some(value)) => (value > 0.0).then_some(value as f32),
            (Some(4), None) => Some(DEFAULT_SQ4_CLIP_QUANTILE),
            _ => None,
        };
        let projection_dims = match quantization_dims {
            None => None,
            Some(_) if !sq => {
                return Err(PyValueError::new_err(
                    "quantization_dims requires quantization='sq8' or 'sq4'",
                ))
            }
            Some(value) if value > 0.0 && value < 1.0 => Some(ProjectionDims::VarianceFraction(value)),
            Some(value) if value >= 1.0 && value.fract() == 0.0 => {
                Some(ProjectionDims::Components(value as usize))
            }
            Some(value) => {
                return Err(PyValueError::new_err(format!(
                    "quantization_dims must be a positive integer or a variance fraction in (0, 1), got {value}"
                )))
            }
        };
        if mips && projection_dims.is_some() {
            return Err(PyValueError::new_err(
                "quantization_dims is not supported with metric='mips'",
            ));
        }
        if sq {
            let supported = matches!(
                parsed_metric,
                Metric::Euclidean | Metric::L2 | Metric::SquaredEuclidean
            ) || normalize_cosine;
            if !supported {
                return Err(PyValueError::new_err(
                    "SQ quantization supports euclidean metrics and metric='cosine' with normalize=True",
                ));
            }
            if quantized_encoding.is_some() || quantize_trees || graph_only {
                return Err(PyValueError::new_err(
                    "SQ quantization is incompatible with quantized cosine modes, tree_quantization and graph_only",
                ));
            }
        }
        if mips_entry_points > 0 && (!mips || bits.is_none() || mips_entry_points > n_points) {
            return Err(PyValueError::new_err(
                "mips_entry_points requires metric='mips', quantization='sq4' or 'sq8', and at most one entry per point",
            ));
        }
        let sq_options = bits.map(|bits| SqOptions {
            mips_entry_points,
            bits,
            clip_quantile,
            rerank_half,
            rotated,
            dims: projection_dims,
        });

        if query_aware_sq4 && (!mips || bits != Some(4) || query_sample.is_none()) {
            return Err(PyValueError::new_err(
                "query_aware_sq4 requires metric='mips', quantization='sq4' and query_sample",
            ));
        }
        let owned_sample = match (query_sample, query_neighbors) {
            (None, None) => {
                if query_sample_options.is_some() {
                    return Err(PyValueError::new_err("query_sample_options requires query_sample"));
                }
                None
            }
            (Some(_), None) if !query_aware_sq4 => {
                return Err(PyValueError::new_err(
                    "query_sample requires query_neighbors: the indices of each sample query's nearest data points",
                ))
            }
            (None, Some(_)) => return Err(PyValueError::new_err("query_neighbors requires query_sample")),
            (Some(sample), neighbors) => {
                if graph_only || quantized_encoding.is_some() {
                    return Err(PyValueError::new_err(
                        "query_sample is incompatible with graph_only and quantized cosine modes",
                    ));
                }
                let (n_queries, sample_dim) = (sample.shape()[0], sample.shape()[1]);
                if sample_dim != dim {
                    return Err(PyValueError::new_err(format!(
                        "query_sample must have {dim} features, got {sample_dim}"
                    )));
                }
                let (neighbors, width) = if let Some(neighbors) = neighbors {
                    let (n_rows, width) = (neighbors.shape()[0], neighbors.shape()[1]);
                    if n_rows != n_queries || width == 0 {
                        return Err(PyValueError::new_err(
                            "query_neighbors must have a row of neighbor indices for each sample query",
                        ));
                    }
                    let ids: Vec<i32> = neighbors.as_array().iter().copied().collect();
                    if ids.iter().any(|&idx| idx >= n_points as i32 || idx < -1) {
                        return Err(PyValueError::new_err(
                            "query_neighbors holds indices beyond the indexed data",
                        ));
                    }
                    (ids, width)
                } else {
                    (Vec::new(), 0)
                };
                let mut options = QuerySampleOptions::default();
                let mut sq4_rank = None;
                if let Some(dict) = query_sample_options {
                    for (key, value) in dict.iter() {
                        let key: String = key.extract()?;
                        let value: usize = value.extract()?;
                        match key.as_str() {
                            "sq4_rank" => {
                                if !mips || bits != Some(4) || n_queries == 0 || !matches!(value, 1 | 8)
                                    || (value == 8 && !(8..=512).contains(&dim)) {
                                    return Err(PyValueError::new_err(
                                        "sq4_rank requires MIPS SQ4 and nonempty queries (1, or 8 for 8..=512 features)",
                                    ));
                                }
                                sq4_rank = Some(value);
                            }
                            _ if width == 0 => return Err(PyValueError::new_err(
                                "graph and tree options require query_neighbors",
                            )),
                            "edges" => options.edges = value,
                            "pivots" => options.pivots = value,
                            "candidates" => options.candidates = value,
                            "tree_leaf_size" => options.tree_leaf_size = value,
                            "tree_entries" => options.tree_entries = value,
                            "tree_ranks" => options.tree_ranks = value,
                            other => {
                                return Err(PyValueError::new_err(format!(
                                    "Unknown query_sample_options key: {other}"
                                )))
                            }
                        }
                    }
                }
                let query_aware_sq4 = query_aware_sq4 || sq4_rank.is_some();
                if query_aware_sq4 && n_queries == 0 {
                    return Err(PyValueError::new_err("query_aware_sq4 requires a nonempty query_sample"));
                }
                // For calibration alone, retain just the rows the fitter reads.
                let step = if width == 0 { n_queries.div_ceil(4096) } else { 1 };
                let sample_view = sample.as_array().slice_axis_move(
                    numpy::ndarray::Axis(0), numpy::ndarray::Slice::new(0, None, step as isize),
                );
                let queries = install_in_pool(thread_pool.as_ref(), || {
                    owned_rows_padded(sample_view, normalize_cosine, usize::from(mips))
                });
                if query_aware_sq4 && queries.iter().any(|x| !x.is_finite()) {
                    return Err(PyValueError::new_err("query_aware_sq4 requires finite sample queries"));
                }
                Some(OwnedQuerySample {
                    queries, neighbors, n_queries: n_queries.div_ceil(step), width, options,
                    query_aware_sq4, sq4_rank,
                })
            }
        };

        let breadth_first_batch_width = match tree_build_strategy {
            "auto" | "breadth_first" => Some(tree_batch_width),
            "depth_first" => None,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unknown tree_build_strategy: {other}; expected 'auto', 'depth_first', or 'breadth_first'"
                )));
            }
        };
        if breadth_first_batch_width.is_some_and(|width| !(1..=8).contains(&width)) {
            return Err(PyValueError::new_err(
                "tree_batch_width must be in 1..=8 for breadth-first construction",
            ));
        }

        if graph_only {
            let build = |values: &[f32]| {
                Self::build_graph(
                    values,
                    n_points,
                    dim,
                    parsed_metric,
                    normalize_cosine,
                    direct_cosine,
                    n_neighbors,
                    n_trees,
                    leaf_size,
                    max_candidates,
                    single_pass_candidates,
                    candidate_cap_multiplier,
                    degree_weighting,
                    initial_single_pass_rounds,
                    adaptive_handoff,
                    n_iters,
                    delta,
                    random_state.unwrap_or(42),
                    verbose,
                    breadth_first_batch_width,
                    progressive,
                )
            };
            let index_data = if data.is_c_contiguous() && (!normalize_cosine || input_normalized) {
                let data_slice = data.as_slice()?;
                install_in_pool(thread_pool.as_ref(), || build(data_slice))
            } else {
                let view = data.as_array();
                let normalize_rows = normalize_cosine && !input_normalized;
                let temporary = install_in_pool(thread_pool.as_ref(), || owned_rows(view, normalize_rows));
                install_in_pool(thread_pool.as_ref(), || build(&temporary))
            }?;

            return Ok(Self {
                n_points,
                dim,
                normalize: normalize_cosine,
                mips: false,
                n_neighbors,
                index_data,
                query_scratch: Mutex::new(Vec::new()),
                thread_pool,
                n_jobs,
                args,
            });
        }

        let (index_dim, mips_norm2) = if mips { (dim + 1, Some(0.0)) } else { (dim, None) };
        // The builder sees only squared L2 after the MIPS transform.
        // Preserve the old auto threshold on the augmented dimension.
        let progressive = if mips && progressive == ProgressiveBuild::Auto
            && index_dim < rinnd_core::nndescent::progressive::MIN_DIMENSION
        {
            ProgressiveBuild::Never
        } else {
            progressive
        };
        // Search-capable indexes own their input after construction.
        let (data_vec, mips_norm2): (Vec<f32>, Option<f32>) = if mips_norm2.is_some() {
            let view = data.as_array();
            let (augmented, norm2) = install_in_pool(thread_pool.as_ref(), || mips_augment(view));
            (augmented, Some(norm2))
        } else {
            let view = data.as_array();
            let normalize_rows = normalize_cosine && !input_normalized;
            (install_in_pool(thread_pool.as_ref(), || owned_rows(view, normalize_rows)), None)
        };

        let retain_fp32_data = retain_fp32_data.unwrap_or_else(|| {
            // Preserve legacy behavior: FP32 data was released only when both
            // trees were quantized and the constructor rerank width was zero.
            !quantize_trees || quantized_rerank_width > 0
        });

        // Build index based on metric
        let index_data = install_in_pool(thread_pool.as_ref(), || {
            Self::build_index(
                data_vec,
                n_points,
                index_dim,
                parsed_metric,
                normalize_cosine,
                direct_cosine,
                quantized_encoding,
                quantized_candidate_width,
                quantized_rerank_width,
                quantize_trees,
                retain_fp32_data,
                n_neighbors,
                n_trees,
                search_tree_leaf_budget,
                leaf_size,
                max_candidates,
                single_pass_candidates,
                candidate_cap_multiplier,
                degree_weighting,
                initial_single_pass_rounds.unwrap_or(0),
                adaptive_handoff.unwrap_or(false),
                n_iters,
                delta,
                random_state.unwrap_or(42),
                diversify_prob,
                pruning_degree_multiplier,
                verbose,
                breadth_first_batch_width,
                sq_options,
                owned_sample,
                mips_norm2,
                diversify_relax,
                vertex_order,
                progressive,
                search_tree_leaf_size,
            )
        })?;
        let index_data = match mips_norm2 {
            Some(norm2) => Box::new(MipsIndex { inner: index_data, dim, norm2 }) as Box<dyn AnyIndex>,
            None => index_data,
        };

        Ok(Self {
            n_points,
            dim,
            normalize: normalize_cosine,
            mips,
            n_neighbors,
            index_data,
            query_scratch: Mutex::new(vec![0.0; dim]),
            thread_pool,
            n_jobs,
            args,
        })
    }

    /// Find the approximate nearest neighbors of each query point.
    ///
    /// The index is prepared (see :meth:`prepare`) first if it hasn't been.
    ///
    /// Parameters
    /// ----------
    /// query_data : numpy.ndarray of float32 or scipy sparse matrix, shape (n_queries, n_features)
    ///     The points to find nearest neighbors for. Sparse queries are
    ///     accepted only by an index built from sparse data.
    /// k : int, default=10
    ///     The number of neighbors to return for each query.
    /// epsilon : float, default=0.1
    ///     How far beyond the current k-th nearest candidate the search
    ///     explores: 0.0 is the fastest and least accurate, and larger values
    ///     (0.2 or 0.3, say) give more accurate but slower searches.
    ///
    /// Returns
    /// -------
    /// indices : numpy.ndarray of int32, shape (n_queries, k)
    ///     The indices (into the indexed data) of each query's neighbors,
    ///     nearest first.
    /// distances : numpy.ndarray of float32, shape (n_queries, k)
    ///     The distances from each query to its neighbors.
    #[pyo3(signature = (query_data, k=10, epsilon=0.1))]
    fn query<'py>(
        &self,
        py: Python<'py>,
        query_data: &Bound<'py, PyAny>,
        k: usize,
        epsilon: f32,
    ) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
        self.ensure_search_enabled()?;
        if let Some(queries) = self.sparse_queries(query_data)? {
            let n_queries = queries.n_rows();
            let (indices, distances) = py.detach(|| {
                self.install(|| self.index_data.query_sparse(&queries, k, epsilon))
            })?;
            let indices_2d = PyArray1::from_vec(py, indices).reshape([n_queries, k])?;
            let distances_2d = PyArray1::from_vec(py, distances).reshape([n_queries, k])?;
            return Ok((indices_2d, distances_2d));
        }
        let query_data: PyReadonlyArray2<f32> = query_data
            .extract()
            .map_err(|error| argument_extraction_error(py, "query_data", error))?;
        let shape = query_data.shape();
        let n_queries = shape[0];
        let query_dim = shape[1];

        if query_dim != self.dim {
            return Err(PyValueError::new_err(format!(
                "Query dimension {} does not match data dimension {}",
                query_dim, self.dim
            )));
        }

        let mut query_vec: Vec<f32> = if query_data.is_c_contiguous() {
            query_data.as_slice().unwrap().to_vec()
        } else {
            let mut vec = Vec::with_capacity(n_queries * query_dim);
            for i in 0..n_queries {
                for j in 0..query_dim {
                    vec.push(*query_data.get([i, j]).unwrap());
                }
            }
            vec
        };

        if self.normalize {
            normalize_rows_inplace(&mut query_vec, query_dim);
        }

        let (indices, distances) = py.detach(|| {
            self.install(|| self.index_data.query(&query_vec, n_queries, k, epsilon))
        });

        // Create 2D arrays directly
        let indices_arr = PyArray1::from_vec(py, indices);
        let distances_arr = PyArray1::from_vec(py, distances);

        let indices_2d = indices_arr.reshape([n_queries, k])?;
        let distances_2d = distances_arr.reshape([n_queries, k])?;

        Ok((indices_2d, distances_2d))
    }

    /// Find approximate nearest neighbors with a quantized index, choosing the
    /// search widths per call.
    ///
    /// An index built with SQ8, SQ4 or rotated SQ4 searches with
    /// compact codes of the data, keeping the ``candidate_width`` best
    /// candidates it finds; the best ``rerank_width`` of those are then
    /// rescored with exact distances, and the nearest ``k`` returned.
    /// With neither width given, the widths are those :meth:`query` uses
    /// (by default ``candidate_width=2 * k``, every candidate reranked).
    /// Batches of queries are searched in parallel.
    ///
    /// Set ``rerank_width`` to get exact distances: with ``rerank_width=0``
    /// nothing is reranked, and the distances returned are the approximate,
    /// squared-scale distances computed from the codes, with neighbors in
    /// the order of those approximate distances.
    ///
    /// Parameters
    /// ----------
    /// query_data : numpy.ndarray of float32, shape (n_queries, n_features)
    ///     The points to find nearest neighbors for.
    /// k : int, default=10
    ///     The number of neighbors to return for each query.
    /// epsilon : float, default=0.1
    ///     How far beyond the current worst candidate the search explores, as
    ///     in :meth:`query`. With quantization ``candidate_width`` is usually
    ///     the more useful control, and small values of ``epsilon`` suffice.
    /// candidate_width : int, optional
    ///     The number of candidates the search keeps. Larger values give more
    ///     accurate but slower searches. Must be at least ``k``; 0 means
    ///     ``max(k, rerank_width)``.
    /// rerank_width : int, optional
    ///     How many of the best candidates to rerank with exact distances,
    ///     between ``k`` and ``candidate_width``. By default every candidate
    ///     is reranked when ``candidate_width`` is given. 0 skips reranking
    ///     (see above).
    /// expansion_budget : int, optional
    ///     For SQ4 and SQ8, expand at most this many graph vertices per
    ///     query. This positive keyword-only limit replaces ``epsilon``.
    ///     Very small budgets can find fewer than ``k`` neighbors, leaving
    ///     indices of -1. Reranking is not affected.
    ///
    /// Returns
    /// -------
    /// indices : numpy.ndarray of int32, shape (n_queries, k)
    ///     The indices of each query's neighbors, nearest first.
    /// distances : numpy.ndarray of float32, shape (n_queries, k)
    ///     The distances from each query to its neighbors.
    #[pyo3(signature = (query_data, k=10, epsilon=0.1, candidate_width=None, rerank_width=None, *, expansion_budget=None))]
    fn query_quantized<'py>(
        &self,
        py: Python<'py>,
        query_data: PyReadonlyArray2<f32>,
        k: usize,
        epsilon: f32,
        candidate_width: Option<usize>,
        rerank_width: Option<usize>,
        expansion_budget: Option<usize>,
    ) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
        self.ensure_search_enabled()?;
        let (candidate_width, rerank_width) = self.resolve_quantized_widths(k, candidate_width, rerank_width);
        validate_quantized_widths(k, candidate_width, rerank_width)?;
        let expansion_budget = self.validate_expansion_budget(expansion_budget)?;
        let shape = query_data.shape();
        let n_queries = shape[0];
        let query_dim = shape[1];
        if query_dim != self.dim {
            return Err(PyValueError::new_err(format!(
                "Query dimension {} does not match data dimension {}",
                query_dim, self.dim
            )));
        }

        let mut query_vec: Vec<f32> = if query_data.is_c_contiguous() {
            query_data.as_slice().unwrap().to_vec()
        } else {
            let mut vec = Vec::with_capacity(n_queries * query_dim);
            for i in 0..n_queries {
                for j in 0..query_dim {
                    vec.push(*query_data.get([i, j]).unwrap());
                }
            }
            vec
        };
        if self.normalize {
            normalize_rows_inplace(&mut query_vec, query_dim);
        }

        let (indices, distances) = py.detach(|| {
            self.install(|| {
                self.index_data.query_quantized_widths(
                    &query_vec,
                    n_queries,
                    k,
                    epsilon,
                    candidate_width,
                    rerank_width,
                    expansion_budget,
                )
            })
        })?;
        let indices_arr = PyArray1::from_vec(py, indices).reshape([n_queries, k])?;
        let distances_arr = PyArray1::from_vec(py, distances).reshape([n_queries, k])?;
        Ok((indices_arr, distances_arr))
    }

    /// Find the approximate nearest neighbors of a single query point.
    ///
    /// Equivalent to ``query(query[None, :], k, epsilon)`` for one point, but
    /// with less overhead, which matters when answering queries one at a
    /// time.
    ///
    /// Parameters
    /// ----------
    /// query : numpy.ndarray of float32, shape (n_features,)
    ///     The point to find nearest neighbors for. An index built from
    ///     sparse data also takes a sparse matrix of shape (1, n_features).
    /// k : int, default=10
    ///     The number of neighbors to return.
    /// epsilon : float, default=0.1
    ///     The search's exploration, as in :meth:`query`.
    ///
    /// Returns
    /// -------
    /// indices : numpy.ndarray of int32, shape (k,)
    ///     The indices of the neighbors, nearest first.
    /// distances : numpy.ndarray of float32, shape (k,)
    ///     The distances to the neighbors.
    #[pyo3(signature = (query, k=10, epsilon=0.1))]
    fn query_one<'py>(
        &self,
        py: Python<'py>,
        query: &Bound<'py, PyAny>,
        k: usize,
        epsilon: f32,
    ) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
        self.ensure_search_enabled()?;
        if let Some((indices, distances)) = self.sparse_query_one(py, query, k, epsilon)? {
            return Ok((PyArray1::from_vec(py, indices), PyArray1::from_vec(py, distances)));
        }
        let query: numpy::PyReadonlyArray1<f32> =
            query.extract().map_err(|error| argument_extraction_error(py, "query", error))?;
        let (indices, distances) = self.run_single_query(py, query, |q| {
            self.index_data.query_one(q, k, epsilon)
        })?;

        let idx = PyArray1::from_vec(py, indices);
        let dist = PyArray1::from_vec(py, distances);
        Ok((idx, dist))
    }

    /// Find the approximate nearest neighbors of a single query point,
    /// returning only their indices.
    ///
    /// Like :meth:`query_one`, without creating a distances array.
    ///
    /// Parameters
    /// ----------
    /// query : numpy.ndarray of float32, shape (n_features,)
    ///     The point to find nearest neighbors for.
    ///     An index built from sparse data also takes a sparse matrix of shape
    ///     (1, n_features).
    /// k : int, default=10
    ///     The number of neighbors to return.
    /// epsilon : float, default=0.1
    ///     The search's exploration, as in :meth:`query`.
    ///
    /// Returns
    /// -------
    /// indices : numpy.ndarray of int32, shape (k,)
    ///     The indices of the neighbors, nearest first.
    #[pyo3(signature = (query, k=10, epsilon=0.1))]
    fn query_one_indices<'py>(
        &self,
        py: Python<'py>,
        query: &Bound<'py, PyAny>,
        k: usize,
        epsilon: f32,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        self.ensure_search_enabled()?;
        if let Some((indices, _)) = self.sparse_query_one(py, query, k, epsilon)? {
            return Ok(PyArray1::from_vec(py, indices));
        }
        let query: numpy::PyReadonlyArray1<f32> =
            query.extract().map_err(|error| argument_extraction_error(py, "query", error))?;
        let indices = self.run_single_query(py, query, |q| {
            self.index_data.query_one_indices(q, k, epsilon)
        })?;
        Ok(PyArray1::from_vec(py, indices))
    }

    /// Find the approximate nearest neighbors of a single query point with a
    /// quantized index, returning only their indices.
    ///
    /// The single-query counterpart of :meth:`query_quantized`.
    ///
    /// Parameters
    /// ----------
    /// query : numpy.ndarray of float32, shape (n_features,)
    ///     The point to find nearest neighbors for.
    /// k : int, default=10
    ///     The number of neighbors to return.
    /// epsilon : float, default=0.1
    ///     The search's exploration, as in :meth:`query`.
    /// candidate_width : int, optional
    ///     The number of candidates the search keeps, as in
    ///     :meth:`query_quantized`.
    /// rerank_width : int, optional
    ///     How many candidates to rerank, as in :meth:`query_quantized`.
    /// expansion_budget : int, optional
    ///     For SQ4 and SQ8, expand at most this many graph vertices per
    ///     query. This positive keyword-only limit replaces ``epsilon``.
    ///     Very small budgets can find fewer than ``k`` neighbors, leaving
    ///     indices of -1. Reranking is not affected.
    ///
    /// Returns
    /// -------
    /// indices : numpy.ndarray of int32, shape (k,)
    ///     The indices of the neighbors, nearest first.
    #[pyo3(signature = (query, k=10, epsilon=0.1, candidate_width=None, rerank_width=None, *, expansion_budget=None))]
    fn query_one_indices_quantized<'py>(
        &self,
        py: Python<'py>,
        query: numpy::PyReadonlyArray1<f32>,
        k: usize,
        epsilon: f32,
        candidate_width: Option<usize>,
        rerank_width: Option<usize>,
        expansion_budget: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        self.ensure_search_enabled()?;
        let (candidate_width, rerank_width) = self.resolve_quantized_widths(k, candidate_width, rerank_width);
        validate_quantized_widths(k, candidate_width, rerank_width)?;
        let expansion_budget = self.validate_expansion_budget(expansion_budget)?;
        let indices = self.run_single_query(py, query, |q| {
            self.index_data.query_one_quantized_indices(q, k, epsilon, candidate_width, rerank_width, expansion_budget)
        })??;
        Ok(PyArray1::from_vec(py, indices))
    }

    /// Return an unordered set of IDs from a dense SQ index with FP16 rows.
    ///
    /// Search for ``candidate_width`` candidates. Keep the best ``keep_approximate``
    /// SQ matches without reranking them, then fill the remaining slots by FP16
    /// distance. Zero reranks the full shortlist. A positive value can change
    /// membership. Values up to ``k`` are allowed. Missing IDs are padded with -1.
    /// Use ``query_one_indices_quantized`` when nearest-first order matters.
    #[pyo3(signature = (query, k, candidate_width, *, keep_approximate=0, epsilon=0.1, expansion_budget=None))]
    fn query_one_indices_quantized_unordered<'py>(
        &self,
        py: Python<'py>,
        query: numpy::PyReadonlyArray1<f32>,
        k: usize,
        candidate_width: usize,
        keep_approximate: usize,
        epsilon: f32,
        expansion_budget: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray1<i32>>> {
        self.ensure_search_enabled()?;
        if k == 0 || candidate_width < k || keep_approximate > k {
            return Err(PyValueError::new_err(
                "require k > 0 and keep_approximate <= k <= candidate_width",
            ));
        }
        let budget = self.validate_expansion_budget(expansion_budget)?;
        let indices = self.run_single_query(py, query, |q| {
            self.index_data.query_one_unordered_fp16(
                q, k, epsilon, candidate_width, keep_approximate, budget,
            )
        })??;
        Ok(PyArray1::from_vec(py, indices))
    }

    /// Find the approximate nearest neighbors of a single query point with a
    /// quantized index, on the calling thread.
    ///
    /// The single-query counterpart of :meth:`query_quantized`; like
    /// :meth:`query_one_indices_quantized`, but also returning distances.
    ///
    /// Parameters
    /// ----------
    /// query : numpy.ndarray of float32, shape (n_features,)
    ///     The point to find nearest neighbors for.
    /// k : int, default=10
    ///     The number of neighbors to return.
    /// epsilon : float, default=0.1
    ///     The search's exploration, as in :meth:`query`.
    /// candidate_width : int, optional
    ///     The number of candidates the search keeps, as in
    ///     :meth:`query_quantized`.
    /// rerank_width : int, optional
    ///     How many candidates to rerank, as in :meth:`query_quantized`.
    /// expansion_budget : int, optional
    ///     For SQ4 and SQ8, expand at most this many graph vertices per
    ///     query. This positive keyword-only limit replaces ``epsilon``.
    ///     Very small budgets can find fewer than ``k`` neighbors, leaving
    ///     indices of -1. Reranking is not affected.
    ///
    /// Returns
    /// -------
    /// indices : numpy.ndarray of int32, shape (k,)
    ///     The indices of the neighbors, nearest first.
    /// distances : numpy.ndarray of float32, shape (k,)
    ///     The distances to the neighbors.
    #[pyo3(signature = (query, k=10, epsilon=0.1, candidate_width=None, rerank_width=None, *, expansion_budget=None))]
    fn query_one_quantized<'py>(
        &self,
        py: Python<'py>,
        query: numpy::PyReadonlyArray1<f32>,
        k: usize,
        epsilon: f32,
        candidate_width: Option<usize>,
        rerank_width: Option<usize>,
        expansion_budget: Option<usize>,
    ) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<f32>>)> {
        self.ensure_search_enabled()?;
        let (candidate_width, rerank_width) = self.resolve_quantized_widths(k, candidate_width, rerank_width);
        validate_quantized_widths(k, candidate_width, rerank_width)?;
        let expansion_budget = self.validate_expansion_budget(expansion_budget)?;
        let (ids, distances) = self.run_single_query(py, query, |q| {
            self.index_data.query_one_quantized_widths(q, k, epsilon, candidate_width, rerank_width, expansion_budget)
        })??;
        Ok((PyArray1::from_vec(py, ids), PyArray1::from_vec(py, distances)))
    }

    /// The search graph, in compressed sparse row form.
    ///
    /// A tuple ``(indptr, indices, min_distance)``: the neighbors of point
    /// ``i`` in the search graph are ``indices[indptr[i]:indptr[i + 1]]``, and
    /// ``min_distance`` is the smallest nonzero distance between the graph's
    /// neighbors. Building it prepares the index if needed.
    #[getter]
    fn search_graph<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray1<i32>>, Bound<'py, PyArray1<i32>>, f32)> {
        self.ensure_search_enabled()?;
        let (graph, min_distance) = py.detach(|| {
            self.install(|| {
                (
                    self.index_data.search_graph_original_order(),
                    self.index_data.search_graph_min_distance(),
                )
            })
        });
        Ok((
            PyArray1::from_vec(py, graph.indptr),
            PyArray1::from_vec(py, graph.indices),
            min_distance,
        ))
    }

    /// Memory used by the index, and how the data is stored for searching.
    ///
    /// Returns
    /// -------
    /// info : dict
    ///     Includes ``'encoding'`` (such as 'fp32' or 'sq8_affine'),
    ///     ``'sq_kernel'`` (the detected dot product kernel on SQ indexes),
    ///     ``'allocated_bytes'`` (the search data and graph) and
    ///     ``'bytes_per_vector'``, along with a breakdown by component.
    fn storage_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (encoding, code_bytes, metadata_bytes, retained_fp32_bytes, encode_seconds) =
            self.index_data.storage_info();
        let info = PyDict::new(py);
        info.set_item("encoding", encoding)?;
        if let Some(kernel) = self.index_data.sq_kernel() {
            info.set_item("sq_kernel", format!("{kernel:?}"))?;
        }
        info.set_item("graph_only", !self.index_data.search_enabled())?;
        info.set_item("graph_bytes", code_bytes + metadata_bytes)?;
        info.set_item("code_bytes", code_bytes)?;
        info.set_item("metadata_bytes", metadata_bytes)?;
        info.set_item("retained_fp32_bytes", retained_fp32_bytes)?;
        info.set_item("encode_seconds", encode_seconds)?;
        let (
            tree_code_bytes,
            tree_scale_bytes,
            tree_offset_bytes,
            tree_topology_bytes,
            hypothetical_releasable_fp32_tree_bytes,
            released_fp32_tree_bytes,
        ) = self.index_data.quantized_tree_storage_info();
        info.set_item("tree_code_bytes", tree_code_bytes)?;
        info.set_item("tree_scale_bytes", tree_scale_bytes)?;
        info.set_item("tree_offset_bytes", tree_offset_bytes)?;
        info.set_item("tree_topology_bytes", tree_topology_bytes)?;
        info.set_item(
            "hypothetical_releasable_fp32_tree_bytes",
            hypothetical_releasable_fp32_tree_bytes,
        )?;
        info.set_item("released_fp32_tree_bytes", released_fp32_tree_bytes)?;
        info.set_item(
            "released_fp32_data_bytes",
            self.index_data.released_fp32_data_bytes(),
        )?;
        let retained_fp32_tree_topology_bytes = self.index_data.retained_fp32_tree_topology_bytes();
        info.set_item(
            "retained_fp32_tree_topology_bytes",
            retained_fp32_tree_topology_bytes,
        )?;
        let allocated_bytes = code_bytes
            + metadata_bytes
            + retained_fp32_bytes
            + retained_fp32_tree_topology_bytes
            + tree_code_bytes
            + tree_scale_bytes
            + tree_offset_bytes
            + tree_topology_bytes;
        info.set_item("allocated_bytes", allocated_bytes)?;
        info.set_item(
            "bytes_per_vector",
            allocated_bytes as f64 / self.n_points as f64,
        )?;
        Ok(info)
    }

    /// Build the structures needed to search the index.
    ///
    /// This builds the search graph and search tree and lays out the data
    /// for searching. It is done automatically by the first query; call it
    /// explicitly to keep that time out of query timings. Calling it again
    /// does nothing.
    fn prepare(&self, py: Python<'_>) -> PyResult<()> {
        self.ensure_search_enabled()?;
        py.detach(|| self.install(|| self.index_data.prepare()));
        Ok(())
    }

    /// Support for ``pickle`` and ``copy``. A search index is prepared
    /// first (see ``prepare``), so an unpickled index answers queries at
    /// once. Pickles load on any machine, but only in a rinnd version with
    /// the same pickle format.
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyBytes>,))> {
        let py = slf.py();
        let this = slf.borrow();
        let index: &PyNNDescent = &this;
        let state = py.detach(|| index.pickle_state())?;
        let restore = slf.get_type().getattr("_from_pickle")?;
        Ok((restore, (PyBytes::new(py, &state),)))
    }

    /// Rebuild an index from the state ``__reduce__`` pickles.
    #[classmethod]
    fn _from_pickle(_cls: &Bound<'_, PyType>, py: Python<'_>, state: &[u8]) -> PyResult<Self> {
        py.detach(|| Self::from_pickle_state(state))
    }

    // Constructor arguments, kept as read-only attributes as pynndescent keeps
    // them (see `ConstructorArgs`).
    /// The `metric` the index was built with, as given.
    #[getter]
    fn metric(&self) -> &str {
        &self.args.metric
    }
    /// The `n_neighbors` the index was built with.
    #[getter]
    fn n_neighbors(&self) -> usize {
        self.n_neighbors
    }
    /// Number of features of the indexed data.
    #[getter]
    fn dim(&self) -> usize {
        self.dim
    }
    /// The `n_jobs` the index was built with.
    #[getter]
    fn n_jobs(&self) -> Option<isize> {
        self.n_jobs
    }
    /// Number of random projection trees the build used (resolved from ``n_trees=None``).
    #[getter]
    fn n_trees(&self) -> usize {
        self.args.n_trees.unwrap_or_else(|| default_n_trees(self.n_points))
    }
    /// The ``search_tree_leaf_budget`` argument the index was built with.
    #[getter]
    fn search_tree_leaf_budget(&self) -> usize {
        self.args.search_tree_leaf_budget
    }
    /// The ``leaf_size`` argument the index was built with.
    #[getter]
    fn leaf_size(&self) -> Option<usize> {
        self.args.leaf_size
    }
    /// The ``max_candidates`` argument the index was built with.
    #[getter]
    fn max_candidates(&self) -> Option<usize> {
        self.args.max_candidates
    }
    /// Maximum number of NN-descent iterations the build used (resolved from ``n_iters=None``).
    #[getter]
    fn n_iters(&self) -> usize {
        self.args.n_iters.unwrap_or_else(|| NNDescentBuilder::default_n_iters(self.n_points))
    }
    /// The ``delta`` argument the index was built with.
    #[getter]
    fn delta(&self) -> f64 {
        self.args.delta
    }
    /// The ``random_state`` argument the index was built with.
    #[getter]
    fn random_state(&self) -> Option<u64> {
        self.args.random_state
    }
    /// The ``diversify_prob`` argument the index was built with.
    #[getter]
    fn diversify_prob(&self) -> f64 {
        self.args.diversify_prob
    }
    /// The ``pruning_degree_multiplier`` argument, under pynndescent's attribute name.
    #[getter]
    fn prune_degree_multiplier(&self) -> f64 {
        self.args.prune_degree_multiplier
    }
    /// The ``verbose`` argument the index was built with.
    #[getter]
    fn verbose(&self) -> bool {
        self.args.verbose
    }
    /// The ``normalize`` argument the index was built with.
    #[getter]
    fn normalize(&self) -> bool {
        self.args.normalize
    }
    /// The ``cosine_distance_mode`` argument the index was built with.
    #[getter]
    fn cosine_distance_mode(&self) -> &str {
        &self.args.cosine_distance_mode
    }
    /// The ``quantized_candidate_width`` argument the index was built with.
    #[getter]
    fn quantized_candidate_width(&self) -> usize {
        self.args.quantized_candidate_width
    }
    /// The ``quantized_rerank_width`` argument the index was built with.
    #[getter]
    fn quantized_rerank_width(&self) -> usize {
        self.args.quantized_rerank_width
    }
    /// The ``tree_quantization`` argument the index was built with.
    #[getter]
    fn tree_quantization(&self) -> &str {
        &self.args.tree_quantization
    }
    /// The ``retain_fp32_data`` argument the index was built with.
    #[getter]
    fn retain_fp32_data(&self) -> Option<bool> {
        self.args.retain_fp32_data
    }
    /// The ``input_normalized`` argument the index was built with.
    #[getter]
    fn input_normalized(&self) -> bool {
        self.args.input_normalized
    }
    /// The ``graph_only`` argument the index was built with.
    #[getter]
    fn graph_only(&self) -> bool {
        self.args.graph_only
    }
    /// The ``tree_build_strategy`` argument the index was built with.
    #[getter]
    fn tree_build_strategy(&self) -> &str {
        &self.args.tree_build_strategy
    }
    /// The ``tree_batch_width`` argument the index was built with.
    #[getter]
    fn tree_batch_width(&self) -> usize {
        self.args.tree_batch_width
    }
    /// The ``quantization`` argument the index was built with.
    #[getter]
    fn quantization(&self) -> Option<&str> {
        self.args.quantization.as_deref()
    }
    /// The ``rerank_precision`` argument the index was built with.
    #[getter]
    fn rerank_precision(&self) -> &str {
        &self.args.rerank_precision
    }
    /// The ``quantization_clip`` argument the index was built with.
    #[getter]
    fn quantization_clip(&self) -> Option<f64> {
        self.args.quantization_clip
    }
    /// The ``diversify_alpha`` argument the index was built with.
    #[getter]
    fn diversify_alpha(&self) -> f64 {
        self.args.diversify_alpha
    }
    /// The ``vertex_order`` argument the index was built with.
    #[getter]
    fn vertex_order(&self) -> &str {
        &self.args.vertex_order
    }
    /// The ``search_tree_leaf_size`` argument the index was built with.
    #[getter]
    fn search_tree_leaf_size(&self) -> Option<usize> {
        self.args.search_tree_leaf_size
    }
    /// The ``single_pass_candidates`` argument the index was built with.
    #[getter]
    fn single_pass_candidates(&self) -> bool {
        self.args.single_pass_candidates
    }
    /// The ``candidate_cap_multiplier`` argument the index was built with.
    #[getter]
    fn candidate_cap_multiplier(&self) -> f64 {
        self.args.candidate_cap_multiplier
    }
    /// The ``initial_single_pass_rounds`` argument the index was built with.
    #[getter]
    fn initial_single_pass_rounds(&self) -> Option<usize> {
        self.args.initial_single_pass_rounds
    }
    /// The ``adaptive_handoff`` argument the index was built with.
    #[getter]
    fn adaptive_handoff(&self) -> Option<bool> {
        self.args.adaptive_handoff
    }
    /// The ``mips_entry_points`` argument the index was built with.
    #[getter]
    fn mips_entry_points(&self) -> usize {
        self.args.mips_entry_points
    }
    /// The ``degree_weighting`` argument the index was built with.
    #[getter]
    fn degree_weighting(&self) -> bool {
        self.args.degree_weighting
    }
    /// The ``query_aware_sq4`` argument the index was built with.
    #[getter]
    fn query_aware_sq4(&self) -> bool {
        self.args.query_aware_sq4
    }
    /// The ``quantization_dims`` argument the index was built with.
    #[getter]
    fn quantization_dims<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        Ok(match self.args.quantization_dims {
            None => None,
            Some(QuantizationDims::Count(count)) => Some(count.into_pyobject(py)?.into_any()),
            Some(QuantizationDims::Fraction(fraction)) => Some(fraction.into_pyobject(py)?.into_any()),
        })
    }

    /// The ``query_sample_options`` argument the index was built with.
    #[getter]
    fn query_sample_options<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(options) = &self.args.query_sample_options else { return Ok(None) };
        let dict = PyDict::new(py);
        for (key, value) in options {
            dict.set_item(key, value)?;
        }
        Ok(Some(dict))
    }

    /// The ``progressive_build`` argument the index was built with.
    #[getter]
    fn progressive_build<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        Ok(match &self.args.progressive_build {
            None => None,
            Some(ProgressiveBuildArg::Flag(flag)) => Some(flag.into_pyobject(py)?.to_owned().into_any()),
            Some(ProgressiveBuildArg::Name(name)) => Some(name.into_pyobject(py)?.into_any()),
        })
    }

    /// Whether the index has been prepared for searching.
    #[getter]
    fn is_prepared(&self) -> bool {
        self.index_data.is_prepared()
    }

    /// The approximate k-nearest neighbor graph of the indexed data.
    ///
    /// A tuple ``(indices, distances)`` of arrays of shape
    /// ``(n_samples, n_neighbors)``: row ``i`` holds the indices of point
    /// ``i``'s nearest neighbors (not including ``i`` itself), nearest
    /// first, and the distances to them. Not available with
    /// ``metric='mips'``.
    #[getter]
    fn neighbor_graph<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
        if self.mips {
            // The graph holds euclidean neighbours of the augmented points, whose
            // distances |x' - y'|^2 = 2 M^2 - 2 <x, y> - 2 a_x a_y depend on the
            // appended features a; it is not an inner-product k-NN graph.
            return Err(PyNotImplementedError::new_err(
                "metric='mips' indexes have no inner-product neighbor graph; query the index with its data for one",
            ));
        }
        self.stored_neighbor_graph(py)
    }

    /// Benchmark access to the actual construction graph. For MIPS these
    /// neighbors live in augmented Euclidean space, even after adaptation.
    #[cfg(feature = "bench-internals")]
    #[getter]
    fn _construction_graph<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
        self.stored_neighbor_graph(py)
    }

    /// Replay entry selection on this exact graph, tree and physical order.
    /// Changing search precision refits codes with default clipping. Return
    /// separate encoding and selection times. Constructor timings stay fixed.
    #[cfg(feature = "bench-internals")]
    fn _replay_mips_search(&mut self, bits: u32, entries: usize) -> PyResult<(f64, f64)> {
        let index = &mut self.index_data;
        install_in_pool(self.thread_pool.as_ref(), || index.replay_mips_search(bits, entries))
    }

    /// Re-encode on a fixed graph, optionally crossing fitted ranges between indexes.
    #[cfg(feature = "bench-internals")]
    #[pyo3(signature = (clip=0.003, ranges=None, moments=None, passes=0, stable=false, factors=None, batched=false))]
    fn _refit_mips_sq4(
        &mut self, clip: f32, ranges: Option<MipsPair>, moments: Option<MipsPair>, passes: usize,
        stable: bool, factors: Option<Vec<Vec<f32>>>, batched: bool,
    ) -> PyResult<(f64, MipsPair)> {
        let fit = MipsFit { clip, ranges, moments, passes, factors: factors.unwrap_or_default(), batched };
        let index = &mut self.index_data;
        install_in_pool(self.thread_pool.as_ref(), || index.refit_mips_sq4(&fit, stable))
    }

    /// Replace epsilon stopping with an expansion limit until the next
    /// _mips_bound(rule) call. Only affects the quantized MIPS workspace.
    #[cfg(feature = "bench-internals")]
    #[pyo3(signature = (limit, batch=1))]
    fn _mips_visits(&self, limit: usize, batch: usize) -> PyResult<()> {
        self.index_data.mips_visits(limit, batch)
    }

    /// Configure MIPS stopping, or read the previous call's expansion count,
    /// neighbor score count (excluding seeds) and progress-stop flag.
    #[cfg(feature = "bench-internals")]
    #[pyo3(signature = (rule=None, min_rate=0.0))]
    fn _mips_bound(&self, rule: Option<&str>, min_rate: f32) -> PyResult<(usize, usize, bool)> {
        if rule.is_none() && min_rate != 0.0 {
            return Err(PyValueError::new_err("min_rate requires a stopping rule"));
        }
        self.index_data.mips_bound(rule.map(|name| (name, min_rate)))
    }

    /// Time, in seconds, spent in each phase of building the index.
    ///
    /// A dict including ``'total_seconds'``; ``'nn_descent_seconds'``, the
    /// whole k-nearest neighbor graph construction, made up of
    /// ``'forest_seconds'`` (the random projection trees),
    /// ``'code_seconds'`` and ``'rescore_seconds'`` (progressive builds),
    /// ``'leaf_initialization_seconds'``, and the per-iteration lists
    /// ``'candidate_seconds'`` and ``'update_seconds'``; and, once the index
    /// is prepared, ``'search_graph_seconds'`` and ``'search_tree_seconds'``.
    /// ``'updates'`` lists the number of graph entries changed by each
    /// nearest neighbor descent iteration.
    #[getter]
    fn build_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let stats = self.index_data.build_stats();
        let result = PyDict::new(py);
        result.set_item("forest_seconds", stats.nn_descent.forest_seconds)?;
        result.set_item("progressive_bits", stats.nn_descent.progressive_bits)?;
        result.set_item("join_tile_kernel", stats.nn_descent.join_tile_kernel)?;
        result.set_item("join_tile_rows", stats.nn_descent.join_tile_rows)?;
        result.set_item("progressive_bytes", stats.nn_descent.progressive_bytes)?;
        result.set_item("approximate_width", stats.nn_descent.approximate_width)?;
        result.set_item("code_seconds", stats.nn_descent.code_seconds)?;
        result.set_item("approximate_iterations", stats.nn_descent.approximate_iterations)?;
        result.set_item("rescore_seconds", stats.nn_descent.rescore_seconds)?;
        #[cfg(feature = "bench-internals")]
        {
            let nn = &stats.nn_descent;
            result.set_item("intermediate_iterations", nn.intermediate_iterations)?;
            result.set_item("intermediate_width", nn.intermediate_width)?;
            result.set_item("intermediate_code_seconds", nn.intermediate_code_seconds)?;
            result.set_item("intermediate_rescore_seconds", nn.intermediate_rescore_seconds)?;
        }
        result.set_item("rescore_refresh", stats.nn_descent.rescore_refresh)?;
        result.set_item("degree_weighting", stats.nn_descent.degree_weighting)?;
        result.set_item("initial_single_pass_rounds", stats.nn_descent.initial_single_pass_rounds)?;
        result.set_item("adaptive_handoff", stats.nn_descent.adaptive_handoff)?;
        result.set_item("handoff_probe_seconds", stats.nn_descent.handoff_probe_seconds)?;
        result.set_item("handoff_promoted_fraction", stats.nn_descent.handoff_promoted_fraction)?;
        result.set_item("handoff_early_sq8", stats.nn_descent.handoff_early_sq8)?;
        result.set_item("handoff_stopped", stats.nn_descent.handoff_stopped)?;
        result.set_item(
            "leaf_initialization_seconds",
            stats.nn_descent.leaf_initialization_seconds,
        )?;
        result.set_item(
            "candidate_seconds",
            stats.nn_descent.candidate_seconds.clone(),
        )?;
        result.set_item("update_seconds", stats.nn_descent.update_seconds.clone())?;
        let phases = &stats.nn_descent.candidate_phases;
        let candidate_phases = PyDict::new(py);
        for (name, values) in [
            ("initialization", phases.iter().map(|phase| phase.initialization_seconds).collect::<Vec<_>>()),
            ("forward", phases.iter().map(|phase| phase.forward_seconds).collect()),
            ("reverse", phases.iter().map(|phase| phase.reverse_seconds).collect()),
            ("mark", phases.iter().map(|phase| phase.mark_seconds).collect()),
            ("release", phases.iter().map(|phase| phase.release_seconds).collect()),
        ] {
            candidate_phases.set_item(name, values)?;
        }
        result.set_item("candidate_phases", candidate_phases)?;
        result.set_item(
            "candidate_active_vertices",
            phases.iter().map(|phase| phase.active_vertices).collect::<Vec<_>>(),
        )?;
        result.set_item(
            "update_generation_seconds",
            stats.nn_descent.update_generation_seconds.clone(),
        )?;
        result.set_item(
            "update_application_seconds",
            stats.nn_descent.update_application_seconds.clone(),
        )?;
        result.set_item("join_pairs", stats.nn_descent.join_pairs.clone())?;
        result.set_item("emitted_updates", stats.nn_descent.emitted_updates.clone())?;
        result.set_item("updates", stats.nn_descent.updates.clone())?;
        result.set_item("nn_descent_seconds", stats.nn_descent.total_seconds())?;
        result.set_item("sort_seconds", stats.sort_seconds)?;
        result.set_item(
            "distance_correction_seconds",
            stats.distance_correction_seconds,
        )?;
        result.set_item("raw_graph_seconds", stats.raw_graph_seconds)?;
        result.set_item("search_graph_seconds", stats.search_graph_seconds)?;
        result.set_item("layout_seconds", stats.layout_seconds)?;
        result.set_item("search_tree_seconds", stats.search_tree_seconds)?;
        result.set_item("total_seconds", stats.total_seconds)?;
        Ok(result)
    }

    /// Export the search tree (built by ``prepare()``) in original input-ID space.
    ///
    /// Returns `(hyperplanes, offsets, children, leaf_indices)`.
    fn export_search_tree<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray2<i32>>,
        Bound<'py, PyArray1<i32>>,
    )> {
        self.ensure_search_enabled()?;
        let tree = py
            .detach(|| self.install(|| self.index_data.export_search_tree()))
            .ok_or_else(|| PyValueError::new_err("no retained search tree is available"))?;
        let children: Vec<i32> = tree.children.into_iter().flatten().collect();
        let hyperplanes =
            PyArray1::from_vec(py, tree.hyperplanes).reshape([tree.n_nodes, tree.dim])?;
        let offsets = PyArray1::from_vec(py, tree.offsets);
        let children = PyArray1::from_vec(py, children).reshape([tree.n_nodes, 2])?;
        let indices = PyArray1::from_vec(py, tree.indices);
        Ok((hyperplanes, offsets, children, indices))
    }
}

fn normalize_rows_inplace(data: &mut [f32], dim: usize) {
    if dim == 0 {
        return;
    }

    for row in data.chunks_mut(dim) {
        normalize_row(row);
    }
}

#[inline]
fn normalize_row(row: &mut [f32]) {
    // Independent lane sums vectorize; one running sum is a serial chain.
    const LANES: usize = 16;
    let mut lanes = [0.0f32; LANES];
    let mut chunks = row.chunks_exact(LANES);
    for chunk in &mut chunks {
        for (lane, &x) in lanes.iter_mut().zip(chunk) {
            *lane += x * x;
        }
    }
    let norm_sq = lanes.iter().sum::<f32>() + chunks.remainder().iter().map(|&x| x * x).sum::<f32>();
    if norm_sq <= 1e-12 {
        return;
    }
    let inv_norm = norm_sq.sqrt().recip();
    for x in row {
        *x *= inv_norm;
    }
}

/// A Rust-owned copy of `data` (any strides), each row L2-normalized when
/// `normalize`: one pass, parallel over rows (run it in the index's pool).
fn owned_rows(data: numpy::ndarray::ArrayView2<'_, f32>, normalize: bool) -> Vec<f32> {
    owned_rows_padded(data, normalize, 0)
}

// Lift MIPS queries directly into the owned copy. A second copy of a
// full learn split can otherwise cost tens of GB at high dimensions.
fn owned_rows_padded(data: numpy::ndarray::ArrayView2<'_, f32>, normalize: bool, padding: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let (n_rows, dim) = data.dim();
    // Zeroed allocations are lazily mapped, so the threads fault their own pages in.
    let mut out = vec![0.0f32; n_rows * (dim + padding)];
    if dim == 0 {
        return out;
    }
    out.par_chunks_mut(dim + padding).with_min_len(64).enumerate().for_each(|(index, row)| {
        let row = &mut row[..dim];
        let source = data.row(index);
        match source.as_slice() {
            Some(values) => row.copy_from_slice(values),
            None => row.iter_mut().zip(source.iter()).for_each(|(out, &value)| *out = value),
        }
        if normalize {
            normalize_row(row);
        }
    });
    out
}

fn validate_quantized_widths(
    k: usize,
    candidate_width: usize,
    rerank_width: usize,
) -> PyResult<()> {
    if rerank_width > 0 && rerank_width < k {
        return Err(PyValueError::new_err(format!(
            "rerank_width {rerank_width} must be zero or at least k ({k})"
        )));
    }
    if candidate_width == 0 {
        return Ok(());
    }
    if candidate_width < k {
        return Err(PyValueError::new_err(format!(
            "candidate_width {candidate_width} must be at least k ({k})"
        )));
    }
    if rerank_width > candidate_width {
        return Err(PyValueError::new_err(format!(
            "rerank_width {rerank_width} must not exceed candidate_width {candidate_width}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod thread_pool_tests {
    use super::*;

    #[test]
    fn rejects_invalid_n_jobs_values() {
        assert!(thread_pool_for_n_jobs(Some(0)).is_err());
        assert!(thread_pool_for_n_jobs(Some(-2)).is_err());
    }

    #[test]
    fn omitted_n_jobs_does_not_create_a_local_pool() {
        assert!(thread_pool_for_n_jobs(None)
            .expect("valid default")
            .is_none());
    }

    #[test]
    fn positive_n_jobs_sets_the_local_pool_size() {
        let global_threads = rayon::current_num_threads();
        let pool = thread_pool_for_n_jobs(Some(2))
            .expect("valid n_jobs")
            .expect("explicit n_jobs creates a pool");

        assert_eq!(pool.install(rayon::current_num_threads), 2);
        assert_eq!(rayon::current_num_threads(), global_threads);
    }

    #[test]
    fn minus_one_uses_available_parallelism() {
        let expected = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);
        let pool = thread_pool_for_n_jobs(Some(-1))
            .expect("valid n_jobs")
            .expect("explicit n_jobs creates a pool");

        assert_eq!(pool.install(rayon::current_num_threads), expected);
    }
}

impl PyNNDescent {
    fn install<R: Send>(&self, operation: impl FnOnce() -> R + Send) -> R {
        install_in_pool(self.thread_pool.as_ref(), operation)
    }

    fn stored_neighbor_graph<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<f32>>)> {
        let (indices, distances) = self.index_data.neighbor_graph();

        let indices_arr = PyArray1::from_vec(py, indices);
        let distances_arr = PyArray1::from_vec(py, distances);

        let indices_2d = indices_arr.reshape([self.n_points, self.n_neighbors])?;
        let distances_2d = distances_arr.reshape([self.n_points, self.n_neighbors])?;

        Ok((indices_2d, distances_2d))
    }

    /// Run a single-query search on the calling thread. One query is searched
    /// serially, so handing it to the thread pool would only add a thread
    /// switch (several microseconds) per call.
    #[inline]
    fn run_single_query<R: Send>(
        &self, py: Python<'_>, query: numpy::PyReadonlyArray1<f32>,
        operation: impl FnOnce(&[f32]) -> R + Send,
    ) -> PyResult<R> {
        let qdim = query.shape()[0];
        if qdim != self.dim {
            return Err(PyValueError::new_err(format!(
                "Query dimension {} does not match data dimension {}", qdim, self.dim
            )));
        }
        let values = query.as_slice()?;
        Ok(py.detach(|| {
            if self.normalize {
                // Drop the guard before reattaching to Python. A concurrent
                // caller must never block on it while holding the GIL.
                let mut scratch = self.query_scratch.lock().unwrap_or_else(PoisonError::into_inner);
                scratch.resize(qdim, 0.0);
                scratch.copy_from_slice(values);
                normalize_row(&mut scratch);
                operation(&scratch)
            } else {
                operation(values)
            }
        }))
    }

    fn validate_expansion_budget(&self, budget: Option<usize>) -> PyResult<Option<NonZeroUsize>> {
        match budget {
            None => Ok(None),
            Some(0) => Err(PyValueError::new_err("expansion_budget must be positive")),
            Some(_) if self.args.quantization.is_none() => Err(PyValueError::new_err(
                "expansion_budget requires SQ4 or SQ8 search",
            )),
            Some(n) => Ok(NonZeroUsize::new(n)),
        }
    }

    /// Widths for a quantized search. Without a ``candidate_width`` the
    /// index's defaults apply (those of ``query()``); without a
    /// ``rerank_width`` every candidate is reranked. Explicit zeros keep
    /// their meaning (``rerank_width=0`` skips reranking).
    fn resolve_quantized_widths(
        &self,
        k: usize,
        candidate_width: Option<usize>,
        rerank_width: Option<usize>,
    ) -> (usize, usize) {
        match (candidate_width, rerank_width) {
            (None, None) => self.index_data.default_quantized_widths(k),
            (Some(candidate), None) if candidate > 0 => (candidate, candidate),
            (Some(_), None) => self.index_data.default_quantized_widths(k),
            (candidate, Some(rerank)) => (candidate.unwrap_or(0), rerank),
        }
    }

    /// The canonical CSR form of sparse queries (`None` for anything else),
    /// checked against the index: a `TypeError` for a dense index, a
    /// `ValueError` for the wrong number of columns.
    fn sparse_queries(&self, queries: &Bound<'_, PyAny>) -> PyResult<Option<CsrMatrix>> {
        if !sparse::is_sparse(queries)? {
            return Ok(None);
        }
        if !self.index_data.is_sparse() {
            return Err(sparse::dense_index_error());
        }
        let queries = sparse::to_csr(queries, self.thread_pool.as_ref())?;
        if queries.n_cols != self.dim {
            return Err(PyValueError::new_err(format!(
                "Query dimension {} does not match data dimension {}",
                queries.n_cols, self.dim
            )));
        }
        Ok(Some(queries))
    }

    /// `query_one` of a sparse query: a single row (shape `(1, n_features)`).
    fn sparse_query_one(
        &self,
        py: Python<'_>,
        query: &Bound<'_, PyAny>,
        k: usize,
        epsilon: f32,
    ) -> PyResult<Option<(Vec<i32>, Vec<f32>)>> {
        let Some(queries) = self.sparse_queries(query)? else {
            return Ok(None);
        };
        if queries.n_rows() != 1 {
            return Err(PyValueError::new_err(format!(
                "a sparse query must have one row (shape (1, n_features)), got {} rows",
                queries.n_rows()
            )));
        }
        let result = py.detach(|| self.index_data.query_sparse(&queries, k, epsilon))?;
        Ok(Some(result))
    }

    fn ensure_search_enabled(&self) -> PyResult<()> {
        if self.index_data.search_enabled() {
            Ok(())
        } else {
            Err(PyValueError::new_err(
                "search is disabled because this index was built with graph_only=True and does not retain the input data",
            ))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_graph(
        data: &[f32],
        n_points: usize,
        dim: usize,
        metric: Metric,
        normalize_cosine: bool,
        direct_cosine: bool,
        n_neighbors: usize,
        n_trees: Option<usize>,
        leaf_size: Option<usize>,
        max_candidates: Option<usize>,
        single_pass_candidates: bool,
        candidate_cap_multiplier: f32,
        degree_weighting: bool,
        initial_single_pass_rounds: Option<usize>,
        adaptive_handoff: Option<bool>,
        n_iters: Option<usize>,
        delta: f32,
        random_seed: u64,
        verbose: bool,
        breadth_first_batch_width: Option<usize>,
        progressive: ProgressiveBuild,
    ) -> PyResult<Box<dyn AnyIndex>> {
        let effective_n_trees = n_trees.unwrap_or_else(|| default_n_trees(n_points));
        let mut builder = NNDescentBuilder::new(data, n_points, dim)
            .metric(metric)
            .n_neighbors(n_neighbors)
            .n_trees(effective_n_trees)
            .delta(delta)
            .random_seed(random_seed)
            .single_pass_candidates(single_pass_candidates)
            .candidate_cap_multiplier(candidate_cap_multiplier)
            .degree_weighting(degree_weighting)
            .progressive_build(progressive)
            .verbose(verbose);
        if let Some(rounds) = initial_single_pass_rounds {
            builder = builder.initial_single_pass_rounds(rounds);
        }
        if let Some(enabled) = adaptive_handoff {
            builder = builder.adaptive_handoff(enabled);
        }
        if let Some(leaf_size) = leaf_size {
            builder = builder.leaf_size(leaf_size);
        }
        if let Some(max_candidates) = max_candidates {
            builder = builder.max_candidates(max_candidates);
        }
        if let Some(n_iters) = n_iters {
            builder = builder.n_iters(n_iters);
        }
        if let Some(batch_width) = breadth_first_batch_width {
            builder = builder.breadth_first_tree_batch_width(batch_width);
        } else {
            builder = builder.depth_first_tree_build();
        }

        let distance = DistanceKind::for_metric(metric, normalize_cosine, direct_cosine);
        Ok(dispatch_distance!(distance, graph_only_index(builder)))
    }

    fn build_index(
        data: Vec<f32>,
        n_points: usize,
        dim: usize,
        metric: Metric,
        normalize_cosine: bool,
        direct_cosine: bool,
        quantized_encoding: Option<QuantizedI8Encoding>,
        quantized_candidate_width: usize,
        quantized_rerank_width: usize,
        quantize_trees: bool,
        retain_fp32_data: bool,
        n_neighbors: usize,
        n_trees: Option<usize>,
        search_tree_leaf_budget: usize,
        leaf_size: Option<usize>,
        max_candidates: Option<usize>,
        single_pass_candidates: bool,
        candidate_cap_multiplier: f32,
        degree_weighting: bool,
        initial_single_pass_rounds: usize,
        adaptive_handoff: bool,
        n_iters: Option<usize>,
        delta: f32,
        random_seed: u64,
        diversify_prob: f32,
        pruning_degree_multiplier: f32,
        verbose: bool,
        breadth_first_batch_width: Option<usize>,
        sq_options: Option<SqOptions>,
        query_sample: Option<OwnedQuerySample>,
        mips_norm2: Option<f32>,
        diversify_relax: f32,
        vertex_order: VertexOrder,
        progressive: ProgressiveBuild,
        search_tree_leaf_size: Option<usize>,
    ) -> PyResult<Box<dyn AnyIndex>> {
        let effective_n_trees = n_trees.unwrap_or_else(|| default_n_trees(n_points));

        let mut builder = NNDescentBuilder::from_vec(data, n_points, dim)
            .metric(metric)
            .n_neighbors(n_neighbors)
            .n_trees(effective_n_trees)
            .search_tree_leaf_budget(search_tree_leaf_budget)
            .delta(delta)
            .random_seed(random_seed)
            .diversify_prob(diversify_prob)
            .diversify_relax(diversify_relax)
            .vertex_order(vertex_order)
            .single_pass_candidates(single_pass_candidates)
            .initial_single_pass_rounds(initial_single_pass_rounds)
            .adaptive_handoff(adaptive_handoff)
            .candidate_cap_multiplier(candidate_cap_multiplier)
            .degree_weighting(degree_weighting)
            .progressive_build(progressive)
            .pruning_degree_multiplier(pruning_degree_multiplier)
            .verbose(verbose);
        if let Some(size) = search_tree_leaf_size {
            builder = builder.search_tree_leaf_size(size);
        }

        if let Some(ls) = leaf_size {
            builder = builder.leaf_size(ls);
        }
        if let Some(mc) = max_candidates {
            builder = builder.max_candidates(mc);
        }
        if let Some(ni) = n_iters {
            builder = builder.n_iters(ni);
        }
        builder = match breadth_first_batch_width {
            Some(width) => builder.breadth_first_tree_batch_width(width),
            None => builder.depth_first_tree_build(),
        };
        // Dispatch to the correct concrete distance type for each metric
        // (see `dispatch_distance`). Metrics with fast alternatives use proxy
        // distances + correction; others use the direct distance function.
        let sample = query_sample.as_ref();
        macro_rules! build_sq {
            ($distance:expr, $kind:expr, $options:expr) => {
                dispatch_distance!(
                    $distance,
                    sq_index(
                        builder,
                        $distance,
                        sample,
                        $kind,
                        $options,
                        quantized_candidate_width,
                        quantized_rerank_width,
                        random_seed
                    )
                )?
            };
        }

        let index_data: Box<dyn AnyIndex> = match metric {
            // Augmented points (see MipsIndex); codes hold the original features.
            Metric::SquaredEuclidean if mips_norm2.is_some() && sq_options.is_some() => build_sq!(
                DistanceKind::SquaredEuclidean,
                AffineKind::Mips { norm2: mips_norm2.unwrap() },
                sq_options.unwrap()
            ),
            Metric::Euclidean | Metric::L2 if sq_options.is_some() => build_sq!(
                DistanceKind::Euclidean,
                AffineKind::SquaredEuclidean,
                sq_options.unwrap()
            ),
            Metric::SquaredEuclidean if sq_options.is_some() => build_sq!(
                DistanceKind::SquaredEuclidean,
                AffineKind::SquaredEuclidean,
                sq_options.unwrap()
            ),
            Metric::Cosine if sq_options.is_some() => build_sq!(
                DistanceKind::DirectNormalizedCosine,
                AffineKind::Dot,
                sq_options.unwrap()
            ),
            Metric::Cosine if normalize_cosine && quantized_encoding.is_some() => {
                Box::new(QuantizedI8Index::new(
                    builder.build_with_distance(DirectNormalizedCosine, None),
                    quantized_candidate_width,
                    quantized_rerank_width,
                    quantized_encoding.unwrap(),
                    quantize_trees,
                    retain_fp32_data,
                )) as Box<dyn AnyIndex>
            }
            _ => {
                let distance = DistanceKind::for_metric(metric, normalize_cosine, direct_cosine);
                dispatch_distance!(distance, fp32_index(builder, distance, sample))
            }
        };

        Ok(index_data)
    }
}

/// A full-precision search index (see `dispatch_distance`).
fn fp32_index<D: Distance<f32> + Default + 'static>(
    builder: NNDescentBuilder<'_>,
    distance: DistanceKind,
    sample: Option<&OwnedQuerySample>,
    correction: Correction,
) -> Box<dyn AnyIndex> {
    let mut index = builder.build_unprepared_with_distance(D::default(), correction);
    // Without a query sample the index is prepared on first use.
    if sample.is_some() {
        prepare_index(&mut index, sample);
    }
    Box::new(AnyIndexWithWorkspace::new(index, distance, None))
}

/// An affine scalar quantization search index (see `dispatch_distance`).
#[allow(clippy::too_many_arguments)]
fn sq_index<D: Distance<f32> + Default + 'static>(
    builder: NNDescentBuilder<'_>,
    distance: DistanceKind,
    sample: Option<&OwnedQuerySample>,
    kind: AffineKind,
    options: SqOptions,
    candidate_width: usize,
    rerank_width: usize,
    seed: u64,
    correction: Correction,
) -> PyResult<Box<dyn AnyIndex>> {
    let mut index = builder.build_unprepared_with_distance(D::default(), correction);
    prepare_index(&mut index, sample);
    Ok(Box::new(QuantizedSqIndex::new(
        index,
        distance,
        kind,
        options,
        candidate_width,
        rerank_width,
        seed,
        sample,
    )?))
}

/// A `graph_only=True` index (see `dispatch_distance`).
fn graph_only_index<D: Distance<f32> + Default + 'static>(
    builder: NNDescentBuilder<'_>,
    correction: Correction,
) -> Box<dyn AnyIndex> {
    Box::new(GraphOnlyIndex::new(
        builder.build_graph_with_distance(D::default(), correction),
    ))
}

// ---- Pickling ----
//
// A pickled RINND is `RINND._from_pickle(state)`, where `state` is
// `PICKLE_MAGIC`, the little-endian `u32` `PICKLE_FORMAT_VERSION`, then a
// sequence of MessagePack values: the writing rinnd version (always first, so
// a mismatch can name it), the `RINND` fields (`HeaderSaved`) and the index
// (`save_state` / `load_index`). Per-process state (workspaces, scratch
// buffers, the thread pool) is recreated on load, and CPU-specific kernels are
// detected again, so pickles move between machines.
//
// Every value is a struct written as a map from field names to values, so the
// format can grow without breaking older pickles. A field added to a pickled
// struct, here or in rinnd-core, needs `#[serde(default)]` (or a
// `default = "..."` function): pickles written before it lack the field and
// load with the default, and older rinnd versions skip fields they do not
// know. Only a change that defaults cannot express (a changed meaning,
// removing a value from the sequence, a new index kind that older versions
// cannot read) bumps `PICKLE_FORMAT_VERSION`.

const PICKLE_MAGIC: &[u8; 8] = b"RINNDPKL";

/// Bump only for changes that `#[serde(default)]` fields cannot express (see
/// "Pickling" above): pickles of any other format version are rejected
/// rather than migrated.
const PICKLE_FORMAT_VERSION: u32 = 1;

/// Which `AnyIndex` a pickle holds; `Fp32`, `QuantizedSq` and `Sparse` name
/// the distance type, and `Mips` is followed by the index it wraps. Pickles
/// store the variant by position: append new variants, never reorder them.
#[derive(Serialize, Deserialize)]
enum StoredIndex {
    GraphOnly,
    Fp32(DistanceKind),
    QuantizedI8,
    QuantizedSq(DistanceKind),
    Mips,
    /// An index built from sparse data (see `sparse::SparseIndex`).
    Sparse(DistanceKind),
}

/// Declares one pickled record from one field list: `$saved<'a>` borrows the
/// fields to write them and `$loaded` owns them when read, so the two cannot
/// drift apart. Field attributes apply to both; a field added later needs
/// `#[serde(default)]`.
macro_rules! pickled_record {
    ($saved:ident, $loaded:ident { $($(#[$attr:meta])* $field:ident: $ty:ty),* $(,)? }) => {
        #[derive(Serialize)]
        struct $saved<'a> {
            $($(#[$attr])* $field: &'a $ty,)*
        }

        #[derive(Deserialize)]
        struct $loaded {
            $($(#[$attr])* $field: $ty,)*
        }
    };
}

pickled_record!(HeaderSaved, Header {
    n_points: usize,
    dim: usize,
    normalize: bool,
    mips: bool,
    n_neighbors: usize,
    n_jobs: Option<isize>,
    args: ConstructorArgs,
});

pickled_record!(GraphOnlySaved, GraphOnlyLoaded {
    graph: NeighborGraph,
    stats: BuildStats,
});

// Follows the `NNDescentIndex<DirectNormalizedCosine>` it wraps.
pickled_record!(QuantizedI8Saved, QuantizedI8Loaded {
    #[serde(with = "rinnd_core::serde_le")]
    quantized_data: Vec<i8>,
    #[serde(with = "rinnd_core::serde_le")]
    inv_norms: Vec<f32>,
    candidate_width: usize,
    rerank_width: usize,
    encoding: QuantizedI8Encoding,
    global_multiplier: f32,
    global_dequant_scale: f32,
    quantized_trees: Vec<QuantizedFlatTree>,
    released_fp32_tree_bytes: usize,
    released_fp32_data_bytes: usize,
    exact_rerank_available: bool,
    encode_seconds: f64,
});

// Follows the `NNDescentIndex` it wraps.
pickled_record!(QuantizedSqSaved, QuantizedSqLoaded {
    codes: AffineCodes,
    projection: Option<PcaProjection>,
    #[serde(default)]
    rotated: bool,
    half: Option<HalfRows>,
    features: usize,
    candidate_width: usize,
    rerank_width: usize,
    encode_seconds: f64,
});

// Followed by the index it wraps.
pickled_record!(MipsSaved, MipsLoaded {
    dim: usize,
    norm2: f32,
});

/// Append one value, with structs as maps from field names to values.
fn put<T: Serialize + ?Sized>(out: &mut Vec<u8>, value: &T) -> PyResult<()> {
    value
        .serialize(&mut rmp_serde::Serializer::new(out).with_struct_map())
        .map_err(|error| PyRuntimeError::new_err(format!("failed to pickle RINND index: {error}")))
}

/// Reads the values of a pickle in order. Byte strings are borrowed from the
/// pickle after a bounds check, and sequences preallocate at most serde's
/// cautious size hint, so a corrupt length fails at the end of the input
/// rather than allocating what it claims.
struct StateReader<'a> {
    values: rmp_serde::Deserializer<rmp_serde::decode::ReadRefReader<'a, [u8]>>,
}

impl<'a> StateReader<'a> {
    fn new(state: &'a [u8]) -> Self {
        Self { values: rmp_serde::Deserializer::from_read_ref(state) }
    }

    fn get<T: serde::de::DeserializeOwned>(&mut self) -> PyResult<T> {
        T::deserialize(&mut self.values)
            .map_err(|error| PyValueError::new_err(format!("corrupt RINND pickle: {error}")))
    }

    /// Require that every value has been read: another value must hit the end.
    fn finish(mut self) -> PyResult<()> {
        match serde::de::IgnoredAny::deserialize(&mut self.values) {
            Err(rmp_serde::decode::Error::InvalidMarkerRead(error))
                if error.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                Ok(())
            }
            _ => Err(corrupt("trailing data")),
        }
    }
}

fn corrupt(what: &str) -> PyErr {
    PyValueError::new_err(format!("corrupt RINND pickle: {what}"))
}

/// Check an unpickled index's arrays agree with its shape and each other, so
/// that searching it stays in bounds (see `NNDescentIndex::validate`).
fn check_index<D: Distance<f32>>(index: &NNDescentIndex<D>, data_released: bool) -> PyResult<()> {
    index.validate(data_released).map_err(corrupt)
}

fn load_fp32<D: Distance<f32> + Default + 'static>(
    reader: &mut StateReader<'_>,
    distance: DistanceKind,
    correction: Correction,
) -> PyResult<Box<dyn AnyIndex>> {
    let mut index: NNDescentIndex<D> = reader.get()?;
    check_index(&index, false)?;
    index.distance_correction = correction;
    Ok(Box::new(AnyIndexWithWorkspace::new(index, distance, None)))
}

fn load_sq<D: Distance<f32> + Default + 'static>(
    reader: &mut StateReader<'_>,
    distance: DistanceKind,
    correction: Correction,
) -> PyResult<Box<dyn AnyIndex>> {
    let mut index: NNDescentIndex<D> = reader.get()?;
    check_index(&index, false)?;
    index.distance_correction = correction;
    let (n_points, initial_k) = (index.n_points, index.n_neighbors.max(1));
    let QuantizedSqLoaded { codes, projection, rotated, half, features, candidate_width, rerank_width, encode_seconds } =
        reader.get()?;
    // Queries have `index.dim` features (mips appends one), of which the first
    // `features` are coded, possibly after a projection.
    codes.validate().map_err(corrupt)?;
    if features == 0 || features > index.dim || codes.n_rows() != n_points {
        return Err(corrupt("codes do not match the index shape"));
    }
    match &projection {
        Some(projection) => {
            projection.validate().map_err(corrupt)?;
            if projection.dim != features || projection.n_components != codes.dim {
                return Err(corrupt("projection does not match the codes"));
            }
        }
        None if codes.dim != features => return Err(corrupt("codes do not match the index shape")),
        None => {}
    }
    if let Some(half) = &half {
        half.validate().map_err(corrupt)?;
        if half.dim != features || half.n_rows() != n_points {
            return Err(corrupt("float16 rows do not match the index shape"));
        }
    }
    let rotation = if rotated {
        if codes.bits != 4 || projection.is_some() || features != index.dim
            || !matches!(codes.kind(), AffineKind::Dot | AffineKind::SquaredEuclidean)
        {
            return Err(corrupt("rotation does not match SQ4 codes"));
        }
        let transform: HadamardRotation = reader.get()?;
        transform.validate(features).map_err(corrupt)?;
        Some(transform)
    } else {
        None
    };
    Ok(Box::new(QuantizedSqIndex {
        index,
        distance,
        codes,
        projection,
        rotation,
        half,
        features,
        scratch: Mutex::new(SqScratch::new(n_points, initial_k)),
        candidate_width,
        rerank_width,
        encode_seconds,
    }))
}

/// Read an index written by `AnyIndex::save_state`.
fn load_index(reader: &mut StateReader<'_>) -> PyResult<Box<dyn AnyIndex>> {
    Ok(match reader.get::<StoredIndex>()? {
        StoredIndex::GraphOnly => {
            let GraphOnlyLoaded { graph, stats } = reader.get()?;
            let consistent = graph.n_points <= i32::MAX as usize
                && graph.n_points.checked_mul(graph.k) == Some(graph.indices.len())
                && graph.distances.len() == graph.indices.len()
                && graph.indices.iter().all(|&i| i >= -1 && i < graph.n_points as i32);
            if !consistent {
                return Err(corrupt("neighbor graph arrays do not match its shape"));
            }
            Box::new(GraphOnlyIndex { graph, stats })
        }
        StoredIndex::Fp32(distance) => dispatch_distance!(distance, load_fp32(reader, distance))?,
        StoredIndex::QuantizedSq(distance) => dispatch_distance!(distance, load_sq(reader, distance))?,
        StoredIndex::QuantizedI8 => {
            // Built with `DirectNormalizedCosine` and no correction.
            let index: NNDescentIndex<DirectNormalizedCosine> = reader.get()?;
            let QuantizedI8Loaded {
                quantized_data,
                inv_norms,
                candidate_width,
                rerank_width,
                encoding,
                global_multiplier,
                global_dequant_scale,
                quantized_trees,
                released_fp32_tree_bytes,
                released_fp32_data_bytes,
                exact_rerank_available,
                encode_seconds,
            } = reader.get()?;
            check_index(&index, !exact_rerank_available)?;
            if quantized_data.len() != index.n_points * index.dim || inv_norms.len() != index.n_points {
                return Err(corrupt("quantized arrays do not match the index shape"));
            }
            for tree in &quantized_trees {
                tree.validate(index.dim, index.n_points).map_err(corrupt)?;
            }
            let (n_points, initial_k, dim) = (index.n_points, index.n_neighbors.max(1), index.dim);
            Box::new(QuantizedI8Index {
                index,
                quantized_data,
                inv_norms,
                workspace: Mutex::new(SearchWorkspace::new(n_points, initial_k)),
                query_scratch: Mutex::new(vec![0; dim]),
                candidate_width,
                rerank_width,
                encoding,
                global_multiplier,
                global_dequant_scale,
                quantized_trees,
                released_fp32_tree_bytes,
                released_fp32_data_bytes,
                exact_rerank_available,
                encode_seconds,
            })
        }
        StoredIndex::Mips => {
            let MipsLoaded { dim, norm2 } = reader.get()?;
            let inner = load_index(reader)?;
            // The wrapped index holds the points with one augmenting feature.
            if inner.is_mips() || inner.shape().1 != dim.checked_add(1) {
                return Err(corrupt("maximum inner product index does not match its points"));
            }
            Box::new(MipsIndex { inner, dim, norm2 })
        }
        StoredIndex::Sparse(distance) => sparse::load_index(reader, distance)?,
    })
}

impl PyNNDescent {
    /// The pickle state of this index (see "Pickling" above), prepared first.
    fn pickle_state(&self) -> PyResult<Vec<u8>> {
        if self.index_data.search_enabled() {
            self.install(|| self.index_data.prepare());
        }
        let mut out = Vec::new();
        out.extend_from_slice(PICKLE_MAGIC);
        out.extend_from_slice(&PICKLE_FORMAT_VERSION.to_le_bytes());
        put(&mut out, env!("CARGO_PKG_VERSION"))?;
        put(
            &mut out,
            &HeaderSaved {
                n_points: &self.n_points,
                dim: &self.dim,
                normalize: &self.normalize,
                mips: &self.mips,
                n_neighbors: &self.n_neighbors,
                n_jobs: &self.n_jobs,
                args: &self.args,
            },
        )?;
        self.index_data.save_state(&mut out)?;
        Ok(out)
    }

    fn from_pickle_state(state: &[u8]) -> PyResult<Self> {
        let rest = state
            .strip_prefix(PICKLE_MAGIC.as_slice())
            .ok_or_else(|| PyValueError::new_err("not a pickled RINND index"))?;
        if rest.len() < 4 {
            return Err(corrupt("truncated header"));
        }
        let (format, rest) = rest.split_at(4);
        let format = u32::from_le_bytes(format.try_into().expect("four bytes"));
        let mut reader = StateReader::new(rest);
        let written_by: String = reader.get()?;
        if format != PICKLE_FORMAT_VERSION {
            return Err(PyValueError::new_err(format!(
                "this RINND index was pickled by rinnd {written_by} in format version {format}; \
                 rinnd {} reads only format version {PICKLE_FORMAT_VERSION}. Rebuild the index with this version",
                env!("CARGO_PKG_VERSION"),
            )));
        }
        let Header { n_points, dim, normalize, mips, n_neighbors, n_jobs, args } = reader.get()?;
        let index_data = load_index(&mut reader)?;
        reader.finish()?;
        if (args.quantization.as_deref() == Some("sq4_rotated")) != index_data.has_rotation() {
            return Err(corrupt("SQ4 rotation does not match the header"));
        }
        // Queries are checked against the header's shape, so it must be the index's.
        let (index_points, index_dim) = index_data.shape();
        if n_points != index_points || index_dim.is_some_and(|index_dim| index_dim != dim) || mips != index_data.is_mips() {
            return Err(corrupt("header does not match the index"));
        }
        let query_scratch = if index_data.search_enabled() { vec![0.0; dim] } else { Vec::new() };
        Ok(Self {
            n_points,
            dim,
            normalize,
            mips,
            n_neighbors,
            index_data,
            query_scratch: Mutex::new(query_scratch),
            thread_pool: thread_pool_for_n_jobs(n_jobs)?,
            n_jobs,
            args,
        })
    }
}

/// The version of the RINND library, as a string.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// The SIMD instruction sets available on this CPU, as a string.
///
/// RINND's distance kernels use AVX2, AVX-512 and AVX-512 VNNI where the CPU
/// supports them.
#[pyfunction]
fn simd_info() -> String {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let mut features = Vec::new();
        if is_x86_feature_detected!("avx512f") {
            features.push("AVX-512F");
        }
        if is_x86_feature_detected!("avx2") {
            features.push("AVX2");
        }
        if is_x86_feature_detected!("fma") {
            features.push("FMA");
        }
        if is_x86_feature_detected!("sse4.1") {
            features.push("SSE4.1");
        }

        if features.is_empty() {
            "Scalar (no SIMD)".to_string()
        } else {
            features.join(", ")
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // NEON is part of every AArch64 target Rust builds for; the int8
        // build kernels also use SDOT where the CPU has it.
        let mut features = Vec::new();
        if cfg!(target_feature = "neon") {
            features.push("NEON");
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            features.push("DotProd");
        }
        if features.is_empty() {
            "Scalar (no SIMD)".to_string()
        } else {
            features.join(", ")
        }
    }

    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "Scalar (non-x86 platform)".to_string()
    }
}

/// Benchmark heap push operations.
///
/// This function simulates the heap push operations that occur during
/// candidate building in NN-Descent.
#[pyfunction]
fn benchmark_heap_push(
    n_vertices: usize,
    k: usize,
    max_candidates: usize,
    n_iters: usize,
    test_indices: PyReadonlyArray2<i32>,
    test_priorities: numpy::PyReadonlyArray4<f32>,
) -> PyResult<usize> {
    let indices_slice = test_indices.as_slice()?;
    let priorities_slice = test_priorities.as_slice()?;

    let mut total_pushes: usize = 0;

    // Allocate flat arrays for heaps
    let size = n_vertices * max_candidates;
    let mut heap_priorities = vec![f32::INFINITY; size];
    let mut heap_indices = vec![-1i32; size];

    for iter_idx in 0..n_iters {
        // Reset heaps
        for i in 0..size {
            heap_priorities[i] = f32::INFINITY;
            heap_indices[i] = -1;
        }

        // Simulate pushing edges (forward + reverse)
        for i in 0..n_vertices {
            for j in 0..k {
                let neighbor = indices_slice[i * k + j];
                if neighbor < 0 {
                    continue;
                }

                // Forward edge: push neighbor as candidate for vertex i
                let priority_idx = iter_idx * n_vertices * k * 2 + i * k * 2 + j * 2;
                let priority = priorities_slice[priority_idx];

                let offset_i = i * max_candidates;
                checked_heap_push_bench(
                    &mut heap_priorities[offset_i..offset_i + max_candidates],
                    &mut heap_indices[offset_i..offset_i + max_candidates],
                    priority,
                    neighbor,
                );
                total_pushes += 1;

                // Reverse edge: push i as candidate for neighbor
                let reverse_priority = priorities_slice[priority_idx + 1];
                let neighbor_idx = neighbor as usize;
                let offset_n = neighbor_idx * max_candidates;
                checked_heap_push_bench(
                    &mut heap_priorities[offset_n..offset_n + max_candidates],
                    &mut heap_indices[offset_n..offset_n + max_candidates],
                    reverse_priority,
                    i as i32,
                );
                total_pushes += 1;
            }
        }
    }

    Ok(total_pushes)
}

/// Push to a bounded priority max-heap with duplicate checking.
#[inline]
fn checked_heap_push_bench(priorities: &mut [f32], indices: &mut [i32], priority: f32, index: i32) {
    // Early exit if priority is worse than current max
    if priority >= priorities[0] {
        return;
    }

    // Check for duplicate (linear scan)
    let n = priorities.len();
    for i in 0..n {
        if indices[i] == index {
            return;
        }
    }

    // Insert by replacing root and sifting down
    priorities[0] = priority;
    indices[0] = index;

    // Sift down to maintain max-heap property
    let mut pos = 0;
    loop {
        let left = 2 * pos + 1;
        let right = 2 * pos + 2;
        let mut largest = pos;

        if left < n && priorities[left] > priorities[largest] {
            largest = left;
        }
        if right < n && priorities[right] > priorities[largest] {
            largest = right;
        }

        if largest != pos {
            priorities.swap(pos, largest);
            indices.swap(pos, largest);
            pos = largest;
        } else {
            break;
        }
    }
}

/// Benchmark candidate building from a graph.
///
/// Takes graph indices, distances, and flags, builds candidate sets.
/// Returns tuple of (new_candidates, old_candidates).
#[pyfunction]
fn benchmark_candidate_building<'py>(
    py: Python<'py>,
    graph_indices: PyReadonlyArray2<i32>,
    graph_distances: PyReadonlyArray2<f32>,
    graph_flags: PyReadonlyArray2<u8>,
    max_candidates: usize,
) -> PyResult<(Bound<'py, PyArray2<i32>>, Bound<'py, PyArray2<i32>>)> {
    use rinnd_core::heap::NeighborHeap;
    use rinnd_core::nndescent::CandidateSets;
    use rinnd_core::rng::FastRng;

    let indices_view = graph_indices.as_array();
    let distances_view = graph_distances.as_array();
    let flags_view = graph_flags.as_array();

    let n_vertices = indices_view.shape()[0];
    let k = indices_view.shape()[1];

    // Create a NeighborHeap from the input data
    let mut heap = NeighborHeap::new(n_vertices, k);

    // Copy data into the heap
    for i in 0..n_vertices {
        for j in 0..k {
            heap.indices[i * k + j] = indices_view[[i, j]];
            heap.distances[i * k + j] = distances_view[[i, j]];
            heap.flags[i * k + j] = flags_view[[i, j]];
        }
    }

    let mut rng = FastRng::new(42);

    let candidates = CandidateSets::build_from_graph(&mut heap, max_candidates, &mut rng);

    // Convert to numpy arrays
    let new_indices = PyArray1::from_vec(py, candidates.new_indices)
        .reshape([n_vertices, max_candidates])?;
    let old_indices = PyArray1::from_vec(py, candidates.old_indices)
        .reshape([n_vertices, max_candidates])?;

    Ok((new_indices, old_indices))
}

/// Benchmark distance computations.
///
/// Computes distances for given pairs.
#[pyfunction]
#[pyo3(signature = (data, pairs_i, pairs_j, metric="sqeuclidean"))]
fn benchmark_distances<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f32>,
    pairs_i: numpy::PyReadonlyArray1<i32>,
    pairs_j: numpy::PyReadonlyArray1<i32>,
    metric: &str,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let data_view = data.as_array();
    let n_points = data_view.shape()[0];
    let dim = data_view.shape()[1];
    let data_slice = data.as_slice()?;

    let pairs_i_slice = pairs_i.as_slice()?;
    let pairs_j_slice = pairs_j.as_slice()?;
    if pairs_i_slice.len() != pairs_j_slice.len() {
        return Err(PyValueError::new_err(
            "pairs_i and pairs_j must have the same length",
        ));
    }

    let metric = Metric::from_str(metric).ok_or_else(|| {
        PyValueError::new_err(format!(
            "Unknown benchmark distance metric: {} (expected one of: sqeuclidean, euclidean, cosine, dot, inner_product)",
            metric
        ))
    })?;

    if !matches!(
        metric,
        Metric::SquaredEuclidean
            | Metric::Euclidean
            | Metric::L2
            | Metric::Cosine
            | Metric::Dot
            | Metric::InnerProduct
    ) {
        return Err(PyValueError::new_err(
            "benchmark_distances currently supports metrics: sqeuclidean, euclidean, cosine, dot, inner_product",
        ));
    }

    let n_pairs = pairs_i_slice.len();

    let mut results = Vec::with_capacity(n_pairs);
    for k in 0..n_pairs {
        let i = usize::try_from(pairs_i_slice[k])
            .map_err(|_| PyValueError::new_err(format!("pairs_i[{}] is negative", k)))?;
        let j = usize::try_from(pairs_j_slice[k])
            .map_err(|_| PyValueError::new_err(format!("pairs_j[{}] is negative", k)))?;
        if i >= n_points {
            return Err(PyValueError::new_err(format!(
                "pairs_i[{}]={} out of range for n_points={} ",
                k, i, n_points
            )));
        }
        if j >= n_points {
            return Err(PyValueError::new_err(format!(
                "pairs_j[{}]={} out of range for n_points={} ",
                k, j, n_points
            )));
        }

        let vi = &data_slice[i * dim..(i + 1) * dim];
        let vj = &data_slice[j * dim..(j + 1) * dim];
        results.push(metric.distance(vi, vj));
    }

    Ok(PyArray1::from_vec(py, results))
}

/// Benchmark quantized u8 squared-euclidean distances.
///
/// Quantizes all data vectors to u8 once per call, then computes distances
/// between float queries (from pairs_i) and quantized vectors (from pairs_j).
#[pyfunction]
#[pyo3(signature = (data, pairs_i, pairs_j))]
fn benchmark_quantized_distances_u8<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<f32>,
    pairs_i: numpy::PyReadonlyArray1<i32>,
    pairs_j: numpy::PyReadonlyArray1<i32>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let data_view = data.as_array();
    let n_points = data_view.shape()[0];
    let dim = data_view.shape()[1];
    let data_slice = data.as_slice()?;

    let pairs_i_slice = pairs_i.as_slice()?;
    let pairs_j_slice = pairs_j.as_slice()?;
    if pairs_i_slice.len() != pairs_j_slice.len() {
        return Err(PyValueError::new_err(
            "pairs_i and pairs_j must have the same length",
        ));
    }

    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &x in data_slice {
        if x < min_v {
            min_v = x;
        }
        if x > max_v {
            max_v = x;
        }
    }
    let span = (max_v - min_v).max(1e-12);
    let step = span / 255.0;

    let mut codebook = vec![0.0f32; 256];
    for (i, c) in codebook.iter_mut().enumerate() {
        *c = min_v + step * (i as f32);
    }

    let mut quantized = vec![0u8; data_slice.len()];
    for (i, &x) in data_slice.iter().enumerate() {
        let q = ((x - min_v) / step).round().clamp(0.0, 255.0) as u8;
        quantized[i] = q;
    }

    let n_pairs = pairs_i_slice.len();
    let mut results = Vec::with_capacity(n_pairs);
    for k in 0..n_pairs {
        let i = usize::try_from(pairs_i_slice[k])
            .map_err(|_| PyValueError::new_err(format!("pairs_i[{}] is negative", k)))?;
        let j = usize::try_from(pairs_j_slice[k])
            .map_err(|_| PyValueError::new_err(format!("pairs_j[{}] is negative", k)))?;
        if i >= n_points || j >= n_points {
            return Err(PyValueError::new_err(format!(
                "pair index out of range at {} (i={}, j={}, n_points={})",
                k, i, j, n_points
            )));
        }

        let q = &data_slice[i * dim..(i + 1) * dim];
        let yq = &quantized[j * dim..(j + 1) * dim];
        results.push(quantized_u8_sq_euclidean(q, yq, &codebook));
    }

    Ok(PyArray1::from_vec(py, results))
}

/// Benchmark candidate distances on data already symmetrically quantized to
/// signed int8. Dataset quantization is intentionally outside this call.
#[pyfunction]
#[pyo3(signature = (data, inv_norms, pairs_i, pairs_j, transformed=true))]
fn benchmark_quantized_angular_i8<'py>(
    py: Python<'py>,
    data: PyReadonlyArray2<i8>,
    inv_norms: numpy::PyReadonlyArray1<f32>,
    pairs_i: numpy::PyReadonlyArray1<i32>,
    pairs_j: numpy::PyReadonlyArray1<i32>,
    transformed: bool,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let shape = data.shape();
    let n_points = shape[0];
    let dim = shape[1];
    let data = data.as_slice()?;
    let inv_norms = inv_norms.as_slice()?;
    let pairs_i = pairs_i.as_slice()?;
    let pairs_j = pairs_j.as_slice()?;

    if inv_norms.len() != n_points {
        return Err(PyValueError::new_err(
            "inv_norms length must match data rows",
        ));
    }
    if pairs_i.len() != pairs_j.len() {
        return Err(PyValueError::new_err(
            "pairs_i and pairs_j must have the same length",
        ));
    }

    let mut results = Vec::with_capacity(pairs_i.len());
    for (pair, (&i, &j)) in pairs_i.iter().zip(pairs_j).enumerate() {
        let i = usize::try_from(i)
            .map_err(|_| PyValueError::new_err(format!("negative pair index at {pair}")))?;
        let j = usize::try_from(j)
            .map_err(|_| PyValueError::new_err(format!("negative pair index at {pair}")))?;
        if i >= n_points || j >= n_points {
            return Err(PyValueError::new_err(format!(
                "pair index out of range at {pair}"
            )));
        }
        let x = &data[i * dim..(i + 1) * dim];
        let y = &data[j * dim..(j + 1) * dim];
        let value = if transformed {
            quantized_i8_alternative_dot(x, y, inv_norms[i], inv_norms[j])
        } else {
            -(quantized_i8_dot(x, y) as f32 * inv_norms[i] * inv_norms[j])
        };
        results.push(value);
    }

    Ok(PyArray1::from_vec(py, results))
}

/// The rinnd Python module.
#[pymodule(gil_used = true)]
fn rinnd(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    let named_distances = PyDict::new(_py);
    for &(name, _) in Metric::NAMED_DISTANCES {
        named_distances.set_item(name, true)?;
    }
    m.add("named_distances", named_distances)?;
    m.add_class::<PyNNDescent>()?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(simd_info, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark_heap_push, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark_candidate_building, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark_distances, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark_quantized_distances_u8, m)?)?;
    m.add_function(wrap_pyfunction!(benchmark_quantized_angular_i8, m)?)?;
    // The out-of-core API, re-exported by the Python package as rinnd.ooc.
    // An attribute rather than an `add`, so `from rinnd.rinnd import *` skips it.
    let ooc = PyModule::new(_py, "rinnd.ooc._native")?;
    rinnd_ooc::python::register(&ooc)?;
    m.setattr("_ooc", ooc)?;
    Ok(())
}

#[cfg(test)]
mod quantization_tests {
    use super::*;

    fn normalized_fixture(n: usize, dim: usize) -> Vec<f32> {
        let mut data: Vec<f32> = (0..n * dim)
            .map(|i| ((i * 37 + 11) as f32 * 0.071).sin() + ((i * 13) as f32 * 0.037).cos() * 0.3)
            .collect();
        normalize_rows_inplace(&mut data, dim);
        data
    }

    fn make_quantized(
        data: &[f32],
        n: usize,
        dim: usize,
        encoding: QuantizedI8Encoding,
        rerank_width: usize,
    ) -> QuantizedI8Index {
        let builder = NNDescentBuilder::new(data, n, dim)
            .n_neighbors(10)
            .n_trees(3)
            .n_iters(3)
            .random_seed(41);
        QuantizedI8Index::new(
            builder.build_with_distance(DirectNormalizedCosine, None),
            0,
            rerank_width,
            encoding,
            false,
            true,
        )
    }

    #[test]
    fn sq8p_storage_and_error_bounds_are_preserved() {
        let (n, dim) = (48, 5);
        let data = normalized_fixture(n, dim);

        let sq8p = make_quantized(&data, n, dim, QuantizedI8Encoding::PerVectorSymmetric, 0);
        let sq8p_storage = sq8p.storage_info();
        assert_eq!(sq8p_storage.1, n * dim);
        assert_eq!(sq8p_storage.2, n * std::mem::size_of::<f32>());
        for ((row, codes), &scale) in sq8p
            .index
            .data
            .chunks_exact(dim)
            .zip(sq8p.quantized_data.chunks_exact(dim))
            .zip(&sq8p.inv_norms)
        {
            for (&value, &code) in row.iter().zip(codes) {
                assert!((value - code as f32 * scale).abs() <= scale * 0.501 + 1e-7);
            }
        }
    }

    #[test]
    fn retained_quantized_modes_return_sorted_production_results() {
        let (n, dim) = (64, 7);
        let data = normalized_fixture(n, dim);
        let encodings = [
            QuantizedI8Encoding::PerVectorCosine,
            QuantizedI8Encoding::GlobalSymmetric,
            QuantizedI8Encoding::PerVectorSymmetric,
        ];
        let query = &data[9 * dim..10 * dim];
        for encoding in encodings {
            let index = make_quantized(&data, n, dim, encoding, 0);
            let default_result = index.query_one_quantized(query, 6, 0.1);
            let explicit_default = index.query_one_quantized_widths(query, 6, 0.1, 0, 0);
            assert_eq!(default_result, explicit_default, "encoding={encoding:?}");
            assert_eq!(default_result.0.len(), 6);
            assert_eq!(default_result.1.len(), 6);
            assert!(default_result.1.windows(2).all(|pair| pair[0] <= pair[1]));
        }
    }

    #[test]
    fn constructor_width_defaults_match_query_time_widths() {
        let (n, dim) = (96, 9);
        let data = normalized_fixture(n, dim);
        let query = &data[17 * dim..18 * dim];
        let width_policies = [(10, 0), (10, 10), (20, 0), (20, 20), (32, 32), (64, 32)];
        let encodings = [
            QuantizedI8Encoding::PerVectorCosine,
            QuantizedI8Encoding::PerVectorSymmetric,
        ];

        for encoding in encodings {
            for (candidate_width, rerank_width) in width_policies {
                let builder = NNDescentBuilder::new(&data, n, dim)
                    .n_neighbors(10)
                    .n_trees(3)
                            .n_iters(3)
                    .random_seed(41);
                let index = QuantizedI8Index::new(
                    builder.build_with_distance(DirectNormalizedCosine, None),
                    candidate_width,
                    rerank_width,
                    encoding,
                    true,
                    true,
                );
                let legacy = index.query_one_quantized(query, 10, 0.08);
                let explicit = index.query_one_quantized_widths(
                    query,
                    10,
                    0.08,
                    candidate_width,
                    rerank_width,
                );
                assert_eq!(
                    legacy, explicit,
                    "encoding={encoding:?}, candidate={candidate_width}, rerank={rerank_width}"
                );
            }
        }
    }

    #[test]
    fn quantized_candidate_and_rerank_widths_are_independent() {
        let (n, dim) = (96, 9);
        let data = normalized_fixture(n, dim);
        let query = &data[13 * dim..14 * dim];
        let index = make_quantized(&data, n, dim, QuantizedI8Encoding::GlobalSymmetric, 0);

        let narrow = index.query_one_quantized_widths(query, 6, 0.08, 6, 0);
        let wide = index.query_one_quantized_widths(query, 6, 0.08, 18, 0);
        let reranked = index.query_one_quantized_widths(query, 6, 0.08, 18, 12);
        assert_eq!(narrow.0.len(), 6);
        assert_eq!(wide.0.len(), 6);
        assert_eq!(reranked.0.len(), 6);
        assert!(reranked.1.windows(2).all(|pair| pair[0] <= pair[1]));
    }

    #[test]
    fn query_time_widths_reuse_the_index_for_single_and_batch_queries() {
        let (n, dim) = (96, 9);
        let data = normalized_fixture(n, dim);
        let queries = &data[11 * dim..14 * dim];
        let index = make_quantized(&data, n, dim, QuantizedI8Encoding::PerVectorCosine, 0);

        let (batch_indices, batch_distances) = index
            .query_quantized_widths(queries, 3, 6, 0.08, 18, 12, None)
            .expect("retained index should support exact reranking");
        let mut expected_indices = Vec::new();
        let mut expected_distances = Vec::new();
        for query in queries.chunks_exact(dim) {
            let (indices, distances) = index.query_one_quantized_widths(query, 6, 0.08, 18, 12);
            expected_indices.extend(indices);
            expected_distances.extend(distances);
        }
        assert_eq!(batch_indices, expected_indices);
        assert_eq!(batch_distances, expected_distances);
    }

    #[test]
    fn pure_quantized_storage_rejects_query_time_exact_reranking() {
        let (n, dim) = (64, 7);
        let data = normalized_fixture(n, dim);
        let builder = NNDescentBuilder::new(&data, n, dim)
            .n_neighbors(10)
            .n_trees(3)
            .n_iters(3)
            .random_seed(43);
        let index = QuantizedI8Index::new(
            builder.build_with_distance(DirectNormalizedCosine, None),
            10,
            0,
            QuantizedI8Encoding::PerVectorCosine,
            true,
            false,
        );
        let query = &data[7 * dim..8 * dim];

        assert!(index.released_fp32_data_bytes > 0);
        assert!(AnyIndex::query_one_quantized_widths(&index, query, 6, 0.08, 18, 0, None).is_ok());
        let error = AnyIndex::query_one_quantized_widths(&index, query, 6, 0.08, 18, 12, None)
            .expect_err("pure storage must reject exact reranking");
        assert!(error.to_string().contains("FP32 vector data was released"));
    }

    #[test]
    fn quantized_width_validation_is_clear_and_legacy_zero_is_accepted() {
        assert!(validate_quantized_widths(10, 0, 5).is_ok());
        assert!(validate_quantized_widths(10, 9, 0).is_err());
        assert!(validate_quantized_widths(10, 20, 21).is_err());
        assert!(validate_quantized_widths(10, 20, 5).is_err());
        assert!(validate_quantized_widths(10, 20, 10).is_ok());
    }
}
