//! NN-descent index over sparse (CSR) rows.
//!
//! The build mirrors [`crate::NNDescentBuilder`]: a sparse random projection
//! forest initializes NN-descent, whose local joins and updates are the dense
//! path's (through [`PairSource`]); the search graph is diversified as for
//! dense data, and queries run the same greedy graph search, started from a
//! leaf of a hub search tree with pynndescent's sparse search radius and
//! seeding.

use super::csr::{CsrMatrix, SparseRow};
use super::distance::{RowAux, SparseDistance};
use super::hub_tree::build_sparse_hub_tree;
use super::tree::{build_sparse_forest, SparseFlatTree};
use crate::distance::Metric;
use crate::graph::{NeighborGraph, SearchGraph};
use crate::heap::NeighborHeap;
use crate::index::{BuildStats, GraphBuildResult, VertexOrder};
use crate::nndescent::{nn_descent_from_leaves, NNDescentParams, NNDescentStats, PairSource};
use crate::rng::FastRng;
use crate::search::{greedy_search_from_leaves, SearchWorkspace};
use rayon::prelude::*;
use std::time::Instant;

/// Exact distances between rows of a CSR matrix, for NN-descent.
struct SparsePairs<'a, D> {
    data: &'a CsrMatrix,
    aux: &'a [RowAux],
    distance: &'a D,
}

impl<D: SparseDistance> PairSource for SparsePairs<'_, D> {
    #[inline(always)]
    fn distances(&self, point: i32, candidates: &[i32], skip_self: bool, mut apply: impl FnMut(usize, i32, f32)) {
        let row = self.data.row(point as usize);
        let aux = &self.aux[point as usize];
        for (slot, &neighbor) in candidates.iter().enumerate() {
            if neighbor >= 0 && (!skip_self || neighbor != point) {
                let d = self.distance.distance(row, aux, self.data.row(neighbor as usize), &self.aux[neighbor as usize]);
                apply(slot, neighbor, d);
            }
        }
    }
}

fn row_aux(data: &CsrMatrix) -> Vec<RowAux> {
    (0..data.n_rows()).into_par_iter().map(|i| RowAux::of(data.row(i))).collect()
}

/// Whether trees for `metric` split by angle: pynndescent's angular metrics
/// (which add dice, jaccard, hellinger and hamming to the dense ones), and
/// inner_product, which pynndescent has for dense data only, as for dense.
fn angular_trees(metric: Metric) -> bool {
    matches!(
        metric,
        Metric::Cosine
            | Metric::InnerProduct
            | Metric::Dot
            | Metric::Correlation
            | Metric::TrueAngular
            | Metric::TSSS
            | Metric::Dice
            | Metric::Jaccard
            | Metric::Hellinger
            | Metric::Hamming
    )
}

/// Leaf size of the sparse hub search tree: pynndescent's
/// `DEFAULT_SEARCH_TREE_LEAF_SIZE`.
pub const DEFAULT_SPARSE_HUB_LEAF_SIZE: usize = 30;

/// Builder for [`SparseNNDescentIndex`]; options and defaults as
/// [`crate::NNDescentBuilder`].
pub struct SparseNNDescentBuilder {
    data: CsrMatrix,
    metric: Metric,
    n_neighbors: usize,
    n_trees: usize,
    search_tree_leaf_budget: usize,
    leaf_size: Option<usize>,
    max_candidates: Option<usize>,
    n_iters: Option<usize>,
    delta: f32,
    random_seed: u64,
    verbose: bool,
    diversify_prob: f32,
    diversify_relax: f32,
    reverse_diversify: bool,
    pruning_degree_multiplier: f32,
    vertex_order: VertexOrder,
    search_tree_leaf_size: Option<usize>,
}

impl SparseNNDescentBuilder {
    pub fn new(data: CsrMatrix) -> Self {
        Self {
            data,
            metric: Metric::Euclidean,
            n_neighbors: 30,
            n_trees: 8,
            search_tree_leaf_budget: 1,
            leaf_size: None,
            max_candidates: None,
            n_iters: None,
            delta: 0.001,
            random_seed: 42,
            verbose: false,
            diversify_prob: 1.0,
            diversify_relax: 1.0,
            reverse_diversify: false,
            pruning_degree_multiplier: 1.5,
            vertex_order: VertexOrder::Tree,
            search_tree_leaf_size: None,
        }
    }

    /// The metric; it selects angular trees (the distance itself is passed to
    /// the build).
    pub fn metric(mut self, metric: Metric) -> Self {
        self.metric = metric;
        self
    }
    pub fn n_neighbors(mut self, n: usize) -> Self {
        self.n_neighbors = n;
        self
    }
    pub fn n_trees(mut self, n: usize) -> Self {
        self.n_trees = n;
        self
    }
    pub fn search_tree_leaf_budget(mut self, n: usize) -> Self {
        self.search_tree_leaf_budget = n;
        self
    }
    pub fn leaf_size(mut self, size: usize) -> Self {
        self.leaf_size = Some(size);
        self
    }
    pub fn max_candidates(mut self, n: usize) -> Self {
        self.max_candidates = Some(n);
        self
    }
    pub fn n_iters(mut self, n: usize) -> Self {
        self.n_iters = Some(n);
        self
    }
    pub fn delta(mut self, d: f32) -> Self {
        self.delta = d;
        self
    }
    pub fn random_seed(mut self, seed: u64) -> Self {
        self.random_seed = seed;
        self
    }
    pub fn verbose(mut self, v: bool) -> Self {
        self.verbose = v;
        self
    }
    pub fn diversify_prob(mut self, prob: f32) -> Self {
        self.diversify_prob = prob;
        self
    }
    pub fn diversify_relax(mut self, relax: f32) -> Self {
        self.diversify_relax = relax;
        self
    }
    pub fn reverse_diversify(mut self, reverse: bool) -> Self {
        self.reverse_diversify = reverse;
        self
    }
    pub fn pruning_degree_multiplier(mut self, mult: f32) -> Self {
        self.pruning_degree_multiplier = mult;
        self
    }
    pub fn vertex_order(mut self, order: VertexOrder) -> Self {
        self.vertex_order = order;
        self
    }
    pub fn search_tree_leaf_size(mut self, size: usize) -> Self {
        self.search_tree_leaf_size = Some(size);
        self
    }

    fn params(&self) -> NNDescentParams {
        let n_points = self.data.n_rows();
        NNDescentParams {
            n_neighbors: self.n_neighbors,
            n_trees: self.n_trees,
            leaf_size: self.leaf_size.unwrap_or_else(|| (5 * self.n_neighbors).min(256).max(60)),
            max_candidates: self.max_candidates.unwrap_or_else(|| self.n_neighbors.min(60)),
            n_iters: self
                .n_iters
                .unwrap_or_else(|| crate::index::NNDescentBuilder::default_n_iters(n_points)),
            delta: self.delta,
            angular: angular_trees(self.metric),
            max_depth: 200,
            verbose: self.verbose,
            ..NNDescentParams::default()
        }
    }

    /// Run the forest and NN-descent; returns the sorted heap.
    fn nn_descent<D: SparseDistance>(&self, aux: &[RowAux], distance: &D) -> (NeighborHeap, NNDescentStats) {
        let params = self.params();
        let n_points = self.data.n_rows();
        let mut rng = FastRng::new(self.random_seed);
        if params.verbose {
            println!("Building sparse RP forest with {} trees...", params.n_trees);
        }
        let started = Instant::now();
        let forest = build_sparse_forest(
            &self.data, aux, params.n_trees, params.leaf_size, &mut rng, params.angular, params.max_depth,
        );
        let leaves: Vec<Vec<i32>> = forest.iter().flat_map(SparseFlatTree::leaves).collect();
        drop(forest);
        let forest_seconds = started.elapsed().as_secs_f64();
        let source = SparsePairs { data: &self.data, aux, distance };
        nn_descent_from_leaves(&leaves, n_points, &source, &params, &mut rng, forest_seconds)
    }

    /// Build only the sorted k-NN graph (distances corrected by `correction`).
    pub fn build_graph<D: SparseDistance>(self, distance: D, correction: Option<fn(f32) -> f32>) -> GraphBuildResult {
        let started = Instant::now();
        let aux = row_aux(&self.data);
        let (mut heap, nn_descent) = self.nn_descent(&aux, &distance);
        let sort_started = Instant::now();
        heap.sort_all();
        let sort_seconds = sort_started.elapsed().as_secs_f64();
        let correction_started = Instant::now();
        let distances = match correction {
            Some(correct) => heap.distances.iter().map(|&d| correct(d)).collect(),
            None => heap.distances,
        };
        let distance_correction_seconds = correction_started.elapsed().as_secs_f64();
        let raw_graph_seconds = nn_descent.total_seconds() + sort_seconds + distance_correction_seconds;
        GraphBuildResult {
            graph: NeighborGraph {
                indices: heap.indices,
                distances,
                n_points: self.data.n_rows(),
                k: self.n_neighbors,
            },
            stats: BuildStats {
                nn_descent,
                sort_seconds,
                distance_correction_seconds,
                raw_graph_seconds,
                total_seconds: started.elapsed().as_secs_f64(),
                ..Default::default()
            },
        }
    }

    /// Build the k-NN graph, deferring the search structures to
    /// [`SparseNNDescentIndex::prepare`].
    pub fn build_unprepared<D: SparseDistance>(
        self,
        distance: D,
        correction: Option<fn(f32) -> f32>,
    ) -> SparseNNDescentIndex<D> {
        let started = Instant::now();
        let aux = row_aux(&self.data);
        let (mut heap, nn_descent) = self.nn_descent(&aux, &distance);
        let sort_started = Instant::now();
        heap.sort_all();
        let sort_seconds = sort_started.elapsed().as_secs_f64();
        let correction_started = Instant::now();
        let neighbor_distances = match correction {
            Some(correct) => heap.distances.iter().map(|&d| correct(d)).collect(),
            None => heap.distances.clone(),
        };
        let distance_correction_seconds = correction_started.elapsed().as_secs_f64();
        let raw_graph_seconds = nn_descent.total_seconds() + sort_seconds + distance_correction_seconds;
        let construction_distances = correction.map(|_| heap.distances);
        let n_points = self.data.n_rows();
        SparseNNDescentIndex {
            n_points,
            distance,
            distance_correction: correction,
            n_neighbors: self.n_neighbors,
            neighbor_indices: heap.indices,
            neighbor_distances,
            search_graph: SearchGraph::new(n_points),
            search_tree: None,
            search_tree_leaf_budget: self.search_tree_leaf_budget,
            vertex_order: (0..n_points).collect(),
            min_distance: f32::INFINITY,
            rng_seed: self.random_seed,
            build_stats: BuildStats {
                nn_descent,
                sort_seconds,
                distance_correction_seconds,
                raw_graph_seconds,
                total_seconds: started.elapsed().as_secs_f64(),
                ..Default::default()
            },
            construction_distances,
            diversify_prob: self.diversify_prob,
            diversify_relax: self.diversify_relax,
            reverse_diversify: self.reverse_diversify,
            pruning_degree_multiplier: self.pruning_degree_multiplier,
            vertex_order_method: self.vertex_order,
            search_tree_leaf_size: self.search_tree_leaf_size.unwrap_or(DEFAULT_SPARSE_HUB_LEAF_SIZE),
            angular_trees: angular_trees(self.metric),
            prepared: false,
            data: self.data,
            aux,
        }
    }

    /// Build the index, ready for queries.
    pub fn build<D: SparseDistance>(self, distance: D, correction: Option<fn(f32) -> f32>) -> SparseNNDescentIndex<D> {
        let mut index = self.build_unprepared(distance, correction);
        index.prepare();
        index
    }
}

/// An NN-descent index over sparse rows.
///
/// With the `serde` feature everything but `distance_correction` is
/// serialized; set it again after loading.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "serde",
    serde(bound(serialize = "D: serde::Serialize", deserialize = "D: serde::Deserialize<'de>"))
)]
pub struct SparseNNDescentIndex<D: SparseDistance> {
    /// The rows, in the search order once prepared (see `vertex_order`).
    pub data: CsrMatrix,
    /// Each row's sums.
    pub aux: Vec<RowAux>,
    pub n_points: usize,
    pub distance: D,
    #[cfg_attr(feature = "serde", serde(skip))]
    pub distance_correction: Option<fn(f32) -> f32>,
    pub n_neighbors: usize,
    /// The k-NN graph in original ids, `n_points x n_neighbors`.
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_le"))]
    pub neighbor_indices: Vec<i32>,
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_le"))]
    pub neighbor_distances: Vec<f32>,
    pub search_graph: SearchGraph,
    pub search_tree: Option<SparseFlatTree>,
    pub search_tree_leaf_budget: usize,
    /// `vertex_order[internal] = original` id.
    pub vertex_order: Vec<usize>,
    /// The smallest construction distance in the graph, as pynndescent
    /// records; its sparse search, like this one, does not use it.
    pub min_distance: f32,
    rng_seed: u64,
    pub build_stats: BuildStats,
    construction_distances: Option<Vec<f32>>,
    diversify_prob: f32,
    diversify_relax: f32,
    reverse_diversify: bool,
    pruning_degree_multiplier: f32,
    vertex_order_method: VertexOrder,
    search_tree_leaf_size: usize,
    angular_trees: bool,
    prepared: bool,
}

impl<D: SparseDistance> SparseNNDescentIndex<D> {
    pub fn n_cols(&self) -> usize {
        self.data.n_cols
    }

    pub fn is_prepared(&self) -> bool {
        self.prepared
    }

    /// Build the search graph and tree, and lay the rows out in search order.
    /// A no-op once prepared.
    pub fn prepare(&mut self) {
        if self.prepared {
            return;
        }
        let started = Instant::now();
        let construction = self.construction_distances.as_deref().unwrap_or(&self.neighbor_distances);
        let (data, aux, distance) = (&self.data, &self.aux, &self.distance);
        let pair_distance = |c: i32, j: i32| {
            let (c, j) = (c as usize, j as usize);
            distance.distance(data.row(c), &aux[c], data.row(j), &aux[j])
        };
        let (mut search_graph, min_distance) = SearchGraph::from_dense_diversified_with(
            &self.neighbor_indices,
            construction,
            self.n_points,
            self.n_neighbors,
            &pair_distance,
            self.diversify_prob,
            self.diversify_relax,
            self.reverse_diversify,
            self.pruning_degree_multiplier,
            None,
        );
        self.build_stats.search_graph_seconds = started.elapsed().as_secs_f64();

        let started = Instant::now();
        // The hub tree over the k-NN graph, as pynndescent's prepare() builds.
        let mut tree = build_sparse_hub_tree(
            &self.data, &self.aux, &self.neighbor_indices, self.search_tree_leaf_size, 200, self.angular_trees,
        );
        self.build_stats.search_tree_seconds = started.elapsed().as_secs_f64();

        let started = Instant::now();
        let vertex_order: Vec<usize> = match self.vertex_order_method {
            VertexOrder::Rcm => search_graph.reverse_cuthill_mckee(),
            VertexOrder::Tree => tree.indices.iter().map(|&idx| idx as usize).collect(),
        };
        let mut old_to_new = vec![usize::MAX; self.n_points];
        for (new_idx, &old_idx) in vertex_order.iter().enumerate() {
            old_to_new[old_idx] = new_idx;
        }
        self.data = self.data.select_rows(&vertex_order);
        self.aux = vertex_order.iter().map(|&old| self.aux[old]).collect();
        search_graph.reorder(&vertex_order);
        search_graph.build_padded();
        tree.remap_indices(&old_to_new);
        self.search_tree = Some(tree);
        self.search_graph = search_graph;
        self.vertex_order = vertex_order;
        self.min_distance = min_distance;
        self.construction_distances = None;
        self.prepared = true;
        self.build_stats.layout_seconds = started.elapsed().as_secs_f64();
        self.build_stats.total_seconds += self.build_stats.search_graph_seconds
            + self.build_stats.search_tree_seconds
            + self.build_stats.layout_seconds;
    }

    /// The `k` nearest neighbours of `query` (original ids, `-1` past the
    /// points found) and their corrected distances. Panics unless prepared.
    pub fn query_one_with_workspace(
        &self,
        query: SparseRow<'_>,
        query_id: usize,
        k: usize,
        epsilon: f32,
        workspace: &mut SearchWorkspace,
    ) -> (Vec<i32>, Vec<f32>) {
        assert!(self.prepared, "prepare() the index before querying it");
        let query_aux = RowAux::of(query);
        let mut rng = FastRng::new(self.rng_seed.wrapping_add(query_id as u64));
        let tree = self.search_tree.as_ref();
        let tree_indices = tree.map_or(&[][..], |tree| &tree.indices[..]);
        let budget = self.search_tree_leaf_budget;
        let (mut indices, mut distances) = greedy_search_from_leaves(
            tree_indices,
            |rng, frontier, leaves| {
                if let Some(tree) = tree {
                    tree.search_leaves(query, rng, budget, frontier, leaves);
                }
            },
            &self.search_graph,
            k,
            // pynndescent's graph counts each point itself among its
            // neighbours; rinnd's does not.
            k.min(self.n_neighbors + 1),
            epsilon,
            // pynndescent's sparse search bound, (1 + epsilon) times the k-th
            // distance (its dense search, like rinnd's, uses min_distance).
            0.0,
            &mut rng,
            workspace,
            |idx| {
                let idx = idx as usize;
                self.distance.distance(query, &query_aux, self.data.row(idx), &self.aux[idx])
            },
        );
        for idx in &mut indices {
            if *idx >= 0 {
                *idx = self.vertex_order[*idx as usize] as i32;
            }
        }
        if let Some(correct) = self.distance_correction {
            for d in &mut distances {
                *d = correct(*d);
            }
        }
        indices.resize(k, -1);
        distances.resize(k, f32::INFINITY);
        (indices, distances)
    }

    /// Query every row of `queries` (in parallel); returns `n_queries x k`
    /// row-major indices and distances.
    pub fn query(&self, queries: &CsrMatrix, k: usize, epsilon: f32) -> (Vec<i32>, Vec<f32>) {
        assert_eq!(queries.n_cols, self.data.n_cols, "queries have the wrong number of columns");
        let n_queries = queries.n_rows();
        let mut indices = vec![-1; n_queries * k];
        let mut distances = vec![f32::INFINITY; n_queries * k];
        if k == 0 {
            return (indices, distances);
        }
        indices
            .par_chunks_mut(k)
            .zip(distances.par_chunks_mut(k))
            .enumerate()
            .with_min_len(16)
            .for_each_init(
                || SearchWorkspace::new(self.n_points, k),
                |workspace, (i, (out_indices, out_distances))| {
                    let (found_indices, found_distances) =
                        self.query_one_with_workspace(queries.row(i), i, k, epsilon, workspace);
                    out_indices.copy_from_slice(&found_indices);
                    out_distances.copy_from_slice(&found_distances);
                },
            );
        (indices, distances)
    }

    /// The search graph with original ids.
    pub fn search_graph_original_order(&self) -> SearchGraph {
        let mut inverse = vec![0; self.n_points];
        for (internal, &original) in self.vertex_order.iter().enumerate() {
            inverse[original] = internal;
        }
        let mut graph = self.search_graph.clone();
        graph.reorder(&inverse);
        graph
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::distance::{SparseAlternativeCosine, SparseSquaredEuclidean};

    /// `n` sparse points in `dim` columns, about `nnz` nonzeros each, drawn
    /// around 10 centers.
    fn data(n: usize, dim: usize, nnz: usize, seed: u64) -> CsrMatrix {
        let mut rng = FastRng::new(seed);
        let centers: Vec<Vec<usize>> = (0..10).map(|_| (0..nnz).map(|_| rng.next_index(dim)).collect()).collect();
        let mut dense = vec![0.0f32; n * dim];
        for i in 0..n {
            let center = &centers[i % 10];
            for &c in center {
                if rng.next_float() < 0.8 {
                    dense[i * dim + c] = 1.0 + rng.next_float();
                }
            }
            for _ in 0..nnz / 4 {
                dense[i * dim + rng.next_index(dim)] = rng.next_float();
            }
        }
        CsrMatrix::from_dense(&dense, n, dim)
    }

    fn exact<D: SparseDistance>(data: &CsrMatrix, queries: &CsrMatrix, k: usize, distance: &D, skip_self: bool) -> Vec<Vec<i32>> {
        let aux = row_aux(data);
        (0..queries.n_rows())
            .map(|q| {
                let qa = RowAux::of(queries.row(q));
                let mut all: Vec<(f32, i32)> = (0..data.n_rows())
                    .filter(|&i| !skip_self || i != q)
                    .map(|i| (distance.distance(queries.row(q), &qa, data.row(i), &aux[i]), i as i32))
                    .collect();
                all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                all.into_iter().take(k).map(|(_, i)| i).collect()
            })
            .collect()
    }

    fn recall(found: &[i32], k: usize, truth: &[Vec<i32>]) -> f64 {
        let mut hits = 0;
        for (q, row) in truth.iter().enumerate() {
            let found = &found[q * k..(q + 1) * k];
            hits += row.iter().filter(|i| found.contains(i)).count();
        }
        hits as f64 / (truth.len() * k) as f64
    }

    #[test]
    fn graph_and_queries_have_high_recall() {
        let (n, dim, k) = (2000, 500, 10);
        // Queries from the same distribution, not in the index.
        let all = data(n + 200, dim, 20, 1);
        let points = all.select_rows(&(0..n).collect::<Vec<_>>());
        let queries = all.select_rows(&(n..n + 200).collect::<Vec<_>>());
        let distance = SparseSquaredEuclidean::new(dim);
        let index = SparseNNDescentBuilder::new(points.clone())
            .n_neighbors(k)
            .n_trees(4)
            .random_seed(3)
            .build(distance, Some(|d: f32| d.sqrt()));

        // The graph excludes each point itself.
        let truth = exact(&points, &points, k - 1, &distance, true);
        let graph: Vec<i32> = (0..n)
            .flat_map(|i| {
                index.neighbor_indices[i * k..(i + 1) * k].iter().copied().filter(move |&j| j != i as i32).take(k - 1)
            })
            .collect();
        assert!(recall(&graph, k - 1, &truth) > 0.95);

        let (found, distances) = index.query(&queries, k, 0.1);
        let truth = exact(&points, &queries, k, &distance, false);
        let r = recall(&found, k, &truth);
        assert!(r > 0.95, "query recall {r}");
        // Distances are corrected (square-rooted) and match exact ones.
        let aux = row_aux(&points);
        for q in 0..5 {
            let qa = RowAux::of(queries.row(q));
            for slot in 0..k {
                let idx = found[q * k + slot] as usize;
                let expected = distance.distance(queries.row(q), &qa, points.row(idx), &aux[idx]).sqrt();
                assert!((distances[q * k + slot] - expected).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn cosine_graph_only_matches_the_full_build() {
        let points = data(1000, 300, 15, 4);
        let distance = SparseAlternativeCosine::new(300);
        let correction = Some(crate::distance::correct_alternative_cosine as fn(f32) -> f32);
        let full = SparseNNDescentBuilder::new(points.clone()).metric(Metric::Cosine).n_neighbors(8).build_unprepared(distance, correction);
        let graph = SparseNNDescentBuilder::new(points).metric(Metric::Cosine).n_neighbors(8).build_graph(distance, correction);
        assert_eq!(full.neighbor_indices, graph.graph.indices);
        assert_eq!(full.neighbor_distances, graph.graph.distances);
        assert!(graph.graph.distances.iter().all(|&d| (0.0..=1.0).contains(&d)));
    }

    #[test]
    fn rcm_order_and_empty_rows_work() {
        let mut points = data(500, 100, 10, 5);
        // Make the first 20 rows empty.
        let mut dense = points.to_dense();
        dense[..20 * 100].iter_mut().for_each(|v| *v = 0.0);
        points = CsrMatrix::from_dense(&dense, 500, 100);
        let distance = SparseAlternativeCosine::new(100);
        let index = SparseNNDescentBuilder::new(points.clone())
            .metric(Metric::Cosine)
            .n_neighbors(10)
            .vertex_order(VertexOrder::Rcm)
            .build(distance, Some(crate::distance::correct_alternative_cosine));
        let (found, distances) = index.query(&points, 5, 0.1);
        // Cosine distance is 0 between empty rows and 1 from an empty row to
        // any other.
        for q in 0..20 {
            for slot in 0..5 {
                let expected = if found[q * 5 + slot] < 20 { 0.0 } else { 1.0 };
                assert_eq!(distances[q * 5 + slot], expected, "row {q}: {:?}", &found[q * 5..q * 5 + 5]);
            }
        }
        // Non-empty rows find themselves, except some whose search starts in
        // another cluster: clusters use their own columns, so the graph has a
        // component per cluster, and a row sharing no column with a tree
        // node's hubs has a zero margin there, which sends it to a random
        // side (as in pynndescent).
        let hits = (20..500).filter(|&q| found[q * 5] == q as i32 || distances[q * 5] == 0.0).count();
        assert!(hits >= 456, "{hits} of 480 rows found themselves");
    }
}
