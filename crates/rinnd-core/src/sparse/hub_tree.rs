//! Graph-informed ("hub") search tree over sparse rows, as pynndescent
//! builds for sparse data (`hub_tree.make_hub_search_tree` with its default
//! split options; see [`crate::tree::build_hub_tree`] for dense rows).
//!
//! Each node considers the hyperplanes between all pairs of its three highest
//! in-degree points ("hubs", ties to the earlier point) and takes the most
//! balanced; when none puts at least `MIN_SPLIT_BALANCE` (10%) of the points on
//! its smaller side, the most balanced direction is moved to the median
//! margin, and a node that still cannot be split becomes a leaf. Planes and
//! margins follow pynndescent's sparse ones: euclidean planes are the
//! (unnormalized) difference of the hubs with the offset of their midpoint,
//! and angular planes the normalized difference of the normalized hubs.
//! pynndescent's planes are `left - right` with positive margins going left;
//! these are `right - left` with positive margins going right (child 1), the
//! same partition. Partitions are stable, and the tree does not depend on the
//! number of threads.
//!
//! As the dense hub tree does (see [`crate::tree::build_hub_tree`]), and
//! unlike pynndescent, hubs are distinct points (no degenerate plane between
//! two of them; only a node of identical rows splits on a zero plane, by rank)
//! and each point's final side is the one a search routes it to
//! ([`super::tree::sparse_side`]: the search's f32 margin, and ties by a hash
//! of the row and the node, not by rank). Every indexed row, queried as
//! itself, then reaches the leaf that holds it, including rows on a plane
//! because they share no column with its hubs.

use super::csr::{CsrMatrix, SparseRow};
use super::distance::RowAux;
use super::tree::{sparse_side, SparseFlatTree};
use crate::tree::tie;
use crate::tree::accepts_split;
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, Ordering};

/// Norms below this count as 1, as in pynndescent; angular hubs whose
/// normalized difference is shorter are parallel (the same direction).
const EPS: f64 = 1e-8;

const HUBS: usize = 3;
const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

/// Nodes with at least this many points score them against dense copies of
/// the planes instead of merging column lists.
const SCATTER_MIN_POINTS: usize = 32;
/// Nodes with more points compute margins in parallel and split their
/// children in parallel.
const PARALLEL_MARGINS: usize = 1 << 15;
const PARALLEL_CHILDREN: usize = 1 << 11;

thread_local! {
    /// `HUBS` dense rows of `n_cols` for scoring; all zeros between uses.
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

struct Plane {
    indices: Vec<u32>,
    values: Vec<f32>,
    offset: f64,
}

enum Built {
    Leaf { start: usize, end: usize },
    Split { plane: Plane, left: Box<Built>, right: Box<Built> },
}

struct Builder<'a> {
    data: &'a CsrMatrix,
    aux: &'a [RowAux],
    degrees: Vec<u32>,
    leaf_size: usize,
    max_depth: usize,
    angular: bool,
}

/// Build the hub search tree of the rows of `data` (with their [`RowAux`])
/// from their k-NN graph (`neighbors`, one row of ids per point, negative
/// entries absent).
pub fn build_sparse_hub_tree(
    data: &CsrMatrix,
    aux: &[RowAux],
    neighbors: &[i32],
    leaf_size: usize,
    max_depth: usize,
    angular: bool,
) -> SparseFlatTree {
    let n_points = data.n_rows();
    assert_eq!(aux.len(), n_points);
    assert!(n_points > 0 && n_points <= i32::MAX as usize);
    let counts: Vec<AtomicU32> = (0..n_points).map(|_| AtomicU32::new(0)).collect();
    neighbors.par_chunks(1 << 16).for_each(|chunk| {
        for &neighbor in chunk {
            if neighbor >= 0 && (neighbor as usize) < n_points {
                counts[neighbor as usize].fetch_add(1, Ordering::Relaxed);
            }
        }
    });
    let builder = Builder {
        data,
        aux,
        degrees: counts.into_iter().map(AtomicU32::into_inner).collect(),
        leaf_size: leaf_size.max(1),
        max_depth,
        angular,
    };
    let mut ids: Vec<i32> = (0..n_points as i32).collect();
    let root = builder.build(&mut ids, 0, 0);

    let mut tree = SparseFlatTree::default();
    tree.hyperplanes.n_cols = data.n_cols;
    tree.hyperplanes.indptr = vec![0];
    flatten(root, &mut tree);
    tree.indices = ids;
    tree
}

/// Append `node` and its subtree in pre-order; returns its node number.
fn flatten(node: Built, tree: &mut SparseFlatTree) -> i32 {
    let id = tree.children.len();
    tree.children.push([0, 0]);
    tree.offsets.push(0.0);
    match node {
        Built::Leaf { start, end } => {
            tree.hyperplanes.indptr.push(tree.hyperplanes.indices.len() as u64);
            tree.children[id] = [-(start as i32), -(end as i32)];
        }
        Built::Split { plane, left, right } => {
            tree.hyperplanes.indices.extend_from_slice(&plane.indices);
            tree.hyperplanes.values.extend_from_slice(&plane.values);
            tree.hyperplanes.indptr.push(tree.hyperplanes.indices.len() as u64);
            tree.offsets[id] = plane.offset as f32;
            let left = flatten(*left, tree);
            let right = flatten(*right, tree);
            tree.children[id] = [left, right];
        }
    }
    id as i32
}

/// pynndescent's `abs(norm) < EPS` guard: such norms count as 1.
#[inline(always)]
fn guarded(norm: f32) -> f32 {
    if (norm as f64).abs() < EPS {
        1.0
    } else {
        norm
    }
}

impl Builder<'_> {
    /// The node's (up to) three highest in-degree distinct points; ties go
    /// to the earlier point, which has the lower id (partitions are stable).
    /// Of rows whose plane would be degenerate ([`Self::same`]), only the
    /// best (the earliest on ties) is a hub; fewer than two hubs means every
    /// row of the node is the same.
    fn hubs(&self, ids: &[i32]) -> Vec<i32> {
        let mut top: Vec<(u32, i32)> = Vec::with_capacity(HUBS + 1);
        for &id in ids {
            let degree = self.degrees[id as usize];
            if top.len() == HUBS && degree <= top.last().unwrap().0 {
                continue;
            }
            match top.iter().position(|&(_, hub)| self.same(hub, id)) {
                // A better copy of a hub replaces it; a later equal one does not.
                Some(copy) if degree > top[copy].0 => {
                    top.remove(copy);
                }
                Some(_) => continue,
                None => {}
            }
            let position = top.iter().position(|other| degree > other.0).unwrap_or(top.len());
            top.insert(position, (degree, id));
            top.truncate(HUBS);
        }
        top.into_iter().map(|(_, id)| id).collect()
    }

    /// Whether the plane between rows `a` and `b` is degenerate: the rows are
    /// equal, or (angular) their normalized difference is shorter than `EPS`.
    fn same(&self, a: i32, b: i32) -> bool {
        let plane = self.difference(a, b);
        if self.angular {
            ((plane.values.iter().map(|&h| h * h).sum::<f32>().sqrt()) as f64) < EPS
        } else {
            plane.indices.is_empty()
        }
    }

    /// The hyperplane `right - left` between two hubs (see the module
    /// documentation).
    fn plane(&self, left: i32, right: i32) -> Plane {
        let mut plane = self.difference(left, right);
        if self.angular {
            let length = guarded(plane.values.iter().map(|&h| h * h).sum::<f32>().sqrt());
            plane.values.iter_mut().for_each(|h| *h /= length);
            plane.offset = 0.0;
        }
        plane
    }

    /// `right - left` (of the normalized rows for angular trees), with the
    /// offset through their midpoint; not yet normalized.
    fn difference(&self, left: i32, right: i32) -> Plane {
        let (l, r) = (self.data.row(left as usize), self.data.row(right as usize));
        let (scale_l, scale_r) = if self.angular {
            let norm = |id: i32| guarded(self.aux[id as usize].sumsq.sqrt());
            (1.0 / norm(left), 1.0 / norm(right))
        } else {
            (1.0, 1.0)
        };
        let (mut indices, mut values) = (Vec::new(), Vec::new());
        let mut midpoint = 0.0f64;
        let mut push = |column: u32, x: f32, y: f32| {
            let h = y * scale_r - x * scale_l;
            if h != 0.0 {
                indices.push(column);
                values.push(h);
                midpoint += (h * ((x + y) * 0.5)) as f64;
            }
        };
        let (li, lv, ri, rv) = (l.indices, l.values, r.indices, r.values);
        let (mut i, mut j) = (0, 0);
        while i < li.len() || j < ri.len() {
            if j >= ri.len() || (i < li.len() && li[i] < ri[j]) {
                push(li[i], lv[i], 0.0);
                i += 1;
            } else if i >= li.len() || ri[j] < li[i] {
                push(ri[j], 0.0, rv[j]);
                j += 1;
            } else {
                push(li[i], lv[i], rv[j]);
                i += 1;
                j += 1;
            }
        }
        Plane { indices, values, offset: -midpoint }
    }

    /// Margins of the points `ids` against `planes`.
    fn margins(&self, ids: &[i32], planes: &[Plane]) -> Vec<[f64; HUBS]> {
        let n_cols = self.data.n_cols;
        let score = |dense: &[f32], id: i32| {
            let row = self.data.row(id as usize);
            let mut out = [0.0f64; HUBS];
            for (slot, plane) in planes.iter().enumerate() {
                let weights = &dense[slot * n_cols..(slot + 1) * n_cols];
                let mut sum = plane.offset;
                for (&c, &v) in row.indices.iter().zip(row.values) {
                    sum += (weights[c as usize] * v) as f64;
                }
                out[slot] = sum;
            }
            out
        };
        if ids.len() >= PARALLEL_MARGINS {
            let mut dense = vec![0.0f32; HUBS * n_cols];
            scatter(&mut dense, n_cols, planes);
            return ids.par_iter().with_min_len(1024).map(|&id| score(&dense, id)).collect();
        }
        if ids.len() >= SCATTER_MIN_POINTS {
            return SCRATCH.with(|scratch| {
                let mut dense = scratch.borrow_mut();
                if dense.len() < HUBS * n_cols {
                    dense.resize(HUBS * n_cols, 0.0);
                }
                scatter(&mut dense, n_cols, planes);
                let margins = ids.iter().map(|&id| score(&dense, id)).collect();
                for (slot, plane) in planes.iter().enumerate() {
                    for &c in &plane.indices {
                        dense[slot * n_cols + c as usize] = 0.0;
                    }
                }
                margins
            });
        }
        ids.iter()
            .map(|&id| {
                let point = self.data.row(id as usize);
                let mut out = [0.0f64; HUBS];
                for (slot, plane) in planes.iter().enumerate() {
                    out[slot] = plane.offset
                        + merge_dot(SparseRow { indices: &plane.indices, values: &plane.values }, point);
                }
                out
            })
            .collect()
    }

    /// The split of a node: its plane and each point's side, or `None` to
    /// make it a leaf.
    fn split(&self, ids: &[i32]) -> Option<(Plane, Vec<u8>)> {
        let n = ids.len();
        let hubs = self.hubs(ids);
        if hubs.len() == 1 {
            // Every row is the same: any split routes a query to copies of
            // itself, so halve the node by rank to keep leaves small.
            let zero = Plane { indices: Vec::new(), values: Vec::new(), offset: 0.0 };
            return Some((zero, (0..n).map(|rank| (rank % 2) as u8).collect()));
        }
        let mut planes: Vec<Plane> = PAIRS
            .iter()
            .filter(|&&(_, j)| j < hubs.len())
            .map(|&(i, j)| self.plane(hubs[i], hubs[j]))
            .collect();
        if planes.is_empty() {
            return None;
        }
        let margins = self.margins(ids, &planes);
        let row = |id: i32| self.data.row(id as usize);
        // Sides by the f64 margins, to choose the plane and its shift; ties
        // go as searches break them.
        let sides_of = |candidate: usize, shift: f64| -> Vec<u8> {
            let plane = &planes[candidate];
            let salt = tie::node_salt(tie::hash_sparse(&plane.indices, &plane.values), (plane.offset - shift) as f32);
            margins
                .iter()
                .zip(ids)
                .map(|(m, &id)| {
                    let point = row(id);
                    tie::side((m[candidate] - shift) as f32, || tie::hash_sparse(point.indices, point.values), || salt) as u8
                })
                .collect()
        };
        let smaller = |sides: &[u8]| {
            let right = sides.iter().map(|&s| s as usize).sum::<usize>();
            right.min(n - right)
        };
        let accept = |small: usize| accepts_split(small, n);
        // The final sides are the ones searches route the rows to, with the
        // offset as stored. A margin farther from zero than its rounding
        // error can be (a search's f32 dot product over at most `nnz` shared
        // columns errs by at most `nnz * u * |x| |h|`, with `u` the f32 unit
        // roundoff, and the build's f32 products by `u` of the same; offsets
        // and the sum by `u` of their size), with a factor 2 to spare, has a
        // search's sign and no tie; only the others are routed as searches
        // are.
        let routed = |candidate: usize, shift: f64| {
            let plane = &planes[candidate];
            let offset64 = plane.offset - shift;
            let offset = offset64 as f32;
            let hyperplane = SparseRow { indices: &plane.indices, values: &plane.values };
            let unit = f32::EPSILON as f64 / 2.0;
            let plane_norm = plane.values.iter().map(|&h| (h as f64) * (h as f64)).sum::<f64>().sqrt();
            let sides: Vec<u8> = margins
                .iter()
                .zip(ids)
                .map(|(m, &id)| {
                    let point = row(id);
                    let margin = m[candidate] - shift;
                    let bound = 4.0 * (point.indices.len() + 1) as f64 * unit * plane_norm * self.aux[id as usize].sumsq64.sqrt()
                        + 2.0 * unit * (offset64.abs() + margin.abs())
                        + tie::TIE_EPS as f64;
                    if margin.abs() > bound {
                        (margin > 0.0) as u8
                    } else {
                        sparse_side(point, hyperplane, offset) as u8
                    }
                })
                .collect();
            accept(smaller(&sides)).then_some((offset, sides))
        };
        let finish = |mut plane: Plane, (offset, sides): (f32, Vec<u8>)| {
            plane.offset = offset as f64;
            (plane, sides)
        };
        // The most balanced candidate, the first on ties.
        let (mut best, mut best_small) = (0, 0);
        for candidate in 0..planes.len() {
            let small = smaller(&sides_of(candidate, 0.0));
            if candidate == 0 || small > best_small {
                (best, best_small) = (candidate, small);
            }
        }
        if accept(best_small) {
            let routed = routed(best, 0.0)?;
            return Some(finish(planes.swap_remove(best), routed));
        }
        // Move the most balanced direction to the median margin.
        let mut values: Vec<f64> = margins.iter().map(|m| m[best]).collect();
        let middle = n / 2;
        let (_, &mut upper, _) = values.select_nth_unstable_by(middle, f64::total_cmp);
        let shift = if n % 2 == 0 {
            let lower = values[..middle].iter().copied().fold(f64::NEG_INFINITY, f64::max);
            0.5 * (lower + upper)
        } else {
            upper
        };
        if !accept(smaller(&sides_of(best, shift))) {
            return None;
        }
        let routed = routed(best, shift)?;
        Some(finish(planes.swap_remove(best), routed))
    }

    /// Build the subtree of the points `ids` (at positions `base..` of the
    /// final order), partitioning them in place.
    fn build(&self, ids: &mut [i32], base: usize, depth: usize) -> Built {
        let n = ids.len();
        let leaf = Built::Leaf { start: base, end: base + n };
        if n <= self.leaf_size || depth >= self.max_depth {
            return leaf;
        }
        let Some((plane, sides)) = self.split(ids) else {
            return leaf;
        };
        let mut right: Vec<i32> = Vec::with_capacity(n);
        let mut n_left = 0;
        for position in 0..n {
            if sides[position] == 0 {
                ids[n_left] = ids[position];
                n_left += 1;
            } else {
                right.push(ids[position]);
            }
        }
        ids[n_left..].copy_from_slice(&right);
        drop((right, sides));
        let (left_ids, right_ids) = ids.split_at_mut(n_left);
        let (left, right) = if n >= PARALLEL_CHILDREN {
            rayon::join(
                || self.build(left_ids, base, depth + 1),
                || self.build(right_ids, base + n_left, depth + 1),
            )
        } else {
            (self.build(left_ids, base, depth + 1), self.build(right_ids, base + n_left, depth + 1))
        };
        Built::Split { plane, left: Box::new(left), right: Box::new(right) }
    }
}

fn scatter(dense: &mut [f32], n_cols: usize, planes: &[Plane]) {
    for (slot, plane) in planes.iter().enumerate() {
        for (&c, &v) in plane.indices.iter().zip(&plane.values) {
            dense[slot * n_cols + c as usize] = v;
        }
    }
}

/// `sum a_i b_i` over shared columns, each product added in f64.
fn merge_dot(a: SparseRow<'_>, b: SparseRow<'_>) -> f64 {
    let (ai, av, bi, bv) = (a.indices, a.values, b.indices, b.values);
    let (mut i, mut j) = (0, 0);
    let mut sum = 0.0f64;
    while i < ai.len() && j < bi.len() {
        let (x, y) = (ai[i], bi[j]);
        if x == y {
            sum += (av[i] * bv[j]) as f64;
            i += 1;
            j += 1;
        } else if x < y {
            i += 1;
        } else {
            j += 1;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::FastRng;

    /// Clustered sparse rows: each cluster has its own columns.
    fn clustered(n: usize, n_cols: usize, seed: u64) -> CsrMatrix {
        let mut rng = FastRng::new(seed);
        let centres: Vec<Vec<u32>> = (0..20).map(|_| (0..12).map(|_| rng.next_index(n_cols) as u32).collect()).collect();
        let mut dense = vec![0.0f32; n * n_cols];
        for p in 0..n {
            let centre = &centres[rng.next_index(20)];
            for &c in centre {
                if rng.next_float() < 0.8 {
                    dense[p * n_cols + c as usize] = 1.0 + rng.next_float();
                }
            }
            dense[p * n_cols + rng.next_index(n_cols)] += rng.next_float();
        }
        CsrMatrix::from_dense(&dense, n, n_cols)
    }

    fn knn(data: &CsrMatrix, k: usize) -> Vec<i32> {
        let n = data.n_rows();
        let dense = data.to_dense();
        let dim = data.n_cols;
        let row = |p: usize| &dense[p * dim..(p + 1) * dim];
        (0..n)
            .flat_map(|p| {
                let mut d: Vec<(f32, i32)> = (0..n)
                    .filter(|&q| q != p)
                    .map(|q| (row(p).iter().zip(row(q)).map(|(a, b)| (a - b) * (a - b)).sum(), q as i32))
                    .collect();
                d.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                d[..k].iter().map(|&(_, q)| q).collect::<Vec<_>>()
            })
            .collect()
    }

    /// The leaf a search routes `point` to.
    fn route(tree: &SparseFlatTree, point: SparseRow<'_>) -> (usize, usize) {
        let (mut frontier, mut leaves) = (Vec::new(), Vec::new());
        tree.search_leaves(point, &mut FastRng::new(0), 1, &mut frontier, &mut leaves);
        leaves[0]
    }

    fn aux(data: &CsrMatrix) -> Vec<RowAux> {
        (0..data.n_rows()).map(|i| RowAux::of(data.row(i))).collect()
    }

    #[test]
    fn sparse_hub_tree_routes_points_to_their_leaves_and_keeps_neighbours_together() {
        let (n, k, leaf_size) = (2000, 10, 30);
        let data = clustered(n, 300, 1);
        let aux = aux(&data);
        let neighbors = knn(&data, k);
        for angular in [false, true] {
            let tree = build_sparse_hub_tree(&data, &aux, &neighbors, leaf_size, 200, angular);
            let mut sorted = tree.indices.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..n as i32).collect::<Vec<_>>());
            assert_eq!(tree.hyperplanes.n_rows(), tree.n_nodes());
            tree.hyperplanes.validate().unwrap();
            let leaves = tree.leaves();
            assert_eq!(tree.n_nodes(), 2 * leaves.len() - 1);
            assert!(leaves.iter().all(|leaf| !leaf.is_empty() && leaf.len() <= leaf_size));
            assert!(leaves.len() < 4 * n / leaf_size, "{} leaves", leaves.len());
            // Every point routes to its own leaf, including rows that tie at
            // a node (at angular nodes, rows sharing no column with the hubs:
            // in this data, with cluster-specific columns, most rows), and
            // leaves hold many of their neighbours.
            let (mut routed, mut same_leaf) = (0, 0);
            for point in 0..n {
                let (start, end) = route(&tree, data.row(point));
                let leaf = &tree.indices[start..end];
                routed += leaf.contains(&(point as i32)) as usize;
                same_leaf += neighbors[point * k..(point + 1) * k].iter().filter(|q| leaf.contains(q)).count();
            }
            assert_eq!(routed, n, "angular={angular}: {routed} of {n} routed to their leaves");
            // Tied rows split by their hash, not by geometry, so angular
            // leaves hold fewer neighbours (0.5.3, splitting ties by rank:
            // 0.21 of them, with 940 of 2000 rows misrouted).
            let locality = if angular { 0.18 } else { 0.3 };
            assert!(same_leaf as f64 > locality * (n * k) as f64, "angular={angular}: {same_leaf}");
        }
    }

    #[test]
    fn sparse_hub_tree_does_not_depend_on_threads_and_splits_duplicates() {
        // 25 distinct rows, each 100 times: hubs are distinct rows, and only
        // nodes of one repeated row split by rank, so leaves stay small and
        // every row reaches a leaf of its copies.
        let base = clustered(25, 200, 3);
        let order: Vec<usize> = (0..2500).map(|i| i % 25).collect();
        let data = base.select_rows(&order);
        let aux = aux(&data);
        let neighbors = knn(&data, 8);
        let build = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| build_sparse_hub_tree(&data, &aux, &neighbors, 20, 200, false))
        };
        let (one, four) = (build(1), build(4));
        assert_eq!(one.indices, four.indices);
        assert_eq!(one.children, four.children);
        assert_eq!(one.hyperplanes, four.hyperplanes);
        assert_eq!(one.offsets, four.offsets);
        assert!(one.leaves().iter().all(|leaf| leaf.len() <= 20));
        for point in 0..2500 {
            let (start, end) = route(&one, data.row(point));
            assert!(one.indices[start..end].iter().any(|&q| q as usize % 25 == point % 25), "row {point}");
        }
    }

    #[test]
    fn planes_put_each_hub_on_its_side() {
        let data = clustered(50, 40, 5);
        let aux = aux(&data);
        for angular in [false, true] {
            let builder = Builder { data: &data, aux: &aux, degrees: vec![0; 50], leaf_size: 1, max_depth: 10, angular };
            for (l, r) in [(0, 1), (3, 7), (10, 20)] {
                let plane = builder.plane(l, r);
                let margins = builder.margins(&[l, r], std::slice::from_ref(&plane));
                assert!(margins[0][0] < 0.0 && margins[1][0] > 0.0, "angular={angular}");
                // Scattered margins agree with merged ones.
                let ids: Vec<i32> = (0..50).collect();
                let scattered = builder.margins(&ids, std::slice::from_ref(&plane));
                for (&id, m) in ids.iter().zip(&scattered) {
                    let merged = builder.margins(&[id], std::slice::from_ref(&plane))[0][0];
                    assert!((m[0] - merged).abs() < 1e-5);
                }
            }
        }
    }
}
