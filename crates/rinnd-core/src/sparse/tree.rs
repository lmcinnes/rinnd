//! Random projection trees over sparse rows, after pynndescent's sparse
//! trees: each node splits on the hyperplane between two random points of
//! the node, a sparse vector (the difference of the two rows, or of their
//! normalizations for angular trees).

use super::csr::{CsrMatrix, SparseRow};
use super::distance::RowAux;
use crate::rng::FastRng;
use crate::tree::tie;
use rayon::prelude::*;

/// Margins within this of zero are ties, broken at random while building a
/// forest (searches break them as [`sparse_side`] does).
const EPS: f32 = 1e-8;

/// Nodes with at least this many points score them against a dense copy of
/// the hyperplane instead of merging column lists.
const SCATTER_MIN_POINTS: usize = 32;

/// A random projection tree over sparse rows, flattened for search.
///
/// Node `i` has hyperplane `hyperplanes.row(i)` (empty for leaves) and offset
/// `offsets[i]`; a point's margin is its dot product with the hyperplane plus
/// the offset, and it goes to child `children[i][1]` when the margin is
/// positive. Leaves have `children[i] = [-start, -end]`, a range of
/// `indices`.
#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SparseFlatTree {
    pub hyperplanes: CsrMatrix,
    pub offsets: Vec<f32>,
    pub children: Vec<[i32; 2]>,
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_le"))]
    pub indices: Vec<i32>,
}

#[inline(always)]
pub(crate) fn sparse_dot(a: SparseRow<'_>, b: SparseRow<'_>) -> f32 {
    let (ai, av, bi, bv) = (a.indices, a.values, b.indices, b.values);
    let (mut i, mut j) = (0, 0);
    let mut sum = 0.0f32;
    while i < ai.len() && j < bi.len() {
        let (x, y) = (ai[i], bi[j]);
        if x == y {
            sum += av[i] * bv[j];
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

#[inline(always)]
fn choose_side(margin: f32, rng: &mut FastRng) -> usize {
    if margin > EPS {
        1
    } else if margin < -EPS {
        0
    } else {
        rng.next_bool() as usize
    }
}

/// The side (1 = right) of `plane` (with `offset`) that a search routes
/// `point` to: by the sign of its margin, ties by a hash of the point and the
/// plane (see `crate::tree::tie`), as the hub tree's build assigns them.
#[inline]
pub(crate) fn sparse_side(point: SparseRow<'_>, plane: SparseRow<'_>, offset: f32) -> usize {
    tie::side(
        sparse_dot(plane, point) + offset,
        || tie::hash_sparse(point.indices, point.values),
        || tie::node_salt(tie::hash_sparse(plane.indices, plane.values), offset),
    )
}

impl SparseFlatTree {
    /// The child of internal `node` that `point` routes to, and its margin
    /// (see [`sparse_side`]); `point_hash` caches the point's hash.
    #[inline(always)]
    fn route(&self, node: usize, point: SparseRow<'_>, point_hash: &mut Option<u64>) -> (usize, f32) {
        let (plane, offset) = (self.hyperplanes.row(node), self.offsets[node]);
        let margin = sparse_dot(plane, point) + offset;
        let side = tie::side(
            margin,
            || *point_hash.get_or_insert_with(|| tie::hash_sparse(point.indices, point.values)),
            || tie::node_salt(tie::hash_sparse(plane.indices, plane.values), offset),
        );
        (side, margin)
    }

    #[inline(always)]
    fn is_leaf(&self, node: usize) -> bool {
        self.children[node][0] <= 0
    }

    #[inline(always)]
    fn leaf_range(&self, node: usize) -> (usize, usize) {
        ((-self.children[node][0]) as usize, (-self.children[node][1]) as usize)
    }

    /// Find up to `leaf_budget` leaves for `point` by best-first traversal:
    /// the side of the point inherits its parent's priority, the other side
    /// is ranked by the margin crossed to reach it (as
    /// [`crate::tree::FlatTree::search_leaves`]). Ties go as
    /// [`sparse_side`] breaks them, so `rng` is unused.
    pub fn search_leaves(
        &self,
        point: SparseRow<'_>,
        _rng: &mut FastRng,
        leaf_budget: usize,
        frontier: &mut Vec<(f32, usize)>,
        leaves: &mut Vec<(usize, usize)>,
    ) {
        frontier.clear();
        leaves.clear();
        if self.children.is_empty() || leaf_budget == 0 {
            return;
        }
        let mut point_hash = None;
        if leaf_budget == 1 {
            let mut node = 0;
            while !self.is_leaf(node) {
                let (side, _) = self.route(node, point, &mut point_hash);
                node = self.children[node][side] as usize;
            }
            leaves.push(self.leaf_range(node));
            return;
        }
        frontier.push((0.0, 0));
        while leaves.len() < leaf_budget && !frontier.is_empty() {
            let best = frontier
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.0.total_cmp(&b.0))
                .map(|(index, _)| index)
                .unwrap();
            let (priority, node) = frontier.swap_remove(best);
            if self.is_leaf(node) {
                leaves.push(self.leaf_range(node));
                continue;
            }
            let (side, margin) = self.route(node, point, &mut point_hash);
            frontier.push((priority, self.children[node][side] as usize));
            frontier.push((priority.max(margin.abs()), self.children[node][1 - side] as usize));
        }
    }

    /// The leaves, as lists of point ids.
    pub fn leaves(&self) -> Vec<Vec<i32>> {
        (0..self.children.len())
            .filter(|&node| self.is_leaf(node))
            .map(|node| {
                let (start, end) = self.leaf_range(node);
                self.indices[start..end].to_vec()
            })
            .collect()
    }

    /// Replace each point id `i` stored in the leaves by `old_to_new[i]`.
    pub fn remap_indices(&mut self, old_to_new: &[usize]) {
        for idx in &mut self.indices {
            *idx = old_to_new[*idx as usize] as i32;
        }
    }

    pub fn n_nodes(&self) -> usize {
        self.children.len()
    }
}

/// Builds one tree.
struct TreeBuilder<'a> {
    data: &'a CsrMatrix,
    aux: &'a [RowAux],
    leaf_size: usize,
    max_depth: usize,
    angular: bool,
    /// Dense scratch row for scoring large nodes; all zeros between uses.
    scratch: Vec<f32>,
    margins: Vec<f32>,
    sides: Vec<u8>,
    buffer: Vec<i32>,
    tree: SparseFlatTree,
}

impl TreeBuilder<'_> {
    /// The unit hyperplane between points `l` and `r` and its offset: positive
    /// margins lie on `l`'s side (pynndescent's convention, `l - r`).
    fn plane(&self, l: i32, r: i32, indices: &mut Vec<u32>, values: &mut Vec<f32>) -> f32 {
        indices.clear();
        values.clear();
        let (a, b) = (self.data.row(l as usize), self.data.row(r as usize));
        let (scale_a, scale_b) = if self.angular {
            let norm = |aux: &RowAux| {
                let n = aux.sumsq.sqrt();
                if n < EPS {
                    1.0
                } else {
                    n
                }
            };
            (1.0 / norm(&self.aux[l as usize]), 1.0 / norm(&self.aux[r as usize]))
        } else {
            (1.0, 1.0)
        };
        // Hyperplane h = a' - b' and, for euclidean trees, h.(a + b) / 2.
        let mut midpoint = 0.0f32;
        let mut push = |column: u32, x: f32, y: f32| {
            let h = x * scale_a - y * scale_b;
            if h != 0.0 {
                indices.push(column);
                values.push(h);
                midpoint += h * (x + y) * 0.5;
            }
        };
        let (ai, av, bi, bv) = (a.indices, a.values, b.indices, b.values);
        let (mut i, mut j) = (0, 0);
        while i < ai.len() || j < bi.len() {
            if j >= bi.len() || (i < ai.len() && ai[i] < bi[j]) {
                push(ai[i], av[i], 0.0);
                i += 1;
            } else if i >= ai.len() || bi[j] < ai[i] {
                push(bi[j], 0.0, bv[j]);
                j += 1;
            } else {
                push(ai[i], av[i], bv[j]);
                i += 1;
                j += 1;
            }
        }
        let length = values.iter().map(|&h| h * h).sum::<f32>().sqrt();
        if length > 0.0 {
            values.iter_mut().for_each(|h| *h /= length);
        }
        let offset = if self.angular || length == 0.0 { 0.0 } else { -midpoint / length };
        offset
    }

    /// Margins of `ids` against the hyperplane `(indices, values)`.
    fn compute_margins(&mut self, ids: &[i32], indices: &[u32], values: &[f32], offset: f32) {
        self.margins.clear();
        if ids.len() >= SCATTER_MIN_POINTS {
            for (&c, &v) in indices.iter().zip(values) {
                self.scratch[c as usize] = v;
            }
            for &id in ids {
                let row = self.data.row(id as usize);
                let mut sum = 0.0f32;
                for (&c, &v) in row.indices.iter().zip(row.values) {
                    sum += self.scratch[c as usize] * v;
                }
                self.margins.push(sum + offset);
            }
            for &c in indices {
                self.scratch[c as usize] = 0.0;
            }
        } else {
            let plane = SparseRow { indices, values };
            for &id in ids {
                self.margins.push(sparse_dot(plane, self.data.row(id as usize)) + offset);
            }
        }
    }

    /// Build the subtree of the points `ids` (positions `start..` of the
    /// tree's indices); returns its node number.
    fn build(&mut self, ids: &mut [i32], start: usize, depth: usize, rng: &mut FastRng) -> i32 {
        let node = self.tree.children.len();
        self.tree.children.push([0, 0]);
        self.tree.offsets.push(0.0);
        self.tree.hyperplanes.indptr.push(self.tree.hyperplanes.indices.len() as u64);
        if ids.len() <= self.leaf_size || depth >= self.max_depth {
            self.tree.children[node] = [-(start as i32), -((start + ids.len()) as i32)];
            return node as i32;
        }

        let n = ids.len();
        let l = rng.next_index(n);
        let mut r = rng.next_index(n);
        if r == l {
            r = (r + 1) % n;
        }
        let (mut plane_indices, mut plane_values) = (Vec::new(), Vec::new());
        let offset = self.plane(ids[l], ids[r], &mut plane_indices, &mut plane_values);
        self.compute_margins(ids, &plane_indices, &plane_values, offset);

        self.sides.clear();
        let mut n_right = 0;
        for position in 0..n {
            let side = choose_side(self.margins[position], rng) as u8;
            n_right += side as usize;
            self.sides.push(side);
        }
        if n_right == 0 || n_right == n {
            // Numerically degenerate (e.g. duplicate points): split at random.
            n_right = 0;
            for side in self.sides.iter_mut() {
                *side = rng.next_bool() as u8;
                n_right += *side as usize;
            }
            if n_right == 0 || n_right == n {
                self.sides[0] ^= 1;
                n_right = if n_right == 0 { 1 } else { n - 1 };
            }
        }

        // Stable partition: left points first.
        self.buffer.clear();
        self.buffer.extend(ids.iter().zip(&self.sides).filter(|(_, &s)| s == 0).map(|(&id, _)| id));
        self.buffer.extend(ids.iter().zip(&self.sides).filter(|(_, &s)| s == 1).map(|(&id, _)| id));
        ids.copy_from_slice(&self.buffer);

        self.tree.offsets[node] = offset;
        // The node's hyperplane row is the last row so far; children follow.
        self.tree.hyperplanes.indices.extend_from_slice(&plane_indices);
        self.tree.hyperplanes.values.extend_from_slice(&plane_values);
        let n_left = n - n_right;
        let (left_ids, right_ids) = ids.split_at_mut(n_left);
        let left = self.build(left_ids, start, depth + 1, rng);
        let right = self.build(right_ids, start + n_left, depth + 1, rng);
        self.tree.children[node] = [left, right];
        node as i32
    }
}

/// Build a random projection tree over all rows of `data` (with their
/// [`RowAux`]), splitting nodes of more than `leaf_size` points.
pub fn build_sparse_tree(
    data: &CsrMatrix,
    aux: &[RowAux],
    leaf_size: usize,
    rng: &mut FastRng,
    angular: bool,
    max_depth: usize,
) -> SparseFlatTree {
    let n_points = data.n_rows();
    assert!(n_points <= i32::MAX as usize, "too many points");
    let mut builder = TreeBuilder {
        data,
        aux,
        leaf_size: leaf_size.max(1),
        max_depth,
        angular,
        scratch: vec![0.0; data.n_cols],
        margins: Vec::new(),
        sides: Vec::new(),
        buffer: Vec::new(),
        tree: SparseFlatTree {
            hyperplanes: CsrMatrix { indptr: Vec::new(), indices: Vec::new(), values: Vec::new(), n_cols: data.n_cols },
            ..Default::default()
        },
    };
    let mut ids: Vec<i32> = (0..n_points as i32).collect();
    if n_points > 0 {
        builder.build(&mut ids, 0, 0, rng);
    }
    let mut tree = builder.tree;
    // Each node's row is written before its children open theirs, so rows
    // are in node order; close the last one.
    tree.hyperplanes.indptr.push(tree.hyperplanes.indices.len() as u64);
    tree.indices = ids;
    tree
}

/// Build `n_trees` trees in parallel, each from its own seed drawn from `rng`.
pub fn build_sparse_forest(
    data: &CsrMatrix,
    aux: &[RowAux],
    n_trees: usize,
    leaf_size: usize,
    rng: &mut FastRng,
    angular: bool,
    max_depth: usize,
) -> Vec<SparseFlatTree> {
    let seeds: Vec<u64> = (0..n_trees).map(|_| rng.next_u64()).collect();
    seeds
        .into_par_iter()
        .map(|seed| build_sparse_tree(data, aux, leaf_size, &mut FastRng::new(seed), angular, max_depth))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two well separated clusters of sparse points in 50 columns.
    fn clusters(n: usize) -> CsrMatrix {
        let mut rng = FastRng::new(3);
        let mut rows = Vec::new();
        for i in 0..n {
            let mut row = vec![0.0f32; 50];
            let base = if i % 2 == 0 { 0 } else { 25 };
            for _ in 0..5 {
                row[base + rng.next_index(25)] = 1.0 + rng.next_float();
            }
            rows.extend(row);
        }
        CsrMatrix::from_dense(&rows, n, 50)
    }

    fn aux(data: &CsrMatrix) -> Vec<RowAux> {
        (0..data.n_rows()).map(|i| RowAux::of(data.row(i))).collect()
    }

    #[test]
    fn trees_partition_the_points_into_small_leaves() {
        let data = clusters(1000);
        let aux = aux(&data);
        for angular in [false, true] {
            let forest = build_sparse_forest(&data, &aux, 3, 20, &mut FastRng::new(1), angular, 200);
            for tree in &forest {
                let mut seen = tree.indices.clone();
                seen.sort_unstable();
                assert_eq!(seen, (0..1000).collect::<Vec<i32>>());
                let leaves = tree.leaves();
                assert_eq!(leaves.iter().map(Vec::len).sum::<usize>(), 1000);
                assert!(leaves.iter().all(|leaf| !leaf.is_empty() && leaf.len() <= 20));
                assert_eq!(tree.hyperplanes.n_rows(), tree.n_nodes());
                tree.hyperplanes.validate().unwrap();
            }
        }
    }

    #[test]
    fn leaves_keep_the_clusters_apart_and_search_finds_a_point_leaf() {
        let data = clusters(400);
        let aux = aux(&data);
        let tree = build_sparse_tree(&data, &aux, 30, &mut FastRng::new(5), false, 200);
        let mixed = tree.leaves().iter().filter(|leaf| {
            let even = leaf.iter().filter(|&&p| p % 2 == 0).count();
            even != 0 && even != leaf.len()
        }).count();
        assert!(mixed <= 1, "{mixed} leaves mix the clusters");
        let (mut frontier, mut leaves) = (Vec::new(), Vec::new());
        let mut rng = FastRng::new(9);
        let mut found = 0;
        for point in 0..400 {
            tree.search_leaves(data.row(point), &mut rng, 1, &mut frontier, &mut leaves);
            let (start, end) = leaves[0];
            found += tree.indices[start..end].contains(&(point as i32)) as usize;
        }
        assert!(found >= 390, "only {found} points routed to their own leaf");
        tree.search_leaves(data.row(0), &mut rng, 3, &mut frontier, &mut leaves);
        assert_eq!(leaves.len(), 3);
    }

    #[test]
    fn split_margins_put_the_two_points_on_their_sides() {
        let data = CsrMatrix::from_dense(&[1.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0], 4, 3);
        let aux = aux(&data);
        for angular in [false, true] {
            let builder = TreeBuilder {
                data: &data,
                aux: &aux,
                leaf_size: 1,
                max_depth: 10,
                angular,
                scratch: vec![0.0; 3],
                margins: Vec::new(),
                sides: Vec::new(),
                buffer: Vec::new(),
                tree: SparseFlatTree::default(),
            };
            let (mut indices, mut values) = (Vec::new(), Vec::new());
            let offset = builder.plane(0, 1, &mut indices, &mut values);
            let plane = SparseRow { indices: &indices, values: &values };
            assert!(sparse_dot(plane, data.row(0)) + offset > 0.0);
            assert!(sparse_dot(plane, data.row(1)) + offset < 0.0);
            // Scattered and merged margins agree.
            let mut builder = builder;
            let ids: Vec<i32> = (0..4).cycle().take(40).collect();
            builder.compute_margins(&ids, &indices, &values, offset);
            let scattered = builder.margins.clone();
            builder.compute_margins(&ids[..4], &indices, &values, offset);
            assert_eq!(&scattered[..4], &builder.margins[..]);
        }
    }
}
