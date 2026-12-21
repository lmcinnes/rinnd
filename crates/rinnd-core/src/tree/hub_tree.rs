//! Graph-informed ("hub") search tree, after pynndescent's `hub_tree`.
//!
//! A search starts from the points in its query's tree leaf, so a search tree
//! should cut the data where the k-NN graph is sparse. Each node splits on the
//! hyperplane between two of its three highest in-degree points ("hubs"),
//! taking the most balanced of the three hub pairs; when none puts at least
//! [`MIN_SPLIT_BALANCE`] of the points on its smaller side, the most balanced
//! direction is moved to the median margin. Planes follow pynndescent's
//! (`hub_tree.make_hub_search_tree` with its default split options):
//! euclidean planes are the unnormalized difference of the hubs through their
//! midpoint, angular planes the normalized difference of the normalized hubs.
//! They are stored as `right - left` (pynndescent's are `left - right`), with
//! positive margins going to child 1: the same partition. Partitions are stable, so leaves
//! (and the vertex order they give) keep the order of the points within a node.
//!
//! Two deliberate departures from pynndescent keep every indexed point, queried
//! as itself, routed to the leaf that holds it (a search starts from that
//! leaf; see [`super::tie`]):
//! - Hubs are the three highest in-degree *distinct* points: a point whose
//!   plane with a chosen hub would be degenerate (identical rows, or parallel
//!   rows for angular planes) is not a second hub. pynndescent keeps such a
//!   pair, whose all-zero plane ties every point and, being perfectly balanced
//!   by its tie rule, wins the split; its points then go left or right by rank,
//!   which no query can replay. Only a node whose points are all the same
//!   (one distinct hub) splits on a zero plane, by rank: every leaf below it
//!   holds copies of each query that reaches it.
//! - Each point's final side is the one query routing gives it
//!   ([`super::tie::dense_side`]: the query's f32 margin, and ties by a hash
//!   of the point and node, not by rank).
//!
//! Large nodes compute margins in parallel, and sibling subtrees are built in
//! parallel; the tree does not depend on the number of threads.

use super::breadth_first::{batched_dot_products, MAX_TREE_BATCH_WIDTH};
use super::builder::dot_product;
use super::flat_tree::FlatTree;
use super::tie;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering};

/// Smallest accepted fraction of a node's points on the smaller side.
pub const MIN_SPLIT_BALANCE: f32 = 0.1;

/// Whether a split with `small` of a node's `n` points on its smaller side is
/// balanced enough, by pynndescent's test (`float32(small) / float32(n)`).
pub(crate) fn accepts_split(small: usize, n: usize) -> bool {
    small > 0 && small as f32 / n as f32 >= MIN_SPLIT_BALANCE
}

/// Norms below this count as 1, as in pynndescent; angular hubs whose
/// normalized difference is shorter are parallel (the same direction).
const EPS: f32 = 1e-8;

/// Hubs per node: all pairs of them are candidate splits.
const HUBS: usize = 3;
const PAIRS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

/// Nodes with more points compute margins in parallel and split their children
/// in parallel.
const PARALLEL_MARGINS: usize = 1 << 15;
const PARALLEL_CHILDREN: usize = 1 << 11;

enum Built {
    Leaf { start: usize, end: usize },
    Split { hyperplane: Vec<f32>, offset: f32, left: Box<Built>, right: Box<Built> },
}

struct Builder<'a> {
    data: &'a [f32],
    dim: usize,
    degrees: Vec<u32>,
    /// Row norms, to bound the rounding of margins.
    norms: Vec<f32>,
    leaf_size: usize,
    max_depth: usize,
    angular: bool,
}

/// Build the hub tree of `n_points` rows of `data` from their k-NN graph
/// (`neighbors`, `n_points` rows, negative entries absent).
pub fn build_hub_tree(
    data: &[f32],
    n_points: usize,
    dim: usize,
    neighbors: &[i32],
    leaf_size: usize,
    max_depth: usize,
    angular: bool,
) -> FlatTree {
    assert_eq!(data.len(), n_points * dim);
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
        dim,
        degrees: counts.into_iter().map(AtomicU32::into_inner).collect(),
        norms: data.par_chunks(dim.max(1)).with_min_len(1024).map(|row| dot_product(row, row).sqrt()).collect(),
        leaf_size: leaf_size.max(1),
        max_depth,
        angular,
    };
    let mut ids: Vec<i32> = (0..n_points as i32).collect();
    let root = builder.build(&mut ids, 0, 0);

    let mut tree = FlatTree {
        hyperplanes: Vec::new(),
        offsets: Vec::new(),
        children: Vec::new(),
        indices: Vec::new(),
        dim,
        n_nodes: 0,
    };
    flatten(root, &mut tree);
    tree.n_nodes = tree.children.len();
    tree.indices = ids;
    tree
}

/// Append `node` and its subtree in pre-order; returns its node number.
fn flatten(node: Built, tree: &mut FlatTree) -> i32 {
    let id = tree.children.len();
    tree.children.push([0, 0]);
    tree.offsets.push(0.0);
    tree.hyperplanes.resize((id + 1) * tree.dim, 0.0);
    match node {
        Built::Leaf { start, end } => tree.children[id] = [-(start as i32), -(end as i32)],
        Built::Split { hyperplane, offset, left, right } => {
            tree.hyperplanes[id * tree.dim..(id + 1) * tree.dim].copy_from_slice(&hyperplane);
            tree.offsets[id] = offset;
            let left = flatten(*left, tree);
            let right = flatten(*right, tree);
            tree.children[id] = [left, right];
        }
    }
    id as i32
}

impl Builder<'_> {
    fn row(&self, point: i32) -> &[f32] {
        &self.data[point as usize * self.dim..(point as usize + 1) * self.dim]
    }

    /// The node's (up to) three highest in-degree distinct points, ties to
    /// lower ids: of points whose plane would be degenerate ([`Self::same`]),
    /// only the best is a hub. Fewer than two hubs means every point of the
    /// node is the same.
    fn hubs(&self, ids: &[i32]) -> Vec<i32> {
        let mut top: Vec<(u32, i32)> = Vec::with_capacity(HUBS + 1);
        for &id in ids {
            let key = (self.degrees[id as usize], id);
            let better = |other: &(u32, i32)| key.0 > other.0 || (key.0 == other.0 && key.1 < other.1);
            if top.len() == HUBS && !better(top.last().unwrap()) {
                continue;
            }
            match top.iter().position(|&(_, hub)| self.same(hub, id)) {
                // A better copy of a hub replaces it; a worse one is no hub.
                Some(copy) if better(&top[copy]) => {
                    top.remove(copy);
                }
                Some(_) => continue,
                None => {}
            }
            let position = top.iter().position(|other| better(other)).unwrap_or(top.len());
            top.insert(position, key);
            top.truncate(HUBS);
        }
        top.into_iter().map(|(_, id)| id).collect()
    }

    /// Whether the plane between points `a` and `b` is degenerate: their rows
    /// are equal, or (angular) their normalized difference is shorter than
    /// `EPS` (see [`Self::plane`]).
    fn same(&self, a: i32, b: i32) -> bool {
        if self.angular {
            // `norms` are `plane`'s norms (the same dot product).
            let guarded = |norm: f32| if norm.abs() < EPS { 1.0 } else { norm };
            let (na, nb) = (guarded(self.norms[a as usize]), guarded(self.norms[b as usize]));
            let (a, b) = (self.row(a), self.row(b));
            let length_sq: f32 = a.iter().zip(b).map(|(&x, &y)| (y / nb - x / na) * (y / nb - x / na)).sum();
            length_sq.sqrt() < EPS
        } else {
            self.row(a) == self.row(b)
        }
    }

    /// The hyperplane between points `a` and `b` (positive margins nearer
    /// `b`), as pynndescent's: euclidean planes are `b - a` (not normalized)
    /// through the midpoint; angular planes are the normalized difference of the
    /// normalized points, through the origin. Norms below `EPS` count as 1, so
    /// coinciding points give a zero plane, on which every margin ties.
    fn plane(&self, a: i32, b: i32) -> (Vec<f32>, f64) {
        let (a, b) = (self.row(a), self.row(b));
        let guarded = |norm: f32| if norm.abs() < EPS { 1.0 } else { norm };
        if self.angular {
            let norm = |x: &[f32]| guarded(dot_product(x, x).sqrt());
            let (na, nb) = (norm(a), norm(b));
            let mut hyperplane: Vec<f32> = a.iter().zip(b).map(|(&x, &y)| y / nb - x / na).collect();
            let length = guarded(dot_product(&hyperplane, &hyperplane).sqrt());
            hyperplane.iter_mut().for_each(|h| *h /= length);
            (hyperplane, 0.0)
        } else {
            let hyperplane: Vec<f32> = a.iter().zip(b).map(|(&x, &y)| y - x).collect();
            let offset = -a
                .iter()
                .zip(b)
                .zip(&hyperplane)
                .map(|((&x, &y), &h)| h as f64 * (x as f64 + y as f64) * 0.5)
                .sum::<f64>();
            (hyperplane, offset)
        }
    }

    /// Margins of the points `ids` against `planes` (one row per point).
    fn margins(&self, ids: &[i32], planes: &[(Vec<f32>, f64)]) -> Vec<[f64; HUBS]> {
        let mut hyperplanes: [Option<&[f32]>; MAX_TREE_BATCH_WIDTH] = [None; MAX_TREE_BATCH_WIDTH];
        for (slot, (hyperplane, _)) in planes.iter().enumerate() {
            hyperplanes[slot] = Some(hyperplane);
        }
        let one = |&id: &i32| {
            let dots = batched_dot_products(self.row(id), &hyperplanes, planes.len());
            let mut out = [0.0; HUBS];
            for (slot, (_, offset)) in planes.iter().enumerate() {
                out[slot] = dots[slot] as f64 + offset;
            }
            out
        };
        if ids.len() >= PARALLEL_MARGINS {
            ids.par_iter().with_min_len(1024).map(one).collect()
        } else {
            ids.iter().map(one).collect()
        }
    }

    /// The split of a node: its hyperplane, offset and each point's side, or
    /// `None` to make it a leaf.
    fn split(&self, ids: &[i32]) -> Option<(Vec<f32>, f32, Vec<u8>)> {
        let n = ids.len();
        let hubs = self.hubs(ids);
        if hubs.len() == 1 {
            // Every point is the same: any split routes a query to copies of
            // itself, so halve the node by rank to keep leaves small.
            return Some((vec![0.0; self.dim], 0.0, (0..n).map(|rank| (rank % 2) as u8).collect()));
        }
        let mut planes: Vec<(Vec<f32>, f64)> = PAIRS
            .iter()
            .filter(|&&(_, j)| j < hubs.len())
            .map(|&(i, j)| self.plane(hubs[i], hubs[j]))
            .collect();
        if planes.is_empty() {
            return None;
        }
        let margins = self.margins(ids, &planes);
        let smaller = |sides: &[u8]| {
            let right = sides.iter().map(|&s| s as usize).sum::<usize>();
            right.min(n - right)
        };
        // Sides by the f64 margins, to choose the plane and its shift; ties
        // go as queries break them.
        let sides_of = |candidate: usize, shift: f64| -> Vec<u8> {
            let (hyperplane, offset) = &planes[candidate];
            let salt = tie::node_salt(tie::hash_dense(hyperplane), (offset - shift) as f32);
            margins
                .iter()
                .zip(ids)
                .map(|(m, &id)| tie::side((m[candidate] - shift) as f32, || tie::hash_dense(self.row(id)), || salt) as u8)
                .collect()
        };
        // The final sides are the ones queries route the points to. A margin
        // farther from zero than its rounding error can be (the build's and a
        // query's f32 dot products each err by at most `dim * u * |x| |h|`,
        // with `u` the f32 unit roundoff; offsets and the sum by `u` of their
        // size), with a factor 2 to spare, has a query's sign and no tie;
        // only the others are routed as queries are.
        let routed = |candidate: usize, shift: f64| {
            let (hyperplane, offset) = &planes[candidate];
            let offset64 = offset - shift;
            let offset = offset64 as f32;
            let unit = f32::EPSILON as f64 / 2.0;
            let dot_bound = 4.0 * self.dim as f64 * unit * dot_product(hyperplane, hyperplane).sqrt() as f64;
            let sides: Vec<u8> = margins
                .iter()
                .zip(ids)
                .map(|(m, &id)| {
                    let margin = m[candidate] - shift;
                    let bound = dot_bound * self.norms[id as usize] as f64
                        + 2.0 * unit * (offset64.abs() + margin.abs())
                        + tie::TIE_EPS as f64;
                    if margin.abs() > bound {
                        (margin > 0.0) as u8
                    } else {
                        tie::dense_side(self.row(id), hyperplane, offset) as u8
                    }
                })
                .collect();
            accepts_split(smaller(&sides), n).then_some((offset, sides))
        };
        // The most balanced candidate (the first on ties).
        let (mut best, mut best_small) = (0, 0);
        for candidate in 0..planes.len() {
            let small = smaller(&sides_of(candidate, 0.0));
            if candidate == 0 || small > best_small {
                (best, best_small) = (candidate, small);
            }
        }
        let accept = |small: usize| accepts_split(small, n);
        if accept(best_small) {
            let (offset, sides) = routed(best, 0.0)?;
            return Some((planes.swap_remove(best).0, offset, sides));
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
        let (offset, sides) = routed(best, shift)?;
        Some((planes.swap_remove(best).0, offset, sides))
    }

    /// Build the subtree of the points `ids` (at positions `base..` of the
    /// final order), partitioning them in place.
    fn build(&self, ids: &mut [i32], base: usize, depth: usize) -> Built {
        let n = ids.len();
        let leaf = Built::Leaf { start: base, end: base + n };
        if n <= self.leaf_size || depth >= self.max_depth {
            return leaf;
        }
        let Some((hyperplane, offset, sides)) = self.split(ids) else {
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
        Built::Split { hyperplane, offset, left: Box::new(left), right: Box::new(right) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::FastRng;

    fn clustered(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = FastRng::new(seed);
        let centres: Vec<f32> = (0..20 * dim).map(|_| rng.next_float() * 4.0 - 2.0).collect();
        (0..n)
            .flat_map(|_| {
                let centre = rng.next_index(20);
                (0..dim).map(|t| centres[centre * dim + t] + rng.next_float() - 0.5).collect::<Vec<_>>()
            })
            .collect()
    }

    fn knn(data: &[f32], dim: usize, k: usize) -> Vec<i32> {
        let n = data.len() / dim;
        let row = |p: usize| &data[p * dim..(p + 1) * dim];
        (0..n)
            .flat_map(|p| {
                let mut d: Vec<(f32, i32)> = (0..n)
                    .filter(|&q| q != p)
                    .map(|q| (row(p).iter().zip(row(q)).map(|(a, b)| (a - b) * (a - b)).sum(), q as i32))
                    .collect();
                d.select_nth_unstable_by(k - 1, |a, b| a.0.total_cmp(&b.0));
                d[..k].sort_by(|a, b| a.0.total_cmp(&b.0));
                d[..k].iter().map(|&(_, q)| q).collect::<Vec<_>>()
            })
            .collect()
    }

    #[test]
    fn hub_tree_routes_points_to_their_leaves_and_keeps_neighbours_together() {
        let (n, dim, k, leaf_size) = (3000, 24, 10, 40);
        let data = clustered(n, dim, 1);
        let neighbors = knn(&data, dim, k);
        for angular in [false, true] {
            let tree = build_hub_tree(&data, n, dim, &neighbors, leaf_size, 200, angular);
            let mut sorted = tree.indices.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..n as i32).collect::<Vec<_>>());
            let leaves = tree.get_all_leaves();
            assert_eq!(tree.n_nodes, 2 * leaves.len() - 1);
            assert!(leaves.iter().all(|&(s, e)| e > s && e - s <= leaf_size));
            // Balanced splits keep the tree shallow: ~n / leaf_size leaves.
            assert!(leaves.len() < 4 * n / leaf_size, "{} leaves", leaves.len());
            // Points route to their own leaves, which hold at least as many of
            // their neighbours as a random projection tree's leaves do.
            let mut rng = FastRng::new(2);
            let mut together = |tree: &FlatTree| {
                let (mut same_leaf, mut routed) = (0, 0);
                for point in 0..n {
                    let (start, end) = tree.search(&data[point * dim..(point + 1) * dim], &mut rng);
                    let leaf = &tree.indices[start..end];
                    routed += leaf.contains(&(point as i32)) as usize;
                    same_leaf += neighbors[point * k..(point + 1) * k].iter().filter(|q| leaf.contains(q)).count();
                }
                (routed, same_leaf)
            };
            let (routed, same_leaf) = together(&tree);
            assert_eq!(routed, n, "angular={angular}: {routed} of {n} routed to their leaves");
            let random = crate::tree::build_rp_tree(&data, n, dim, leaf_size, &mut FastRng::new(3), angular, 200);
            let (_, random_same_leaf) = together(&random);
            assert!(same_leaf as f64 >= 0.95 * random_same_leaf as f64, "angular={angular}: {same_leaf} vs {random_same_leaf}");
        }
    }

    #[test]
    fn hub_tree_does_not_depend_on_threads_and_handles_duplicates() {
        let (n, dim, k) = (2500, 16, 8);
        let base = clustered(25, dim, 3);
        let data: Vec<f32> = (0..n).flat_map(|i| base[(i % 25) * dim..(i % 25 + 1) * dim].to_vec()).collect();
        let neighbors = knn(&data, dim, k);
        let build = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| build_hub_tree(&data, n, dim, &neighbors, 20, 200, false))
        };
        let (one, four) = (build(1), build(4));
        assert_eq!(one.indices, four.indices);
        assert_eq!(one.children, four.children);
        assert_eq!(one.hyperplanes, four.hyperplanes);
        // 25 distinct points: hubs are distinct, and only nodes of one
        // repeated point split (by rank), so leaves stay small and every point
        // reaches a leaf of its copies.
        let mut sorted = one.indices.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..n as i32).collect::<Vec<_>>());
        assert!(one.get_all_leaves().iter().all(|&(s, e)| e - s <= 20));
        let mut rng = FastRng::new(0);
        for point in 0..n {
            let (start, end) = one.search(&data[point * dim..(point + 1) * dim], &mut rng);
            assert!(one.indices[start..end].iter().any(|&q| q as usize % 25 == point % 25), "point {point}");
        }
    }

    fn norms(data: &[f32], dim: usize) -> Vec<f32> {
        data.chunks(dim).map(|row| dot_product(row, row).sqrt()).collect()
    }

    #[test]
    fn hub_planes_follow_pynndescent() {
        let data = [1.0f32, 2.0, 3.0, 5.0, 1.0, 2.0, 0.0, 0.0];
        let builder = |angular| Builder { data: &data, dim: 2, degrees: vec![0; 4], norms: norms(&data, 2), leaf_size: 1, max_depth: 200, angular };
        // Euclidean: b - a, not normalized, through the midpoint.
        let (plane, offset) = builder(false).plane(0, 1);
        assert_eq!(plane, vec![2.0, 3.0]);
        assert_eq!(offset, -(2.0 * 2.0 + 3.0 * 3.5));
        // Angular: the normalized difference of the normalized points.
        let (plane, offset) = builder(true).plane(0, 1);
        let (a, b) = ([1.0f32, 2.0].map(|x| x / 5f32.sqrt()), [3.0f32, 5.0].map(|x| x / 34f32.sqrt()));
        let difference = [b[0] - a[0], b[1] - a[1]];
        let length = (difference[0] * difference[0] + difference[1] * difference[1]).sqrt();
        assert!((plane[0] - difference[0] / length).abs() < 1e-6 && (plane[1] - difference[1] / length).abs() < 1e-6);
        assert_eq!(offset, 0.0);
        // Identical (or zero) points give a zero plane, and are not two hubs.
        for angular in [false, true] {
            assert_eq!(builder(angular).plane(0, 2), (vec![0.0, 0.0], 0.0));
            assert_eq!(builder(angular).plane(3, 3), (vec![0.0, 0.0], 0.0));
            assert!(builder(angular).same(0, 2) && !builder(angular).same(0, 1));
        }
        // Parallel points are the same for angular planes only.
        let parallel = [1.0f32, 2.0, 2.0, 4.0];
        let parallel_builder = |angular| Builder { data: &parallel, dim: 2, degrees: vec![0; 2], norms: norms(&parallel, 2), leaf_size: 1, max_depth: 200, angular };
        assert!(parallel_builder(true).same(0, 1) && !parallel_builder(false).same(0, 1));
        // A node of identical points splits by rank, down to the leaf size
        // (any leaf holds copies of a query that reaches it).
        let (n, dim) = (64, 3);
        let same = vec![0.5f32; n * dim];
        let neighbors: Vec<i32> = (0..n as i32).flat_map(|p| [(p + 1) % n as i32, (p + 2) % n as i32]).collect();
        let tree = build_hub_tree(&same, n, dim, &neighbors, 8, 200, false);
        let leaves = tree.get_all_leaves();
        assert_eq!(leaves.len(), 8);
        assert!(leaves.iter().all(|&(s, e)| e - s == 8));
    }
}
