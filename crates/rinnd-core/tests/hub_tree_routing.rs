//! Every indexed point must route, as a query, to the search-tree leaf that
//! holds it. A split that a query cannot replay (ties broken by a point's rank
//! in its node at build time, by a coin flip at query time) breaks this.

use rinnd_core::sparse::{build_sparse_hub_tree, CsrMatrix, RowAux};
use rinnd_core::tree::{build_hub_tree, FlatTree};
use rinnd_core::FastRng;

/// `n` rows of N(100, 50) in `dim` dimensions, each stored twice.
fn duplicated_gaussian(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = FastRng::new(seed);
    let normal = |rng: &mut FastRng| {
        // Box-Muller from two uniforms in (0, 1].
        let (u, v) = (1.0 - rng.next_float(), rng.next_float());
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    };
    let base: Vec<f32> = (0..n * dim).map(|_| 100.0 + 50.0 * normal(&mut rng)).collect();
    [base.clone(), base].concat()
}

/// Sparse rows in disjoint groups of columns: each row shares columns only
/// with rows of its own group, so angular planes between two hubs give margin
/// exactly 0 to every row of the other groups.
fn disjoint_sparse(groups: usize, per_group: usize, cols: usize, seed: u64) -> Vec<f32> {
    let mut rng = FastRng::new(seed);
    let n_cols = groups * cols;
    let mut data = vec![0.0f32; groups * per_group * n_cols];
    for g in 0..groups {
        for r in 0..per_group {
            let row = g * per_group + r;
            for c in 0..cols {
                if rng.next_float() < 0.5 {
                    data[row * n_cols + g * cols + c] = 1.0 + rng.next_float();
                }
            }
        }
    }
    data
}

fn knn(data: &[f32], dim: usize, k: usize, angular: bool) -> Vec<i32> {
    let n = data.len() / dim;
    let row = |p: usize| &data[p * dim..(p + 1) * dim];
    let dist = |a: &[f32], b: &[f32]| -> f32 {
        if angular {
            let (ab, aa, bb) = a.iter().zip(b).fold((0.0, 0.0, 0.0), |(ab, aa, bb), (&x, &y)| {
                (ab + x * y, aa + x * x, bb + y * y)
            });
            1.0 - ab / (aa * bb).sqrt().max(1e-12)
        } else {
            a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
        }
    };
    (0..n)
        .flat_map(|p| {
            let mut d: Vec<(f32, i32)> =
                (0..n).filter(|&q| q != p).map(|q| (dist(row(p), row(q)), q as i32)).collect();
            d.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            d[..k].iter().map(|&(_, q)| q).collect::<Vec<_>>()
        })
        .collect()
}

/// Points of `n` whose own leaf the dense tree does not route them to.
fn dense_misrouted(tree: &FlatTree, data: &[f32], dim: usize) -> usize {
    let n = data.len() / dim;
    let mut rng = FastRng::new(7);
    (0..n)
        .filter(|&p| {
            let (start, end) = tree.search(&data[p * dim..(p + 1) * dim], &mut rng);
            !tree.indices[start..end].contains(&(p as i32))
        })
        .count()
}

fn dense_zero_planes(tree: &FlatTree) -> (usize, usize) {
    let internal: Vec<usize> = (0..tree.n_nodes).filter(|&i| tree.children[i][0] > 0).collect();
    let zero = internal
        .iter()
        .filter(|&&i| tree.hyperplanes[i * tree.dim..(i + 1) * tree.dim].iter().all(|&h| h == 0.0))
        .count();
    (zero, internal.len())
}

fn sparse_misrouted(data: &[f32], dim: usize, k: usize, leaf_size: usize, angular: bool) -> (usize, usize, usize) {
    let n = data.len() / dim;
    let csr = CsrMatrix::from_dense(data, n, dim);
    let aux: Vec<RowAux> = (0..n).map(|i| RowAux::of(csr.row(i))).collect();
    let neighbors = knn(data, dim, k, angular);
    let tree = build_sparse_hub_tree(&csr, &aux, &neighbors, leaf_size, 200, angular);
    let mut rng = FastRng::new(7);
    let (mut frontier, mut leaves) = (Vec::new(), Vec::new());
    let misrouted = (0..n)
        .filter(|&p| {
            tree.search_leaves(csr.row(p), &mut rng, 1, &mut frontier, &mut leaves);
            let (start, end) = leaves[0];
            !tree.indices[start..end].contains(&(p as i32))
        })
        .count();
    let internal: Vec<usize> = (0..tree.children.len()).filter(|&i| tree.children[i][0] > 0).collect();
    let zero = internal.iter().filter(|&&i| tree.hyperplanes.row(i).values.iter().all(|&h| h == 0.0)).count();
    (misrouted, zero, internal.len())
}

#[test]
fn dense_hub_tree_routes_duplicated_points_to_their_leaves() {
    let (n, dim, k, leaf_size) = (150, 50, 14, 30);
    let data = duplicated_gaussian(n, dim, 1);
    for angular in [false, true] {
        let neighbors = knn(&data, dim, k, angular);
        let tree = build_hub_tree(&data, 2 * n, dim, &neighbors, leaf_size, 200, angular);
        let misrouted = dense_misrouted(&tree, &data, dim);
        let (zero, internal) = dense_zero_planes(&tree);
        eprintln!("dense angular={angular}: misrouted {misrouted}/{} zero planes {zero}/{internal}", 2 * n);
        assert_eq!(misrouted, 0, "angular={angular}: {misrouted} of {} points miss their leaf", 2 * n);
        assert_eq!(zero, 0, "angular={angular}: {zero} of {internal} splits on an all-zero plane");
    }
}

#[test]
fn sparse_hub_tree_routes_duplicated_points_to_their_leaves() {
    let (n, dim, k, leaf_size) = (150, 50, 14, 30);
    let data = duplicated_gaussian(n, dim, 1);
    for angular in [false, true] {
        let (misrouted, zero, internal) = sparse_misrouted(&data, dim, k, leaf_size, angular);
        eprintln!("sparse angular={angular}: misrouted {misrouted}/{} zero planes {zero}/{internal}", 2 * n);
        assert_eq!(misrouted, 0, "angular={angular}: {misrouted} of {} points miss their leaf", 2 * n);
        assert_eq!(zero, 0, "angular={angular}: {zero} of {internal} splits on an all-zero plane");
    }
}

#[test]
fn sparse_angular_hub_tree_routes_rows_on_the_plane_to_their_leaves() {
    // No duplicates: ties come from rows that share no column with a node's
    // hubs, whose margin on a nonzero angular plane is exactly 0.
    let (groups, per_group, cols, k, leaf_size) = (10, 30, 20, 10, 30);
    let data = disjoint_sparse(groups, per_group, cols, 3);
    let dim = groups * cols;
    let (misrouted, zero, internal) = sparse_misrouted(&data, dim, k, leaf_size, true);
    let n = groups * per_group;
    eprintln!("sparse disjoint angular: misrouted {misrouted}/{n} zero planes {zero}/{internal}");
    assert_eq!(misrouted, 0, "{misrouted} of {n} rows miss their leaf");
}

#[test]
fn hub_trees_route_distinct_points_to_their_leaves() {
    // No duplicates and dense rows: no zero planes and no structural ties, so
    // only build/query arithmetic differences can misroute a point.
    let (n, k) = (2000, 14);
    for (dim, leaf_size) in [(50, 30), (8, 10)] {
        let data: Vec<f32> = duplicated_gaussian(n / 2, dim, 5);
        // Make the second copy distinct: shift each of its rows by a small, unique amount.
        let data: Vec<f32> = data
            .chunks(dim)
            .enumerate()
            .flat_map(|(i, r)| r.iter().map(move |&x| if i >= n / 2 { x + 0.37 * (i as f32).sqrt() } else { x }))
            .collect();
        for angular in [false, true] {
            let neighbors = knn(&data, dim, k, angular);
            let tree = build_hub_tree(&data, n, dim, &neighbors, leaf_size, 200, angular);
            let dense = dense_misrouted(&tree, &data, dim);
            let (sparse, _, _) = sparse_misrouted(&data, dim, k, leaf_size, angular);
            eprintln!("distinct dim={dim} angular={angular}: dense misrouted {dense}/{n}, sparse {sparse}/{n}, internal {}", dense_zero_planes(&tree).1);
            assert_eq!((dense, sparse), (0, 0), "dim={dim} angular={angular}");
        }
    }
}
