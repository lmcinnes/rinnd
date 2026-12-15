//! The random projection pynndescent builds the initialization forest of wide
//! data on (`progressive_build.project_for_trees`).
//!
//! The leaf join only needs leaves of roughly nearby points, and splits of a
//! random low-dimensional projection give those about as well as splits of the
//! data itself (Johnson-Lindenstrauss), at a fraction of the memory traffic:
//! building a forest is memory bound on wide data, since every level reads
//! every row and its node's hyperplane. More trees make up for the slightly
//! less accurate leaves.

use crate::nndescent::ProgressiveBuild;
use crate::rng::FastRng;
use rayon::prelude::*;

/// From this many features up, a forest that does not split 8-bit codes is
/// built on the projection (pynndescent's `TREE_PROJECTION_MIN_DIMENSION`).
pub const TREE_PROJECTION_MIN_DIMENSION: usize = 1024;

/// Features of the projection (pynndescent's `TREE_DIMENSION`).
pub const TREE_DIMENSION: usize = 128;

/// A projected forest has this many times the trees, rounded up
/// (pynndescent's `TREE_MULTIPLIER`).
pub const TREE_MULTIPLIER: f64 = 1.5;

/// Whether the initialization forest is built on the projection, as in
/// pynndescent's `_projected_trees`: wide data, a distance with a code form
/// (pynndescent's squared euclidean and alternative dot kernels), a build
/// that may run progressively, and a forest that does not split codes
/// (which pynndescent prefers where both apply).
pub(crate) fn projects(progressive: ProgressiveBuild, has_code_form: bool, dim: usize, splits_codes: bool) -> bool {
    progressive != ProgressiveBuild::Never && has_code_form && dim >= TREE_PROJECTION_MIN_DIMENSION && !splits_codes
}

/// Trees of a projected forest of `n_trees`.
pub(crate) fn projected_trees(n_trees: usize) -> usize {
    (n_trees as f64 * TREE_MULTIPLIER).ceil() as usize
}

/// `data` (`n_points` rows of `dim`) times a `dim` x [`TREE_DIMENSION`] matrix
/// of standard normal values drawn from `seed`, row major.
pub(crate) fn project_for_trees(data: &[f32], n_points: usize, dim: usize, seed: u64) -> Vec<f32> {
    let basis = gaussian_basis(dim, seed);
    let mut out = vec![0.0f32; n_points * TREE_DIMENSION];
    const ROWS_PER_TASK: usize = 64;
    out.par_chunks_mut(ROWS_PER_TASK * TREE_DIMENSION).enumerate().for_each(|(chunk, rows)| {
        for (offset, projected) in rows.chunks_exact_mut(TREE_DIMENSION).enumerate() {
            let row = chunk * ROWS_PER_TASK + offset;
            let mut sums = [0.0f32; TREE_DIMENSION];
            for (&value, weights) in data[row * dim..(row + 1) * dim].iter().zip(basis.chunks_exact(TREE_DIMENSION)) {
                for (sum, &weight) in sums.iter_mut().zip(weights) {
                    *sum += value * weight;
                }
            }
            projected.copy_from_slice(&sums);
        }
    });
    out
}

/// `dim` rows of [`TREE_DIMENSION`] standard normal values (Box-Muller).
fn gaussian_basis(dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = FastRng::new(seed);
    let uniform = |rng: &mut FastRng| (rng.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
    let mut basis = Vec::with_capacity(dim * TREE_DIMENSION + 1);
    while basis.len() < dim * TREE_DIMENSION {
        // 1 - u lies in (0, 1], so its logarithm is finite.
        let radius = (-2.0 * (1.0 - uniform(&mut rng)).ln()).sqrt();
        let angle = std::f64::consts::TAU * uniform(&mut rng);
        basis.push((radius * angle.cos()) as f32);
        basis.push((radius * angle.sin()) as f32);
    }
    basis.truncate(dim * TREE_DIMENSION);
    basis
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projection_multiplies_by_a_standard_normal_basis() {
        let (n, dim) = (70, 300);
        let mut rng = FastRng::new(1);
        let data: Vec<f32> = (0..n * dim).map(|_| rng.next_float() - 0.5).collect();
        let projected = project_for_trees(&data, n, dim, 9);
        let basis = gaussian_basis(dim, 9);
        assert_eq!(projected.len(), n * TREE_DIMENSION);
        for row in [0, 37, 69] {
            for column in [0, 64, 127] {
                let expected: f64 = (0..dim)
                    .map(|j| data[row * dim + j] as f64 * basis[j * TREE_DIMENSION + column] as f64)
                    .sum();
                assert!((projected[row * TREE_DIMENSION + column] as f64 - expected).abs() < 1e-3);
            }
        }
        let mean = basis.iter().map(|&x| x as f64).sum::<f64>() / basis.len() as f64;
        let variance = basis.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / basis.len() as f64;
        assert!(mean.abs() < 0.02 && (variance - 1.0).abs() < 0.03, "{mean} {variance}");
        assert_eq!(project_for_trees(&data, n, dim, 9), projected, "deterministic for a seed");
    }

    #[test]
    fn projects_as_pynndescent() {
        use ProgressiveBuild::*;
        let wide = TREE_PROJECTION_MIN_DIMENSION;
        assert!(projects(Auto, true, wide, false));
        assert!(projects(Always, true, wide, false));
        assert!(!projects(Never, true, wide, false));
        assert!(!projects(Auto, false, wide, false));
        assert!(!projects(Auto, true, wide - 1, false));
        assert!(!projects(Auto, true, wide, true));
        assert_eq!(projected_trees(8), 12);
        assert_eq!(projected_trees(7), 11);
    }
}
