//! Randomized Walsh-Hadamard transform for SQ4 search codes.
//! Leave routing and reranking in the original feature space.
use super::{clipped_ranges, full_ranges, AffineCodes, AffineKind};
use crate::FastRng;
use rayon::prelude::*;

/// Independent random signs followed by normalized Hadamard butterflies.
/// Split non-power-of-two dimensions into descending power-of-two blocks,
/// so no padding, output expansion or dense matrix is needed.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HadamardRotation {
    signs: Vec<f32>,
}

impl HadamardRotation {
    pub fn new(dim: usize, seed: u64) -> Self {
        assert!(dim > 0);
        let mut rng = FastRng::new(seed);
        let signs = (0..dim)
            .map(|_| if rng.next_bool() { 1.0 } else { -1.0 })
            .collect();
        Self { signs }
    }

    pub fn validate(&self, dim: usize) -> Result<(), &'static str> {
        if dim == 0 || self.signs.len() != dim || self.signs.iter().any(|s| s.abs() != 1.0) {
            return Err("invalid SQ4 rotation signs");
        }
        Ok(())
    }

    pub fn storage_bytes(&self) -> usize {
        std::mem::size_of_val(self.signs.as_slice())
    }

    pub fn apply(&self, input: &[f32], out: &mut [f32]) {
        assert_eq!(self.signs.len(), input.len());
        assert_eq!(input.len(), out.len());
        let mut start = 0;
        while start < out.len() {
            let len = 1usize << (out.len() - start).ilog2();
            let end = start + len;
            let block = &mut out[start..end];
            let scale = (len as f32).sqrt().recip();
            for ((dst, x), sign) in block
                .iter_mut()
                .zip(&input[start..end])
                .zip(&self.signs[start..end])
            {
                *dst = x * sign * scale;
            }
            let mut half = 1;
            while half < len {
                for pair in block.chunks_exact_mut(2 * half) {
                    let (left, right) = pair.split_at_mut(half);
                    for (a, b) in left.iter_mut().zip(right) {
                        (*a, *b) = (*a + *b, *a - *b);
                    }
                }
                half *= 2;
            }
            start = end;
        }
    }

    /// Fit clipped ranges on a bounded, evenly spaced sample. If clipping
    /// is disabled, scan every row in bounded chunks. During packing the
    /// rotated floats are temporary worker scratch only.
    pub fn encode(&self, data: &[f32], kind: AffineKind, clip: Option<f32>) -> AffineCodes {
        let dim = self.signs.len();
        assert!(!data.is_empty() && data.len() % dim == 0);
        assert!(matches!(
            kind,
            AffineKind::Dot | AffineKind::SquaredEuclidean
        ));
        let n = data.len() / dim;
        let capacity = n.min(16_384).min((32 * 1024 * 1024 / dim).max(1));
        let mut sample = vec![0.0; capacity * dim];
        let (low, high) = if let Some(q) = clip.filter(|&q| q > 0.0) {
            let step = n.div_ceil(capacity);
            let used = n.div_ceil(step) * dim;
            sample[..used]
                .par_chunks_mut(dim)
                .enumerate()
                .for_each(|(i, dst)| {
                    let start = i * step * dim;
                    self.apply(&data[start..start + dim], dst);
                });
            clipped_ranges(&sample[..used], dim, dim, q)
        } else {
            let (mut lo, mut hi) = (vec![f32::INFINITY; dim], vec![f32::NEG_INFINITY; dim]);
            for rows in data.chunks(capacity * dim) {
                let tmp = &mut sample[..rows.len()];
                tmp.par_chunks_mut(dim)
                    .zip(rows.par_chunks(dim))
                    .for_each(|(dst, src)| self.apply(src, dst));
                let (a, b) = full_ranges(tmp, dim, dim);
                for j in 0..dim {
                    lo[j] = lo[j].min(a[j]);
                    hi[j] = hi[j].max(b[j]);
                }
            }
            (lo, hi)
        };
        drop(sample);
        AffineCodes::encode_mapped(data, dim, dim, kind, 4, &low, &high, Some(self), |_, _| {})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(x: &[f32], y: &[f32]) -> f64 {
        x.iter()
            .zip(y)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum()
    }

    #[test]
    fn preserves_geometry_without_padding() {
        for dim in [1, 2, 7, 37, 128, 200, 768, 2048] {
            let r = HadamardRotation::new(dim, 5);
            assert_eq!(r.signs, HadamardRotation::new(dim, 5).signs);
            let x: Vec<_> = (0..dim).map(|i| (i as f32 * 0.7).sin()).collect();
            let y: Vec<_> = (0..dim).map(|i| (i as f32 * 1.3).cos()).collect();
            let (mut a, mut b) = (vec![f32::NAN; dim], vec![f32::NAN; dim]);
            r.apply(&x, &mut a);
            r.apply(&y, &mut b);
            let tol = dim as f64 * 1e-6;
            assert!((dot(&a, &a) - dot(&x, &x)).abs() < tol);
            assert!((dot(&b, &b) - dot(&y, &y)).abs() < tol);
            assert!((dot(&a, &b) - dot(&x, &y)).abs() < tol);
        }
    }

    #[test]
    fn spreads_a_coordinate_within_its_block() {
        let r = HadamardRotation::new(65, 123);
        assert_ne!(r.signs, HadamardRotation::new(65, 124).signs);
        let mut x = vec![0.0; 65];
        x[9] = 1.0;
        let mut y = x.clone();
        r.apply(&x, &mut y);
        assert!(y[..64].iter().all(|v| v.abs() == 0.125));
        assert_eq!(y[64], 0.0);
        assert!(r.validate(65).is_ok());
        assert!(r.validate(64).is_err());
    }

    #[test]
    fn streaming_encoder_matches_explicit_rotation() {
        for (dim, rows, clip) in [(37, 700, Some(0.01)), (5, 16_389, None), (64, 1, None)] {
            let mut rng = FastRng::new(3);
            let mut x: Vec<_> = (0..dim * rows).map(|_| rng.next_float()).collect();
            x[..dim].fill(0.0);
            x[dim * rows - 1] = 12.0;
            let r = HadamardRotation::new(dim, 5);
            let mut y = vec![0.0; x.len()];
            for (input, out) in x.chunks_exact(dim).zip(y.chunks_exact_mut(dim)) {
                r.apply(input, out);
            }
            for kind in [AffineKind::Dot, AffineKind::SquaredEuclidean] {
                let expected = AffineCodes::encode_bits(&y, dim, kind, 4, clip);
                let actual = r.encode(&x, kind, clip);
                assert!(actual.validate().is_ok());
                assert_eq!(actual.offsets, expected.offsets);
                assert_eq!(actual.scales, expected.scales);
                assert_eq!(actual.codes.as_slice(), expected.codes.as_slice());
                assert_eq!(actual.norms, expected.norms);
                assert_eq!(actual.means, expected.means);
            }
        }
    }
}
