//! Benchmark-only SQ4 range and rounding experiments on a fixed MIPS index.
use super::{clipped_ranges, AffineCodes, AffineKind};

pub type Pair = (Vec<f32>, Vec<f32>);

pub struct Fit {
    pub clip: f32,
    pub ranges: Option<Pair>,
    pub moments: Option<Pair>,
    pub passes: usize,
}

struct Feature {
    lo: f32,
    scale: f32,
    mean: f32,
    variance: f32,
    inverse: f32,
}

impl Fit {
    /// Estimate diagonal covariance and mean from at most 4096 sample
    /// queries. The last coordinate is padding for the lifted L2 graph.
    pub fn from_queries(queries: &[f32], stride: usize, clip: f32) -> Option<Self> {
        if queries.is_empty() || stride < 2 || queries.len() % stride != 0 {
            return None;
        }
        let dim = stride - 1;
        let mut mu = vec![0.0f64; dim];
        let mut var = vec![0.0f64; dim];
        let step = (queries.len() / stride).div_ceil(4096);
        let mut n = 0.0f64;
        for q in queries.chunks_exact(stride).step_by(step) {
            n += 1.0;
            for j in 0..dim {
                let value = f64::from(q[j]);
                let delta = value - mu[j];
                mu[j] += delta / n;
                var[j] += delta * (value - mu[j]);
            }
        }
        // Penalize changes to the per-feature rounding more strongly
        // than the diagonal covariance model alone (tuned on the pilot).
        let moments = (
            mu.into_iter().map(|v| v as f32).collect(),
            var.into_iter().map(|v| (4.0 * v / n) as f32).collect(),
        );
        Some(Self { clip, ranges: None, moments: Some(moments), passes: 1 })
    }

    pub fn encode(
        &self,
        data: &[f32],
        stride: usize,
        dim: usize,
        kind: AffineKind,
        original_ids: Option<&[usize]>,
    ) -> Result<(AffineCodes, Pair), &'static str> {
        if !matches!(kind, AffineKind::Mips { .. })
            || dim == 0
            || stride != dim + 1
            || data.len() % stride != 0
            || !(0.0..0.5).contains(&self.clip)
            || self.passes > 8
            || (self.passes > 0) != self.moments.is_some()
            || original_ids.is_some_and(|ids| ids.len() != data.len() / stride || self.ranges.is_some())
        {
            return Err("invalid SQ4 refit or query moment settings");
        }
        let (lo, hi) = self.ranges.clone().unwrap_or_else(|| {
            if self.clip == 0.0 {
                super::full_ranges(data, stride, dim)
            } else if let Some(ids) = original_ids {
                // Select by original ID, gather in physical order for locality.
                let step = ids.len().div_ceil(super::CLIP_SAMPLE_ROWS).max(1);
                let sample: Vec<usize> =
                    ids.iter().enumerate().filter_map(|(i, id)| (id % step == 0).then_some(i)).collect();
                super::sampled_ranges(data, stride, dim, self.clip, &sample)
            } else {
                clipped_ranges(data, stride, dim, self.clip)
            }
        });
        let valid = |v: &[f32]| v.len() == dim && v.iter().all(|x| x.is_finite());
        if !valid(&lo) || !valid(&hi) || lo.iter().zip(&hi).any(|(l, h)| l > h) {
            return Err("expected ordered finite feature limits for each MIPS feature");
        }
        let codes = if let Some((mu, var)) = &self.moments {
            if !valid(mu) || !valid(var) || var.iter().any(|&v| v < 0.0) {
                return Err("expected a mean and nonnegative variance per MIPS feature");
            }
            let features: Vec<_> = (0..dim)
                .map(|j| {
                    let scale = (hi[j] - lo[j]) / 15.0;
                    let second = mu[j] * mu[j] + var[j];
                    Feature {
                        lo: lo[j],
                        scale,
                        mean: mu[j],
                        variance: var[j],
                        inverse: if second > 0.0 && scale > 0.0 { (scale * second).recip() } else { 0.0 },
                    }
                })
                .collect();
            AffineCodes::encode_adjusted(data, stride, dim, kind, 4, &lo, &hi, |x, packed| {
                adjust(x, packed, &features, self.passes)
            })
        } else {
            AffineCodes::encode_ranges(data, stride, dim, kind, 4, &lo, &hi)
        };
        Ok((codes, (lo, hi)))
    }
}

// For error e = decoded - original, minimize E[(q.e)^2] using
// (mean.e)^2 + sum_j variance_j * e_j^2. Each coordinate has a
// convex quadratic objective. Clamp the nearest integer minimizer
// and update the shared residual before moving to the next feature.
fn adjust(x: &[f32], packed: &mut [u8], features: &[Feature], passes: usize) {
    let mut residual = 0.0;
    for (j, f) in features.iter().enumerate() {
        let code = (packed[j / 2] >> (4 * (j % 2))) & 15;
        residual += f.mean * (f.lo + f.scale * f32::from(code) - x[j]);
    }
    for pass in 0..passes {
        for i in 0..features.len() {
            let j = if pass % 2 == 0 { i } else { x.len() - 1 - i };
            let f = &features[j];
            let shift = 4 * (j % 2);
            let byte = &mut packed[j / 2];
            let old = (*byte >> shift) & 15;
            let e = f.lo + f.scale * f32::from(old) - x[j];
            let delta = (f.mean * residual + f.variance * e) * f.inverse;
            let new = (f32::from(old) - delta).round().clamp(0.0, 15.0) as u8;
            residual += f.mean * f.scale * (f32::from(new) - f32::from(old));
            *byte = (*byte & !(15 << shift)) | (new << shift);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_by_original_id_survives_a_change_of_layout() {
        let n = super::super::CLIP_SAMPLE_ROWS + 2;
        let kind = AffineKind::Mips { norm2: 9.0 };
        let data: Vec<f32> = (0..n)
            .flat_map(|i| {
                let t = i as f32 / n as f32;
                [t, (i % 2) as f32 + t, 0.0]
            })
            .collect();
        let ids: Vec<_> = (0..n).rev().collect();
        let permuted: Vec<_> = data.chunks_exact(3).rev().flatten().copied().collect();
        let fit = Fit::from_queries(&[0.1, 1.0, 0.0, 0.0, 0.9, 0.0], 3, 0.003).unwrap();
        let (base, ranges) = fit.encode(&data, 3, 2, kind, None).unwrap();
        let (reordered, stable) = fit.encode(&permuted, 3, 2, kind, Some(&ids)).unwrap();
        assert_eq!(ranges, stable);
        assert_ne!(ranges, clipped_ranges(&permuted, 3, 2, 0.003));
        assert_eq!(base.means, reordered.means);
        for (i, &original) in ids.iter().enumerate() {
            assert_eq!(base.row(original as i32), reordered.row(i as i32));
        }
    }

    #[test]
    fn fitted_rounding_reduces_expected_dot_error_and_preserves_padding() {
        let (n, d) = (127, 17);
        let data: Vec<f32> =
            (0..n * (d + 1)).map(|i| if i % (d + 1) == 0 { 0.0 } else { (i as f32).sin() }).collect();
        let mu: Vec<f32> = (0..d).map(|i| (i as f32).cos()).collect();
        let var = vec![0.125; d];
        let kind = AffineKind::Mips { norm2: d as f32 };
        let fit = Fit { clip: 0.03, ranges: None, moments: None, passes: 0 };
        let (base, limits) = fit.encode(&data, d + 1, d, kind, None).unwrap();
        let trial = Fit { ranges: Some(limits), moments: Some((mu.clone(), var.clone())), passes: 2, ..fit };
        let (adjusted, _) = trial.encode(&data, d + 1, d, kind, None).unwrap();
        let mut wins = 0;
        for (i, row) in data.chunks_exact(d + 1).enumerate() {
            let loss = |c: &AffineCodes| {
                let codes = c.row(i as i32);
                let mut bias = 0.0;
                let mut dispersion = 0.0;
                for j in 0..d {
                    let code = (codes[j / 2] >> (4 * (j % 2))) & 15;
                    let e = c.offsets[j] + c.scales[j] * f32::from(code) - row[j];
                    bias += mu[j] * e;
                    dispersion += var[j] * e * e;
                }
                assert_eq!(codes[d / 2] >> 4, 0);
                assert!(codes[d / 2 + 1..].iter().all(|&byte| byte == 0));
                bias * bias + dispersion
            };
            assert!(loss(&adjusted) <= loss(&base) + 1e-6);
            wins += usize::from(loss(&adjusted) < loss(&base) - 1e-6);
        }
        assert!(wins > n / 2);
        let invalid = Fit { moments: None, ..trial };
        assert!(invalid.encode(&data, d + 1, d, kind, None).is_err());
    }
}
