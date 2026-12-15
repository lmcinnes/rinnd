//! Query-aware SQ4 search codes for maximum inner product indexes.
//! Fit with a representative sample of zero-padded queries. The labels
//! used for graph adaptation are unnecessary for fitting the codes.
use super::{clipped_ranges, AffineCodes, AffineKind};

pub type Pair = (Vec<f32>, Vec<f32>);

pub struct Fit {
    pub clip: f32,
    pub ranges: Option<Pair>,
    pub moments: Option<Pair>,
    pub passes: usize,
    /// Additional square-root covariance factors. The first direction
    /// (the mean) and the remaining diagonal are supplied in moments.
    pub factors: Vec<Vec<f32>>,
    pub batched: bool,
}

struct Feature {
    lo: f32,
    scale: f32,
    mean: f32,
    variance: f32,
    inverse: f32,
}

impl Fit {
    /// Choose eight directions for short vectors and the mean plus a
    /// regularized diagonal for other widths. The last column is padding.
    /// Override the automatic choice with rank 1 or 8.
    pub fn query_aware(
        queries: &[f32], stride: usize, clip: f32, rank: Option<usize>,
    ) -> Result<Self, &'static str> {
        let short = (9..=513).contains(&stride);
        match rank.unwrap_or(if short { 8 } else { 1 }) {
            8 => Self::rank_eight(queries, stride, clip),
            1 => {
                let mut fit = Self::from_queries(queries, stride, clip)
                    .ok_or("expected nonempty sample queries for SQ4")?;
                fit.batched = true;
                Ok(fit)
            }
            _ => Err("SQ4 rank must be 1 or 8"),
        }
    }

    /// The short-vector pilot uses the mean and seven leading covariance
    /// directions. Bound the size of the dense eigensystem and omit the
    /// last (lifted) coordinate. No held-out queries or labels are used.
    pub fn rank_eight(queries: &[f32], stride: usize, clip: f32) -> Result<Self, &'static str> {
        if queries.is_empty() || !(9..=513).contains(&stride) || queries.len() % stride != 0 {
            return Err("rank-eight SQ4 needs sample queries with 8..=512 features");
        }
        let d = stride - 1;
        let step = (queries.len() / stride).div_ceil(4096);
        let rows = queries.chunks_exact(stride).step_by(step);
        let n = rows.len() as f64;
        let mut mu = vec![0.0; d];
        for q in rows.clone() {
            for (m, x) in mu.iter_mut().zip(q) {
                *m += f64::from(*x);
            }
        }
        for m in &mut mu {
            *m /= n;
            if !m.is_finite() {
                return Err("expected finite MIPS sample queries");
            }
        }
        let mut cov = vec![0.0; d * d];
        let mut row = vec![0.0; d];
        for q in rows {
            for i in 0..d {
                row[i] = f64::from(q[i]) - mu[i];
            }
            for (i, out) in cov.chunks_exact_mut(d).enumerate() {
                for (sum, &x) in out[i..].iter_mut().zip(&row[i..]) {
                    *sum += row[i] * x;
                }
            }
        }
        for i in 0..d {
            for j in i..d {
                cov[i * d + j] /= n;
                cov[j * d + i] = cov[i * d + j];
            }
        }
        let (values, vectors) = crate::linalg::symmetric_eigen(&cov, d);
        let mut remaining: Vec<f64> = (0..d).map(|i| cov[i * d + i]).collect();
        let mut factors = Vec::with_capacity(7);
        // Match the reference encoder's order of floating point additions.
        for k in (0..7).rev() {
            let scale = values[k].max(0.0).sqrt();
            factors.push(
                (0..d)
                    .map(|i| {
                        let u = scale * vectors[k * d + i];
                        remaining[i] -= u * u;
                        u as f32
                    })
                    .collect(),
            );
        }
        let moments = (
            mu.into_iter().map(|v| (v * 0.5) as f32).collect(),
            remaining.into_iter().map(|v| (v.max(0.0) * 4.0) as f32).collect(),
        );
        Ok(Self { clip, ranges: None, moments: Some(moments), passes: 1, factors, batched: true })
    }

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
        Some(Self { clip, ranges: None, moments: Some(moments), passes: 1, factors: vec![], batched: false })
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
            || (self.batched && self.moments.is_none())
            || (!self.factors.is_empty()
                && (self.moments.is_none()
                    || !matches!(self.factors.len(), 1 | 3 | 7)
                    || self.factors.iter().any(|v| v.len() != dim || v.iter().any(|x| !x.is_finite()))))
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
                    let mut second = mu[j] * mu[j] + var[j];
                    for u in &self.factors {
                        second += u[j] * u[j];
                    }
                    Feature {
                        lo: lo[j],
                        scale,
                        mean: mu[j],
                        variance: var[j],
                        inverse: if second > 0.0 && scale > 0.0 { (scale * second).recip() } else { 0.0 },
                    }
                })
                .collect();
            macro_rules! ranked {
                ($rank:literal) => {{
                    let directions: Vec<[f32; $rank]> = (0..dim)
                        .map(|j| std::array::from_fn(|k| if k == 0 { mu[j] } else { self.factors[k - 1][j] }))
                        .collect();
                    if self.batched {
                        encode_batch(data, stride, kind, &features, &directions, self.passes)
                    } else {
                        AffineCodes::encode_adjusted(data, stride, dim, kind, 4, &lo, &hi, |x, packed| {
                            adjust_ranked(x, packed, &features, &directions, self.passes)
                        })
                    }
                }};
            }
            match self.factors.len() {
                0 if self.batched => ranked!(1),
                1 => ranked!(2),
                3 => ranked!(4),
                7 => ranked!(8),
                _ => AffineCodes::encode_adjusted(data, stride, dim, kind, 4, &lo, &hi, |x, packed| {
                    adjust(x, packed, &features, self.passes)
                }),
            }
        } else {
            AffineCodes::encode_ranges(data, stride, dim, kind, 4, &lo, &hi)
        };
        Ok((codes, (lo, hi)))
    }
}

// Process independent vectors in lanes, keeping the serial recurrence
// within each vector. Pack just once, after the last coordinate pass.
fn encode_batch<const R: usize>(
    data: &[f32],
    stride: usize,
    kind: AffineKind,
    features: &[Feature],
    directions: &[[f32; R]],
    passes: usize,
) -> AffineCodes {
    use super::{AlignedBytes, LINE};
    use rayon::prelude::*;
    const B: usize = 8;
    let dim = features.len();
    let width = dim.div_ceil(2).div_ceil(LINE) * LINE;
    let mut output = AlignedBytes::zeroed(data.len() / stride * width);
    let offsets: Vec<_> = features.iter().map(|f| f.lo).collect();
    let scales: Vec<_> = features.iter().map(|f| if f.scale > 0.0 { f.scale } else { 1.0 }).collect();
    output
        .as_mut_slice()
        .par_chunks_mut(width * B)
        .zip(data.par_chunks(stride * B))
        .with_min_len(32)
        .for_each_init(
            || (vec![[0.0; B]; dim], vec![[0.0; B]; dim]),
            |(values, codes), (out, rows)| {
                let mut residual = [[0.0f32; B]; R];
                for (lane, row) in rows.chunks_exact(stride).enumerate() {
                    for (dst, x) in values.iter_mut().zip(row) {
                        dst[lane] = *x;
                    }
                }
                // Any unused lanes of the last group are discarded.
                for j in 0..dim {
                    let f = &features[j];
                    let inv = scales[j].recip();
                    let mut error = [0.0; B];
                    for b in 0..B {
                        let c = (values[j][b] - f.lo) * inv;
                        let old = (c.clamp(0.0, 15.0) + 0.5).trunc();
                        codes[j][b] = old;
                        error[b] = f.lo + f.scale * old - values[j][b];
                    }
                    for k in 0..R {
                        for b in 0..B {
                            residual[k][b] += directions[j][k] * error[b];
                        }
                    }
                }
                for pass in 0..passes {
                    for i in 0..dim {
                        let j = if pass % 2 == 0 { i } else { dim - 1 - i };
                        let f = &features[j];
                        let mut dot = [0.0f32; B];
                        for k in 0..R {
                            for b in 0..B {
                                dot[b] += directions[j][k] * residual[k][b];
                            }
                        }
                        let mut diff = [0.0; B];
                        for b in 0..B {
                            let old = codes[j][b];
                            let e = f.lo + f.scale * old - values[j][b];
                            let delta = (dot[b] + f.variance * e) * f.inverse;
                            let new = (old - delta).round().clamp(0.0, 15.0);
                            codes[j][b] = new;
                            diff[b] = new - old;
                        }
                        for k in 0..R {
                            for b in 0..B {
                                // Preserve the scalar encoders' multiplication order.
                                residual[k][b] += if R == 1 {
                                    directions[j][k] * f.scale * diff[b]
                                } else {
                                    directions[j][k] * (f.scale * diff[b])
                                };
                            }
                        }
                    }
                }
                for (b, row) in out.chunks_exact_mut(width).enumerate() {
                    for (byte, pair) in row.iter_mut().zip(codes.chunks_exact(2)) {
                        *byte = (pair[0][b] as u8) | ((pair[1][b] as u8) << 4);
                    }
                    if dim % 2 != 0 {
                        row[dim / 2] = codes[dim - 1][b] as u8;
                    }
                }
            },
        );
    AffineCodes::finish_codes(output, width, offsets, scales, 4, Vec::new(), kind)
}

// Maintain U^T e for a second moment U U^T + diag(v). The minimizer
// needs one projection and one residual update per coordinate.
fn adjust_ranked<const R: usize>(
    x: &[f32],
    packed: &mut [u8],
    features: &[Feature],
    directions: &[[f32; R]],
    passes: usize,
) {
    let mut residual = [0.0f32; R];
    for (j, f) in features.iter().enumerate() {
        let code = (packed[j / 2] >> (4 * (j % 2))) & 15;
        let e = f.lo + f.scale * f32::from(code) - x[j];
        for k in 0..R {
            residual[k] += directions[j][k] * e;
        }
    }
    for pass in 0..passes {
        for i in 0..features.len() {
            let j = if pass % 2 == 0 { i } else { x.len() - 1 - i };
            let f = &features[j];
            let shift = 4 * (j % 2);
            let byte = &mut packed[j / 2];
            let old = (*byte >> shift) & 15;
            let e = f.lo + f.scale * f32::from(old) - x[j];
            let mut projected = 0.0;
            for k in 0..R {
                projected += directions[j][k] * residual[k];
            }
            let delta = (projected + f.variance * e) * f.inverse;
            let new = (f32::from(old) - delta).round().clamp(0.0, 15.0) as u8;
            let change = f.scale * (f32::from(new) - f32::from(old));
            for k in 0..R {
                residual[k] += directions[j][k] * change;
            }
            *byte = (*byte & !(15 << shift)) | (new << shift);
        }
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
    fn batched_rounding_matches_scalar_bytes_and_reduces_ranked_error() {
        for d in [1, 17, 128, 129, 511] {
            let stride = d + 1;
            let n = 73;
            let data: Vec<_> = (0..n * stride)
                .map(|i| if i % stride == 0 { 0.0 } else { (0.07 * i as f32).sin() })
                .collect();
            let kind = AffineKind::Mips { norm2: d as f32 };
            let mut fit = Fit::from_queries(&data, stride, 0.01).unwrap();
            fit.moments = Some(((0..d).map(|j| (j as f32).cos()).collect(), vec![0.3; d]));
            let base = AffineCodes::encode_columns(&data, stride, d, kind, 4, Some(fit.clip));
            for rank in [1, 2, 4, 8] {
                fit.factors = (1..rank)
                    .map(|k| (0..d).map(|j| (k as f32 * (j + 1) as f32 * 0.1).sin()).collect())
                    .collect();
                for passes in [1, 2] {
                    fit.passes = passes;
                    fit.batched = false;
                    let (scalar, _) = fit.encode(&data, stride, d, kind, None).unwrap();
                    fit.batched = true;
                    let (batched, _) = fit.encode(&data, stride, d, kind, None).unwrap();
                    assert_eq!(scalar.codes.as_slice(), batched.codes.as_slice());
                    assert_eq!(scalar.means, batched.means);
                    for (i, row) in data.chunks_exact(stride).enumerate() {
                        let loss = |c: &AffineCodes| {
                            let bytes = c.row(i as i32);
                            let e: Vec<_> = (0..d)
                                .map(|j| {
                                    let code = (bytes[j / 2] >> (4 * (j % 2))) & 15;
                                    f64::from(c.offsets[j] + c.scales[j] * f32::from(code) - row[j])
                                })
                                .collect();
                            let (mu, v) = fit.moments.as_ref().unwrap();
                            let squared = std::iter::once(mu)
                                .chain(&fit.factors)
                                .map(|u| {
                                    u.iter().zip(&e).map(|(a, b)| f64::from(*a) * b).sum::<f64>().powi(2)
                                })
                                .sum::<f64>();
                            squared + v.iter().zip(&e).map(|(a, b)| f64::from(*a) * b * b).sum::<f64>()
                        };
                        assert!(loss(&batched) <= loss(&base) + 1e-5);
                    }
                }
            }
        }
    }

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
        let fit = Fit { clip: 0.03, ranges: None, moments: None, passes: 0, factors: vec![], batched: false };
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
