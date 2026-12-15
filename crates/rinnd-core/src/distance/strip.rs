//! Exact float joins on AArch64. Each SIMD lane is a separate query.
//! Keep the scalar kernels' left-to-right groups of four products, including
//! a separate addition to the running sum. Horizontal sums or fused multiply-
//! adds here would change which updates get accepted at a heap threshold.

use core::arch::aarch64::*;

/// Transpose just four query rows, once for all the targets of this strip.
/// Two targets at a time amortize panel loads without a large register file.
#[inline]
pub(super) fn score<const L2: bool>(
    queries: [&[f32]; 4],
    targets: &[&[f32]],
    out: &mut [[f32; 4]],
) {
    let dim = queries[0].len();
    assert_eq!(targets.len(), out.len());
    for query in queries {
        assert_eq!(query.len(), dim);
    }
    let mut scratch = [[0.0; 4]; 512];
    let panel = &mut scratch[..dim];
    for (i, values) in panel.iter_mut().enumerate() {
        *values = queries.map(|q| q[i]);
    }
    let end = dim / 4 * 4;
    for (rows, scores) in targets.chunks(2).zip(out.chunks_mut(2)) {
        // A repeated target for an odd tail never escapes the strip.
        let pair = [rows[0], rows[rows.len() - 1]];
        for row in pair {
            assert_eq!(row.len(), dim);
        }
        // SAFETY: NEON is enabled at compile time. The panel contains dim
        // contiguous four-float rows. Both targets have dim floats and
        // i+3 < dim in the main loop. Loads need no extra alignment.
        unsafe {
            let mut sums = [vdupq_n_f32(0.0); 2];
            for i in (0..end).step_by(4) {
                let x: [float32x4_t; 4] = std::array::from_fn(|j| {
                    vld1q_f32(panel.as_ptr().add(i + j).cast())
                });
                for col in 0..2 {
                    let y = vld1q_f32(pair[col].as_ptr().add(i));
                    macro_rules! term {
                        ($k:literal) => {{
                            if L2 {
                                let d = vsubq_f32(x[$k], vdupq_laneq_f32::<$k>(y));
                                vmulq_f32(d, d)
                            } else {
                                vmulq_laneq_f32::<$k>(x[$k], y)
                            }
                        }};
                    }
                    let group = vaddq_f32(term!(0), term!(1));
                    let group = vaddq_f32(group, term!(2));
                    sums[col] = vaddq_f32(sums[col], vaddq_f32(group, term!(3)));
                }
            }
            for i in end..dim {
                let x = vld1q_f32(panel[i].as_ptr());
                for col in 0..2 {
                    let y = vdupq_n_f32(pair[col][i]);
                    let term = if L2 {
                        let d = vsubq_f32(x, y);
                        vmulq_f32(d, d)
                    } else {
                        vmulq_f32(x, y)
                    };
                    sums[col] = vaddq_f32(sums[col], term);
                }
            }
            for (score, sum) in scores.iter_mut().zip(sums) {
                vst1q_f32(score.as_mut_ptr(), sum);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::{Distance, SquaredEuclidean};

    #[test]
    fn raw_strip_matches_scalar_arithmetic() {
        for dim in (0..18).chain([63, 64, 65, 129, 200, 384, 511, 512]) {
            let data: Vec<Vec<f32>> = (0..11)
                .map(|i| (0..dim).map(|d| {
                    let f = ((d * 97 + i * 83) % 257) as f32 - 128.0;
                    match (i + d) % 9 {
                        0 => -0.0,
                        1 => f * 1e6,
                        2 => f * 1e-6,
                        _ => f / 59.0,
                    }
                }).collect())
                .collect();
            let queries = std::array::from_fn(|i| data[i].as_slice());
            let targets: Vec<_> = data.iter().map(Vec::as_slice).collect();
            for n in [0, 1, 2, 9, 10, 11] {
                let mut dots = vec![[f32::NAN; 4]; n];
                let mut squares = dots.clone();
                score::<false>(queries, &targets[..n], &mut dots);
                score::<true>(queries, &targets[..n], &mut squares);
                for col in 0..n {
                    for (lane, &q) in queries.iter().enumerate() {
                        let target = targets[col];
                        let mut dot = 0.0f32;
                        for (a, b) in q.chunks(4).zip(target.chunks(4)) {
                            if a.len() == 4 {
                                dot += a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
                            } else {
                                for i in 0..a.len() {
                                    dot += a[i] * b[i];
                                }
                            }
                        }
                        assert_eq!(dots[col][lane].to_bits(), dot.to_bits());
                        assert_eq!(squares[col][lane].to_bits(), SquaredEuclidean.distance(q, target).to_bits());
                    }
                }
            }
        }
    }
}
