//! NEON kernels for aarch64 that score one query against four candidates,
//! one candidate per lane.
//!
//! Each lane repeats its scalar kernel's arithmetic in the scalar kernel's
//! order, with separate multiplies and adds (never fused), so a lane's result
//! has the same bits as the scalar kernel on that candidate. That is what
//! [`Distance::distance_four`](super::Distance::distance_four) promises, and
//! what the exact local joins in `strip.rs` rely on: a pair gets the same
//! distance whichever path scores it. Vectorizing across the dimensions of
//! one pair instead would reorder the sums.
//!
//! The scalar kernels come in two orders:
//!
//! - grouped: `sum += ((t0 + t1) + t2) + t3` for each block of four values,
//!   then `sum += t` for each value of the tail (squared euclidean, dot,
//!   manhattan);
//! - sequential: `dot += q * c`, `query_norm += q * q`, `norm += c * c` value
//!   by value (cosine and alternative cosine).

use core::arch::aarch64::*;

// SAFETY (for the `unsafe` blocks below): NEON is enabled at compile time
// (this module is compiled only with `target_feature = "neon"`), so the
// intrinsics are available. The only memory accesses are the loads and
// stores, whose bounds each block states.

/// Value `offset + k` of each candidate in lane order:
/// `out[k] = [c0[offset + k], c1[offset + k], c2[offset + k], c3[offset + k]]`.
///
/// # Safety
/// Each candidate holds at least `offset + 4` values.
#[inline(always)]
unsafe fn transposed(candidates: [&[f32]; 4], offset: usize) -> [float32x4_t; 4] {
    // SAFETY: the caller guarantees offset + 4 <= len for every candidate.
    unsafe {
        let rows = candidates.map(|candidate| vld1q_f32(candidate.as_ptr().add(offset)));
        // [r0[0] r1[0] r0[2] r1[2]], [r0[1] r1[1] r0[3] r1[3]], and so on for r2, r3.
        let even01 = vtrn1q_f32(rows[0], rows[1]);
        let odd01 = vtrn2q_f32(rows[0], rows[1]);
        let even23 = vtrn1q_f32(rows[2], rows[3]);
        let odd23 = vtrn2q_f32(rows[2], rows[3]);
        let low = |a: float32x4_t, b: float32x4_t| {
            vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(b)))
        };
        let high = |a: float32x4_t, b: float32x4_t| {
            vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(b)))
        };
        [low(even01, even23), low(odd01, odd23), high(even01, even23), high(odd01, odd23)]
    }
}

/// Value `index` of each candidate in lane order.
#[inline(always)]
fn column(candidates: [&[f32]; 4], index: usize) -> float32x4_t {
    let values = candidates.map(|candidate| candidate[index]);
    // SAFETY: `values` holds four floats.
    unsafe { vld1q_f32(values.as_ptr()) }
}

#[inline(always)]
fn check_lengths(query: &[f32], candidates: [&[f32]; 4]) {
    for candidate in candidates {
        assert_eq!(query.len(), candidate.len());
    }
}

#[inline(always)]
fn lanes(v: float32x4_t) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    // SAFETY: `out` holds four floats.
    unsafe { vst1q_f32(out.as_mut_ptr(), v) };
    out
}

/// The grouped order with `term(query value, candidate values)`.
#[inline(always)]
fn grouped_four<Term>(query: &[f32], candidates: [&[f32]; 4], term: Term) -> [f32; 4]
where
    Term: Fn(float32x4_t, float32x4_t) -> float32x4_t,
{
    check_lengths(query, candidates);
    let end = query.len() / 4 * 4;
    // SAFETY: loads read offset..offset + 4 with offset + 4 <= end <= len for
    // the query and every candidate.
    unsafe {
        let mut sum = vdupq_n_f32(0.0);
        for offset in (0..end).step_by(4) {
            let q = vld1q_f32(query.as_ptr().add(offset));
            let c = transposed(candidates, offset);
            let group = vaddq_f32(term(vdupq_laneq_f32::<0>(q), c[0]), term(vdupq_laneq_f32::<1>(q), c[1]));
            let group = vaddq_f32(group, term(vdupq_laneq_f32::<2>(q), c[2]));
            let group = vaddq_f32(group, term(vdupq_laneq_f32::<3>(q), c[3]));
            sum = vaddq_f32(sum, group);
        }
        for index in end..query.len() {
            sum = vaddq_f32(sum, term(vdupq_n_f32(query[index]), column(candidates, index)));
        }
        lanes(sum)
    }
}

/// Squared euclidean distances, as `scalar_l2_sqr(query, candidate)`.
#[inline]
pub(super) fn squared_euclidean_four(query: &[f32], candidates: [&[f32]; 4]) -> [f32; 4] {
    // SAFETY: see the module comment.
    grouped_four(query, candidates, |q, c| unsafe {
        let d = vsubq_f32(q, c);
        vmulq_f32(d, d)
    })
}

/// Dot products, as `scalar_dot(query, candidate)`.
#[inline]
pub(super) fn dot_four(query: &[f32], candidates: [&[f32]; 4]) -> [f32; 4] {
    // SAFETY: see the module comment.
    grouped_four(query, candidates, |q, c| unsafe { vmulq_f32(q, c) })
}

/// Manhattan distances, as `scalar_manhattan(query, candidate)`.
#[inline]
pub(super) fn manhattan_four(query: &[f32], candidates: [&[f32]; 4]) -> [f32; 4] {
    // SAFETY: see the module comment.
    grouped_four(query, candidates, |q, c| unsafe { vabsq_f32(vsubq_f32(q, c)) })
}

/// Dot products, the query's squared norm and the candidates' squared norms
/// in the sequential order of `scalar_cosine` and `AlternativeCosine`.
#[inline]
pub(super) fn dot_and_norms_four(query: &[f32], candidates: [&[f32]; 4]) -> ([f32; 4], f32, [f32; 4]) {
    check_lengths(query, candidates);
    let end = query.len() / 4 * 4;
    // SAFETY: loads read offset..offset + 4 with offset + 4 <= end <= len for
    // the query and every candidate.
    unsafe {
        let zero = vdupq_n_f32(0.0);
        let (mut dot, mut query_norm, mut norm) = (zero, zero, zero);
        let mut step = |q: float32x4_t, c: float32x4_t| {
            dot = vaddq_f32(dot, vmulq_f32(q, c));
            query_norm = vaddq_f32(query_norm, vmulq_f32(q, q));
            norm = vaddq_f32(norm, vmulq_f32(c, c));
        };
        for offset in (0..end).step_by(4) {
            let q = vld1q_f32(query.as_ptr().add(offset));
            let c = transposed(candidates, offset);
            step(vdupq_laneq_f32::<0>(q), c[0]);
            step(vdupq_laneq_f32::<1>(q), c[1]);
            step(vdupq_laneq_f32::<2>(q), c[2]);
            step(vdupq_laneq_f32::<3>(q), c[3]);
        }
        for index in end..query.len() {
            step(vdupq_n_f32(query[index]), column(candidates, index));
        }
        // Every lane of query_norm holds the same sum.
        (lanes(dot), lanes(query_norm)[0], lanes(norm))
    }
}

#[cfg(test)]
mod tests {
    use crate::distance::{
        AlternativeCosine, AlternativeDot, AlternativeInnerProduct, Cosine, DirectNormalizedCosine,
        Distance, Dot, Euclidean, InnerProduct, Manhattan, SquaredEuclidean,
    };

    /// Rows mixing signs, magnitudes, zeros and -0.0, so that any change of
    /// order or a fused multiply-add shows in the low bits.
    fn rows(dim: usize) -> Vec<Vec<f32>> {
        let mut state = 0x2545_f491_4f6c_dd1du64 ^ dim as u64;
        (0..6)
            .map(|row| {
                (0..dim)
                    .map(|i| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        let f = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                        match (i + row) % 7 {
                            0 if row == 5 => 0.0,
                            0 => -0.0,
                            1 => f * 1e4,
                            2 => f * 1e-4,
                            _ => f / 3.0,
                        }
                    })
                    .collect()
            })
            .collect()
    }

    fn check<D: Distance<f32>>(distance: D) {
        for dim in (0..=40).chain([63, 64, 65, 100, 511, 784]) {
            let rows = rows(dim);
            for query in &rows {
                for start in 0..rows.len() - 3 {
                    let candidates: [&[f32]; 4] = std::array::from_fn(|i| rows[start + i].as_slice());
                    let four = distance.distance_four(query, candidates);
                    for (lane, candidate) in candidates.iter().enumerate() {
                        let single = distance.distance(query, candidate);
                        assert_eq!(
                            four[lane].to_bits(),
                            single.to_bits(),
                            "{} dim {dim} lane {lane}: {} != {}",
                            distance.name(),
                            four[lane],
                            single,
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn four_candidate_kernels_match_single_bits() {
        check(SquaredEuclidean);
        check(Euclidean);
        check(InnerProduct);
        check(Dot);
        check(AlternativeDot);
        check(DirectNormalizedCosine);
        check(AlternativeInnerProduct);
        check(Cosine);
        check(AlternativeCosine);
        check(Manhattan);
    }
}
