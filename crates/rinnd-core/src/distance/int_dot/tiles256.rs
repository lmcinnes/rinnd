//! Experimental x86 construction kernels. Use at most two queries per
//! strip to leave room for packed codes and weights in 16 YMM registers.
//! Callers check the CPU features and that all rows span whole cache lines.

use core::arch::x86_64::*;

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sum(x: __m256i) -> i32 {
    let x = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
    let x = _mm_add_epi32(x, _mm_shuffle_epi32::<0x4e>(x));
    _mm_cvtsi128_si32(_mm_add_epi32(x, _mm_shuffle_epi32::<0xb1>(x)))
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn avx2_tile<const M: usize>(
    rows: [&[u8]; 4], weights: [&[i8]; M], n: usize,
) -> [[i32; 4]; M] {
    // The sum of two full u8 x i8 products can overflow a signed word.
    // Widen before multiplication so every pair sum lands in an i32.
    let mut acc = [[_mm256_setzero_si256(); 4]; M];
    for offset in (0..n).step_by(16) {
        let w = weights.map(|r| _mm256_cvtepi8_epi16(_mm_loadu_si128(r.as_ptr().add(offset).cast())));
        for j in 0..4 {
            let c = _mm256_cvtepu8_epi16(_mm_loadu_si128(rows[j].as_ptr().add(offset).cast()));
            for i in 0..M {
                acc[i][j] = _mm256_add_epi32(acc[i][j], _mm256_madd_epi16(c, w[i]));
            }
        }
    }
    acc.map(|row| row.map(|x| sum(x)))
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn avx2_tile_u4<const M: usize>(
    rows: [&[u8]; 4], weights: [&[i8]; M], n: usize,
) -> [[i32; 4]; M] {
    // Two nibbles per plane give pair sums in [-3840, 3810]. Even
    // combining both planes fits in i16, so maddubs cannot saturate.
    let mask = _mm256_set1_epi8(15);
    let ones = _mm256_set1_epi16(1);
    // Compute two columns at a time. With two queries, eight accumulators
    // plus both weight planes and unpack temporaries would spill on AVX2.
    let mut out = [[0; 4]; M];
    for base in [0, 2] {
        let mut acc = [[_mm256_setzero_si256(); 2]; M];
        for offset in (0..n).step_by(32) {
            let lo = weights.map(|r| _mm256_loadu_si256(r.as_ptr().add(offset).cast()));
            let hi = weights.map(|r| _mm256_loadu_si256(r.as_ptr().add(n + offset).cast()));
            for j in 0..2 {
                let c = _mm256_loadu_si256(rows[base + j].as_ptr().add(offset).cast());
                let even = _mm256_and_si256(c, mask);
                let odd = _mm256_and_si256(_mm256_srli_epi16::<4>(c), mask);
                for i in 0..M {
                    let a = _mm256_maddubs_epi16(even, lo[i]);
                    let b = _mm256_maddubs_epi16(odd, hi[i]);
                    let dot = _mm256_madd_epi16(_mm256_add_epi16(a, b), ones);
                    acc[i][j] = _mm256_add_epi32(acc[i][j], dot);
                }
            }
        }
        for i in 0..M {
            out[i][base] = sum(acc[i][0]);
            out[i][base + 1] = sum(acc[i][1]);
        }
    }
    out
}

#[target_feature(enable = "avx2,avxvnni")]
pub(super) unsafe fn avxvnni_tile<const M: usize>(
    rows: [&[u8]; 4], weights: [&[i8]; M], n: usize,
) -> [[i32; 4]; M] {
    let mut acc = [[_mm256_setzero_si256(); 4]; M];
    for offset in (0..n).step_by(32) {
        let w = weights.map(|r| _mm256_loadu_si256(r.as_ptr().add(offset).cast()));
        for j in 0..4 {
            let c = _mm256_loadu_si256(rows[j].as_ptr().add(offset).cast());
            for i in 0..M {
                acc[i][j] = _mm256_dpbusd_avx_epi32(acc[i][j], c, w[i]);
            }
        }
    }
    acc.map(|row| row.map(|x| sum(x)))
}

#[target_feature(enable = "avx2,avxvnni")]
pub(super) unsafe fn avxvnni_tile_u4<const M: usize>(
    rows: [&[u8]; 4], weights: [&[i8]; M], n: usize,
) -> [[i32; 4]; M] {
    let mask = _mm256_set1_epi8(15);
    let mut acc = [[_mm256_setzero_si256(); 4]; M];
    for offset in (0..n).step_by(32) {
        let lo = weights.map(|r| _mm256_loadu_si256(r.as_ptr().add(offset).cast()));
        let hi = weights.map(|r| _mm256_loadu_si256(r.as_ptr().add(n + offset).cast()));
        for j in 0..4 {
            let c = _mm256_loadu_si256(rows[j].as_ptr().add(offset).cast());
            let even = _mm256_and_si256(c, mask);
            let odd = _mm256_and_si256(_mm256_srli_epi16::<4>(c), mask);
            for i in 0..M {
                acc[i][j] = _mm256_dpbusd_avx_epi32(acc[i][j], even, lo[i]);
                acc[i][j] = _mm256_dpbusd_avx_epi32(acc[i][j], odd, hi[i]);
            }
        }
    }
    acc.map(|row| row.map(|x| sum(x)))
}
