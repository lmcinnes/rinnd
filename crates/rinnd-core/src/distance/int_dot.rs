//! Integer dot products of unsigned code bytes with signed 8-bit query weights,
//! the inner loop of quantized search (see [`super::affine`]).
//!
//! 8-bit codes hold one value per byte; 4-bit codes hold two (the low nibble is
//! the even feature, the high nibble the odd one), and their weights are two
//! rows of the code row's length: low nibbles' weights, then high nibbles'.
//!
//! Code rows and weights are padded to whole 64-byte lines and stored 64-byte
//! aligned ([`AlignedBytes`]), so a row touches the fewest cache lines. With
//! AVX-512 VNNI each line costs one `vpdpbusd` (two for 4-bit codes). AArch64
//! can use SDOT for SQ4 scoring and both SQ4 and centered SQ8 build tiles. Other cases
//! use a portable loop, compiled for AVX2 where available.

#[cfg(all(target_arch = "x86_64", any(test, feature = "bench-internals", feature = "x86-tiles")))]
mod tiles256;

/// Bytes per cache line, the unit of code row storage.
pub const LINE: usize = 64;

/// One cache line.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub struct Line(pub [u8; LINE]);

/// Lines from which [`zeroed_lines`] zeroes in parallel (4 MiB).
const PARALLEL_ZERO_LINES: usize = 1 << 16;

/// `n` zero lines. A large buffer is zeroed in parallel: `vec![line; n]` writes
/// it serially (`Line` misses the standard library's zeroed-allocation fast
/// path, as would `alloc_zeroed`, which falls back to `memset` for 64-byte
/// alignment), so filling and faulting in gigabytes of codes would take a
/// single thread most of a second.
fn zeroed_lines(n: usize) -> Vec<Line> {
    use rayon::prelude::*;
    if n < PARALLEL_ZERO_LINES {
        return vec![Line([0; LINE]); n];
    }
    let mut lines = Vec::with_capacity(n);
    lines.spare_capacity_mut()[..n].par_chunks_mut(4096).for_each(|chunk| {
        for line in chunk {
            line.write(Line([0; LINE]));
        }
    });
    // SAFETY: the first `n` lines were initialized above.
    unsafe { lines.set_len(n) };
    lines
}

/// Bytes stored in whole, 64-byte aligned lines.
#[derive(Clone, Debug, Default)]
pub struct AlignedBytes {
    lines: Vec<Line>,
}

impl AlignedBytes {
    /// `n_bytes` zero bytes (rounded up to whole lines).
    pub fn zeroed(n_bytes: usize) -> Self {
        Self { lines: zeroed_lines(n_bytes.div_ceil(LINE)) }
    }

    /// Make this `n_bytes` long (rounded up to whole lines), all zero.
    pub fn reset_zeroed(&mut self, n_bytes: usize) {
        let n_lines = n_bytes.div_ceil(LINE);
        self.lines.clear();
        self.lines.resize(n_lines, Line([0; LINE]));
    }

    /// Total stored bytes (a multiple of [`LINE`]).
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.lines.len() * LINE
    }

    /// Whether nothing is stored.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        // Lines are plain bytes, laid out contiguously.
        unsafe { core::slice::from_raw_parts(self.lines.as_ptr() as *const u8, self.len()) }
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.lines.as_mut_ptr() as *mut u8, self.len()) }
    }

    /// The bytes as signed values (for query weights).
    #[inline(always)]
    pub fn as_i8_slice(&self) -> &[i8] {
        unsafe { core::slice::from_raw_parts(self.lines.as_ptr() as *const i8, self.len()) }
    }

    #[inline(always)]
    pub fn as_mut_i8_slice(&mut self) -> &mut [i8] {
        unsafe { core::slice::from_raw_parts_mut(self.lines.as_mut_ptr() as *mut i8, self.len()) }
    }
}

/// Serialized as one byte string (its length a multiple of [`LINE`]).
#[cfg(feature = "serde")]
impl serde::Serialize for AlignedBytes {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(self.as_slice())
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for AlignedBytes {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct BytesVisitor;

        impl<'de> serde::de::Visitor<'de> for BytesVisitor {
            type Value = AlignedBytes;

            fn expecting(&self, formatter: &mut core::fmt::Formatter) -> core::fmt::Result {
                write!(formatter, "a byte string whose length is a multiple of {LINE}")
            }

            fn visit_bytes<E: serde::de::Error>(self, bytes: &[u8]) -> Result<AlignedBytes, E> {
                if bytes.len() % LINE != 0 {
                    return Err(E::invalid_length(bytes.len(), &self));
                }
                let mut aligned = AlignedBytes::zeroed(bytes.len());
                aligned.as_mut_slice().copy_from_slice(bytes);
                Ok(aligned)
            }

            fn visit_byte_buf<E: serde::de::Error>(self, bytes: Vec<u8>) -> Result<AlignedBytes, E> {
                self.visit_bytes(&bytes)
            }
        }

        deserializer.deserialize_bytes(BytesVisitor)
    }
}

/// Which implementation computes the dot products.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Kernel {
    /// AVX-512 VNNI `vpdpbusd` (needs whole-line rows).
    Vnni,
    /// The portable loop compiled for AVX2.
    Avx2,
    /// AArch64 signed dot product for 4-bit codes and centered SQ8 tiles.
    #[cfg(target_arch = "aarch64")]
    NeonDot,
    /// The portable loop.
    Portable,
}

impl Kernel {
    /// The fastest kernel this CPU supports.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni")
            {
                return Kernel::Vnni;
            }
            if is_x86_feature_detected!("avx2") {
                return Kernel::Avx2;
            }
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return Kernel::NeonDot;
        }
        Kernel::Portable
    }

    /// Number of independent queries that fit alongside the four targets.
    pub(crate) fn tile_rows(self) -> usize {
        match self {
            #[cfg(target_arch = "aarch64")]
            Kernel::NeonDot => 4,
            Kernel::Vnni => 4,
            Kernel::Avx2 => 2,
            Kernel::Portable => 0,
        }
    }
}

/// Capability token for safe tile dispatch. Only CPU detection constructs
/// a non-portable value. Rust folds statically enabled feature checks to true.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DetectedKernel {
    kernel: Kernel,
    #[cfg(all(target_arch = "x86_64", any(test, feature = "bench-internals", feature = "x86-tiles")))]
    avx_vnni: bool,
}

impl DetectedKernel {
    pub(crate) fn detect() -> Self {
        let kernel = Kernel::detect();
        Self {
            kernel,
            #[cfg(all(target_arch = "x86_64", any(test, feature = "bench-internals", feature = "x86-tiles")))]
            avx_vnni: kernel == Kernel::Avx2 && is_x86_feature_detected!("avxvnni"),
        }
    }

    pub(crate) fn kernel(self) -> Kernel {
        self.kernel
    }

    /// Every name [`Self::tile_name`] returns, so deserialized build stats
    /// can refer to the same static strings.
    #[cfg(feature = "serde")]
    pub(crate) const TILE_NAMES: [&'static str; 5] =
        ["neon-dotprod", "avx512vnni", "avxvnni", "avx2", "portable"];

    pub(crate) fn tile_name(self) -> &'static str {
        match self.kernel {
            #[cfg(target_arch = "aarch64")]
            Kernel::NeonDot => "neon-dotprod",
            Kernel::Vnni => "avx512vnni",
            #[cfg(all(target_arch = "x86_64", any(test, feature = "bench-internals", feature = "x86-tiles")))]
            Kernel::Avx2 if self.avx_vnni => "avxvnni",
            Kernel::Avx2 => "avx2",
            Kernel::Portable => "portable",
        }
    }
}

/// `sum_t row[t] * weights[t]` for 8-bit codes (`weights.len() == row.len()`).
#[inline(always)]
pub fn dot_u8(kernel: Kernel, row: &[u8], weights: &[i8]) -> i32 {
    debug_assert_eq!(row.len(), weights.len());
    match kernel {
        #[cfg(target_arch = "x86_64")]
        Kernel::Vnni => unsafe { vnni::dot4_u8([row; 4], weights, 1)[0] },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { avx2::dot_u8(row, weights) },
        _ => portable_dot_u8(row, weights),
    }
}

/// [`dot_u8`] of four rows.
#[inline(always)]
pub fn dot4_u8(kernel: Kernel, rows: [&[u8]; 4], weights: &[i8]) -> [i32; 4] {
    match kernel {
        #[cfg(target_arch = "x86_64")]
        Kernel::Vnni => unsafe { vnni::dot4_u8(rows, weights, 4) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { avx2::dot4_u8(rows, weights) },
        _ => rows.map(|row| portable_dot_u8(row, weights)),
    }
}

/// Whole-line construction rows. Each query's bias is 128 * sum(weights)
/// on Arm. Other implementations multiply unsigned codes directly.
#[inline]
pub(crate) fn build_tile<const M: usize>(
    kernel: DetectedKernel, rows: [&[u8]; 4], weights: [&[i8]; M], _bias: [i32; M],
) -> [[i32; 4]; M] {
    let n = rows[0].len();
    assert!(n % LINE == 0 && rows.iter().all(|row| row.len() == n)
        && weights.iter().all(|w| w.len() == n));
    match kernel.kernel {
        #[cfg(target_arch = "aarch64")]
        Kernel::NeonDot => {
            // SAFETY: DetectedKernel guarantees dotprod and all lengths were checked.
            unsafe { dotprod_tile(rows, weights, _bias, n) }
        }
        #[cfg(target_arch = "x86_64")]
        Kernel::Vnni => {
            // SAFETY: DetectedKernel guarantees CPU support, rows span whole lines.
            unsafe { vnni::tile(rows, weights, n) }
        }
        #[cfg(all(target_arch = "x86_64", any(test, feature = "bench-internals", feature = "x86-tiles")))]
        Kernel::Avx2 if M <= 2 => {
            // SAFETY: DetectedKernel guarantees CPU support, rows span whole lines.
            if kernel.avx_vnni {
                unsafe { tiles256::avxvnni_tile(rows, weights, n) }
            } else {
                unsafe { tiles256::avx2_tile(rows, weights, n) }
            }
        }
        _ => weights.map(|w| rows.map(|row| portable_dot_u8(row, w))),
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dotprod_tile<const M: usize>(
    rows: [&[u8]; 4], weights: [&[i8]; M], bias: [i32; M], n: usize,
) -> [[i32; 4]; M] {
    use core::arch::aarch64::*;
    let mut acc = [[vdupq_n_s32(0); 4]; M];
    for offset in (0..n).step_by(16) {
        let codes = rows.map(|row| veorq_u8(vld1q_u8(row.as_ptr().add(offset)), vdupq_n_u8(128)));
        for i in 0..M {
            let w = vld1q_s8(weights[i].as_ptr().add(offset));
            for j in 0..4 {
                // vdotq_s32 is newer than the project's minimum Rust version.
                core::arch::asm!(
                    "sdot {d:v}.4s, {c:v}.16b, {w:v}.16b",
                    d = inout(vreg) acc[i][j], c = in(vreg) codes[j], w = in(vreg) w,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
        }
    }
    std::array::from_fn(|i| acc[i].map(|sum| vaddvq_s32(sum).wrapping_add(bias[i])))
}

/// M queries against four packed construction rows. Unpack each nibble
/// once per column and reuse it across every query in the strip.
#[inline]
pub(crate) fn build_tile_u4<const M: usize>(
    kernel: DetectedKernel, rows: [&[u8]; 4], weights: [&[i8]; M],
) -> [[i32; 4]; M] {
    let n = rows[0].len();
    assert!(n % LINE == 0 && rows.iter().all(|row| row.len() == n)
        && weights.iter().all(|w| w.len() == 2 * n));
    match kernel.kernel {
        #[cfg(target_arch = "aarch64")]
        Kernel::NeonDot => {
            // SAFETY: complete 16-byte blocks in both planes, CPU verified at detection.
            unsafe { dotprod_tile_u4(rows, weights, n) }
        }
        #[cfg(target_arch = "x86_64")]
        Kernel::Vnni => {
            // SAFETY: DetectedKernel guarantees VNNI, rows span whole lines.
            unsafe { vnni::tile_u4(rows, weights, n) }
        }
        #[cfg(all(target_arch = "x86_64", any(test, feature = "bench-internals", feature = "x86-tiles")))]
        Kernel::Avx2 if M <= 2 => {
            // SAFETY: each plane and code row spans n bytes, CPU verified at detection.
            if kernel.avx_vnni {
                unsafe { tiles256::avxvnni_tile_u4(rows, weights, n) }
            } else {
                unsafe { tiles256::avx2_tile_u4(rows, weights, n) }
            }
        }
        _ => weights.map(|w| rows.map(|row| portable_dot_u4(row, w))),
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dotprod_tile_u4<const M: usize>(
    rows: [&[u8]; 4], weights: [&[i8]; M], n: usize,
) -> [[i32; 4]; M] {
    use core::arch::aarch64::*;
    // Sixteen independent accumulators for 4x4. Both nibbles contribute
    // to the same sum so the whole tile fits in the vector registers.
    let mut acc = [[vdupq_n_s32(0); 4]; M];
    for offset in (0..n).step_by(16) {
        let packed = rows.map(|r| vld1q_u8(r.as_ptr().add(offset)));
        let even = packed.map(|v| vandq_u8(v, vdupq_n_u8(15)));
        let odd = packed.map(|v| vshrq_n_u8::<4>(v));
        for i in 0..M {
            let lo = vld1q_s8(weights[i].as_ptr().add(offset));
            let hi = vld1q_s8(weights[i].as_ptr().add(n + offset));
            for j in 0..4 {
                // As in dotprod_u4, use SDOT directly for the crate's MSRV.
                core::arch::asm!(
                    "sdot {a:v}.4s, {x:v}.16b, {lo:v}.16b",
                    "sdot {a:v}.4s, {y:v}.16b, {hi:v}.16b",
                    a = inout(vreg) acc[i][j],
                    x = in(vreg) even[j], y = in(vreg) odd[j],
                    lo = in(vreg) lo, hi = in(vreg) hi,
                    options(pure, nomem, nostack, preserves_flags),
                );
            }
        }
    }
    acc.map(|row| row.map(|sum| vaddvq_s32(sum)))
}

/// [`dot_u8`] of one row with the first `count` (at most 4) of `weights`; the
/// other results are zero.
#[inline(always)]
pub fn dot_u8_weights4(kernel: Kernel, row: &[u8], weights: [&[i8]; 4], count: usize) -> [i32; 4] {
    debug_assert!(count <= 4);
    match kernel {
        #[cfg(target_arch = "x86_64")]
        Kernel::Vnni => unsafe { vnni::dot_u8_weights4(row, weights, count) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { avx2::dot_u8_weights4(row, weights, count) },
        _ => portable_dot_u8_weights4(row, weights, count),
    }
}

#[inline(always)]
fn portable_dot_u8_weights4(row: &[u8], weights: [&[i8]; 4], count: usize) -> [i32; 4] {
    let mut out = [0; 4];
    for (out, weights) in out.iter_mut().zip(weights).take(count) {
        *out = portable_dot_u8(row, weights);
    }
    out
}

/// `sum_t lo(row[t]) * weights[t] + hi(row[t]) * weights[n + t]` for 4-bit
/// codes (`n == row.len()`, `weights.len() == 2 * n`).
#[inline(always)]
pub fn dot_u4(kernel: Kernel, row: &[u8], weights: &[i8]) -> i32 {
    debug_assert_eq!(2 * row.len(), weights.len());
    match kernel {
        #[cfg(target_arch = "x86_64")]
        Kernel::Vnni => unsafe { vnni::dot4_u4([row; 4], weights, 1)[0] },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { avx2::dot_u4(row, weights) },
        #[cfg(target_arch = "aarch64")]
        Kernel::NeonDot => neon_dot_u4([row], weights)[0],
        _ => portable_dot_u4(row, weights),
    }
}

/// [`dot_u4`] of four rows.
#[inline(always)]
pub fn dot4_u4(kernel: Kernel, rows: [&[u8]; 4], weights: &[i8]) -> [i32; 4] {
    match kernel {
        #[cfg(target_arch = "x86_64")]
        Kernel::Vnni => unsafe { vnni::dot4_u4(rows, weights, 4) },
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => unsafe { avx2::dot4_u4(rows, weights) },
        #[cfg(target_arch = "aarch64")]
        Kernel::NeonDot => neon_dot_u4(rows, weights),
        _ => rows.map(|row| portable_dot_u4(row, weights)),
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn neon_dot_u4<const N: usize>(rows: [&[u8]; N], weights: &[i8]) -> [i32; N] {
    // Kernel is public, so the caller can supply it without running detect().
    let n = rows[0].len();
    if n % 16 != 0 || !std::arch::is_aarch64_feature_detected!("dotprod") {
        return rows.map(|row| portable_dot_u4(row, weights));
    }
    assert!(rows.iter().all(|row| row.len() == n) && weights.len() == 2 * n);
    // SAFETY: each input plane contains n bytes in complete 16-byte blocks.
    unsafe { dotprod_u4(rows, weights, n) }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn dotprod_u4<const N: usize>(rows: [&[u8]; N], weights: &[i8], n: usize) -> [i32; N] {
    use core::arch::aarch64::*;
    let mut low = [vdupq_n_s32(0); N];
    let mut high = low;
    for offset in (0..n).step_by(16) {
        let lo = vld1q_s8(weights.as_ptr().add(offset));
        let hi = vld1q_s8(weights.as_ptr().add(n + offset));
        for i in 0..N {
            let bytes = vld1q_u8(rows[i].as_ptr().add(offset));
            // Both nibbles fit in signed bytes. Keep the two dependency
            // chains separate and share query loads across all four rows.
            let even = vandq_u8(bytes, vdupq_n_u8(15));
            let odd = vshrq_n_u8::<4>(bytes);
            // vdotq_s32 requires Rust 1.98, above the crate's MSRV.
            core::arch::asm!(
                "sdot {l:v}.4s, {even:v}.16b, {lo:v}.16b",
                "sdot {h:v}.4s, {odd:v}.16b, {hi:v}.16b",
                l = inout(vreg) low[i], h = inout(vreg) high[i],
                even = in(vreg) even, odd = in(vreg) odd,
                lo = in(vreg) lo, hi = in(vreg) hi,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
    }
    std::array::from_fn(|i| vaddvq_s32(vaddq_s32(low[i], high[i])))
}

#[inline(always)]
fn portable_dot_u8(row: &[u8], weights: &[i8]) -> i32 {
    row.iter().zip(weights).map(|(&c, &w)| i32::from(c) * i32::from(w)).sum()
}

#[inline(always)]
fn portable_dot_u4(row: &[u8], weights: &[i8]) -> i32 {
    let (low, high) = weights.split_at(row.len());
    row.iter()
        .zip(low)
        .zip(high)
        .map(|((&c, &lo), &hi)| i32::from(c & 15) * i32::from(lo) + i32::from(c >> 4) * i32::from(hi))
        .sum()
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{portable_dot_u4, portable_dot_u8, portable_dot_u8_weights4};

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_u8_weights4(row: &[u8], weights: [&[i8]; 4], count: usize) -> [i32; 4] {
        portable_dot_u8_weights4(row, weights, count)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_u8(row: &[u8], weights: &[i8]) -> i32 {
        portable_dot_u8(row, weights)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot4_u8(rows: [&[u8]; 4], weights: &[i8]) -> [i32; 4] {
        rows.map(|row| portable_dot_u8(row, weights))
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_u4(row: &[u8], weights: &[i8]) -> i32 {
        portable_dot_u4(row, weights)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot4_u4(rows: [&[u8]; 4], weights: &[i8]) -> [i32; 4] {
        rows.map(|row| portable_dot_u4(row, weights))
    }
}

#[cfg(target_arch = "x86_64")]
mod vnni {
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn tile<const M: usize>(
        rows: [&[u8]; 4], weights: [&[i8]; M], n: usize,
    ) -> [[i32; 4]; M] {
        let mut acc = [[_mm512_setzero_si512(); 4]; M];
        for offset in (0..n).step_by(super::LINE) {
            let codes = rows.map(|row| _mm512_loadu_si512(row.as_ptr().add(offset).cast()));
            for i in 0..M {
                let w = _mm512_loadu_si512(weights[i].as_ptr().add(offset).cast());
                for j in 0..4 {
                    acc[i][j] = _mm512_dpbusd_epi32(acc[i][j], codes[j], w);
                }
            }
        }
        acc.map(|row| row.map(|sum| _mm512_reduce_add_epi32(sum)))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn tile_u4<const M: usize>(
        rows: [&[u8]; 4], weights: [&[i8]; M], n: usize,
    ) -> [[i32; 4]; M] {
        let mut acc = [[_mm512_setzero_si512(); 4]; M];
        let mask = _mm512_set1_epi8(15);
        for offset in (0..n).step_by(super::LINE) {
            let packed = rows.map(|r| _mm512_loadu_si512(r.as_ptr().add(offset).cast()));
            let even = packed.map(|v| _mm512_and_si512(v, mask));
            let odd = packed.map(|v| _mm512_and_si512(_mm512_srli_epi16::<4>(v), mask));
            for i in 0..M {
                let lo = _mm512_loadu_si512(weights[i].as_ptr().add(offset).cast());
                let hi = _mm512_loadu_si512(weights[i].as_ptr().add(n + offset).cast());
                for j in 0..4 {
                    acc[i][j] = _mm512_dpbusd_epi32(acc[i][j], even[j], lo);
                    acc[i][j] = _mm512_dpbusd_epi32(acc[i][j], odd[j], hi);
                }
            }
        }
        acc.map(|row| row.map(|sum| _mm512_reduce_add_epi32(sum)))
    }

    /// Dot products of the first `count` (1 or 4) of `rows`; the rest are zero.
    /// Rows must be whole lines long.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot4_u8(rows: [&[u8]; 4], weights: &[i8], count: usize) -> [i32; 4] {
        let n = weights.len();
        debug_assert_eq!(n % super::LINE, 0);
        let w = weights.as_ptr();
        let mut acc = [_mm512_setzero_si512(); 4];
        let mut offset = 0;
        while offset < n {
            let wv = _mm512_loadu_si512(w.add(offset).cast());
            for r in 0..count {
                let c = _mm512_loadu_si512(rows[r].as_ptr().add(offset).cast());
                acc[r] = _mm512_dpbusd_epi32(acc[r], c, wv);
            }
            offset += super::LINE;
        }
        let mut out = [0i32; 4];
        for r in 0..count {
            out[r] = _mm512_reduce_add_epi32(acc[r]);
        }
        out
    }

    /// One row against the first `count` (at most 4) of `weights`; the rest are
    /// zero. The row must be whole lines long.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot_u8_weights4(row: &[u8], weights: [&[i8]; 4], count: usize) -> [i32; 4] {
        let n = row.len();
        debug_assert_eq!(n % super::LINE, 0);
        let mut acc = [_mm512_setzero_si512(); 4];
        let mut offset = 0;
        while offset < n {
            let c = _mm512_loadu_si512(row.as_ptr().add(offset).cast());
            for w in 0..count {
                let wv = _mm512_loadu_si512(weights[w].as_ptr().add(offset).cast());
                acc[w] = _mm512_dpbusd_epi32(acc[w], c, wv);
            }
            offset += super::LINE;
        }
        let mut out = [0i32; 4];
        for w in 0..count {
            out[w] = _mm512_reduce_add_epi32(acc[w]);
        }
        out
    }

    /// As [`dot4_u8`] for 4-bit codes (weights: low nibbles', then high nibbles').
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn dot4_u4(rows: [&[u8]; 4], weights: &[i8], count: usize) -> [i32; 4] {
        let n = weights.len() / 2;
        debug_assert_eq!(n % super::LINE, 0);
        let w_low = weights.as_ptr();
        let w_high = w_low.add(n);
        let mask = _mm512_set1_epi8(0x0F);
        let mut acc = [_mm512_setzero_si512(); 4];
        let mut offset = 0;
        while offset < n {
            let wl = _mm512_loadu_si512(w_low.add(offset).cast());
            let wh = _mm512_loadu_si512(w_high.add(offset).cast());
            for r in 0..count {
                let c = _mm512_loadu_si512(rows[r].as_ptr().add(offset).cast());
                let low = _mm512_and_si512(c, mask);
                let high = _mm512_and_si512(_mm512_srli_epi16::<4>(c), mask);
                acc[r] = _mm512_dpbusd_epi32(acc[r], low, wl);
                acc[r] = _mm512_dpbusd_epi32(acc[r], high, wh);
            }
            offset += super::LINE;
        }
        let mut out = [0i32; 4];
        for r in 0..count {
            out[r] = _mm512_reduce_add_epi32(acc[r]);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::FastRng;

    #[test]
    fn strip_height_matches_the_register_file() {
        for (kernel, height) in [(Kernel::Portable, 0), (Kernel::Avx2, 2), (Kernel::Vnni, 4)] {
            assert_eq!(kernel.tile_rows(), height);
        }
        #[cfg(target_arch = "aarch64")]
        assert_eq!(Kernel::NeonDot.tile_rows(), 4);
    }

    // Exercise the 256-bit paths even when the host normally selects AVX-512.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn narrow_tiles_match_full_range_products() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        for n in [64, 128, 192, 384, 2112] {
            let codes = random_bytes(4 * n, 41);
            let weights = random_bytes(4 * n, 42);
            let full = vec![255; n];
            let negative = vec![-128; 2 * n];
            let mut rows = std::array::from_fn(|j| &codes.as_slice()[j * n..(j + 1) * n]);
            rows[0] = &full;
            let w4 = [negative.as_slice(), &weights.as_i8_slice()[..2 * n]];
            let w8 = w4.map(|w| &w[..n]);
            let sq4 = w4.map(|w| rows.map(|r| portable_dot_u4(r, w)));
            let sq8 = w8.map(|w| rows.map(|r| portable_dot_u8(r, w)));
            // SAFETY: CPU support checked above, full blocks in all inputs.
            unsafe {
                assert_eq!(tiles256::avx2_tile(rows, w8, n), sq8);
                assert_eq!(tiles256::avx2_tile_u4(rows, w4, n), sq4);
                assert_eq!(tiles256::avx2_tile(rows, [w8[1]], n), [sq8[1]]);
                if is_x86_feature_detected!("avxvnni") {
                    assert_eq!(tiles256::avxvnni_tile(rows, w8, n), sq8);
                    assert_eq!(tiles256::avxvnni_tile_u4(rows, w4, n), sq4);
                    assert_eq!(tiles256::avxvnni_tile(rows, [w8[1]], n), [sq8[1]]);
                }
            }
        }
    }

    #[test]
    fn sq4_tiles_preserve_both_nibble_planes() {
        for n in [64, 128, 384, 1024, 2112] {
            let bytes = random_bytes(n * 12, 78);
            let mut rows: [&[u8]; 4] = std::array::from_fn(|i| &bytes.as_slice()[n*i..n*(i+1)]);
            let mut weights: [&[i8]; 4] = std::array::from_fn(|i| {
                &bytes.as_i8_slice()[n*(4+2*i)..n*(6+2*i)]
            });
            let low = vec![15; n];
            let high = vec![240; n];
            let extremes = [vec![-128; n], vec![127; n]].concat();
            rows[0] = &low;
            rows[2] = &high;
            weights[3] = &extremes;
            let expected = weights.map(|w| rows.map(|row| portable_dot_u4(row, w)));
            let cpu = DetectedKernel::detect();
            for kernel in [DetectedKernel { kernel: Kernel::Portable, ..cpu }, cpu] {
                assert_eq!(build_tile_u4(kernel, rows, weights), expected);
                assert_eq!(build_tile_u4(kernel, rows, [weights[2], weights[3]]), [expected[2], expected[3]]);
            }
        }
    }

    #[test]
    fn sq8_tiles_preserve_unsigned_products() {
        for n in [64, 192, 768, 2112] {
            let bytes = random_bytes(n * 8, 45);
            let mut rows: [&[u8]; 4] = std::array::from_fn(|i| &bytes.as_slice()[n*i..n*(i+1)]);
            let mut w: [&[i8]; 4] = std::array::from_fn(|i| &bytes.as_i8_slice()[n*(i+4)..n*(i+5)]);
            let max = vec![255; n];
            let min = vec![-128; n];
            rows[0] = &max;
            w[1] = &min;
            let bias = w.map(|w| w.iter().map(|&v| v as i32).sum::<i32>() * 128);
            let expected = w.map(|w| rows.map(|r| portable_dot_u8(r, w)));
            let cpu = DetectedKernel::detect();
            for kernel in [DetectedKernel { kernel: Kernel::Portable, ..cpu }, cpu] {
                assert_eq!(build_tile(kernel, rows, w, bias), expected);
                assert_eq!(build_tile(kernel, rows, [w[1], w[3]], [bias[1], bias[3]]), [expected[1], expected[3]]);
                assert_eq!(build_tile(kernel, rows, [w[1]], [bias[1]]), [expected[1]]);
            }
        }
    }

    fn random_bytes(n: usize, seed: u64) -> AlignedBytes {
        let mut rng = FastRng::new(seed);
        let mut out = AlignedBytes::zeroed(n);
        for b in out.as_mut_slice().iter_mut() {
            *b = (rng.next_float() * 256.0) as u8;
        }
        out
    }

    #[cfg(feature = "serde")]
    #[test]
    fn aligned_bytes_serde_round_trip_keeps_alignment_and_rejects_partial_lines() {
        let bytes = random_bytes(3 * LINE, 7);
        let restored: AlignedBytes = rmp_serde::from_slice(&rmp_serde::to_vec_named(&bytes).unwrap()).unwrap();
        assert_eq!(restored.as_slice(), bytes.as_slice());
        assert_eq!(restored.as_slice().as_ptr() as usize % LINE, 0);

        let partial = rmp_serde::to_vec_named(&serde_bytes_of(&[1u8; LINE + 1])).unwrap();
        assert!(rmp_serde::from_slice::<AlignedBytes>(&partial).is_err());
    }

    /// Serializes like `AlignedBytes` (one byte string), for any length.
    #[cfg(feature = "serde")]
    fn serde_bytes_of(bytes: &[u8]) -> impl serde::Serialize + '_ {
        struct Bytes<'a>(&'a [u8]);
        impl serde::Serialize for Bytes<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_bytes(self.0)
            }
        }
        Bytes(bytes)
    }

    #[test]
    fn aligned_bytes_are_line_aligned_and_zeroed() {
        let bytes = AlignedBytes::zeroed(70);
        assert_eq!(bytes.len(), 128);
        assert_eq!(bytes.as_slice().as_ptr() as usize % LINE, 0);
        assert!(bytes.as_slice().iter().all(|&b| b == 0));
    }

    #[test]
    fn kernels_match_the_portable_loops() {
        let mut kernels = vec![Kernel::Portable];
        let detected = Kernel::detect();
        if detected == Kernel::Vnni {
            kernels.push(Kernel::Avx2);
        }
        if detected != Kernel::Portable {
            kernels.push(detected);
        }
        for n in [64, 128, 384, 1024] {
            let rows: Vec<AlignedBytes> = (0..4).map(|i| random_bytes(n, 10 + i)).collect();
            let weights = random_bytes(2 * n, 99);
            let w = weights.as_i8_slice();
            let views = [rows[0].as_slice(), rows[1].as_slice(), rows[2].as_slice(), rows[3].as_slice()];
            let expect8 = views.map(|r| portable_dot_u8(r, &w[..n]));
            let expect4 = views.map(|r| portable_dot_u4(r, w));
            for &kernel in &kernels {
                assert_eq!(dot4_u8(kernel, views, &w[..n]), expect8, "{kernel:?} n={n}");
                assert_eq!(dot4_u4(kernel, views, w), expect4, "{kernel:?} n={n}");
                assert_eq!(dot_u8(kernel, views[2], &w[..n]), expect8[2]);
                let planes = [&w[..n], &w[n..], &w[..n], &w[n..]];
                let expect = planes.map(|plane| portable_dot_u8(views[1], plane));
                assert_eq!(dot_u8_weights4(kernel, views[1], planes, 4), expect, "{kernel:?} n={n}");
                assert_eq!(dot_u8_weights4(kernel, views[1], planes, 3), [expect[0], expect[1], expect[2], 0]);
                assert_eq!(dot_u4(kernel, views[3], w), expect4[3]);
            }
            // Spot check the portable loops themselves.
            let direct: i32 = (0..n).map(|t| i32::from(views[0][t]) * i32::from(w[t])).sum();
            assert_eq!(expect8[0], direct);
        }
    }
}
