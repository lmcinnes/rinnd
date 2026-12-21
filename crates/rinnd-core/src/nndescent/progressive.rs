//! Progressive-precision NN-descent for dense data.
//!
//! On data with many features most of a build's time goes into distance
//! evaluations in the RP-tree leaf join and the first NN-descent iterations.
//! Those phases only need to find roughly the right neighbours, so they can run
//! on 8-bit or packed 4-bit codes scored with integer dot
//! products (AVX-512 VNNI where available): each point acts as a query, with
//! int8 weights and a 16-byte record ([`AffineCodes::row_queries`]), against
//! the other points' code rows, four at a time. Code and weight rows are padded
//! to whole 64-byte cache lines and start on one.
//!
//! Wider heaps keep extra candidates for exact rescoring, since pairs
//! compared on the codes may never be visited again.
//! At the precision switch, every heap entry is re-scored
//! exactly ([`rescore`]), the heaps are cut to `n_neighbors`, and float
//! NN-descent runs to convergence from there. The resulting graph has exact
//! distances.

use super::{CandidateSets, PairSource};
use crate::distance::affine::{AffineCodes, AffineKind, RowQuery, DEFAULT_SQ4_CLIP_QUANTILE};
use crate::distance::int_dot::{build_tile, build_tile_u4, dot4_u4, dot4_u8, dot_u4, dot_u8, AlignedBytes, LINE};
use crate::distance::Distance;
use crate::heap::NeighborHeap;
use rayon::prelude::*;

/// Precision for the leaf join and early NN-descent iterations.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ProgressiveBuild {
    /// Use SQ8 for supported Euclidean and normalized cosine distances, up
    /// to [`MAX_CODE_BYTES`] features. MIPS retains the [`MIN_DIMENSION`]
    /// threshold after augmentation.
    #[default]
    Auto,
    /// SQ8 whenever the distance has a code form, up to [`MAX_CODE_BYTES`]
    /// features.
    Always,
    /// Packed 4-bit codes for supported distances, followed by exact rescoring.
    Sq4,
    /// Never: every distance is exact.
    Never,
}

/// Boundary for short-vector sampling and precision handoff. Also the
/// minimum internal dimension for automatic progressive MIPS builds.
pub const MIN_DIMENSION: usize = 512;

/// Above this many features the codes' i32 dot products (255 x 128 per
/// feature at most) could overflow, so no build runs progressively:
/// pynndescent's `MAX_CODE_BYTES`.
pub const MAX_CODE_BYTES: usize = i32::MAX as usize / (255 * 128);

/// Width of the SQ8 phase's heaps, relative to `n_neighbors`.
pub const APPROX_WIDTH: f32 = 1.25;

/// Code (and weight) rows of up to this many cache lines are requested whole
/// ahead of a join (at 768 features, 4% to 5% faster than none); of longer
/// rows, only the first [`LONG_ROW_PREFETCH_LINES`], as the hardware prefetcher
/// streams the rest (at 4096 features, 16 lines measured 4% to 6% slower).
const PREFETCH_LINES: usize = 16;
const LONG_ROW_PREFETCH_LINES: usize = 4;

/// Lines of a `stride`-byte row to request ahead of a join.
fn prefetch_lines(stride: usize) -> usize {
    let lines = stride / LINE;
    if lines <= PREFETCH_LINES {
        lines
    } else {
        LONG_ROW_PREFETCH_LINES
    }
}

/// The code form of `distance` for this build, if it runs progressively.
pub(crate) fn code_kind<D: Distance<f32>>(
    mode: ProgressiveBuild,
    distance: &D,
    n_points: usize,
    dim: usize,
    n_neighbors: usize,
) -> Option<AffineKind> {
    let kind = distance.build_code_kind()?;
    if n_points <= n_neighbors + 1 || dim > MAX_CODE_BYTES {
        return None;
    }
    match mode {
        ProgressiveBuild::Never => None,
        ProgressiveBuild::Always | ProgressiveBuild::Sq4 => Some(kind),
        ProgressiveBuild::Auto => (dim >= MIN_DIMENSION
            || matches!(kind, AffineKind::SquaredEuclidean | AffineKind::Dot)).then_some(kind),
    }
}

/// Heap width of the approximate phase.
pub(crate) fn approximate_width(n_neighbors: usize, n_points: usize, sq4: bool) -> usize {
    // SQ4 needs a few more slots near the cutoff. Keep the join candidate
    // cap tied to the requested k so widening does not square the pair budget.
    let wide = if sq4 {
        n_neighbors + n_neighbors.div_ceil(3)
    } else {
        (APPROX_WIDTH * n_neighbors as f32).round() as usize
    };
    wide.max(n_neighbors).min(n_points.saturating_sub(1).max(n_neighbors))
}

/// Point p's signed weights against point q's unsigned codes. SQ4 and SQ8
/// use the same score form, offset_p + scale_p * dot(w_p, c_q) + norm_q.
/// The candidate term is zero for SQ8 dot distances.
pub(crate) struct CodePairs {
    codes: AffineCodes,
    weights: AlignedBytes,
    records: Vec<RowQuery>,
    weight_stride: usize,
    add_norm: bool,
    pub(super) tile_rows: usize,
    prefetch_lines: usize,
    weight_lines: usize,
}

impl CodePairs {
    /// Encode `data` (`dim` values per row).
    pub(crate) fn encode(data: &[f32], dim: usize, kind: AffineKind, sq4: bool) -> Self {
        let codes = if sq4 {
            AffineCodes::encode_bits(data, dim, kind, 4, Some(DEFAULT_SQ4_CLIP_QUANTILE))
        } else {
            AffineCodes::encode_for_build(data, dim, kind)
        };
        let (weights, records) = codes.row_queries(data);
        Self::from_rows(codes, weights, records)
    }

    #[cfg(feature = "bench-internals")]
    pub(super) fn into_sq8(self, data: &[f32], dim: usize) -> Self {
        let Self { codes, mut weights, records, .. } = self;
        let kind = codes.kind();
        drop(codes);
        // Refit from the original vectors. SQ4's two weight planes are
        // at least as wide as one SQ8 row, even with partial cache lines.
        let codes = AffineCodes::encode_for_build(data, dim, kind);
        weights.reset_zeroed(records.len() * codes.weight_stride());
        let (weights, records) = codes.fill_sq8_queries(data, weights, records);
        Self::from_rows(codes, weights, records)
    }

    fn from_rows(codes: AffineCodes, weights: AlignedBytes, records: Vec<RowQuery>) -> Self {
        let sq4 = codes.bits == 4;
        let kind = codes.kind();
        let stride = codes.stride();
        let available = codes.kernel().tile_rows();
        let tile_rows = if cfg!(target_arch = "x86_64") && !cfg!(feature = "x86-tiles") {
            0
        } else {
            available
        };
        #[cfg(feature = "bench-internals")]
        let tile_rows = {
            let name = if sq4 { "RINND_SQ4_TILE" } else { "RINND_SQ8_TILE" };
            std::env::var(name).map_or(tile_rows, |s| match s.as_str() {
                "auto" => available,
                "0" => 0,
                "1" if available >= 1 => 1,
                "2" if available >= 2 => 2,
                "4" if available >= 4 => 4,
                _ => panic!("unsupported {name}={s} for {}", codes.detected_kernel().tile_name()),
            })
        };
        Self {
            tile_rows,
            weight_stride: codes.weight_stride(),
            weight_lines: prefetch_lines(codes.weight_stride()),
            add_norm: sq4 || kind == AffineKind::SquaredEuclidean,
            prefetch_lines: prefetch_lines(stride),
            codes,
            weights,
            records,
        }
    }

    /// The codes.
    pub(crate) fn codes(&self) -> &AffineCodes {
        &self.codes
    }

    /// Bytes of codes, weights and records.
    pub(crate) fn storage_bytes(&self) -> usize {
        self.codes.storage_bytes() + self.weights.len() + self.records.len() * std::mem::size_of::<RowQuery>()
    }

    #[inline(always)]
    fn weights(&self, point: i32) -> &[i8] {
        let start = point as usize * self.weight_stride;
        &self.weights.as_i8_slice()[start..start + self.weight_stride]
    }

    #[inline(always)]
    fn finish(&self, record: &RowQuery, dot: i32, neighbor: i32) -> f32 {
        let distance = record.offset + record.scale * dot as f32;
        if self.add_norm {
            distance + self.records[neighbor as usize].norm
        } else {
            distance
        }
    }

    /// Evaluate a strip of the upper triangle, including padded tail
    /// columns. Callers replay only the original pairs, in row order.
    #[inline(always)]
    fn dot_strip<const M: usize, const N: usize>(
        &self, ids: &[i32], base: usize, count: usize, dots: &mut [[i32; N]; M],
    ) -> [RowQuery; M] {
        let weights = std::array::from_fn(|i| self.weights(ids[base + i]));
        let records: [RowQuery; M] = std::array::from_fn(|i| self.records[ids[base + i] as usize]);
        for col in (base + 1..count).step_by(4) {
            let rows = std::array::from_fn(|j| self.codes.row(ids[col + j]));
            let tile = if self.codes.bits == 4 {
                build_tile_u4(self.codes.detected_kernel(), rows, weights)
            } else {
                build_tile(self.codes.detected_kernel(), rows, weights, records.map(|r| r.signed_bias))
            };
            for i in 0..M {
                dots[i][col..col + 4].copy_from_slice(&tile[i]);
            }
        }
        records
    }

    /// Both leaf writers must visit identical ordered pairs. The code
    /// distance is asymmetric, so swapping endpoints can change the heap.
    pub(super) fn leaf_pairs(
        &self, leaf: &[i32], tile: bool, mut emit: impl FnMut(i32, i32, f32),
    ) {
        let start = match (tile, self.tile_rows) {
            (true, 4) => self.leaf_strips::<4>(leaf, &mut emit),
            (true, 2) => self.leaf_strips::<2>(leaf, &mut emit),
            _ => 0,
        };
        for i in start..leaf.len() {
            self.distances(leaf[i], &leaf[i + 1..], false, |_, q, d| emit(leaf[i], q, d));
        }
    }

    fn leaf_strips<const M: usize>(
        &self, leaf: &[i32], emit: &mut impl FnMut(i32, i32, f32),
    ) -> usize {
        // Leaf size defaults to min(5*k, 256), with a floor of 60.
        // Bound stack use even for very large user-specified leaves.
        const WIDTH: usize = 256;
        if !(8..=WIDTH).contains(&leaf.len()) {
            return 0;
        }
        let mut ids = [0; WIDTH + 3];
        ids[..leaf.len()].copy_from_slice(leaf);
        ids[leaf.len()..leaf.len() + 3].fill(leaf[leaf.len() - 1]);
        let mut dots = [[0; WIDTH + 3]; M];
        let end = leaf.len() / M * M;
        for base in (0..end).step_by(M) {
            let records = self.dot_strip(&ids, base, leaf.len(), &mut dots);
            for i in 0..M {
                let j = base + i;
                for col in j + 1..leaf.len() {
                    emit(ids[j], ids[col], self.finish(&records[i], dots[i][col], ids[col]));
                }
            }
        }
        end
    }

    /// Score a strip of M new points against four candidates at a time.
    /// Compact holes but keep original slots for packed updates. Replay the
    /// strip one row at a time so equal distances and heap flags are stable.
    fn score_strips<const M: usize>(
        &self, new: &[i32], old: &[i32], root: impl Fn(i32) -> f32,
        mut emit: impl FnMut(usize, usize, i32, bool, f32, f32, f32),
    ) -> usize {
        const WIDTH: usize = 60;
        if new.len() > WIDTH || old.len() > WIDTH || new.len() < 8 {
            return 0;
        }
        let mut slots = [0u8; 2 * WIDTH];
        let mut ids = [0i32; 2 * WIDTH + 3];
        let mut count = 0;
        for (slot, &id) in new.iter().enumerate() {
            if id >= 0 {
                ids[count] = id;
                slots[count] = slot as u8;
                count += 1;
            }
        }
        let n_new = count;
        if n_new < 8 {
            return 0;
        }
        for (slot, &id) in old.iter().enumerate() {
            if id >= 0 {
                ids[count] = id;
                slots[count] = slot as u8;
                count += 1;
            }
        }
        // Only a strip of dots lives in scratch. Duplicate the last valid
        // column for SIMD tail loads, never emit a padded score.
        let last = ids[count - 1];
        ids[count..count + 3].fill(last);
        let end = n_new / M * M;
        // Roots stay fixed until all producers finish this block. Stage
        // the random loads once, alongside the optional target norm.
        let mut roots = [0.0; 2 * WIDTH];
        let mut norms = [0.0; 2 * WIDTH];
        for col in 0..count {
            roots[col] = root(ids[col]);
            if self.add_norm {
                norms[col] = self.records[ids[col] as usize].norm;
            }
        }
        let mut dots = [[0i32; 2 * WIDTH + 3]; M];
        for base in (0..end).step_by(M) {
            let records = self.dot_strip(&ids, base, count, &mut dots);
            for i in 0..M {
                let j = base + i;
                for col in j + 1..count {
                    let old = col >= n_new;
                    let q = ids[col];
                    if !old || q != ids[j] {
                        let d = records[i].offset + records[i].scale * dots[i][col] as f32;
                        let value = if self.add_norm { d + norms[col] } else { d };
                        emit(slots[j] as usize, slots[col] as usize, q, old, value, roots[j], roots[col]);
                    }
                }
            }
        }
        slots[end - 1] as usize + 1
    }

    /// Request the lines a join reads of `point`: its code row and record, and
    /// its weights when it acts as the query.
    #[inline(always)]
    fn prefetch_point(&self, point: i32, with_weights: bool) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            if point < 0 {
                return;
            }
            let index = point as usize;
            let codes = self.codes.row(point).as_ptr() as *const i8;
            let weights = self.weights.as_slice().as_ptr().add(index * self.weight_stride) as *const i8;
            for line in 0..self.prefetch_lines {
                _mm_prefetch(codes.add(line * LINE), _MM_HINT_T0);
            }
            if with_weights {
                for line in 0..self.weight_lines {
                    _mm_prefetch(weights.add(line * LINE), _MM_HINT_T0);
                }
            }
            _mm_prefetch(self.records.as_ptr().add(index) as *const i8, _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = (point, with_weights);
    }
}

impl PairSource for CodePairs {
    #[inline(always)]
    fn leaf_pairs(&self, leaf: &[i32], tile: bool, emit: impl FnMut(i32, i32, f32)) {
        CodePairs::leaf_pairs(self, leaf, tile, emit)
    }

    #[inline(always)]
    fn direct_leaves(&self, graph: &mut NeighborHeap, leaves: &[&[i32]], tile: bool) -> bool {
        super::leaves::direct(graph, leaves, self, tile)
    }

    #[inline]
    fn tiled_prefix(
        &self, new: &[i32], old: &[i32], root: impl Fn(i32) -> f32,
        apply: impl FnMut(usize, usize, i32, bool, f32, f32, f32),
    ) -> usize {
        match self.tile_rows {
            4 => self.score_strips::<4>(new, old, root, apply),
            2 => self.score_strips::<2>(new, old, root, apply),
            _ => 0,
        }
    }

    #[inline(always)]
    fn distances(&self, point: i32, candidates: &[i32], skip_self: bool, mut apply: impl FnMut(usize, i32, f32)) {
        let weights = self.weights(point);
        let record = self.records[point as usize];
        let dot_one = |neighbor| {
            let row = self.codes.row(neighbor);
            if self.codes.bits == 4 {
                dot_u4(self.codes.kernel(), row, weights)
            } else {
                dot_u8(self.codes.kernel(), row, weights)
            }
        };
        let valid = |neighbor: i32| neighbor >= 0 && (!skip_self || neighbor != point);
        let mut offset = 0;
        while offset + 4 <= candidates.len() {
            let group = [candidates[offset], candidates[offset + 1], candidates[offset + 2], candidates[offset + 3]];
            if group.iter().all(|&neighbor| valid(neighbor)) {
                let rows = group.map(|neighbor| self.codes.row(neighbor));
                let dots = if self.codes.bits == 4 && self.tile_rows == 1 {
                    build_tile_u4(self.codes.detected_kernel(), rows, [weights])[0]
                } else if self.codes.bits == 4 {
                    dot4_u4(self.codes.kernel(), rows, weights)
                } else if self.tile_rows != 0 {
                    build_tile(self.codes.detected_kernel(), rows, [weights], [record.signed_bias])[0]
                } else {
                    dot4_u8(self.codes.kernel(), rows, weights)
                };
                for slot in 0..4 {
                    apply(offset + slot, group[slot], self.finish(&record, dots[slot], group[slot]));
                }
                offset += 4;
            } else {
                let neighbor = group[0];
                if valid(neighbor) {
                    let dot = dot_one(neighbor);
                    apply(offset, neighbor, self.finish(&record, dot, neighbor));
                }
                offset += 1;
            }
        }
        for (slot, &neighbor) in candidates.iter().enumerate().skip(offset) {
            if valid(neighbor) {
                let dot = dot_one(neighbor);
                apply(slot, neighbor, self.finish(&record, dot, neighbor));
            }
        }
    }

    #[inline(always)]
    fn prefetch_hub(&self, candidates: &CandidateSets, hub: usize, _graph: &NeighborHeap) {
        // New candidates are joined against everything (as queries); old ones
        // only as the other side.
        for &point in candidates.get_new(hub) {
            self.prefetch_point(point, true);
        }
        for &point in candidates.get_old(hub) {
            self.prefetch_point(point, false);
        }
    }

    #[inline(always)]
    fn prefetch_points(&self, points: &[i32]) {
        for &point in points {
            self.prefetch_point(point, true);
        }
    }
}

/// Points in order of first appearance in `leaves` (then any others): a
/// permutation that visits neighbouring points close together.
pub(crate) fn leaf_order(leaves: &[Vec<i32>], n_points: usize) -> Vec<u32> {
    let mut seen = vec![false; n_points];
    let mut order = Vec::with_capacity(n_points);
    for &point in leaves.iter().flatten() {
        if point >= 0 && !std::mem::replace(&mut seen[point as usize], true) {
            order.push(point as u32);
            if order.len() == n_points {
                return order;
            }
        }
    }
    order.extend((0..n_points as u32).filter(|&point| !seen[point as usize]));
    order
}

/// Raw pointers to a heap's arrays, for writing disjoint rows from threads.
struct RowWriter {
    indices: *mut i32,
    distances: *mut f32,
    flags: *mut u8,
}
// SAFETY: rows are written by one thread each (the order is a permutation).
unsafe impl Send for RowWriter {}
unsafe impl Sync for RowWriter {}

/// Order of equally distant neighbours in `point`'s row. It must vary from
/// row to row: the order survives to the final graph, and a search graph
/// built from rows that all list the same copy of an exact duplicate first
/// sends every edge to that copy and can cut the pair off.
#[inline]
fn tie_key(point: usize, neighbor: i32) -> u64 {
    let mut value = ((point as u64) << 32 | neighbor as u32 as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn rank_row<S: PairSource>(
    source: &S, point: usize, indices: &[i32], flags: &[u8], k: usize,
    scored: &mut Vec<(f32, i32, u8)>,
) {
    scored.clear();
    source.distances(point as i32, indices, true, |slot, neighbor, distance| {
        scored.push((distance, neighbor, flags[slot]));
    });
    let order = |a: &(f32, i32, u8), b: &(f32, i32, u8)| {
        a.0.total_cmp(&b.0)
            .then_with(|| tie_key(point, a.1).cmp(&tie_key(point, b.1)))
            .then(a.1.cmp(&b.1))
    };
    if scored.len() > k {
        scored.select_nth_unstable_by(k - 1, order);
        scored.truncate(k);
    }
    // Descending order is a valid max-heap; missing entries
    // (infinite distance) come first.
    scored.sort_unstable_by(|a, b| order(b, a));
}

/// Reuse the SQ4 heap. Rescore independent rows in parallel before
/// compacting them in ascending order, so unread rows cannot be clobbered.
#[cfg(feature = "bench-internals")]
pub(super) fn rescore_in_place<S: PairSource>(
    heap: &mut NeighborHeap, source: &S, k: usize, refresh: usize,
) {
    let width = heap.k;
    assert!(k > 0 && k <= width);
    heap.indices.par_chunks_mut(width)
        .zip(heap.distances.par_chunks_mut(width))
        .zip(heap.flags.par_chunks_mut(width))
        .enumerate()
        .for_each_init(|| Vec::with_capacity(width), |scored, (point, ((ids, distances), flags))| {
            rank_row(source, point, ids, flags, k, scored);
            let gap = k - scored.len();
            ids[..gap].fill(-1);
            distances[..gap].fill(f32::INFINITY);
            flags[..gap].fill(0);
            for (i, &(distance, id, flag)) in scored.iter().enumerate() {
                let slot = gap + i;
                ids[slot] = id;
                distances[slot] = distance;
                flags[slot] = flag | u8::from(slot >= k.saturating_sub(refresh));
            }
        });
    if k < width {
        for row in 1..heap.n_points {
            let start = row * width;
            heap.indices.copy_within(start..start + k, row * k);
            heap.distances.copy_within(start..start + k, row * k);
            heap.flags.copy_within(start..start + k, row * k);
        }
        heap.k = k;
        heap.indices.truncate(heap.n_points * k);
        heap.distances.truncate(heap.n_points * k);
        heap.flags.truncate(heap.n_points * k);
    }
}

/// Re-score every entry of the approximate graph with `exact` distances and
/// keep each row's `k` nearest (with their new/old flags). Rows are processed
/// in `order` (see [`leaf_order`]): re-scoring is memory bound, and neighbours'
/// rows are shared between points that are close in that order.
/// Mark up to `refresh` nearest edges new for the first exact join.
pub(crate) fn rescore<S: PairSource>(
    approximate: &NeighborHeap, exact: &S, k: usize, order: &[u32], refresh: usize,
) -> NeighborHeap {
    let mut graph = NeighborHeap::new(approximate.n_points, k);
    let writer = RowWriter {
        indices: graph.indices.as_mut_ptr(),
        distances: graph.distances.as_mut_ptr(),
        flags: graph.flags.as_mut_ptr(),
    };
    let writer = &writer;
    order.par_chunks(256).for_each_init(
        || Vec::with_capacity(approximate.k),
        |scored: &mut Vec<(f32, i32, u8)>, chunk| {
            for &point in chunk {
                let point = point as usize;
                let (indices, _, flags) = approximate.get_row(point);
                rank_row(exact, point, indices, flags, k, scored);
                let start = point * k + (k - scored.len());
                let keep_flags = scored.len().saturating_sub(refresh);
                for (position, &(distance, neighbor, flag)) in scored.iter().enumerate() {
                    // SAFETY: in bounds, and row `point` belongs to this thread (see RowWriter).
                    unsafe {
                        *writer.indices.add(start + position) = neighbor;
                        *writer.distances.add(start + position) = distance;
                        *writer.flags.add(start + position) = flag | u8::from(position >= keep_flags);
                    }
                }
            }
        },
    );
    graph
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::{DirectNormalizedCosine, SquaredEuclidean};
    use crate::nndescent::FloatPairs;
    use crate::rng::FastRng;

    #[test]
    fn progressive_builds_stop_where_code_dot_products_could_overflow() {
        let kind = |mode, dim| code_kind(mode, &SquaredEuclidean, 1000, dim, 10).is_some();
        assert_eq!(MAX_CODE_BYTES, 65_793);
        for mode in [ProgressiveBuild::Auto, ProgressiveBuild::Always] {
            assert!(kind(mode, MAX_CODE_BYTES));
            assert!(!kind(mode, MAX_CODE_BYTES + 1));
        }
    }

    fn clustered(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = FastRng::new(seed);
        let centres: Vec<f32> = (0..20 * dim).map(|_| rng.next_float() * 4.0 - 2.0).collect();
        let mut data = Vec::with_capacity(n * dim);
        for _ in 0..n {
            let centre = rng.next_index(20);
            data.extend((0..dim).map(|t| centres[centre * dim + t] + rng.next_float() - 0.5));
        }
        data
    }

    #[test]
    fn rescore_order_visits_each_row_once_even_with_incomplete_leaves() {
        let mut leaves = vec![vec![3, -1, 0], vec![0, 1, 3]];
        assert_eq!(leaf_order(&leaves, 5), [3, 0, 1, 2, 4]);
        leaves.extend([vec![4, 3, 2], vec![3, 2, 0]]);
        assert_eq!(leaf_order(&leaves, 5), [3, 0, 1, 4, 2]);
        assert!(leaf_order(&[], 0).is_empty());
    }

    #[test]
    fn tiled_codes_preserve_slots_and_replay_order() {
        for sq4 in [false, true] {
            check_strip_order(sq4);
        }
    }

    fn check_strip_order(sq4: bool) {
        let data = clustered(128, 259, 18);
        for kind in [AffineKind::Dot, AffineKind::SquaredEuclidean] {
            let mut pairs = CodePairs::encode(&data, 259, kind, sq4);
            for width in [1, 7, 8, 13, 30, 59, 60, 61] {
                let new: Vec<i32> = (0..width).collect();
                let holes: Vec<i32> = new.iter().map(|&id| if id % 5 == 2 { -1 } else { id }).collect();
                let old: Vec<i32> = new.iter().map(|&id| (id * 3) % 119).collect();
                for new in [&new, &holes] {
                    for old in [old.as_slice(), holes.as_slice(), &[]] {
                        let replay = |pairs: &CodePairs| {
                            let mut out = Vec::new();
                            let start = pairs.tiled_prefix(new, old, |id| id as f32, |j, s, q, o, d, a, b| {
                                assert_eq!((a, b), (new[j] as f32, q as f32));
                                out.push((j, s, q, o, d.to_bits()));
                            });
                            for j in start..new.len() {
                                if new[j] < 0 { continue; }
                                pairs.distances(new[j], &new[j+1..], false, |s,q,d| out.push((j,s+j+1,q,false,d.to_bits())));
                                pairs.distances(new[j], old, true, |s,q,d| out.push((j,s,q,true,d.to_bits())));
                            }
                            out
                        };
                        pairs.tile_rows = 0;
                        let expected = replay(&pairs);
                        for rows in [1, 2, 4] {
                            pairs.tile_rows = rows;
                            assert_eq!(replay(&pairs), expected);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sq4_four_way_joins_match_single_scores_with_skips_and_tails() {
        let (n, dim) = (80, 257);
        let data = clustered(n, dim, 99);
        let candidates = [1, 7, -1, 2, 3, 4, 5, 6, 8, 9];
        for kind in [AffineKind::SquaredEuclidean, AffineKind::Dot] {
            let pairs = CodePairs::encode(&data, dim, kind, true);
            let mut slots = Vec::new();
            pairs.distances(7, &candidates, true, |slot, q, score| {
                assert_eq!(q, candidates[slot]);
                pairs.distances(7, &[q], true, |_, _, single| {
                    assert_eq!(score.to_bits(), single.to_bits());
                });
                slots.push(slot);
            });
            assert_eq!(slots, [0, 3, 4, 5, 6, 7, 8, 9]);
        }
        assert_eq!(approximate_width(30, 100, true), 40);
        assert_eq!(approximate_width(30, 33, true), 32);
    }

    #[test]
    fn code_pairs_approximate_exact_distances() {
        let (n, dim) = (600, 96);
        let mut data = clustered(n, dim, 3);
        for (kind, normalize) in [(AffineKind::SquaredEuclidean, false), (AffineKind::Dot, true)] {
            if normalize {
                for row in data.chunks_exact_mut(dim) {
                    let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                    row.iter_mut().for_each(|x| *x /= norm);
                }
            }
            let pairs = CodePairs::encode(&data, dim, kind, false);
            let candidates: Vec<i32> = (0..n as i32).collect();
            let mut worst = 0.0f32;
            let mut scale = 0.0f32;
            for point in [0, 7, 311] {
                let mut approximate = vec![f32::NAN; n];
                pairs.distances(point, &candidates, true, |slot, _, d| approximate[slot] = d);
                assert!(approximate[point as usize].is_nan(), "self is skipped");
                let x = &data[point as usize * dim..(point as usize + 1) * dim];
                for q in (0..n).filter(|&q| q != point as usize) {
                    let y = &data[q * dim..(q + 1) * dim];
                    let exact = if normalize {
                        DirectNormalizedCosine.distance(x, y)
                    } else {
                        SquaredEuclidean.distance(x, y)
                    };
                    worst = worst.max((approximate[q] - exact).abs());
                    scale = scale.max(exact.abs());
                }
            }
            assert!(worst < 0.02 * scale, "{kind:?}: worst error {worst} of {scale}");
        }
    }

    #[cfg(feature = "bench-internals")]
    #[test]
    fn intermediate_stage_matches_fresh_codes_and_heap() {
        let n = 311;
        for dim in [129, 200] {
            let data = clustered(n, dim, 31);
            for kind in [AffineKind::Dot, AffineKind::SquaredEuclidean] {
                let sq4 = CodePairs::encode(&data, dim, kind, true);
                let reused = sq4.into_sq8(&data, dim);
                let fresh = CodePairs::encode(&data, dim, kind, false);
                assert_eq!(reused.weights.as_slice(), fresh.weights.as_slice());
                let mut heap = NeighborHeap::new(n, 16);
                for point in 0..n {
                    // Include partial and empty heaps with a mix of old and new edges.
                    for delta in 1..=point % 17 {
                        let id = ((point + delta) % n) as i32;
                        heap.checked_flagged_push(point, id, delta as f32, delta % 2 == 0);
                    }
                }
                let order: Vec<_> = (0..n as u32).rev().collect();
                for (width, refresh) in [(16, 0), (14, 3), (12, 20)] {
                    let expected = rescore(&heap, &fresh, width, &order, refresh);
                    let mut actual = heap.clone();
                    rescore_in_place(&mut actual, &reused, width, refresh);
                    assert_eq!(expected.k, actual.k);
                    assert_eq!(expected.indices, actual.indices);
                    assert_eq!(expected.distances, actual.distances);
                    assert_eq!(expected.flags, actual.flags);
                }
            }
        }
    }

    #[test]
    fn rescore_keeps_the_nearest_with_exact_distances() {
        let (n, dim, width, k) = (200, 64, 12, 8);
        let data = clustered(n, dim, 5);
        let exact = FloatPairs { data: &data, dim, distance: &SquaredEuclidean };
        let mut approximate = NeighborHeap::new(n, width);
        let mut rng = FastRng::new(9);
        for point in 0..n {
            for _ in 0..width {
                let neighbor = rng.next_index(n) as i32;
                if neighbor != point as i32 && !approximate.contains(point, neighbor) {
                    // Approximate distances unrelated to the exact ones.
                    approximate.checked_flagged_push(point, neighbor, rng.next_float(), neighbor % 2 == 0);
                }
            }
        }
        let order: Vec<u32> = (0..n as u32).rev().collect();
        let graph = rescore(&approximate, &exact, k, &order, 0);
        let refreshed = rescore(&approximate, &exact, k, &order, 3);
        assert_eq!(graph.indices, refreshed.indices);
        assert_eq!(graph.distances, refreshed.distances);
        for point in 0..n {
            let (indices, distances, flags) = graph.get_row(point);
            let mut expected: Vec<(f32, i32)> = approximate
                .get_row(point)
                .0
                .iter()
                .filter(|&&q| q >= 0)
                .map(|&q| (SquaredEuclidean.distance(&data[point * dim..(point + 1) * dim], &data[q as usize * dim..(q as usize + 1) * dim]), q))
                .collect();
            expected.sort_by(|a, b| a.0.total_cmp(&b.0));
            expected.truncate(k);
            let mut got: Vec<(f32, i32)> = indices.iter().zip(distances).filter(|(&q, _)| q >= 0).map(|(&q, &d)| (d, q)).collect();
            got.sort_by(|a, b| a.0.total_cmp(&b.0));
            assert_eq!(got.len(), expected.len());
            for (g, e) in got.iter().zip(&expected) {
                assert_eq!(g.1, e.1);
                assert!((g.0 - e.0).abs() <= 1e-4 * (1.0 + e.0));
            }
            // A valid max-heap: the root is the largest.
            assert!(distances.iter().all(|&d| d <= distances[0]));
            for (slot, (&q, &flag)) in indices.iter().zip(flags).enumerate() {
                if q >= 0 {
                    assert_eq!(flag, u8::from(q % 2 == 0));
                }
                let expected_flag = flag | u8::from(q >= 0 && slot >= k - 3);
                assert_eq!(refreshed.flags[point * k + slot], expected_flag);
            }
        }
    }
}
