//! Frequency-weighted candidate priorities and early filtering of old slots.
//! Draws and retry flags follow the ordinary or single-pass sampler.

use super::candidates::contains_candidate;
use super::{CandidateSets, NeighborHeap};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Default)]
pub(super) struct Sampling {
    pub(super) counts: Vec<u8>,
    pub(super) packed: Packed,
}

impl Sampling {
    pub(super) fn begin(&mut self, graph: &NeighborHeap, round: usize) {
        sample_counts(&mut self.counts, &graph.indices, graph.k, round, 3);
        if (2..=3).contains(&round) {
            // The threshold is in quarter bits of excess overlap.
            self.packed.enable(graph.n_points, 12, false);
        } else {
            self.packed = Packed::default();
        }
    }

    #[inline(always)]
    pub(super) fn key(&self, candidate: usize, draw: f32) -> f32 {
        if self.counts.is_empty() {
            draw
        } else {
            draw * (2.0 + self.counts[candidate] as f32)
        }
    }
}

/// Sample one complete row per group with a deterministic, rotating offset.
/// Freeze the estimate for both passes. Holes do not count as incoming edges.
pub(super) fn sample_counts(counts: &mut Vec<u8>, ids: &[i32], width: usize, round: usize, bits: u32) {
    if width == 0 {
        return;
    }
    counts.clear();
    counts.resize(ids.len() / width, 0);
    for (_, row) in sample_rows(ids, width, round, bits) {
        for &q in row {
            if q >= 0 {
                let n = &mut counts[q as usize];
                *n = n.saturating_add(1);
            }
        }
    }
}

pub(super) fn sample_rows(
    ids: &[i32], width: usize, round: usize, bits: u32,
) -> impl Iterator<Item = (usize, &[i32])> {
    let salt = (round as u32).wrapping_mul(0x85eb_ca6b);
    ids.chunks(width << bits).enumerate().filter_map(move |(block, chunk)| {
        let h = (block as u32 ^ salt).wrapping_mul(0x9e37_79b1);
        let offset = (h >> (32 - bits)) as usize;
        let start = offset * width;
        Some(((block << bits) + offset, chunk.get(start..start + width)?))
    })
}

#[inline]
pub(super) fn mix(x: u32) -> u32 {
    (x ^ (x >> 16)).wrapping_mul(0x9e37_79b1)
}

/// Use the already sampled union of incoming and outgoing candidates as
/// a proxy for a second neighborhood. Store its occupancy in the top byte
/// so a lookup needs one load and one intersection popcount.
#[derive(Default)]
pub(super) struct Packed {
    rows: Vec<AtomicU64>,
    level: u32,
    include_graph: bool,
}

pub(super) const BINS: u32 = 56;
const LOW: u64 = (1 << BINS) - 1;

#[inline(always)]
fn proxy_bit(id: i32) -> u64 {
    1 << ((mix(id as u32) as u64 * BINS as u64) >> 32)
}

pub(super) fn proxy_mask(ids: &[i32]) -> u64 {
    ids.iter().fold(0, |mask, &id| mask | if id >= 0 { proxy_bit(id) } else { 0 })
}

impl Packed {
    pub(super) fn enable(&mut self, n: usize, level: u32, include_graph: bool) {
        self.level = level;
        self.include_graph = include_graph;
        // Every row is overwritten before the first read.
        self.rows.resize_with(n, || AtomicU64::new(0));
    }

    pub(super) fn finish_bucket(
        &self, graph: &NeighborHeap, start: usize, ids: &mut [i32], width: usize,
        new_rows: Option<&[i32]>,
    ) {
        if !self.rows.is_empty() && width != 0 {
            match new_rows {
                None => self.build(graph, start, ids, width),
                Some(new) => self.prune(start, ids, width, new),
            }
        }
    }

    /// Builders that fill both heaps together perform the same two steps
    /// after all candidates are known. Neither operation changes new flags.
    pub(super) fn finish_lists(&self, graph: &NeighborHeap, lists: &mut CandidateSets) {
        if !self.rows.is_empty() && lists.max_candidates != 0 {
            self.build(graph, 0, &lists.new_indices, lists.max_candidates);
            self.prune(0, &mut lists.old_indices, lists.max_candidates, &lists.new_indices);
        }
    }

    // The producer and remote phases are finished for this destination
    // bucket. Its candidate IDs are still hot. One writer per word.
    fn build(&self, graph: &NeighborHeap, start: usize, ids: &[i32], width: usize) {
        for (offset, new) in ids.chunks_exact(width).enumerate() {
            let h = start + offset;
            let mut bits = proxy_mask(new);
            if self.include_graph {
                bits |= proxy_mask(&graph.indices[h * graph.k..(h + 1) * graph.k]);
            }
            let packed = bits | ((bits.count_ones() as u64) << BINS);
            self.rows[h].store(packed, Ordering::Relaxed);
        }
    }

    // Every new bucket has finished before any old bucket starts. A
    // decision only affects old candidates and never changes a sketch.
    fn prune(&self, start: usize, ids: &mut [i32], width: usize, new_ids: &[i32]) {
        let threshold = self.level * (BINS / 4);
        for (offset, old) in ids.chunks_exact_mut(width).enumerate() {
            let h = start + offset;
            let new = &new_ids[h * width..(h + 1) * width];
            let context = if self.include_graph {
                proxy_mask(new)
            } else {
                self.rows[h].load(Ordering::Relaxed) & LOW
            };
            let count = context.count_ones();
            if count == 0 {
                continue;
            }
            let mut kept = 0;
            for i in 0..width {
                let q = old[i];
                if q < 0 {
                    continue;
                }
                let packed = self.rows[q as usize].load(Ordering::Relaxed);
                let correction = count * (packed >> BINS) as u32;
                let covered = (context & packed).count_ones() * BINS >= threshold + correction;
                let duplicate = context & proxy_bit(q) != 0 && contains_candidate::<true>(new, q);
                old[kept] = q;
                kept += (!(covered || duplicate)) as usize;
            }
            old[kept..].fill(-1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weighted_priorities_rotate_and_release_the_filter() {
        let mut g = NeighborHeap::new(32, 3);
        for row in g.indices.chunks_mut(3) {
            row.copy_from_slice(&[2, -1, 0]);
        }
        let mut s = Sampling::default();
        assert_eq!(s.key(2, 0.25), 0.25);
        for round in 1..=5 {
            s.begin(&g, round);
            assert_eq!(s.key(2, 0.25), 1.5);
            assert_eq!(s.key(1, 0.25), 0.5);
            assert_eq!(!s.packed.rows.is_empty(), (2..=3).contains(&round));
        }
    }

    #[test]
    fn one_word_proxy_matches_explicit_sampled_sets() {
        let n = 271;
        let k = 19;
        let mut graph = NeighborHeap::new(n, k);
        let mut c = CandidateSets {
            n_vertices: n, max_candidates: k,
            new_indices: vec![-1; n * k], old_indices: vec![-1; n * k],
        };
        for h in 0..n {
            for j in 0..k {
                let i = h * k + j;
                graph.indices[i] = ((h + 7 * j + 2) % n) as i32;
                if h % 17 != 0 && j % 11 != 0 {
                    c.new_indices[i] = ((h + 3 * j + 1) % n) as i32;
                    c.old_indices[i] = ((h + 5 * j + 3) % n) as i32;
                }
            }
        }
        for blend in [false, true] {
            let proxy = Packed {
                rows: (0..n).map(|_| AtomicU64::new(0)).collect(),
                level: 14,
                include_graph: blend,
            };
            let mut old = c.old_indices.clone();
            // Include a partial final bucket and exercise nonzero row offsets.
            for (b, ids) in c.new_indices.chunks(40 * k).enumerate() {
                proxy.build(&graph, b * 40, ids, k);
            }
            for (b, ids) in old.chunks_mut(40 * k).enumerate() {
                proxy.prune(b * 40, ids, k, &c.new_indices);
            }
            for (h, row) in old.chunks(k).enumerate() {
                let context = proxy_mask(c.get_new(h));
                let mut expected = vec![];
                for &q in c.get_old(h) {
                    if q < 0 || c.get_new(h).contains(&q) {
                        continue;
                    }
                    let q = q as usize;
                    let mut mask = proxy_mask(c.get_new(q));
                    if blend {
                        mask |= proxy_mask(&graph.indices[q * k..(q + 1) * k]);
                    }
                    let score = (context & mask).count_ones() as f64
                        - (context.count_ones() * mask.count_ones()) as f64 / BINS as f64;
                    if score < 3.5 {
                        expected.push(q as i32);
                    }
                }
                expected.resize(k, -1);
                assert_eq!(row, expected);
            }
        }
    }
}
