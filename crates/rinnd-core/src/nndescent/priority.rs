//! Deterministic, frequency-weighted candidate priorities (benchmarks only).
//! A smaller key wins. Keep the existing uniform or single-pass draw,
//! multiplying its key by a soft penalty for repeated appearances.
//! All writers finish before consumers start. No atomics, extra RNG draws
//! or changes to the retry flags for losing offers.

use super::{CandidateSets, NeighborHeap};

#[derive(Default, PartialEq, Clone, Copy)]
enum Policy {
    #[default]
    Uniform,
    Old,
    History,
    Degree,
}

#[derive(Default)]
pub(super) struct Sampler {
    policy: Policy,
    scale: f32,
    round: usize,
    counts: Vec<u8>,
}

#[derive(Default, Clone, Copy)]
pub(super) struct Weights<'a> {
    counts: &'a [u8],
    scale: f32,
}

impl Weights<'_> {
    #[inline(always)]
    pub(super) fn key(&self, id: usize, draw: f32) -> f32 {
        if self.counts.is_empty() {
            draw
        } else {
            draw * (self.scale + self.counts[id] as f32)
        }
    }
}

impl Sampler {
    pub(super) fn begin(&mut self, graph: &NeighborHeap, round: usize) {
        let Ok(name) = std::env::var("RINND_RANK") else {
            self.policy = Policy::Uniform;
            return;
        };
        let option = |name, default| {
            std::env::var(name).map_or(default, |s| s.parse::<usize>().expect("expected unsigned integer"))
        };
        if round > option("RINND_RANK_ROUNDS", usize::MAX) {
            *self = Self::default();
            return;
        }
        assert!(graph.n_points >= 256 && rayon::current_num_threads() > 1
            && cfg!(feature = "active-candidates")
            && (!cfg!(feature = "blocked-candidates")
                || std::env::var("RINND_BLOCKED_CANDIDATES").as_deref() == Ok("0")),
            "weighted ranks require the active parallel builder");
        self.round = round;
        self.scale = option("RINND_RANK_SCALE", 8) as f32;
        assert!(self.scale >= 1.0);
        self.policy = match name.as_str() {
            "old" => Policy::Old,
            "history" => Policy::History,
            "degree" => Policy::Degree,
            _ => panic!("unknown RINND_RANK"),
        };
        if self.policy == Policy::Degree {
            self.count(&graph.indices, graph.k);
        }
    }

    /// One row in each group of eight. The sampled offset changes with
    /// round and block. Each ID appears at most once in a completed row.
    fn count(&mut self, ids: &[i32], width: usize) {
        if width == 0 {
            return;
        }
        self.counts.clear();
        self.counts.resize(ids.len() / width, 0);
        let salt = (self.round as u32).wrapping_mul(0x85eb_ca6b);
        for (block, chunk) in ids.chunks(8 * width).enumerate() {
            let h = (block as u32 ^ salt).wrapping_mul(0x9e37_79b1);
            let start = (h >> 29) as usize * width;
            if let Some(row) = chunk.get(start..start + width) {
                for &q in row {
                    if q >= 0 {
                        let n = &mut self.counts[q as usize];
                        *n = n.saturating_add(1);
                    }
                }
            }
        }
    }

    pub(super) fn observe_new(&mut self, new: &[i32], width: usize, after_leaves: bool) {
        if self.policy == Policy::History || (self.policy == Policy::Old && !after_leaves) {
            self.count(new, width);
        }
    }

    pub(super) fn weights(&self, new_pass: bool) -> Weights<'_> {
        if self.policy == Policy::Uniform || (new_pass && self.policy == Policy::Old) {
            Weights::default()
        } else {
            Weights { counts: &self.counts, scale: self.scale }
        }
    }
}

// Exact coverage is measured in audit runs only. For the union count an
// ID in both lists at a hub once. Effective count is 1 / sum(p_i^2).
pub(super) fn audit(lists: &CandidateSets) {
    fn summarize(counts: &[u32]) -> (usize, u64, u64, u32) {
        counts.iter().fold((0, 0, 0, 0), |(covered, total, squares, max), &n| {
            (covered + usize::from(n > 0), total + n as u64,
             squares + n as u64 * n as u64, max.max(n))
        })
    }
    let mut counts = vec![0u32; lists.n_vertices];
    for &q in &lists.new_indices {
        if q >= 0 {
            counts[q as usize] += 1;
        }
    }
    let (a, b, c, d) = summarize(&counts);
    for h in 0..lists.n_vertices {
        let new = lists.get_new(h);
        for &q in lists.get_old(h) {
            if q >= 0 && !new.contains(&q) {
                counts[q as usize] += 1;
            }
        }
    }
    let (e, f, g, h) = summarize(&counts);
    eprintln!("LISTS {a} {b} {c} {d} {e} {f} {g} {h}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_priority_uses_surviving_ids_and_keeps_exploration() {
        let mut sample = Sampler { policy: Policy::Old, scale: 4.0, ..Default::default() };
        let ids = [3, -1, 4].repeat(32);
        sample.observe_new(&ids, 3, false);
        assert_eq!(sample.counts[3], 4);
        assert_eq!(sample.weights(true).key(3, 0.5), 0.5);
        let old = sample.weights(false);
        assert!(old.key(3, 0.5) > old.key(1, 0.5));
        assert!(old.key(3, 0.1) < old.key(1, 0.5));
        sample.policy = Policy::History;
        assert_eq!(sample.weights(true).key(3, 0.5), 4.0);
        sample.observe_new(&vec![-1; ids.len()], 3, false);
        assert_eq!(sample.counts[3], 0);
    }

    #[test]
    fn counter_saturates_and_ignores_holes() {
        let mut sample = Sampler::default();
        sample.count(&[0, -1].repeat(4096), 2);
        assert_eq!(sample.counts[0], 255);
        assert_eq!(sample.counts.iter().filter(|&&n| n > 0).count(), 1);
    }
}
