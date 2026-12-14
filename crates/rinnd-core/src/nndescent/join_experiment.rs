//! Benchmark controls for varying heap width, candidate work and the
//! precision schedule independently. No per-pair bookkeeping.

use crate::rng::FastRng;

pub(super) struct Schedule {
    early_rounds: usize,
    early_candidates: usize,
    early_single_pass: bool,
    advance_cap_seed: bool,
    build_width: Option<usize>,
    pub code_iters: usize,
    pub refresh: Option<usize>,
    sq8_rounds: usize,
    sq8_width: Option<usize>,
    pub sq8_refresh: usize,
}

impl Schedule {
    pub fn from_env() -> Self {
        let read = |key: &str| {
            std::env::var(key).ok().map(|s| s.parse::<usize>().expect("expected unsigned integer"))
        };
        Self {
            early_rounds: read("RINND_EARLY_ROUNDS").unwrap_or(usize::MAX),
            early_candidates: read("RINND_EARLY_CANDIDATES").unwrap_or(usize::MAX).max(1),
            early_single_pass: read("RINND_EARLY_SINGLE_PASS") == Some(1),
            advance_cap_seed: read("RINND_ADVANCE_CAP_SEED") == Some(1),
            build_width: read("RINND_BUILD_WIDTH"),
            code_iters: read("RINND_CODE_ITERS").unwrap_or(usize::MAX).max(1),
            refresh: read("RINND_REFRESH"),
            sq8_rounds: read("RINND_SQ8_ROUNDS").unwrap_or(0),
            sq8_width: read("RINND_SQ8_WIDTH"),
            sq8_refresh: read("RINND_SQ8_REFRESH").unwrap_or(0),
        }
    }

    pub fn heap_width(&self, default: usize, k: usize, n: usize) -> usize {
        self.build_width.unwrap_or(default).max(k).min(n.saturating_sub(1))
    }

    // Reserve at least one iteration for FP32, even at a very large SQ8 cap.
    pub fn intermediate_rounds(&self, completed: usize, budget: usize) -> usize {
        self.sq8_rounds.min(budget.saturating_sub(completed).saturating_sub(1))
    }

    pub fn intermediate_width(&self, default: usize, k: usize, previous: usize) -> usize {
        self.sq8_width.unwrap_or(default).max(k).min(previous)
    }

    // Only the sampler changes. In particular, early single pass does
    // not force a short-vector precision switch or reduce the float width.
    pub fn round(&self, iteration: usize, (width, cap, single): (usize, f32, bool),
                 rng: &mut FastRng) -> (usize, f32, bool) {
        if iteration > self.early_rounds {
            return (width, 0.0, single);
        }
        if self.advance_cap_seed && cap == 0.0 && width > 0 {
            // Match the RNG stream of the capped arm without counting.
            rng.next_u64();
        }
        (width.min(self.early_candidates), cap, single || self.early_single_pass)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_schedule_restores_full_width_and_retries() {
        let schedule = Schedule {
            early_rounds: 2, early_candidates: 24, early_single_pass: true,
            advance_cap_seed: false, build_width: Some(80), code_iters: 3, refresh: None,
            sq8_rounds: usize::MAX, sq8_width: None, sq8_refresh: 0,
        };
        let mut rng = FastRng::new(7);
        let settings = (30, 1.5, false);
        assert_eq!(schedule.round(2, settings, &mut rng), (24, 1.5, true));
        assert_eq!(schedule.round(3, settings, &mut rng), (30, 0.0, false));
        assert_eq!(rng.next_u64(), FastRng::new(7).next_u64());
        assert_eq!(schedule.heap_width(38, 30, 58), 57);
        assert_eq!(schedule.intermediate_rounds(2, 2), 0);
        assert_eq!(schedule.intermediate_rounds(2, 3), 0);
        assert_eq!(schedule.intermediate_rounds(2, 6), 3);
        assert_eq!(schedule.intermediate_width(38, 30, 35), 35);
        let limited = Schedule { sq8_rounds: 2, sq8_width: Some(2), ..schedule };
        assert_eq!(limited.intermediate_rounds(2, 10), 2);
        assert_eq!(limited.intermediate_width(38, 30, 40), 30);
    }
}
