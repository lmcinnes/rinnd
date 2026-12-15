//! Optional short-vector precision switch. All decisions use counts, never
//! timings or the sampler's RNG. The probe only reads the current heap.
use super::{NeighborHeap, PairSource};

const SAMPLE_ROWS: usize = 256;

/// Estimate what fraction of the extra heap slots enter the top k after
/// exact rescoring. This measures disagreement within the retained lists,
/// not recall against the full corpus. Skip incomplete lists.
pub(super) fn promotions<S: PairSource>(
    heap: &NeighborHeap,
    exact: &S,
    k: usize,
) -> Option<f64> {
    if heap.k <= k || k == 0 {
        return None;
    }
    let samples = SAMPLE_ROWS.min(heap.n_points);
    let mut rows = 0;
    let mut moved = 0;
    let mut scores = Vec::with_capacity(heap.k);
    let mut kept = vec![false; heap.k];
    for i in 0..samples {
        // Stratify in original input order, centered in each interval.
        let point = ((2 * i + 1) as u64 * heap.n_points as u64 / (2 * samples) as u64) as usize;
        let (ids, distances, _) = heap.get_row(point);
        scores.clear();
        exact.distances(point as i32, ids, true, |slot, _, d| scores.push((slot, d)));
        if scores.len() != heap.k {
            continue;
        }
        rows += 1;
        scores.select_nth_unstable_by(k, |&(a, _), &(b, _)| {
            distances[a].total_cmp(&distances[b]).then(ids[a].cmp(&ids[b]))
        });
        kept.fill(false);
        for &(slot, _) in &scores[..k] {
            kept[slot] = true;
        }
        scores.select_nth_unstable_by(k, |&(a, x), &(b, y)| {
            x.total_cmp(&y).then(ids[a].cmp(&ids[b]))
        });
        moved += scores[..k].iter().filter(|&&(slot, _)| !kept[slot]).count();
    }
    (rows > 0).then(|| moved as f64 / (rows * (heap.k - k).min(k)) as f64)
}

/// A growing frontier should stay on codes. Switch SQ8 while useful edges
/// are still flagged if exact scoring promotes much of the reserve.
pub(super) fn switch_sq8(updates: &[usize], slots: usize, promoted: Option<f64>) -> bool {
    matches!(updates, [first, second] if second < first && *second < slots)
        && promoted.is_some_and(|rate| rate >= 0.25)
}

/// Never extend the iteration budget. Slow decay (including a growing
/// second round) retains the regular convergence test throughout.
pub(super) fn finish(
    updates: &[usize],
    code_rounds: usize,
    slots: usize,
    sq4: bool,
    switched_sq8: bool,
) -> bool {
    if code_rounds != 2 || updates.len() <= code_rounds || updates[1] >= updates[0] {
        return false;
    }
    let last = updates[updates.len() - 1];
    if switched_sq8 {
        // A large correction still warrants another full-width float join.
        return last <= slots / 6;
    }
    // SQ4 needs a second pass to propagate the refreshed edges. Stop
    // only on a small, rapidly shrinking tail.
    sq4 && updates.len() >= code_rounds + 2
        && last <= slots / 200
        && last <= updates[updates.len() - 2] / 4
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::SquaredEuclidean;
    use crate::nndescent::FloatPairs;

    #[test]
    fn probe_counts_membership_changes_and_skips_short_rows() {
        // Only row 0 is full. Approximate ties prefer 1 and 2. The exact
        // top two are 1 and 4, so one of two spare slots is promoted.
        let mut heap = NeighborHeap::new(5, 4);
        heap.indices[..4].copy_from_slice(&[3, 2, 4, 1]);
        heap.distances[..4].fill(1.0);
        let exact = FloatPairs {
            data: &[0., 1., 4., 5., 2.],
            dim: 1,
            distance: &SquaredEuclidean,
        };
        assert_eq!(promotions(&heap, &exact, 2), Some(0.5));
        assert_eq!(promotions(&heap, &exact, 4), None);
        assert_eq!(heap.indices[..4], [3, 2, 4, 1]);
        heap.indices[0] = -1;
        assert_eq!(promotions(&heap, &exact, 2), None);
    }

    #[test]
    fn sq8_requires_shrinking_activity_and_disagreement() {
        assert!(switch_sq8(&[80, 40], 100, Some(0.25)));
        assert!(!switch_sq8(&[80, 40], 100, Some(0.24)));
        assert!(!switch_sq8(&[80, 40], 100, None));
        assert!(!switch_sq8(&[80, 90], 100, Some(0.8)));
        assert!(!switch_sq8(&[120, 100], 100, Some(0.8)));
    }

    #[test]
    fn finish_distinguishes_slow_frontiers_and_large_corrections() {
        assert!(!finish(&[600, 700, 30, 3], 2, 1200, true, false));
        assert!(!finish(&[700, 600, 4], 2, 1200, true, false));
        assert!(!finish(&[700, 600, 12, 6], 2, 1200, true, false));
        assert!(finish(&[700, 600, 24, 6], 2, 1200, true, false));
        assert!(!finish(&[700, 600, 1], 2, 1200, false, false));
        assert!(!finish(&[700, 600, 201], 2, 1200, false, true));
        assert!(finish(&[700, 600, 200], 2, 1200, false, true));
    }
}
