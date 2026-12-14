//! Benchmark-only allocation of the first exact join. No truth data
//! enters sampling, rescore decisions or the choice of old partners.
use super::{CandidateSets, NeighborHeap};
use rayon::prelude::*;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Policy {
    Ordinary,
    Sparse,
    Busy,
    Gap,
    Thin,
    Trim,
}

impl Policy {
    pub fn from_env() -> Self {
        match std::env::var("RINND_REFINE").as_deref() {
            Err(_) | Ok("off") => Self::Ordinary,
            Ok("sparse") => Self::Sparse,
            Ok("busy") => Self::Busy,
            Ok("gap") => Self::Gap,
            Ok("thin") => Self::Thin,
            Ok("trim") => Self::Trim,
            Ok(s) => panic!("invalid RINND_REFINE={s}"),
        }
    }

    pub fn redistribute(self, refresh: usize) -> bool {
        refresh > 0 && matches!(self, Self::Sparse | Self::Busy | Self::Gap | Self::Thin)
    }

    /// Rows have descending exact distances. The ordinary policy flags
    /// the nearest r edges, some of which can already be new. Transfer
    /// only genuinely additional flags, never retiring an existing one.
    pub fn refresh(self, graph: &mut NeighborHeap, refresh: usize) {
        let k = graph.k;
        if k == 0 || !self.redistribute(refresh) {
            return;
        }
        let r = refresh.min(k);
        let changed: usize = graph
            .flags
            .par_chunks_mut(2 * k)
            .zip(graph.indices.par_chunks(2 * k))
            .zip(graph.distances.par_chunks(2 * k))
            .with_min_len(256)
            .map(|((flags, ids), distances)| {
                let mut moves = 0;
                let mut widths = [r; 2];
                if ids.len() == 2 * k && !ids.contains(&-1) {
                    let count = |row: &[u8]| row.iter().map(|&x| x as usize).sum::<usize>() as f32;
                    let signal = if self == Self::Gap {
                        // The smaller normalized gap receives the extra flag.
                        [gap(&distances[..k]), gap(&distances[k..])]
                    } else {
                        [count(&flags[..k]), count(&flags[k..])]
                    };
                    if self == Self::Thin {
                        for row in 0..2 {
                            if signal[row] >= (2 * r) as f32 {
                                widths[row] -= 1;
                                moves += usize::from(flags[row * k + k - r] == 0);
                            }
                        }
                    } else if signal[0] != signal[1] {
                        let larger = usize::from(signal[1] > signal[0]);
                        let donor = if self == Self::Busy { 1 - larger } else { larger };
                        let recipient = 1 - donor;
                        // Removing one refresh opportunity and adding one
                        // costs exactly one old-to-new flag at each end.
                        let give = &flags[donor * k..(donor + 1) * k];
                        let take = &flags[recipient * k..(recipient + 1) * k];
                        if let (Some(a), Some(b)) = (
                            give[k - r..].iter().position(|&f| f == 0),
                            take[..k - r].iter().rposition(|&f| f == 0),
                        ) {
                            widths[donor] = r - a - 1;
                            widths[recipient] = k - b;
                            moves = 1;
                        }
                    }
                }
                for ((row, neighbors), width) in flags.chunks_mut(k).zip(ids.chunks(k)).zip(widths) {
                    for slot in k - width..k {
                        if neighbors[slot] >= 0 {
                            row[slot] = 1;
                        }
                    }
                }
                moves
            })
            .sum();
        eprintln!("REFINE_FLAGS {changed}");
    }

    /// Cut four low-priority old slots only at hubs with a dense new
    /// list and a full old heap. Preserve the entire new frontier.
    pub fn trim(self, lists: &mut CandidateSets) {
        let k = lists.max_candidates;
        if self != Self::Trim || lists.old_indices.is_empty() || k < 8 {
            return;
        }
        let changed: usize = lists
            .old_indices
            .par_chunks_mut(k)
            .zip(lists.new_indices.par_chunks(k))
            .with_min_len(512)
            .map(|(old, new)| {
                if !old.contains(&-1) && new.iter().filter(|&&id| id >= 0).count() * 2 >= k {
                    // The heap root is the worst draw. Nearby internal
                    // nodes are a cheap approximation for the next worst.
                    old[..4].fill(-1);
                    4
                } else {
                    0
                }
            })
            .sum();
        eprintln!("REFINE_OLD {changed}");
    }
}

fn gap(distances: &[f32]) -> f32 {
    if distances.len() < 2 || !distances[0].is_finite() {
        return 0.0;
    }
    (distances[0] - distances[1]) / (distances[0] - distances[distances.len() - 1]).max(f32::EPSILON)
}

/// Untimed diagnostic on exactly the training IDs used by the VIBE
/// worker. An outgoing two-hop path is a possibility, not a guarantee
/// that either endpoint wins a slot at a common hub.
pub(super) fn audit(approximate: &NeighborHeap, exact: &NeighborHeap) {
    let Some(path) = std::env::var_os("RINND_REFINE_REFERENCE") else { return };
    let bytes = std::fs::read(path).expect("missing refinement reference");
    assert_eq!(exact.k, 30);
    assert_eq!(bytes.len() % (31 * 4), 0);
    for record in bytes.chunks_exact(31 * 4) {
        let mut words = record.chunks_exact(4).map(|s| i32::from_le_bytes(s.try_into().unwrap()));
        let point = words.next().unwrap() as usize;
        let (ids, d, flags) = approximate.get_row(point);
        let (kept, distances, _) = exact.get_row(point);
        let mut order: Vec<_> = (0..ids.len()).filter(|&i| ids[i] >= 0).collect();
        order.sort_unstable_by(|&i, &j| d[i].total_cmp(&d[j]).then(ids[i].cmp(&ids[j])));
        let promoted = order.iter().skip(exact.k).filter(|&&i| kept.contains(&ids[i])).count();
        let live = order.iter().filter(|&&i| flags[i] != 0 && kept.contains(&ids[i])).count();
        let gap = gap(distances);
        let mut hits = 0;
        let mut reachable = 0;
        for p in words {
            if kept.contains(&p) {
                hits += 1;
            } else if kept.iter().any(|&q| q >= 0 && exact.get_row(q as usize).0.contains(&p)) {
                reachable += 1;
            }
        }
        eprintln!("REFINEMENT {point} {live} {promoted} {gap} {hits} {reachable}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reallocating_preserves_all_original_flags_and_the_total() {
        // Exhaust the possible pairs of four-slot flag masks. The last
        // row is unmatched and has a missing neighbor.
        let mut original = NeighborHeap::new(513, 4);
        original.indices.fill(2);
        for (bits, pair) in original.flags.chunks_exact_mut(8).enumerate() {
            for (i, flag) in pair.iter_mut().enumerate() {
                *flag = ((bits >> i) & 1) as u8;
            }
        }
        original.indices[2048] = -1;
        for r in 1..=4 {
            for policy in [Policy::Sparse, Policy::Busy, Policy::Gap, Policy::Thin] {
                let mut actual = original.clone();
                policy.refresh(&mut actual, r);
                for (before, after) in original.flags.chunks_exact(8).zip(actual.flags.chunks(8)) {
                    assert!(before.iter().zip(after).all(|(old, new)| old <= new));
                    let count = |row: &[u8]| row.iter().map(|&x| x as usize).sum::<usize>();
                    let expected = count(&before[..4 - r]) + count(&before[4..8 - r]) + 2 * r;
                    if policy == Policy::Thin {
                        assert!(count(after) <= expected);
                    } else {
                        assert_eq!(count(after), expected);
                    }
                }
                assert_eq!(actual.flags[2048], 0);
                assert_eq!(&actual.flags[2049..], &[[0, 0, 1], [0, 1, 1], [1, 1, 1], [1, 1, 1]][r - 1]);
            }
        }
    }

    #[test]
    fn smaller_margin_receives_refresh_even_when_less_active() {
        let mut graph = NeighborHeap::new(2, 4);
        graph.indices.fill(0);
        graph.distances.copy_from_slice(&[9., 8., 3., 1., 9., 6., 4., 1.]);
        graph.flags[4] = 1;
        Policy::Gap.refresh(&mut graph, 1);
        assert_eq!(graph.flags, [0, 0, 1, 1, 1, 0, 0, 0]);
    }

    #[test]
    fn old_work_only_removed_at_dense_hubs() {
        let mut lists = CandidateSets {
            max_candidates: 8,
            n_vertices: 3,
            new_indices: vec![0; 24],
            old_indices: vec![1; 24],
        };
        lists.new_indices[8..13].fill(-1);
        lists.old_indices[20] = -1;
        let before = lists.clone();
        Policy::Trim.trim(&mut lists);
        assert_eq!(lists.new_indices, before.new_indices);
        assert_eq!(&lists.old_indices[..4], &[-1; 4]);
        assert_eq!(&lists.old_indices[4..], &before.old_indices[4..]);
    }
}
