//! Benchmark-only estimates of alternative meetings. All policies use
//! the same sampled source rows as degree weighting and consume no RNG.

use super::{degree, NeighborHeap};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Evidence {
    Mutual,
    External,
    Support,
    Redundant,
    Breadth,
}

/// Among sampled hubs h listing q, count reciprocal links or use q's
/// current neighbors as stand-ins for missing true partners. Marking one
/// hub at a time gives exact intersections without an n by n table.
pub(super) fn estimate(
    graph: &NeighborHeap, round: usize, evidence: Evidence, percent: usize,
    counts: &[u8], factors: &mut Vec<f32>,
) {
    let n = graph.n_points;
    let k = graph.k;
    assert!(k > 0 && percent <= 100);
    let mutual = matches!(evidence, Evidence::Mutual | Evidence::External);
    let distinct = matches!(evidence, Evidence::Redundant | Evidence::Breadth);
    let mut seen = if distinct {
        assert!(k <= 64, "distinct route estimates need at most 64 heap positions");
        vec![0u64; n]
    } else {
        Vec::new()
    };
    let mut marks = if mutual { Vec::new() } else { vec![usize::MAX; n] };
    factors.clear();
    factors.resize(n, 0.0);
    for (h, row) in degree::sample_rows(&graph.indices, k, round, 3) {
        if !mutual {
            for &p in row {
                if p >= 0 {
                    marks[p as usize] = h;
                }
            }
        }
        for &id in row {
            if id < 0 {
                continue;
            }
            let q = id as usize;
            let neighbors = &graph.indices[q * k..(q + 1) * k];
            let contribution = if mutual {
                let back = super::candidates::contains_candidate::<true>(neighbors, h as i32);
                u32::from(back == (evidence == Evidence::Mutual))
            } else if distinct {
                let mut covered = 0u64;
                for (slot, &p) in neighbors.iter().enumerate() {
                    if p >= 0 && marks[p as usize] == h {
                        covered |= 1 << slot;
                    }
                }
                let previous = seen[q];
                seen[q] |= covered;
                if evidence == Evidence::Redundant {
                    (covered & previous).count_ones()
                } else {
                    (covered & !previous).count_ones()
                }
            } else {
                neighbors.iter().filter(|&&p| p >= 0 && marks[p as usize] == h).count() as u32
            };
            factors[q] += contribution as f32;
        }
    }
    // Keep the additive offset and mean variable penalty comparable to
    // degree. Zero evidence for the whole graph falls back to degree.
    let total: f64 = factors.iter().map(|&x| x as f64).sum();
    let degree: f64 = counts.iter().map(|&x| x as f64).sum();
    let fraction = if total == 0.0 { 0.0 } else { percent as f32 / 100.0 };
    let scale = fraction * (degree / total.max(1.0)) as f32;
    for (x, &d) in factors.iter_mut().zip(counts) {
        *x = (1.0 - fraction) * d as f32 + scale * *x;
    }
}

/// Independent row-wise count for the first-join audit. Only visit the
/// sampled hubs offering this endpoint. No limit on the number of slots.
pub(super) fn sampled_support(
    graph: &NeighborHeap, q: usize, hubs: &[i32], sampled: &[bool],
) -> (u8, usize) {
    let mut degree = 0u8;
    let mut repeats = 0;
    let mut seen = vec![false; graph.k];
    for &h in hubs {
        let h = h as usize;
        if !sampled[h] {
            continue;
        }
        let neighbors = graph.get_row(h).0;
        if neighbors.contains(&(q as i32)) {
            degree = degree.saturating_add(1);
            for (slot, &p) in graph.get_row(q).0.iter().enumerate() {
                if p >= 0 && neighbors.contains(&p) {
                    repeats += usize::from(seen[slot]);
                    seen[slot] = true;
                }
            }
        }
    }
    (degree, repeats)
}

/// Cheap approximations folded into the sampled degree scan. Keep the
/// same byte lookup in the heap loop. Rescale the offset by the mean
/// contribution so it remains worth about two ordinary invitations.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Estimate {
    Radius,
    Sketch,
    Repeat,
    Both,
}

pub(super) fn weighted_counts(
    graph: &NeighborHeap, round: usize, kind: Estimate, level: u8,
    counts: &mut Vec<u8>,
) -> f32 {
    use rayon::prelude::*;
    let k = graph.k;
    let mut radii = Vec::new();
    let mut masks = Vec::new();
    let mut prior = Vec::new();
    if kind == Estimate::Repeat {
        prior.resize(graph.n_points, 0u64);
    }
    if matches!(kind, Estimate::Radius | Estimate::Both) {
        radii = graph.distances.par_chunks_exact(k).map(|row| row[0]).collect();
    }
    if kind != Estimate::Radius {
        masks = graph.indices.par_chunks_exact(k).map(degree::proxy_mask).collect();
    }
    counts.clear();
    counts.resize(graph.n_points, 0);
    let mut total = 0u64;
    let mut edges = 0u64;
    for (h, row) in degree::sample_rows(&graph.indices, k, round, 3) {
        let scores = &graph.distances[h * k..(h + 1) * k];
        for (&id, &distance) in row.iter().zip(scores) {
            if id < 0 {
                continue;
            }
            let q = id as usize;
            // A score outside q's heap is evidence for a one-way link.
            // This is only a proxy, particularly on asymmetric scores.
            let outside = !radii.is_empty() && distance > radii[q];
            let excess = if masks.is_empty() {
                0
            } else {
                let bits = degree::BINS;
                let a = masks[h];
                let b = if kind == Estimate::Repeat {
                    // Restrict to partners of q already covered by an
                    // earlier sampled incoming hub in this round.
                    let b = masks[q] & prior[q];
                    prior[q] |= a;
                    b
                } else {
                    masks[q]
                };
                let observed = (a & b).count_ones() * bits;
                let chance = a.count_ones() * b.count_ones();
                ((observed.saturating_sub(chance) + bits / 2) / bits) as u8
            };
            let inc = match kind {
                Estimate::Radius => 1 + level * u8::from(outside),
                Estimate::Sketch | Estimate::Repeat => level + excess,
                Estimate::Both => 1 + level * u8::from(outside) + excess,
            };
            counts[q] = counts[q].saturating_add(inc);
            total += inc as u64;
            edges += 1;
        }
    }
    2.0 * total.max(1) as f32 / edges.max(1) as f32
}

/// Approximate the partners already scheduled to meet q in the current
/// new-new join. Never carry these masks into a different round or precision.
#[derive(Default)]
pub(super) struct Meetings {
    masks: Vec<u64>,
    partners: Vec<u64>,
    strength: f32,
    prefer: bool,
}

impl Meetings {
    pub(super) fn build(&mut self, new: &[i32], width: usize, strength: usize, prefer: bool) {
        let width = width.max(1);
        let n = new.len() / width;
        self.masks.clear();
        self.masks.reserve(n);
        self.partners.clear();
        self.partners.resize(n, 0);
        self.strength = strength as f32;
        self.prefer = prefer;
        for row in new.chunks_exact(width) {
            // A shared hash sample keeps crowded unions from immediately
            // saturating. The same sampled partner always uses the same bit.
            let mut bits = 0;
            for &id in row {
                if id >= 0 {
                    let h = degree::mix(id as u32);
                    if h >> 29 == 0 {
                        bits |= 1u64 << ((h >> 23) & 63);
                    }
                }
            }
            self.masks.push(bits);
            if bits != 0 {
                for &id in row {
                    if id >= 0 {
                        self.partners[id as usize] |= bits;
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub(super) fn adjust(&self, hub: usize, q: usize, draw: f32) -> f32 {
        let a = self.masks[hub];
        let b = self.partners[q];
        let overlap = (a & b).count_ones() * 64;
        let expected = a.count_ones() * b.count_ones();
        let factor = 1.0 + self.strength * (overlap.saturating_sub(expected) as f32 / 64.0);
        if self.prefer { draw / factor } else { draw * factor }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_repeated_paths_from_distinct_partners() {
        // Two sampled hubs connect q to p. A third connects r to
        // two different partners. Only the first invitation is mutual.
        let mut g = NeighborHeap::new(40, 3);
        let hubs: Vec<_> = degree::sample_rows(&g.indices, 3, 1, 3)
            .map(|(h, _)| h).collect();
        let last = hubs[4];
        let mut extra: Vec<_> = (32..40).filter(|&q| q != last).collect();
        let q = extra.remove(0);
        let r = extra.remove(0);
        let [p, u, v] = [extra[0], extra[1], extra[2]];
        for (h, row) in [
            (hubs[0], [q as i32, p as i32, -1]), (hubs[1], [q as i32, p as i32, -1]),
            (hubs[2], [r as i32, u as i32, v as i32]),
            (q, [hubs[0] as i32, p as i32, -1]), (r, [u as i32, v as i32, -1]),
        ] {
            g.indices[h * 3..(h + 1) * 3].copy_from_slice(&row);
        }
        let mut counts = Vec::new();
        degree::sample_counts(&mut counts, &g.indices, 3, 1, 3);
        let values = |kind, level| {
            let mut weights = Vec::new();
            estimate(&g, 1, kind, level, &counts, &mut weights);
            (weights[q], weights[r])
        };
        assert_eq!(values(Evidence::Support, 0), (2., 1.));
        let (a, b) = values(Evidence::Support, 100);
        assert_eq!(a, b);
        let (a, b) = values(Evidence::Breadth, 100);
        assert_eq!(a * 2., b);
        assert_eq!(values(Evidence::Redundant, 100).1, 0.);
        assert_eq!(values(Evidence::Mutual, 100).1, 0.);
        let (a, b) = values(Evidence::External, 100);
        assert_eq!(a, b);
        let mut sampled = vec![false; 40];
        sampled[hubs[0]] = true;
        let offers = [hubs[0] as i32, hubs[1] as i32];
        assert_eq!(sampled_support(&g, q, &offers, &sampled), (1, 0));
        sampled[hubs[1]] = true;
        assert_eq!(sampled_support(&g, q, &offers, &sampled), (2, 1));
    }

    #[test]
    fn one_way_bonus_uses_the_offered_candidates_radius() {
        let mut g = NeighborHeap::new(16, 2);
        let h = degree::sample_rows(&g.indices, 2, 1, 3).next().unwrap().0;
        g.indices[h * 2..h * 2 + 2].copy_from_slice(&[8, 9]);
        g.distances[h * 2..h * 2 + 2].fill(3.);
        g.distances[16] = 3.;
        g.distances[18] = 2.;
        let mut counts = Vec::new();
        let scale = weighted_counts(&g, 1, Estimate::Radius, 2, &mut counts);
        assert_eq!(&counts[8..10], &[1, 3]);
        assert_eq!(scale, 4.);
    }

    #[test]
    fn scheduled_partners_expire_at_each_new_pass() {
        let mut m = Meetings::default();
        // Point 0 is always sampled. The shared partner 0 is already
        // scheduled with 1, while 3 has no new-list membership at all.
        m.build(&[0, 1, 0, 2, -1, -1, -1, -1], 2, 1, false);
        assert!(m.adjust(1, 1, 1.) > 1.);
        assert_eq!(m.adjust(1, 3, 1.), 1.);
        m.build(&[-1, -1, 0, 2, -1, -1, -1, -1], 2, 1, false);
        assert_eq!(m.adjust(1, 1, 1.), 1.);
    }
}
