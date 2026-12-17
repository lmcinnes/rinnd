//! Deterministic, frequency-weighted candidate priorities (benchmarks only).
//! A smaller key wins. Keep the existing uniform or single-pass draw,
//! multiplying its key by a soft penalty for repeated appearances.
//! The online variant uses only a producer's own history. All other
//! estimates are frozen before the pass. No per-edge synchronization,
//! extra RNG draws or changes to the retry flags for losing offers.

use super::{CandidateSets, NeighborHeap};
use super::routes::{self, Estimate, Evidence, Meetings};
use std::sync::{Mutex, MutexGuard};

#[derive(Default, PartialEq, Clone, Copy)]
enum Policy {
    #[default]
    Uniform,
    Old,
    History,
    Degree,
    Routes(Evidence),
    Weighted(Estimate),
    Avoid,
    Prefer,
    Stalled,
    Moving,
    Taper,
    Fresh,
    Quiet,
    DegreeNew,
    DegreeOld,
    Square,
    Sparse,
    Frozen,
    Online,
    Full,
    Traffic,
    Direction,
    Near,
    Margin,
    Bridge,
}

#[derive(Default)]
pub(super) struct Sampler {
    policy: Policy,
    scale: f32,
    round: usize,
    counts: Vec<u8>,
    meetings: Meetings,
    previous: Vec<f32>,
    factors: Vec<f32>,
    power: u32,
    local: Vec<Mutex<Vec<u8>>>,
}

#[derive(Default, Clone, Copy)]
pub(super) struct Weights<'a> {
    counts: &'a [u8],
    meetings: Option<&'a Meetings>,
    scale: f32,
    policy: Policy,
    factors: &'a [f32],
    power: u32,
    local: &'a [Mutex<Vec<u8>>],
}

impl<'a> Weights<'a> {
    /// Each producer owns its scratch for a whole pass. The lock only
    /// lends a disjoint buffer through Rayon's shared closure. Ownership
    /// follows the fixed source block and is independent of scheduling.
    pub(super) fn producer(self, producer: usize, new: bool, n: usize) -> Option<MutexGuard<'a, Vec<u8>>> {
        let mut counts = self.local.get(producer)?.lock().unwrap();
        if new {
            counts.clear();
            counts.resize(n, 0);
        }
        Some(counts)
    }

    /// Correct the scale as history grows. Without this, reverse offers
    /// from the start of a producer's block have systematically lower
    /// keys than equally popular candidates near the end.
    #[inline(always)]
    pub(super) fn normalizer(self, seen: usize, k: usize, n: usize) -> f32 {
        (self.scale + seen as f32 * k as f32 / n as f32).recip()
    }

    #[inline(always)]
    pub(super) fn online_pair(
        self, counts: &mut [u8], new: bool, norm: f32, source: usize, dest: usize,
        forward: f32, reverse: f32,
    ) -> (f32, f32) {
        let f = (self.scale + counts[dest] as f32) * norm;
        let r = (self.scale + counts[source] as f32) * norm;
        if new {
            counts[dest] = counts[dest].saturating_add(1);
        }
        (forward * f, reverse * r)
    }

    #[inline(always)]
    pub(super) fn key(&self, id: usize, draw: f32) -> f32 {
        if matches!(self.policy, Policy::Full | Policy::Traffic | Policy::Routes(_) | Policy::Stalled
            | Policy::Moving | Policy::Taper | Policy::Fresh | Policy::Quiet)
        {
            draw * (self.scale + self.factors[id])
        } else if self.counts.is_empty() {
            draw
        } else {
            let weight = self.scale + self.counts[id] as f32;
            if self.policy == Policy::Square { draw * weight * weight } else { draw * weight }
        }
    }

    // Two views of the same edge. A reverse offer brings the source
    // into the destination's list. In single-pass mode the complementary
    // draw must be taken before any change of scale.
    #[inline(always)]
    pub(super) fn pair(
        self, source: usize, dest: usize, distance: impl FnOnce() -> f32,
        forward: f32, reverse: f32,
    ) -> (f32, f32) {
        if self.policy == Policy::Direction {
            return (forward, reverse * self.scale);
        }
        let f = self.key(dest, forward);
        let r = self.key(source, reverse);
        if let Some(m) = self.meetings {
            return (m.adjust(source, dest, f), m.adjust(dest, source, r));
        }
        if !matches!(self.policy, Policy::Near | Policy::Margin | Policy::Bridge) {
            return (f, r);
        }
        let d = distance();
        let penalty = |id: usize| {
            let inv = self.factors[id];
            if inv == 0.0 || !d.is_finite() {
                return 1.0;
            }
            // Bound the odds even on duplicate vectors or noisy codes.
            let x = (d * inv).clamp(0.25, 4.0);
            let square = x * x;
            let fourth = square * square;
            match self.power {
                1 => x,
                2 => square,
                4 => fourth,
                _ => fourth * fourth,
            }
        };
        if self.policy == Policy::Margin {
            (f * penalty(dest), r * penalty(source))
        } else {
            (f * penalty(source), r * penalty(dest))
        }
    }
}

impl Sampler {
    pub(super) fn begin(&mut self, graph: &NeighborHeap, round: usize, width: usize, single: bool) {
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
            "radius" => Policy::Weighted(Estimate::Radius),
            "sketch" => Policy::Weighted(Estimate::Sketch),
            "repeat" => Policy::Weighted(Estimate::Repeat),
            "combined" => Policy::Weighted(Estimate::Both),
            "mutual" => Policy::Routes(Evidence::Mutual),
            "external" => Policy::Routes(Evidence::External),
            "support" => Policy::Routes(Evidence::Support),
            "redundant" => Policy::Routes(Evidence::Redundant),
            "breadth" => Policy::Routes(Evidence::Breadth),
            "avoid" => Policy::Avoid,
            "prefer" => Policy::Prefer,
            "stalled" => Policy::Stalled,
            "moving" => Policy::Moving,
            "taper" => Policy::Taper,
            "fresh" => Policy::Fresh,
            "quiet" => Policy::Quiet,
            // Start on the all-new graph. After that, avoid deferring
            // popular fresh edges in rounds with ordinary retry flags.
            "front" if round == 1 || single => Policy::Degree,
            "front" => Policy::DegreeOld,
            "newdegree" => Policy::DegreeNew,
            "olddegree" => Policy::DegreeOld,
            "square" => Policy::Square,
            "sparse" => Policy::Sparse,
            "frozen" => Policy::Frozen,
            "online" => Policy::Online,
            "full" => Policy::Full,
            "traffic" => Policy::Traffic,
            "direction" => Policy::Direction,
            "near" => Policy::Near,
            "margin" => Policy::Margin,
            "bridge" => Policy::Bridge,
            _ => panic!("unknown RINND_RANK"),
        };
        match self.policy {
            Policy::Weighted(kind) => {
                let level = option("RINND_ROUTE_LEVEL", 2);
                assert!((1..=100).contains(&level));
                self.scale = routes::weighted_counts(graph, round, kind, level as u8, &mut self.counts);
            }
            Policy::Routes(evidence) => {
                self.count(&graph.indices, graph.k);
                routes::estimate(graph, round, evidence, option("RINND_ROUTE_LEVEL", 50),
                                 &self.counts, &mut self.factors);
            }
            Policy::Avoid | Policy::Prefer => {
                self.count(&graph.indices, graph.k);
                self.power = option("RINND_ROUTE_LEVEL", 1) as u32;
            }
            Policy::Stalled | Policy::Moving | Policy::Taper | Policy::Fresh | Policy::Quiet => {
                self.count(&graph.indices, graph.k);
                self.adapt(graph);
            }
            Policy::Online => {
                self.local.resize_with(rayon::current_num_threads(), Mutex::default);
            }
            Policy::Full => {
                self.factors.clear();
                self.factors.resize(graph.n_points, 0.0);
                for &id in &graph.indices {
                    if id >= 0 {
                        self.factors[id as usize] += 1.0;
                    }
                }
            }
            Policy::Traffic => self.factors = traffic(graph, width),
            Policy::Direction => self.scale = self.scale.recip(),
            Policy::Near | Policy::Margin | Policy::Bridge => {
                self.power = option("RINND_RANK_POWER", 4) as u32;
                assert!(matches!(self.power, 1 | 2 | 4 | 8));
                self.factors.clear();
                self.factors.extend(graph.distances.chunks_exact(graph.k.max(1)).map(|row| {
                    let root = row[0];
                    if root.is_finite() && root >= f32::MIN_POSITIVE { root.recip() } else { 0.0 }
                }));
                if self.policy == Policy::Bridge {
                    self.count(&graph.indices, graph.k);
                }
            }
            Policy::DegreeOld if round == 1 => {}
            Policy::Degree | Policy::DegreeOld | Policy::DegreeNew | Policy::Square | Policy::Sparse => {
                self.count(&graph.indices, graph.k);
            }
            // One snapshot per precision workspace, including the leaf heap.
            Policy::Frozen if self.counts.is_empty() => self.count(&graph.indices, graph.k),
            _ => {}
        }
    }

    // Estimate how much each row is still changing. Radius history is
    // local to a precision stage. Flags also reflect deferred offers.
    fn adapt(&mut self, graph: &NeighborHeap) {
        self.factors.resize(graph.n_points, 0.0);
        self.previous.resize(graph.n_points, f32::INFINITY);
        let k = graph.k;
        let mean = self.scale + k as f32 / 8.0;
        for i in 0..graph.n_points {
            let root = graph.distances[i * k];
            let prev = std::mem::replace(&mut self.previous[i], root);
            let degree = self.scale + self.counts[i] as f32;
            let progress = if matches!(self.policy, Policy::Fresh | Policy::Quiet) {
                let flags = &graph.flags[i * k..(i + 1) * k];
                flags.iter().filter(|&&f| f != 0).count() as f32 / k as f32
            } else if prev.is_finite() && prev > 0.0 && root.is_finite() {
                ((prev - root) * 10.0 / prev).clamp(0.0, 1.0)
            } else {
                0.0
            };
            self.factors[i] = match self.policy {
                Policy::Taper => degree + progress * (mean - degree),
                Policy::Moving | Policy::Fresh => degree / (1.0 + progress),
                _ => degree * (1.0 + progress),
            };
        }
        self.scale = 0.0;
    }

    /// One row in each group of eight (16 for Sparse). The offset changes with
    /// round and block. Each ID appears at most once in a completed row.
    fn count(&mut self, ids: &[i32], width: usize) {
        let bits = if self.policy == Policy::Sparse { 4 } else { 3 };
        super::degree::sample_counts(&mut self.counts, ids, width, self.round, bits);
    }

    pub(super) fn observe_new(&mut self, new: &[i32], width: usize, after_leaves: bool) {
        if matches!(self.policy, Policy::Avoid | Policy::Prefer) && !after_leaves {
            self.meetings.build(new, width, self.power as usize, self.policy == Policy::Prefer);
        }
        if self.policy == Policy::History || (self.policy == Policy::Old && !after_leaves) {
            self.count(new, width);
        }
    }

    pub(super) fn degrees(&self) -> &[u8] {
        &self.counts
    }

    pub(super) fn weights(&self, new_pass: bool) -> Weights<'_> {
        if self.policy == Policy::Uniform
            || (new_pass && matches!(self.policy, Policy::Old | Policy::DegreeOld))
            || (!new_pass && self.policy == Policy::DegreeNew)
        {
            Weights::default()
        } else {
            Weights {
                counts: &self.counts, scale: self.scale, policy: self.policy,
                meetings: (!new_pass && matches!(self.policy, Policy::Avoid | Policy::Prefer))
                    .then_some(&self.meetings),
                factors: &self.factors, power: self.power,
                local: &self.local,
            }
        }
    }
}

/// Each point can enter both its outgoing and incoming neighbors' lists.
/// Materialize that union only for the expensive reference and diagnostics.
/// Visiting rows in order keeps each unique hub list sorted.
fn incidence(graph: &NeighborHeap) -> Vec<Vec<i32>> {
    let mut hubs = vec![Vec::new(); graph.n_points];
    for (i, row) in graph.indices.chunks_exact(graph.k.max(1)).enumerate() {
        for &q in row {
            if q >= 0 {
                hubs[q as usize].push(i as i32);
            }
        }
    }
    for (h, row) in hubs.iter_mut().enumerate() {
        row.extend(graph.get_row(h).0.iter().copied().filter(|&q| q >= 0));
        row.sort_unstable();
        row.dedup();
    }
    hubs
}

/// Expected list appearances under uniform sampling of unique proposals,
/// ignoring flags and directional preferences. Normalize to mean k to
/// put the smoothing constant on the same scale as full in-degree.
fn traffic(graph: &NeighborHeap, width: usize) -> Vec<f32> {
    let hubs = incidence(graph);
    let slots: usize = hubs.iter().map(|v| width.min(v.len())).sum();
    let scale = graph.k as f32 * graph.n_points as f32 / slots.max(1) as f32;
    let mut exposure = vec![0.0; graph.n_points];
    for row in hubs {
        let share = scale * width.min(row.len()) as f32 / row.len().max(1) as f32;
        for q in row {
            exposure[q as usize] += share;
        }
    }
    exposure
}

fn common(mut a: &[i32], mut b: &[i32]) -> usize {
    let mut count = 0;
    while let (Some(&x), Some(&y)) = (a.first(), b.first()) {
        count += usize::from(x == y);
        a = &a[usize::from(x <= y)..];
        b = &b[usize::from(y <= x)..];
    }
    count
}

/// Diagnostics only. All valid edges on the first pass are new.
/// For each missing directed truth edge count both the possible common
/// hubs and those that actually retained both endpoints. The truth file
/// is read after selection and is never used to choose candidates.
pub(super) fn audit_first_join(graph: &NeighborHeap, lists: &CandidateSets) -> Option<Partners> {
    let path = std::env::var_os("RINND_RANK_REFERENCE")?;
    let bytes = std::fs::read(path).expect("missing sample reference");
    assert_eq!(bytes.len() % (31 * 4), 0);
    let mut trace = Partners::new(graph.n_points);
    let offers = incidence(graph);
    // Hold out the other seven eighths of hub rows. Count potential
    // routes through them independently of this build's heap selection.
    let mut sampled = vec![false; graph.n_points];
    for (h, _) in super::degree::sample_rows(&graph.indices, graph.k, 1, 3) {
        sampled[h] = true;
    }
    let mut radius = Vec::new();
    let mut repeat = Vec::new();
    routes::weighted_counts(graph, 1, Estimate::Radius, 2, &mut radius);
    routes::weighted_counts(graph, 1, Estimate::Repeat, 1, &mut repeat);
    let mut chosen = vec![Vec::new(); graph.n_points];
    let mut degree = vec![0usize; graph.n_points];
    for &q in &graph.indices {
        if q >= 0 {
            degree[q as usize] += 1;
        }
    }
    for h in 0..lists.n_vertices {
        for &id in lists.get_new(h) {
            if id >= 0 {
                chosen[id as usize].push(h as i32);
            }
        }
    }
    for record in bytes.chunks_exact(31 * 4) {
        let mut ids = record.chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
        let q = ids.next().unwrap();
        trace.sample(q, ids.clone().map(|x| x as i32).collect());
        let held_out: Vec<_> = offers[q].iter().copied().filter(|&h| !sampled[h as usize]).collect();
        let (incoming, repeated) = routes::sampled_support(graph, q, &offers[q], &sampled);
        let (mut reachable, mut alternatives) = (0usize, 0usize);
        let (mut present, mut possible, mut covered, mut visits) = (0u32, 0u32, 0u32, 0);
        for (slot, p) in ids.enumerate() {
            let bit = 1 << slot;
            if graph.get_row(q).0.contains(&(p as i32)) {
                present |= bit;
                continue;
            }
            let routes = common(&offers[q], &offers[p]);
            let hits = common(&chosen[q], &chosen[p]);
            assert!(hits <= routes);
            if routes > 0 {
                possible |= bit;
                let held = common(&held_out, &offers[p]);
                reachable += usize::from(held > 0);
                alternatives += usize::from(held > 1);
            }
            if hits > 0 {
                covered |= bit;
            }
            visits += hits;
        }
        eprintln!("COVERAGE {q} {} {} {} {} {} {} {visits} {present} {possible} {covered}",
            degree[q], offers[q].len(), chosen[q].len(),
            present.count_ones(), possible.count_ones(), covered.count_ones());
        eprintln!("ROUTES {q} {incoming} {} {} {repeated} {reachable} {alternatives}", radius[q], repeat[q]);
    }
    Some(trace)
}

// Audit only. Retain both orientations for sampled endpoints, including
// repeat visits within a hub and across precision changes. No old-old pairs.
pub(super) struct Partners {
    index: Vec<u32>,
    rows: Vec<PartnerRow>,
}

struct PartnerRow {
    id: usize,
    truth: Vec<i32>,
    visits: Vec<i32>,
    as_old: usize,
    code_end: usize,
}

impl Partners {
    fn new(n: usize) -> Self {
        Self { index: vec![u32::MAX; n], rows: Vec::new() }
    }

    fn sample(&mut self, id: usize, truth: Vec<i32>) {
        assert_eq!(self.index[id], u32::MAX);
        self.index[id] = self.rows.len() as u32;
        self.rows.push(PartnerRow { id, truth, visits: Vec::new(), as_old: 0, code_end: 0 });
    }

    fn visit(&mut self, endpoints: &[i32], partners: &[i32], old: bool) {
        for &q in endpoints {
            if q >= 0 {
                let index = self.index[q as usize];
                if index != u32::MAX {
                    let row = &mut self.rows[index as usize];
                    let before = row.visits.len();
                    row.visits.extend(partners.iter().copied().filter(|&p| p >= 0 && p != q));
                    if old {
                        row.as_old += row.visits.len() - before;
                    }
                }
            }
        }
    }

    pub(super) fn observe(&mut self, lists: &CandidateSets) {
        for h in 0..lists.n_vertices {
            let new = lists.get_new(h);
            let old = lists.get_old(h);
            self.visit(new, new, false);
            self.visit(new, old, false);
            self.visit(old, new, true);
        }
    }

    pub(super) fn start_exact(&mut self) {
        for row in &mut self.rows {
            row.code_end = row.visits.len();
        }
    }

    pub(super) fn report(self) {
        for PartnerRow { id, truth, mut visits, as_old, code_end } in self.rows {
            let total = visits.len();
            let (codes, exact) = visits.split_at_mut(code_end);
            let code_mask = matched(&truth, codes);
            let exact_mask = matched(&truth, exact);
            visits.sort_unstable();
            visits.dedup();
            eprintln!("PARTNERS {id} {total} {} {as_old} {code_mask} {exact_mask}", visits.len());
        }
    }
}

fn matched(truth: &[i32], visits: &mut [i32]) -> u32 {
    visits.sort_unstable();
    let mut mask = 0;
    for (slot, p) in truth.iter().enumerate() {
        if visits.binary_search(p).is_ok() {
            mask |= 1 << slot;
        }
    }
    mask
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
    fn sampled_visits_match_the_join_across_rounds() {
        let mut trace = Partners::new(4);
        trace.sample(0, vec![1, 2]);
        trace.sample(2, vec![0, 3]);
        let lists = CandidateSets {
            new_indices: vec![0, -1, 1], old_indices: vec![2, 0, 3],
            n_vertices: 1, max_candidates: 3,
        };
        trace.observe(&lists);
        trace.start_exact();
        trace.observe(&lists);
        assert_eq!(trace.rows[0].code_end, 4);
        assert_eq!(trace.rows[1].code_end, 2);
        assert_eq!(matched(&[0, 1, 2], &mut [2, 0, 2]), 5);
        assert_eq!(trace.rows[0].as_old, 2);
        assert_eq!(trace.rows[1].as_old, 4);
        assert_eq!(trace.rows[0].visits, [1, 2, 3, 1].repeat(2));
        assert_eq!(trace.rows[1].visits, [0, 1].repeat(2));
    }

    #[test]
    fn radius_progress_changes_only_the_intended_odds() {
        let mut graph = NeighborHeap::new(3, 2);
        graph.distances.fill(1.0);
        for (policy, expected) in [(Policy::Moving, 1.0), (Policy::Stalled, 4.0), (Policy::Taper, 2.25)] {
            let mut sampler = Sampler {
                policy, scale: 2., counts: vec![0, 0, 0], ..Default::default()
            };
            graph.distances[0] = 1.0;
            sampler.adapt(&graph);
            assert_eq!(sampler.weights(true).key(0, 1.0), 2.0);
            sampler.scale = 2.;
            graph.distances[0] = 0.8;
            graph.distances[4] = f32::INFINITY;
            sampler.adapt(&graph);
            let w = sampler.weights(false);
            assert_eq!(w.key(0, 1.0), expected);
            assert_eq!(w.key(1, 1.0), 2.0);
            assert_eq!(w.key(2, 1.0), 2.0);
        }
    }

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

    #[test]
    fn priorities_keep_orientation_and_use_original_draws() {
        let w = Weights { policy: Policy::Degree, counts: &[2, 6], scale: 2., ..Default::default() };
        let unused = || panic!("degree should not read the distance");
        assert_eq!(w.pair(0, 1, unused, 0.25, 0.375), (2., 1.5));
        let w = Weights { policy: Policy::Direction, scale: 0.25, ..Default::default() };
        assert_eq!(w.pair(0, 1, unused, 0.25, 0.375), (0.25, 0.09375));
        let w = Weights { policy: Policy::Full, factors: &[2., 6.], scale: 2., ..Default::default() };
        assert_eq!(w.pair(0, 1, unused, 0.25, 0.375), (2., 1.5));
    }

    #[test]
    fn online_counts_are_local_and_read_only_on_the_second_pass() {
        let storage = [Mutex::default(), Mutex::default()];
        let w = Weights { policy: Policy::Online, local: &storage, scale: 1., ..Default::default() };
        for (producer, destination) in [(0, 1), (1, 2)] {
            let mut counts = w.producer(producer, true, 3).unwrap();
            let norm = w.normalizer(0, 1, 3);
            assert_eq!(w.online_pair(&mut counts, true, norm, 0, destination, 0.5, 0.25), (0.5, 0.25));
        }
        let mut counts = w.producer(0, false, 3).unwrap();
        assert_eq!(counts.as_slice(), [0, 1, 0]);
        assert_eq!(w.online_pair(&mut counts, false, w.normalizer(1, 3, 3), 1, 0, 0.5, 0.25), (0.25, 0.25));
        assert_eq!(counts.as_slice(), [0, 1, 0]);
        drop(counts);
        assert_eq!(w.producer(0, true, 3).unwrap().as_slice(), [0; 3]);
    }

    #[test]
    fn isolate_new_and_old_degrees() {
        let mut s = Sampler { policy: Policy::DegreeNew, scale: 2., counts: vec![3], ..Default::default() };
        assert_eq!(s.weights(true).key(0, 1.), 5.);
        assert_eq!(s.weights(false).key(0, 1.), 1.);
        s.policy = Policy::DegreeOld;
        assert_eq!(s.weights(true).key(0, 1.), 1.);
        assert_eq!(s.weights(false).key(0, 1.), 5.);
    }

    #[test]
    fn relative_distances_use_the_right_radius_and_bound_odds() {
        let near = Weights {
            policy: Policy::Near, power: 2, factors: &[0.5, 1., 0.], ..Default::default()
        };
        let margin = Weights { policy: Policy::Margin, ..near };
        let bridge = Weights { policy: Policy::Bridge, scale: 2., counts: &[2, 6], ..near };
        assert_eq!(near.pair(0, 1, || 1., 0.25, 0.5), (0.0625, 0.5));
        assert_eq!(margin.pair(0, 1, || 1., 0.25, 0.5), (0.25, 0.125));
        assert_eq!(bridge.pair(0, 1, || 1., 0.25, 0.5), (0.5, 2.));
        assert_eq!(near.pair(0, 2, || -1., 0.25, 0.5), (0.015625, 0.5));
        assert_eq!(near.pair(0, 1, || f32::NAN, 0.25, 0.5), (0.25, 0.5));
    }

    #[test]
    fn opportunity_counts_merge_reciprocal_offers_and_charge_busy_hubs_less() {
        let mut graph = NeighborHeap::new(4, 2);
        graph.indices.copy_from_slice(&[1, 2, 0, -1, 3, -1, -1, -1]);
        let lists = incidence(&graph);
        assert_eq!(lists, [vec![1, 2], vec![0], vec![0, 3], vec![2]]);
        assert_eq!(common(&lists[0], &lists[3]), 1);
        assert_eq!(common(&lists[1], &lists[3]), 0);
        assert_eq!(common(&[1, 3, 5], &[0, 1, 2, 5]), 2);
        assert_eq!(traffic(&graph, 1), [3., 1., 3., 1.]);
        assert_eq!(traffic(&graph, 0), [0.; 4]);
    }
}
