//! Experiments on repeated comparisons across candidate lists.
//!
//! Filter only completed *old* lists. This leaves the RNG, retries, new/new
//! joins and marking of new edges untouched. Even removing an old ID that
//! also occurs in the new list can change results: the surviving comparison
//! can use a different orientation on asymmetric codes, or a different order.
//! Keep all policies confined to benchmark builds.

use super::candidates::contains_candidate;
use super::{CandidateSets, NeighborHeap, Ownership, UpdateRecord};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};

#[inline]
fn mix(x: u32) -> u32 {
    (x ^ (x >> 16)).wrapping_mul(0x9e37_79b1)
}

#[inline]
fn bit(id: i32) -> u64 {
    1 << (mix(id as u32) >> 26)
}

fn signature(row: &[i32]) -> u64 {
    row.iter().filter(|&&x| x >= 0).fold(0, |s, &x| s | bit(x))
}

/// A signature of sources offering a reverse candidate to each destination.
/// It sees incoming edges *before* the priority heap samples them. Old edges
/// to inactive rows are absent because the builder skips them entirely.
#[derive(Default)]
pub(super) struct Incoming {
    reverse: Vec<AtomicU64>,
    proxy: Proxy,
}

fn level() -> u32 {
    let value = std::env::var("RINND_EXPOSURE_LEVEL")
        .map_or(18, |s| s.parse().expect("expected an unsigned level"));
    assert!(value <= 256);
    value
}

fn limit() -> usize {
    std::env::var("RINND_EXPOSURE_ROUNDS")
        .map_or(usize::MAX, |s| s.parse().expect("expected an unsigned round limit"))
}

impl Incoming {
    pub(super) fn prepare(&mut self, n: usize, round: usize) {
        let mode = std::env::var("RINND_EXPOSURE").unwrap_or_default();
        self.proxy.prepare(n, &mode, round);
        let requested = matches!(mode.as_str(), "reverse" | "common" | "both");
        if (requested || !self.proxy.rows.is_empty()) && round > 1 && round <= limit() {
            assert!(
                cfg!(feature = "active-candidates") && n >= 256 && rayon::current_num_threads() > 1
                    && (!cfg!(feature = "blocked-candidates")
                        || std::env::var("RINND_BLOCKED_CANDIDATES").as_deref() == Ok("0")),
                "incoming and proxy sketches require the parallel active builder"
            );
        }
        if !requested || round == 1 || round > limit() {
            self.reverse = Vec::new();
            return;
        }
        self.reverse.clear();
        self.reverse.resize_with(n, || AtomicU64::new(0));
    }

    pub(super) fn finish_bucket(
        &self, graph: &NeighborHeap, start: usize, ids: &mut [i32], width: usize,
        new_rows: Option<&[i32]>,
    ) {
        if !self.proxy.rows.is_empty() {
            match new_rows {
                None => self.proxy.build(graph, start, ids, width),
                Some(new) => self.proxy.prune(start, ids, width, new),
            }
        }
    }

    // Each destination has one writer in each phase. The local producer
    // phase completes before the remote buckets start, and the new pass
    // finishes before the old pass. Relaxed loads/stores give safe shared
    // access without an atomic read-modify-write on every edge.
    #[inline(always)]
    pub(super) fn record(&self, dest: usize, source: usize) {
        if !self.reverse.is_empty() {
            let mask = &self.reverse[dest];
            mask.store(mask.load(Ordering::Relaxed) | bit(source as i32), Ordering::Relaxed);
        }
    }

    #[inline(always)]
    fn row(&self, i: usize) -> u64 {
        self.reverse[i].load(Ordering::Relaxed)
    }
}

/// Use the already sampled union of incoming and outgoing candidates as
/// a proxy for a second neighborhood. Store its occupancy in the top byte
/// so a lookup needs one load and one intersection popcount.
#[derive(Default)]
struct Proxy {
    rows: Vec<AtomicU64>,
    level: u32,
    include_graph: bool,
}

const BINS: u32 = 56;
const LOW: u64 = (1 << BINS) - 1;

#[inline(always)]
fn proxy_bit(id: i32) -> u64 {
    1 << ((mix(id as u32) as u64 * BINS as u64) >> 32)
}

fn proxy_mask(ids: &[i32]) -> u64 {
    ids.iter().fold(0, |mask, &id| mask | if id >= 0 { proxy_bit(id) } else { 0 })
}

impl Proxy {
    fn prepare(&mut self, n: usize, mode: &str, round: usize) {
        if !matches!(mode, "fast" | "blend") || round == 1 || round > limit() {
            self.rows = Vec::new();
            return;
        }
        self.level = level();
        self.include_graph = mode == "blend";
        self.rows.clear();
        self.rows.resize_with(n, || AtomicU64::new(0));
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

#[derive(Clone, Copy, PartialEq)]
enum Method {
    Disjoint,
    Forward,
    Triangle,
    Shared,
    Random,
    Reverse,
    Common,
    Both,
}

pub(super) fn filter(
    graph: &NeighborHeap, mut lists: CandidateSets, round: usize, incoming: &Incoming,
) -> CandidateSets {
    if lists.old_indices.is_empty() || lists.max_candidates == 0 || graph.k == 0 {
        return lists;
    }
    let Ok(mode) = std::env::var("RINND_EXPOSURE") else { return lists };
    if round == 1 || round > limit() {
        return lists;
    }
    let level = level();
    let method = match mode.as_str() {
        "fast" | "blend" => {
            assert!(incoming.proxy.rows.len() == graph.n_points,
                    "the proxy needs the parallel active candidate builder and workspace");
            return lists;
        }
        "disjoint" => Method::Disjoint,
        "forward" => Method::Forward,
        "triangle" => Method::Triangle,
        "shared" => Method::Shared,
        "random" => Method::Random,
        "reverse" => Method::Reverse,
        "common" => Method::Common,
        "both" => Method::Both,
        "anchor" | "adjusted" => {
            assert!(level <= 100);
            anchors(&mut lists, round, level, mode == "adjusted");
            return lists;
        }
        _ => panic!("unknown RINND_EXPOSURE"),
    };
    if matches!(method, Method::Reverse | Method::Common | Method::Both) {
        assert!(
            incoming.reverse.len() == graph.n_points,
            "reverse signatures require the parallel active candidate builder and workspace",
        );
    }
    controls(graph, &mut lists, round, level, method, incoming);
    lists
}

// Excess common bits over the overlap expected at these occupancies.
// Divide by 64 for bits, by 16 for quarter bits.
#[inline]
fn support(a: u64, b: u64) -> u32 {
    ((a & b).count_ones() * 64).saturating_sub(a.count_ones() * b.count_ones())
}

fn controls(
    graph: &NeighborHeap, lists: &mut CandidateSets, round: usize, level: u32,
    method: Method, incoming: &Incoming,
) {
    let sketches: Vec<u64> = if matches!(method, Method::Triangle | Method::Shared | Method::Both) {
        graph.indices.par_chunks_exact(graph.k).map(signature).collect()
    } else {
        Vec::new()
    };
    let width = lists.max_candidates;
    lists.old_indices.par_chunks_exact_mut(width)
        .zip(lists.new_indices.par_chunks_exact(width))
        .zip(graph.indices.par_chunks_exact(graph.k))
        .enumerate()
        .with_min_len(256)
        .for_each(|(h, ((old, new), neighbors))| {
            let mask = signature(new);
            if mask == 0 {
                return;
            }
            let context = match method {
                Method::Forward => signature(neighbors),
                Method::Shared => sketches[h],
                Method::Common => incoming.row(h),
                _ => mask,
            };
            let mut kept = 0;
            for i in 0..width {
                let q = old[i];
                if q < 0 || (mask & bit(q) != 0 && contains_candidate::<true>(new, q)) {
                    continue;
                }
                let drop = match method {
                    Method::Forward | Method::Random => {
                        let rank = mix(mix(h as u32) ^ mix(q as u32) ^ round as u32) >> 24;
                        rank < level && (method == Method::Random
                            || (context & bit(q) != 0 && contains_candidate::<true>(neighbors, q)))
                    }
                    Method::Triangle | Method::Shared => {
                        support(context, sketches[q as usize]) >= level * 16
                    }
                    Method::Reverse | Method::Common => {
                        support(context, incoming.row(q as usize)) >= level * 16
                    }
                    Method::Both => {
                        let forward = support(context, sketches[q as usize]);
                        let reverse = support(context, incoming.row(q as usize));
                        forward.max(reverse) >= level * 16
                    }
                    Method::Disjoint => false,
                };
                old[kept] = q;
                kept += (!drop) as usize;
            }
            old[kept..].fill(-1);
        });
}

fn anchor(h: usize, round: usize) -> bool {
    mix((h as u32).wrapping_add((round as u32).wrapping_mul(0x85eb_ca6b))) >> 29 == 0
}

// A quarter of point IDs, mapped to 64 bins. Sampling is by ID so an
// endpoint is either always represented or never represented this round.
fn partners(new: &[i32], round: usize) -> u64 {
    let salt = (round as u32).wrapping_mul(0x9e37_79b9);
    new.iter().fold(0u64, |mask, &p| {
        let h = mix((p as u32) ^ salt) >> 24;
        mask | (u64::from(p >= 0 && h < 64) << (h & 63))
    })
}

fn anchors(lists: &mut CandidateSets, round: usize, level: u32, corrected: bool) {
    let width = lists.max_candidates;
    let seen: Vec<_> = (0..lists.n_vertices).map(|_| AtomicU64::new(0)).collect();

    // Keep every anchor join. Each candidate q here will be compared to
    // every new candidate p (except itself), regardless of q's own status.
    // OR is commutative. The barrier separates all writes from all reads.
    lists.new_indices.par_chunks_exact(width)
        .zip(lists.old_indices.par_chunks_exact(width))
        .enumerate()
        .with_min_len(256)
        .for_each(|(h, (new, old))| {
            if anchor(h, round) {
                let witness = partners(new, round);
                if witness != 0 {
                    for &q in new.iter().chain(old) {
                        if q >= 0 {
                            seen[q as usize].fetch_or(witness, Ordering::Relaxed);
                        }
                    }
                }
            }
        });
    lists.old_indices.par_chunks_exact_mut(width)
        .zip(lists.new_indices.par_chunks_exact(width))
        .enumerate()
        .with_min_len(256)
        .for_each(|(h, (old, new))| {
            let sampled = partners(new, round);
            let n = sampled.count_ones();
            let prune = !anchor(h, round) && n >= 3;
            let mask = signature(new);
            if mask == 0 { return; }
            let mut kept = 0;
            for i in 0..width {
                let q = old[i];
                if q < 0 { continue; }
                let mut drop = mask & bit(q) != 0 && contains_candidate::<true>(new, q);
                if prune {
                    let exposure = seen[q as usize].load(Ordering::Relaxed);
                    let missed = (sampled & !exposure).count_ones();
                    drop |= if corrected {
                        let spare = exposure.count_zeros();
                        spare >= 8 && missed * 6400 <= (100 - level) * spare * n
                    } else {
                        missed * 100 <= (100 - level) * n
                    };
                }
                old[kept] = q;
                kept += (!drop) as usize;
            }
            old[kept..].fill(-1);
        });
}

// Sample targets once, then retain all occurrences of each directed pair,
// including occurrences where the other endpoint came first. Sorting is
// diagnostic only. Never time a build with this observer turned on.
fn sampled(id: i32) -> bool {
    // Independent of the bit used to estimate overlap in the filters.
    let x = (id as u32).wrapping_mul(0x85eb_ca6b);
    (x ^ (x >> 13)).wrapping_mul(0xc2b2_ae35) >> 24 == 0
}

fn key(p: i32, q: i32) -> u64 {
    (p as u64) << 32 | q as u64
}

#[derive(Default)]
pub(super) struct Audit {
    comparisons: Vec<(u64, u32)>,
    offers: Vec<u64>,
    present: Vec<u64>,
}

impl Audit {
    pub(super) fn start(graph: &NeighborHeap, lists: &CandidateSets) -> Option<Self> {
        if std::env::var("RINND_EXPOSURE_AUDIT").as_deref() != Ok("1") {
            return None;
        }
        Some(Self::collect(graph, lists))
    }

    fn collect(graph: &NeighborHeap, lists: &CandidateSets) -> Self {
        let mut a = Self::default();
        for h in 0..lists.n_vertices {
            let new = lists.get_new(h);
            let old = lists.get_old(h);
            if sampled(h as i32) {
                for &q in &graph.indices[h * graph.k..(h + 1) * graph.k] {
                    if q >= 0 {
                        a.present.push(key(h as i32, q));
                    }
                }
            }
            for (targets, extra) in [(new, old), (old, &[][..])] {
                for &p in targets {
                    if p < 0 || !sampled(p) {
                        continue;
                    }
                    for &q in new.iter().chain(extra) {
                        if q >= 0 && q != p {
                            a.comparisons.push((key(p, q), h as u32));
                        }
                    }
                }
            }
        }
        a
    }

    pub(super) fn observe<R: UpdateRecord>(
        &mut self, buckets: &[Vec<Vec<R>>], start: usize, lists: &CandidateSets, ownership: Ownership,
    ) {
        // A shared local record offers both directions. Cross-owner copies
        // only offer the direction owned by this bucket. !q is one-sided.
        for producer in buckets {
            for (owner, records) in producer.iter().enumerate() {
                for &record in records {
                    let u = record.decode(lists, start);
                    let p = u.point;
                    let q = if u.neighbor < 0 { !u.neighbor } else { u.neighbor };
                    if sampled(p) && ownership.owns(owner, p as usize) {
                        self.offers.push(key(p, q));
                    }
                    if u.neighbor >= 0 && sampled(q) && ownership.owns(owner, q as usize) {
                        self.offers.push(key(q, p));
                    }
                }
            }
        }
    }

    fn counts(mut self) -> [usize; 6] {
        self.comparisons.sort_unstable();
        self.offers.sort_unstable();
        self.present.sort_unstable();
        let comparisons = self.comparisons.len();
        self.comparisons.dedup();
        let hubs = self.comparisons.len();
        self.comparisons.dedup_by_key(|e| e.0);
        let offers = self.offers.len();
        self.offers.dedup();
        let present = self.offers.iter().filter(|x| self.present.binary_search(x).is_ok()).count();
        [comparisons, hubs, self.comparisons.len(), offers, self.offers.len(), present]
    }

    pub(super) fn finish(self) {
        let [comparisons, hubs, pairs, offers, unique, present] = self.counts();
        eprintln!("EXPOSURE {comparisons} {hubs} {pairs} {offers} {unique} {present}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::PotentialUpdate;

    fn lists(n: usize, k: usize) -> CandidateSets {
        CandidateSets {
            n_vertices: n,
            max_candidates: k,
            new_indices: vec![-1; n * k],
            old_indices: vec![-1; n * k],
        }
    }

    #[cfg(all(feature = "active-candidates", not(feature = "blocked-candidates")))]
    #[test]
    fn reverse_sketch_matches_materialized_transpose_before_sampling() {
        use super::super::candidates::CandidateWorkspace;
        use crate::rng::FastRng;

        // Exercise both the small buckets and cache-blocked offsets.
        for n in [512, 12_323] {
            rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap().install(|| {
                let mut graph = NeighborHeap::new(n, 8);
                for p in 0..n {
                    for i in 0..8 {
                        let q = (p + 1 + i * 113) % n;
                        graph.checked_flagged_push(p, q as i32, i as f32, i == 0 && p % 3 == 0);
                    }
                }
                let original = graph.clone();
                let mut workspace = CandidateWorkspace::default();
                workspace.incoming.reverse.resize_with(n, || AtomicU64::new(0));
                let (c, _) = CandidateSets::build_from_graph_reusing(
                    &mut graph, 3, &mut FastRng::new(7), &mut workspace, 0.0, false, false,
                );
                let mut exact = vec![0; n];
                for (i, &q) in original.indices.iter().enumerate() {
                    let q = q as usize;
                    if original.flags[i] != 0 || c.get_new(q).iter().any(|&p| p >= 0) {
                        exact[q] |= bit((i / original.k) as i32);
                    }
                }
                for (q, mask) in exact.into_iter().enumerate() {
                    assert_eq!(workspace.incoming.row(q), mask);
                }
            });
        }
    }

    #[test]
    fn one_word_proxy_matches_explicit_sampled_sets() {
        let n = 271;
        let k = 19;
        let mut graph = NeighborHeap::new(n, k);
        let mut c = lists(n, k);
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
            let proxy = Proxy {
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

    #[test]
    fn disjoint_preserves_partner_set_and_checks_collisions() {
        let mut c = lists(128, 4);
        let collision = (2..128).find(|&i| bit(i) == bit(0)).unwrap();
        c.new_indices[..4].copy_from_slice(&[0, -1, 1, -1]);
        c.old_indices[..4].copy_from_slice(&[1, collision, -1, 0]);
        let unique = c.distinct_join_pairs();
        controls(&NeighborHeap::new(128, 4), &mut c, 2, 0, Method::Disjoint, &Incoming::default());
        assert_eq!(c.get_old(0), &[collision, -1, -1, -1]);
        assert_eq!(c.get_new(0), &[0, -1, 1, -1]);
        assert_eq!(c.distinct_join_pairs(), unique);
    }

    #[test]
    fn only_drop_on_non_anchor_rows_with_enough_evidence() {
        let round = 2;
        let mut c = lists(4096, 8);
        let first = (0..32).find(|&h| anchor(h, round)).unwrap();
        let second = (3000..3100).find(|&h| !anchor(h, round)).unwrap();
        let sparse = (1000..1100).find(|&h| !anchor(h, round)).unwrap();
        let points: Vec<_> = (100..512).filter(|&i| partners(&[i], round) != 0).take(8).collect();
        assert!(partners(&points, round).count_ones() >= 3);
        for h in [first, second] {
            c.new_indices[h * 8..h * 8 + 8].copy_from_slice(&points);
            c.old_indices[h * 8] = 91;
        }
        c.old_indices[second * 8 + 5] = 92;
        c.new_indices[sparse * 8] = points[0];
        c.old_indices[sparse * 8] = 91;
        let run = |threads| {
            let mut result = c.clone();
            rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
                .install(|| anchors(&mut result, round, 100, false));
            result
        };
        let filtered = run(4);
        assert_eq!(filtered.old_indices, run(1).old_indices);
        assert_eq!(filtered.new_indices, c.new_indices);
        assert_eq!(filtered.get_old(first)[0], 91);
        assert_eq!(filtered.get_old(second), &[92, -1, -1, -1, -1, -1, -1, -1]);
        assert_eq!(filtered.get_old(sparse)[0], 91);
        assert_eq!(filtered.distinct_join_pairs(), c.distinct_join_pairs());
    }

    #[test]
    fn count_same_hub_repeats_cross_hub_repeats_and_directed_offers_separately() {
        // Only vertex zero is sampled. (0,1) occurs twice at 2 and once
        // at 3. (0,4) appears just at 3. Suppress the self-comparison.
        let mut c = lists(5, 2);
        c.new_indices[4..8].copy_from_slice(&[0, 1, 0, -1]);
        c.old_indices[4..8].copy_from_slice(&[1, -1, 1, 4]);
        let mut graph = NeighborHeap::new(5, 2);
        graph.indices[0] = 1;
        let mut a = Audit::collect(&graph, &c);
        let offer = |point, neighbor| PotentialUpdate { point, neighbor, distance: 0.25 };
        let buckets = [vec![
            vec![offer(1, 0), offer(0, !1), offer(0, 4), offer(1, !0)],
            vec![offer(0, 4)],
        ]];
        a.observe(&buckets, 0, &c, Ownership::new(5, 2, false));
        assert_eq!(a.counts(), [4, 3, 2, 3, 2, 1]);
    }
}
