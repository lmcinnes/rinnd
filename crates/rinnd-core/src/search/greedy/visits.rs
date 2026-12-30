//! Fixed-work traversal over affine SQ4 and SQ8 codes. The expansion
//! limit is independent of the size of the shortlist for reranking.
use super::{AffineCodes, AffineQuery, SearchGraph, SearchWorkspace};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

#[derive(Clone, Debug, Default)]
pub(super) struct Buffers {
    queue: BinaryHeap<Reverse<u64>>,
    candidates: Vec<u64>,
}

// Sort by finite score, breaking ties by internal ID. Flip the sign
// bit on positive scores and reverse the negative half of the range.
#[inline]
fn key(d: f32, id: i32) -> u64 {
    let bits = d.to_bits();
    let ordered = if bits >> 31 != 0 { !bits } else { bits ^ (1 << 31) };
    (u64::from(ordered) << 32) | u64::from(id as u32)
}

#[inline]
fn distance(key: u64) -> f32 {
    let ordered = (key >> 32) as u32;
    f32::from_bits(if ordered >> 31 == 0 { !ordered } else { ordered ^ (1 << 31) })
}

pub(super) fn traverse(
    query: &AffineQuery,
    codes: &AffineCodes,
    graph: &SearchGraph,
    workspace: &mut SearchWorkspace,
    limit: usize,
    batch: usize,
) {
    let width = workspace.k;
    let keep = limit.max(width);
    let prefetch = workspace.prefetch_lines();
    let SearchWorkspace {
        visits: Buffers { queue, candidates },
        seed_set,
        result_heap,
        visited,
        pending,
        #[cfg(feature = "bench-internals")]
        mips_bound,
        ..
    } = workspace;
    queue.clear();
    candidates.clear();
    result_heap.clear();
    while let Some((d, id)) = seed_set.pop() {
        let v = key(d, id);
        queue.push(Reverse(v));
        candidates.push(v);
    }
    let mut threshold = u64::MAX;
    let mut expanded = 0;
    #[cfg(feature = "bench-internals")]
    let mut scored = 0;
    while expanded < limit && !queue.is_empty() {
        // Take the first step greedily. Then overlap random graph and
        // code loads from several of the best remaining vertices.
        let n = if expanded == 0 { 1 } else { batch.min(limit - expanded).min(queue.len()) };
        let mut group = [0; 32];
        for id in &mut group[..n] {
            *id = queue.pop().unwrap().0 as i32;
            graph.prefetch_search_row(*id);
        }
        expanded += n;
        pending.clear();
        for &vertex in &group[..n] {
            for &id in graph.search_row(vertex as usize) {
                if id >= 0 && !visited.check_and_mark(id) {
                    codes.prefetch(id, prefetch);
                    pending.push(id);
                }
            }
        }
        #[cfg(feature = "bench-internals")]
        {
            scored += pending.len();
        }
        let mut offer = |id: i32, d: f32| {
            let v = key(d, id);
            if v < threshold {
                queue.push(Reverse(v));
                candidates.push(v);
            }
        };
        let mut chunks = pending.chunks_exact(4);
        for chunk in &mut chunks {
            let ids = [chunk[0], chunk[1], chunk[2], chunk[3]];
            let ds = codes.distance_four(query, ids);
            for i in 0..4 {
                offer(ids[i], ds[i]);
            }
        }
        for &id in chunks.remainder() {
            offer(id, codes.distance(query, id));
        }
        // A key worse than keep previously seen keys cannot make either
        // the next limit expansions or the final width results. Tighten
        // periodically instead of maintaining a second heap per offer.
        if candidates.len() >= keep.saturating_mul(2) {
            threshold = *candidates.select_nth_unstable(keep).1;
            candidates.truncate(keep);
        }
    }
    if candidates.len() > width {
        candidates.select_nth_unstable(width);
        candidates.truncate(width);
    }
    for &v in candidates.iter() {
        result_heap.push(distance(v), v as i32);
    }
    #[cfg(feature = "bench-internals")]
    mips_bound.finish_visits(expanded, scored, expanded == limit);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::affine::AffineKind;

    #[test]
    fn periodic_selection_matches_an_unpruned_frontier() {
        let (n, d, degree) = (509, 31, 11);
        let data: Vec<_> = (0..n * d).map(|j| ((j % 751) as f32).sin()).collect();
        let rows: Vec<_> = (0..n * degree)
            .map(|i| {
                let j = i / degree;
                if i % degree == 0 {
                    ((j + 1) % n) as i32
                } else {
                    ((31 * i + 5 * j) % n) as i32
                }
            })
            .collect();
        let graph = SearchGraph::from_dense(&rows, n, degree);
        for (kind, bits) in [AffineKind::Dot, AffineKind::SquaredEuclidean, AffineKind::Mips { norm2: 32.0 }]
            .into_iter()
            .flat_map(|kind| [(kind, 4), (kind, 8)])
        {
            let codes = AffineCodes::encode_bits(&data, d, kind, bits, None);
            let mut q = AffineQuery::default();
            codes.prepare_query(&data[..d], &mut q);
            let mut ws = SearchWorkspace::new(n, 1);
            for (limit, batch, width) in [(1, 4, 2), (8, 1, 20), (63, 4, 17), (128, 8, 40), (n + 1, 32, 31)] {
                ws.reset(n, width);
                let mut seen = vec![false; n];
                let mut all = Vec::new();
                for id in [1, 9, 17, 25, 33] {
                    let value = codes.distance(&q, id);
                    ws.visited.check_and_mark(id);
                    ws.seed_set.push(value, id);
                    all.push((value, id));
                    seen[id as usize] = true;
                }
                traverse(&q, &codes, &graph, &mut ws, limit, batch);
                ws.sort_results();

                // Simple reference. Keep every score, sort the whole queue
                // on each step and score neighbors individually.
                let order = |a: &(f32, i32), b: &(f32, i32)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
                let mut queue = all.clone();
                let mut steps = 0;
                while steps < limit && !queue.is_empty() {
                    queue.sort_unstable_by(order);
                    let take = if steps == 0 { 1 } else { batch.min(limit - steps).min(queue.len()) };
                    let next = queue.drain(..take).collect::<Vec<_>>();
                    steps += take;
                    for (_, v) in next {
                        for &id in graph.search_row(v as usize) {
                            if id >= 0 && !std::mem::replace(&mut seen[id as usize], true) {
                                let value = (codes.distance(&q, id), id);
                                queue.push(value);
                                all.push(value);
                            }
                        }
                    }
                }
                #[cfg(feature = "bench-internals")]
                assert_eq!(ws.mips_bound.counts(), (steps, all.len() - 5, steps == limit));
                all.sort_unstable_by(order);
                all.truncate(width);
                assert_eq!(ws.results, all);
            }
        }
    }

    #[test]
    fn ordered_keys_preserve_signs_ties_and_ids() {
        let mut previous = None;
        for d in [-93.0, -0.0, 0.0, 5.2, 1e6] {
            for id in [0, 1, i32::MAX] {
                let v = key(d, id);
                assert_eq!(distance(v).to_bits(), d.to_bits());
                assert_eq!(v as i32, id);
                assert!(previous.is_none_or(|old| old < v));
                previous = Some(v);
            }
        }
    }
}
