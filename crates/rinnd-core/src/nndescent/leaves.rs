//! RP leaves in one tree form a partition. When that holds we can give
//! a worker every heap row touched by its leaf, including reverse pushes.
use super::{progressive::CodePairs, NeighborHeap, PairSource, RawRows};
use rayon::prelude::*;
use std::ops::Range;

/// Validate the partition before *any* writes. Alternate the mark between
/// trees, since exactly n distinct in-bounds IDs touch every mark once.
fn partitions(leaves: &[&[i32]], n: usize) -> Option<Vec<Range<usize>>> {
    if n == 0 {
        return None;
    }
    let mut seen = vec![false; n];
    let mut mark = true;
    let mut ranges = Vec::new();
    let (mut start, mut count) = (0, 0);
    for (i, leaf) in leaves.iter().enumerate() {
        for &id in *leaf {
            let entry = seen.get_mut(id as usize)?;
            if *entry == mark {
                return None;
            }
            *entry = mark;
        }
        count += leaf.len();
        if count == n {
            ranges.push(start..i + 1);
            start = i + 1;
            count = 0;
            mark = !mark;
        }
    }
    (count == 0).then_some(ranges)
}

pub(super) fn direct(
    graph: &mut NeighborHeap, leaves: &[&[i32]], source: &CodePairs, tile: bool,
) -> bool {
    let Some(trees) = partitions(leaves, graph.n_points) else { return false };
    let slots = graph.n_points.checked_mul(graph.k).expect("heap size overflow");
    assert!(graph.k > 0 && graph.indices.len() == slots
        && graph.distances.len() == slots && graph.flags.len() == slots);
    let rows = RawRows::new(graph);
    for tree in trees {
        leaves[tree].par_chunks(8).for_each(|chunk| {
            for (i, leaf) in chunk.iter().enumerate() {
                if let Some(next) = chunk.get(i + 1) {
                    source.prefetch_points(next);
                }
                source.leaf_pairs(leaf, tile, |p, q, d| {
                    // The bucketed path never emits NaNs. The heap's
                    // >= rejection alone would let one through.
                    if !d.is_nan() {
                        // SAFETY: partitions checked that both endpoints
                        // belong exclusively to this leaf. Rayon finishes
                        // all writes before the next tree starts.
                        unsafe {
                            rows.push(p as usize, q, d);
                            rows.push(q as usize, p, d);
                        }
                    }
                });
            }
        });
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::affine::AffineKind;
    use crate::nndescent::leaf_chunks;

    #[test]
    fn partition_requires_disjoint_complete_trees() {
        assert_eq!(partitions(&[&[2, 0], &[1], &[1], &[0, 2]], 3), Some(vec![0..2, 2..4]));
        for leaves in [
            vec![&[0, 1][..], &[1, 2]],
            vec![&[2, 1, 0], &[0, 0, 2]],
            vec![&[0, 1], &[-1]],
            vec![&[0, 1, 3]],
            vec![&[0, 1, 2], &[0]],
        ] {
            assert!(partitions(&leaves, 3).is_none());
        }
    }

    #[test]
    fn leaf_writers_match_ordered_scalar_pushes() {
        let n = 521usize;
        let dim = 67;
        // Deliberate ties, repeated vectors, irregular leaf boundaries,
        // negative padding, short and oversized leaves.
        let data: Vec<_> = (0..n * dim).map(|i| (i % (29 * dim) % 31) as f32 / 31.0).collect();
        let mut leaves = Vec::new();
        for step in [1, 17, 13] {
            let ids: Vec<_> = (0..n).map(|i| (i * step % n) as i32).collect();
            for chunk in ids.chunks(259) {
                let mut leaf = chunk.to_vec();
                leaf.push(-1);
                leaves.push(leaf);
            }
        }
        for sq4 in [true, false] {
            let mut source = CodePairs::encode(&data, dim, AffineKind::SquaredEuclidean, sq4);
            for size in [17, 256, 259] {
                let chunks = leaf_chunks(&leaves, size);
                let mut expected = NeighborHeap::new(n, 17);
                source.tile_rows = 0;
                for leaf in &chunks {
                    for (i, &id) in leaf.iter().enumerate() {
                        source.distances(id, &leaf[i + 1..], false, |_, q, d| {
                            expected.checked_flagged_push(id as usize, q, d, true);
                            expected.checked_flagged_push(q as usize, id, d, true);
                        });
                    }
                }
                for (rows, workers) in [(0, 2), (2, 1), (4, 4)] {
                    source.tile_rows = rows;
                    let mut actual = NeighborHeap::new(n, 17);
                    let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
                    pool.install(|| assert!(direct(&mut actual, &chunks, &source, true)));
                    assert_eq!(actual.indices, expected.indices);
                    assert_eq!(actual.flags, expected.flags);
                    assert!(actual.distances.iter().zip(&expected.distances)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
    }
}
