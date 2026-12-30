//! Diversify and symmetrize into wide CSR without constructing a resident
//! SearchGraph or its padded adjacency. Forward and reverse edges live in
//! private scratch files. Store positions into the immutable input graph so
//! 64-bit IDs need no extra scratch space for distances.

use crate::storage::{scratch, Writer};
use crate::{invalid, require, IndexInfo, Metric};
use rayon::prelude::*;
use std::io;
use std::path::Path;

#[derive(Clone, Copy)]
struct Edge {
    id: usize,
    distance: f32,
}

pub(crate) fn validate<I: Copy + Into<i64> + PartialEq>(
    info: &IndexInfo,
    ids: &[I],
    distances: &[f32],
) -> io::Result<()> {
    let k = info.neighbors;
    for (i, (row, dist)) in ids
        .chunks_exact(k)
        .zip(distances.chunks_exact(k))
        .enumerate()
    {
        let mut last = 0.;
        for (j, (&id, &d)) in row.iter().zip(dist).enumerate() {
            let index = id.into();
            let valid = if index == -1 {
                d == f32::INFINITY
            } else {
                (index as usize) < info.rows
                    && index as usize != i
                    && d.is_finite()
                    && d >= last
                    && !row[..j].contains(&id)
            };
            if !valid {
                return Err(invalid(format!(
                    "invalid neighbor or squared distance at ({i}, {j})"
                )));
            }
            last = d;
        }
    }
    Ok(())
}

pub(crate) fn prepare(
    dir: &Path,
    info: &mut IndexInfo,
    ids: &[i32],
    distances: &[f32],
    data: &[f32],
    order: &[i32],
) -> io::Result<()> {
    let mut map = scratch(dir, size_of::<usize>() * ids.len())?;
    let forward = bytemuck::cast_slice_mut(&mut map);
    diversify(info, ids, distances, data, 0, forward);
    finish(dir, info, ids, distances, forward, Order::Tree(order), true)
}

const EMPTY: usize = usize::MAX;

pub(crate) fn degree_cap(k: usize) -> usize {
    (3 * k).div_ceil(2)
}

fn weight(metric: Metric, d: f32) -> f32 {
    if metric == Metric::Cosine {
        d * 0.5
    } else {
        d
    }
}

/// Same relative-neighborhood test as RINND with probability and relaxation
/// both 1. Both input formats store squared L2 internally for all metrics.
pub(crate) fn diversify<I: Copy + Into<i64> + Sync>(
    info: &IndexInfo,
    ids: &[I],
    distances: &[f32],
    data: &[f32],
    start: usize,
    forward: &mut [usize],
) {
    let (k, d, metric) = (info.neighbors, info.dim, info.metric);
    let row = |j: usize| {
        let a = ids[j].into() as usize * d;
        &data[a..a + d]
    };
    forward
        .par_chunks_exact_mut(k)
        .enumerate()
        .for_each(|(i, out)| {
            let mut kept = 0;
            let base = (start + i) * k;
            for j in base..base + k {
                if ids[j].into() < 0 {
                    break;
                }
                let distance = weight(metric, distances[j]);
                if out[..kept].iter().any(|&t| {
                    weight(metric, distances[t]) > f32::MIN_POSITIVE
                        && metric.distance(row(t), row(j)) < distance
                }) {
                    continue;
                }
                out[kept] = j;
                kept += 1;
            }
            out[..kept].sort_unstable_by_key(|&j| ids[j].into());
            out[kept..].fill(EMPTY);
        });
}

#[derive(Clone, Copy)]
pub(crate) enum Order<'a> {
    Original,
    Tree(&'a [i32]),
    Chain {
        logical: &'a [u64],
        physical: &'a [usize],
    },
}

/// Build the transpose on disk. Prune and break ties in logical ID space
/// before translating destinations to physical rows.
pub(crate) fn finish<I: Copy + Into<i64>>(
    dir: &Path,
    info: &mut IndexInfo,
    ids: &[I],
    distances: &[f32],
    forward: &[usize],
    order: Order<'_>,
    compact: bool,
) -> io::Result<()> {
    let (n, k, metric) = (info.rows, info.neighbors, info.metric);
    let mut offset_map = scratch(dir, (n + 1) * size_of::<usize>())?;
    let offsets: &mut [usize] = bytemuck::cast_slice_mut(&mut offset_map);
    let dest = |j: usize| ids[j].into() as usize;
    let score = |j: usize| weight(metric, distances[j]);
    let mut min = f32::INFINITY;
    for &j in forward.iter().filter(|&&j| j != EMPTY) {
        offsets[dest(j) + 1] += 1;
        let distance = score(j);
        min = min.min(if distance == 0. {
            f32::EPSILON
        } else {
            distance
        });
    }
    require(min.is_finite(), "graph has no valid edges")?;
    // The traversal bound must use the same units as the code scorer.
    // PQ uses squared L2 even for normalized cosine vectors.
    info.min_distance = if info.quantization.parts().is_some() && metric == Metric::Cosine {
        2. * min
    } else {
        min
    };
    let mut total = 0;
    for bucket in &mut offsets[1..] {
        let count = *bucket;
        *bucket = total;
        total += count;
    }
    let mut reverse_map = scratch(dir, total * size_of::<usize>())?;
    let reverse: &mut [usize] = bytemuck::cast_slice_mut(&mut reverse_map);
    // Scatter in source ID order. The cursors finish as CSR offsets.
    for &j in forward.iter().filter(|&&j| j != EMPTY) {
        let cursor = &mut offsets[dest(j) + 1];
        reverse[*cursor] = j;
        *cursor += 1;
    }
    let mut inverse = Vec::new();
    if let Order::Tree(order) = order {
        inverse.resize(n, 0u32);
        for (physical, &logical) in order.iter().enumerate() {
            inverse[logical as usize] = physical as u32;
        }
    }
    require(
        !compact || n <= u32::MAX as usize,
        "local graph ID exceeds u32",
    )?;
    let mut ptr = Writer::new(dir, "indptr.u64")?;
    let mut dst = Writer::new(
        dir,
        if compact {
            "neighbors.u32"
        } else {
            "neighbors.u64"
        },
    )?;
    let cap = degree_cap(k);
    let mut merged = Vec::with_capacity(2 * cap);
    let mut remapped = Vec::with_capacity(cap);
    let mut wide = Vec::with_capacity(cap);
    let mut edges = 0u64;
    ptr.append(&[edges])?;
    for physical in 0..n {
        let i = match order {
            Order::Original => physical,
            Order::Tree(ids) => ids[physical] as usize,
            Order::Chain { logical, .. } => logical[physical] as usize,
        };
        let fwd = forward[i * k..(i + 1) * k]
            .iter()
            .take_while(|&&j| j != EMPTY)
            .map(|&j| Edge {
                id: dest(j),
                distance: score(j),
            });
        let rev = reverse[offsets[i]..offsets[i + 1]].iter().map(|&j| Edge {
            id: j / k,
            distance: score(j),
        });
        union(fwd, rev, cap, &mut merged);
        let target = |e: &Edge| match order {
            Order::Tree(_) => inverse[e.id] as usize,
            Order::Chain { physical, .. } => physical[e.id],
            Order::Original => e.id,
        };
        if compact {
            remapped.clear();
            remapped.extend(merged.iter().map(|e| target(e) as u32));
            dst.append(&remapped)?;
        } else {
            wide.clear();
            wide.extend(merged.iter().map(|e| target(e) as u64));
            dst.append(&wide)?;
        }
        edges += merged.len() as u64;
        ptr.append(&[edges])?;
    }
    info.edges = edges as usize;
    ptr.finish(&mut info.files)?;
    dst.finish(&mut info.files)
}

fn prune(edges: &mut Vec<Edge>, cap: usize) {
    if edges.len() > cap {
        edges.select_nth_unstable_by(cap, |a, b| {
            a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id))
        });
        edges.truncate(cap);
    }
}

// Both streams are in original ID order. Take the maximum duplicate weight
// before pruning. Periodic selection bounds memory even for a huge hub.
fn union(
    forward: impl Iterator<Item = Edge>,
    reverse: impl Iterator<Item = Edge>,
    cap: usize,
    out: &mut Vec<Edge>,
) {
    out.clear();
    let mut f = forward.peekable();
    for edge in reverse {
        while f.peek().is_some_and(|e| e.id < edge.id) {
            out.push(f.next().unwrap());
        }
        let mut e = edge;
        if let Some(other) = f.next_if(|v| v.id == edge.id) {
            e.distance = e.distance.max(other.distance);
        }
        out.push(e);
        if out.len() >= 2 * cap {
            prune(out, cap);
        }
    }
    out.extend(f);
    prune(out, cap);
    out.sort_unstable_by_key(|e| e.id);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn high_degree_hub_prunes_after_combining_duplicate_weights() {
        let forward = [
            Edge {
                id: 42,
                distance: 0.,
            },
            Edge {
                id: 1000,
                distance: 1.,
            },
        ];
        let reverse: Vec<_> = (0..1000)
            .map(|id| Edge {
                id,
                distance: (1000 - id) as f32,
            })
            .collect();
        let mut result = Vec::new();
        union(forward.into_iter(), reverse.into_iter(), 3, &mut result);
        assert_eq!(
            result.iter().map(|e| e.id).collect::<Vec<_>>(),
            [998, 999, 1000]
        );
        assert!(result.capacity() < 32);
    }
}
