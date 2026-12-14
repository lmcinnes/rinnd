//! Experimental hierarchical e-means partition for graph initialization.
//! A split fits prototypes on mini-batches, then assigns the whole node once.
//! Only the leaf member lists survive. See the graph_bench example.

use super::NNDescentParams;
use crate::distance::{Distance, SquaredEuclidean};
use crate::rng::FastRng;
use rayon::prelude::*;

pub(super) fn option(key: &str, default: usize) -> usize {
    std::env::var(key).map_or(default, |v| v.parse().expect("expected an unsigned integer"))
}

pub(super) fn partition(data: &[f32], dim: usize, params: &NNDescentParams, rng: FastRng) -> Vec<Vec<i32>> {
    Partition {
        data,
        dim,
        leaf_size: params.leaf_size.max(1),
        angular: params.angular,
        steps: option("RINND_EMEANS_STEPS", 4),
    }.split((0..(data.len() / dim) as i32).collect(), params.max_depth, rng)
}

struct Partition<'a> {
    data: &'a [f32],
    dim: usize,
    leaf_size: usize,
    angular: bool,
    steps: usize,
}

fn normalize(row: &mut [f32]) {
    let norm = row.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        row.iter_mut().for_each(|x| *x /= norm);
    }
}

impl Partition<'_> {
    fn row(&self, id: i32) -> &[f32] {
        let start = id as usize * self.dim;
        &self.data[start..start + self.dim]
    }

    fn closest(&self, centers: &[f32], id: i32) -> usize {
        let query = self.row(id);
        let mut best = (f32::INFINITY, 0);
        for (i, group) in centers.chunks_exact(self.dim * 4).enumerate() {
            let distances = SquaredEuclidean.distance_four(query,
                std::array::from_fn(|j| &group[j*self.dim..(j+1)*self.dim]));
            for (j, &d) in distances.iter().enumerate() {
                if d < best.0 {
                    best = (d, 4*i + j);
                }
            }
        }
        best.1
    }

    fn fit(&self, ids: &[i32], k: usize, rng: &mut FastRng) -> Vec<f32> {
        let mut centers = Vec::with_capacity(k*self.dim);
        for &id in &ids[..k] {
            centers.extend_from_slice(self.row(id));
        }
        if self.angular {
            centers.chunks_exact_mut(self.dim).for_each(normalize);
        }
        // Exponentially decay both the sums and masses. Freeze the centers
        // within a batch so assignments don't depend on the order of updates.
        let mut sums = centers.clone();
        let mut masses = vec![1f32; k];
        for _ in 0..self.steps {
            sums.iter_mut().for_each(|x| *x *= 0.75);
            masses.iter_mut().for_each(|x| *x *= 0.75);
            for _ in 0..8*k {
                let id = ids[rng.next_index(ids.len())];
                let i = self.closest(&centers, id);
                let dst = &mut sums[i*self.dim..(i+1)*self.dim];
                masses[i] += 1.0;
                if self.angular {
                    let row = self.row(id);
                    let norm = row.iter().map(|x| x*x).sum::<f32>().sqrt();
                    if norm > 0.0 {
                        for (s, &x) in dst.iter_mut().zip(row) { *s += x / norm; }
                    }
                } else {
                    for (s, &x) in dst.iter_mut().zip(self.row(id)) { *s += x; }
                }
            }
            for (i, row) in centers.chunks_exact_mut(self.dim).enumerate() {
                row.copy_from_slice(&sums[i*self.dim..(i+1)*self.dim]);
                if self.angular {
                    normalize(row);
                } else if masses[i] > 0.0 {
                    let scale = masses[i].recip();
                    row.iter_mut().for_each(|x| *x *= scale);
                }
            }
        }
        centers
    }

    fn split(&self, mut ids: Vec<i32>, depth: usize, mut rng: FastRng) -> Vec<Vec<i32>> {
        let n = ids.len();
        if n <= self.leaf_size { return vec![ids]; }
        let fallback = |ids: &[i32]| ids.chunks(self.leaf_size).map(<[i32]>::to_vec).collect();
        if depth == 0 || n < 4 { return fallback(&ids); }

        let k = n.div_ceil(self.leaf_size).next_multiple_of(4).min(16).min(n/4*4);
        for i in 0..k {
            ids.swap(i, i + rng.next_index(n - i));
        }
        let centers = self.fit(&ids, k, &mut rng);
        let assign = |&id: &i32| self.closest(&centers, id) as u8;
        let labels: Vec<_> = if n >= 4096 {
            ids.par_iter().with_min_len(512).map(assign).collect()
        } else {
            ids.iter().map(assign).collect()
        };
        let mut groups = vec![Vec::new(); k];
        for (label, &id) in labels.into_iter().zip(&ids) {
            groups[label as usize].push(id);
        }
        // Identical points and highly skewed centers must still make progress.
        if groups.iter().any(|g| g.len() > n - n.div_ceil(32)) { return fallback(&ids); }
        drop(ids);
        let children: Vec<_> = groups.into_iter().filter(|g| !g.is_empty())
            .map(|g| (g, rng.fork())).collect();
        let recurse = |(group, rng)| self.split(group, depth - 1, rng);
        if n >= 2048 {
            // Indexed collection keeps tree order stable across worker counts.
            children.into_par_iter().map(recurse).collect::<Vec<_>>().into_iter().flatten().collect()
        } else {
            children.into_iter().flat_map(recurse).collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stable_complete_bounded_leaves() {
        let mut rng = FastRng::new(42);
        let mut data: Vec<_> = (0..4097*7).map(|_| rng.next_float()).collect();
        for angular in [false, true] {
            for steps in [0, 4] {
                let p = Partition { data: &data, dim: 7, angular, steps, leaf_size: 29 };
                let run = |threads| rayon::ThreadPoolBuilder::new().num_threads(threads)
                    .build().unwrap().install(|| p.split((0..4097).collect(), 10, FastRng::new(11)));
                let a = run(1);
                assert_eq!(a, run(3));
                assert!(a.iter().all(|g| (1..=29).contains(&g.len())));
                let mut ids: Vec<i32> = a.into_iter().flatten().collect();
                ids.sort_unstable();
                assert_eq!(ids, (0..4097).collect::<Vec<i32>>());
            }
            data.fill(0.0);
        }
    }
}
