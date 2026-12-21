//! Flat e-means and the capped spill objective used by PyNNDescent coarse.py.
//! Keep reductions in row order so worker scheduling cannot change the model.
use super::{Plan, Rows};
use crate::require;
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use rinnd_core::distance::{Distance, SquaredEuclidean};
use std::io;

pub(super) struct Router {
    pub centers: Vec<f32>,
    pub offsets: Vec<f32>,
}

// E-means batch and peak step laws (equations 7 and 6).
pub(super) fn batch_size(n: usize, k: usize, epochs: usize) -> usize {
    let scale = if n <= 2_000_000 { 0.035 } else { 0.0044 };
    let b = scale * (k as f64).powf(0.13) * (n as f64).powf(0.88) * (epochs as f64).powf(0.81);
    (b.max(1.).log2().round().exp2() as usize).max(256).min(n)
}

fn schedule(progress: f64) -> f64 {
    0.55 + 0.45 * (std::f64::consts::PI * progress).cos()
}

// No row-by-cluster score matrix for training or the full assignment pass.
fn distances(row: &[f32], centers: &[f32], mut visit: impl FnMut(usize, f32)) {
    let d = row.len();
    let mut tiles = centers.chunks_exact(4 * d);
    for (i, tile) in tiles.by_ref().enumerate() {
        let scores =
            SquaredEuclidean.distance_four(row, std::array::from_fn(|j| &tile[j * d..(j + 1) * d]));
        for (j, score) in scores.into_iter().enumerate() {
            visit(4 * i + j, score);
        }
    }
    let start = (centers.len() - tiles.remainder().len()) / d;
    for (i, center) in tiles.remainder().chunks_exact(d).enumerate() {
        visit(start + i, SquaredEuclidean.distance(row, center));
    }
}

#[derive(Default, Clone, Copy)]
struct Mass {
    count: f64,
    error: f64,
    last: usize,
    batch: usize,
    batch_error: f64,
}

pub(super) fn train(rows: &Rows<'_>, plan: &Plan) -> io::Result<(Vec<f32>, Vec<usize>)> {
    let c = &plan.cfg;
    let (n, k, d, b) = (c.sample_size, c.n_clusters, c.dim, plan.batch_size);
    let mut rng = ChaCha8Rng::seed_from_u64(c.seed);
    // Uniform reservoir without an N-row permutation.
    let mut sample: Vec<usize> = (0..n).collect();
    for i in n..c.rows {
        let j = rng.gen_range(0..=i);
        if j < n {
            sample[j] = i;
        }
    }
    sample.shuffle(&mut rng);
    let mut centers = vec![0.; k * d];
    rows.gather(&sample[..k], &mut centers)?;
    let mut mass = vec![
        Mass {
            count: 1e-10,
            ..Mass::default()
        };
        k
    ];
    let mut sums: Vec<f64> = centers.iter().map(|&x| x as f64 * 1e-10).collect();
    let mut last = vec![0.; k * d];
    let mut batch_sums = vec![0.; k * d];
    let mut batch = vec![0.; b * d];
    let mut nearest = vec![(0usize, 0f32); b];
    let peak = (0.824
        * (k as f64).powf(-0.46)
        * (b as f64).powf(0.90)
        * (n as f64).powf(-0.45)
        * (c.epochs as f64).powf(-0.11))
    .min(1.);
    let steps = n.div_ceil(b) as f64 * c.epochs as f64;
    let mut step = 0;
    for epoch in 0..c.epochs {
        let final_epoch = epoch + 1 == c.epochs;
        sample.shuffle(&mut rng);
        for ids in sample.chunks(b) {
            let batch = &mut batch[..ids.len() * d];
            let nearest = &mut nearest[..ids.len()];
            rows.gather(ids, batch)?;
            nearest
                .par_iter_mut()
                .zip(batch.par_chunks_exact(d))
                .for_each(|(best, row)| {
                    *best = (0, f32::INFINITY);
                    distances(row, &centers, |j, score| {
                        if score < best.1 {
                            *best = (j, score);
                        }
                    });
                });
            batch_sums.fill(0.);
            for (&(j, error), row) in nearest.iter().zip(batch.chunks_exact(d)) {
                mass[j].batch += 1;
                mass[j].batch_error += error as f64;
                for (sum, &x) in batch_sums[j * d..(j + 1) * d].iter_mut().zip(row) {
                    *sum += x as f64;
                }
            }
            let alpha = peak * schedule(step as f64 / steps);
            for (j, m) in mass.iter_mut().enumerate() {
                m.error = (1. - alpha) * m.error + alpha * m.batch_error;
                m.count = (1. - alpha) * m.count + alpha * m.batch as f64;
                if final_epoch {
                    m.last += m.batch;
                }
                for i in j * d..(j + 1) * d {
                    sums[i] = if m.count == 0. {
                        centers[i] as f64 * 1e-10
                    } else {
                        (1. - alpha) * sums[i] + alpha * batch_sums[i]
                    };
                    if final_epoch {
                        last[i] += batch_sums[i];
                    }
                }
                if m.count == 0. {
                    m.count = 1e-10;
                }
            }
            step += 1;
            // Every fifth step, split the highest-error cluster to revive
            // underused centers. Leave final-epoch means undisturbed.
            if step % 5 == 0 && (!final_epoch || c.epochs == 1) {
                let limit = mass.iter().map(|m| m.count).sum::<f64>() * 0.1 / k as f64;
                for j in 0..k {
                    if mass[j].count >= limit {
                        continue;
                    }
                    let donor = (0..k)
                        .rev()
                        .max_by(|&a, &b| mass[a].error.total_cmp(&mass[b].error))
                        .unwrap();
                    if j == donor || mass[donor].batch == 0 {
                        continue;
                    }
                    let choice = rng.gen_range(0..mass[donor].batch);
                    let (i, _) = nearest
                        .iter()
                        .enumerate()
                        .filter(|(_, pair)| pair.0 == donor)
                        .nth(choice)
                        .unwrap();
                    mass[donor].count *= 0.5;
                    mass[donor].error *= 0.5;
                    mass[j].count = mass[donor].count;
                    mass[j].error = mass[donor].error;
                    mass[j].last = 0;
                    for col in 0..d {
                        sums[donor * d + col] *= 0.5;
                        sums[j * d + col] = batch[i * d + col] as f64 * mass[j].count;
                        last[j * d + col] = 0.;
                    }
                }
            }
            for (j, m) in mass.iter_mut().enumerate() {
                for i in j * d..(j + 1) * d {
                    centers[i] = (sums[i] / m.count) as f32;
                }
                m.batch = 0;
                m.batch_error = 0.;
            }
        }
    }
    for (j, m) in mass.iter().enumerate() {
        if m.last > 0 {
            for i in j * d..(j + 1) * d {
                centers[i] = (last[i] / m.last as f64) as f32;
            }
        }
    }
    sample.shuffle(&mut rng);
    sample.truncate(c.balance_size);
    sample.sort_unstable();
    Ok((centers, sample))
}

// Centers arrive in increasing ID order. Strict comparisons preserve that
// order for ties, including duplicate input vectors.
fn insert(top: &mut [(f32, u32)], j: usize, score: f32) {
    let mut i = top.len() - 1;
    if score >= top[i].0 {
        return;
    }
    while i > 0 && score < top[i - 1].0 {
        top[i] = top[i - 1];
        i -= 1;
    }
    top[i] = (score, j as u32);
}

impl Router {
    /// B1 assignment and query routing share the same scores and tie order.
    pub fn nearest(&self, row: &[f32], top: &mut [(f32, u32)]) {
        top.fill((f32::INFINITY, 0));
        distances(row, &self.centers, |j, score| {
            insert(top, j, score + self.offsets[j])
        });
    }

    pub fn label_block(
        &self,
        rows: &Rows<'_>,
        start: usize,
        spill: usize,
        buf: &mut [f32],
        labels: &mut [u32],
    ) -> io::Result<()> {
        let data = &mut buf[..labels.len() / spill * rows.dim];
        rows.read(start, data)?;
        self.assign(data, rows.dim, spill, labels);
        Ok(())
    }

    pub fn assign(&self, rows: &[f32], dim: usize, spill: usize, labels: &mut [u32]) {
        rows.par_chunks_exact(dim)
            .zip(labels.par_chunks_exact_mut(spill))
            .for_each_init(
                || vec![(0., 0); spill],
                |top, (row, out)| {
                    self.nearest(row, top);
                    for (dst, &(_, j)) in out.iter_mut().zip(top.iter()) {
                        *dst = j;
                    }
                },
            );
    }
}

// A histogram only needs the membership set, not the order within it.
// Four u16 IDs and a margin fit in the retired sample ID and gap storage.
#[derive(Default, Clone, Copy)]
struct Membership {
    safe: f32,
    ids: [u16; 4],
}

impl Membership {
    fn update(&mut self, top: &[(f32, u32)]) {
        let spill = top.len() - 1;
        for (dst, &(_, j)) in self.ids.iter_mut().zip(&top[..spill]) {
            *dst = j as u16;
        }
        // Enclose the unrounded sums on either side of the cutoff. If every
        // offset moves by less than a quarter of this gap, even the rounded
        // costs stay strictly separated: the two enclosing floats are each
        // within one movement of the respective worst-case boundary, so
        // rounding can consume at most one further movement on either side.
        let inside = top[spill - 1].0.next_up();
        let outside = top[spill].0.next_down();
        self.safe = ((outside - inside) * 0.25).next_down();
    }
}

struct Counter<'a> {
    scores: &'a [f32],
    counts: Vec<usize>,
    top: Vec<(f32, u32)>,
    cache: Vec<Membership>,
}

impl<'a> Counter<'a> {
    fn new(scores: &'a [f32], k: usize, spill: usize) -> Self {
        let cached = spill <= 4 && k <= u16::MAX as usize + 1;
        Self {
            scores,
            counts: vec![0; k],
            top: vec![(0., 0); spill + usize::from(cached)],
            cache: vec![Membership::default(); if cached { scores.len() / k } else { 0 }],
        }
    }

    fn recount(&mut self, offsets: &[f32], spill: usize, movement: f32) {
        self.counts.fill(0);
        for (i, row) in self.scores.chunks_exact(offsets.len()).enumerate() {
            let mut entry = self.cache.get_mut(i);
            if let Some(item) = entry.as_deref_mut() {
                let safe = (item.safe - movement).next_down();
                if safe > 0. {
                    for &j in &item.ids[..spill] {
                        self.counts[j as usize] += 1;
                    }
                    item.safe = safe;
                    continue;
                }
            }
            self.top.fill((f32::INFINITY, 0));
            for (j, (&v, &offset)) in row.iter().zip(offsets).enumerate() {
                insert(&mut self.top, j, v + offset);
            }
            for &(_, j) in &self.top[..spill] {
                self.counts[j as usize] += 1;
            }
            if let Some(item) = entry {
                item.update(&self.top);
            }
        }
    }
}

pub(super) fn balance(
    rows: &Rows<'_>,
    plan: &Plan,
    centers: Vec<f32>,
    ids: Vec<usize>,
) -> io::Result<Router> {
    let c = &plan.cfg;
    let (n, k, d, s) = (ids.len(), c.n_clusters, c.dim, c.spill);
    let mut offsets = vec![0.; k];
    let target = c.cap_rows as f64 * (1. - c.cap_headroom) * n as f64 / c.rows as f64;
    if target >= n as f64 {
        return Ok(Router { centers, offsets });
    }
    // Cache only the explicitly budgeted subset for repeated offset updates.
    let mut base = vec![0.; n * k];
    let mut buf = vec![0.; plan.block_rows * d];
    for (chunk, scores) in ids
        .chunks(plan.block_rows)
        .zip(base.chunks_mut(plan.block_rows * k))
    {
        let part = &mut buf[..chunk.len() * d];
        rows.gather(chunk, part)?;
        scores
            .par_chunks_exact_mut(k)
            .zip(part.par_chunks_exact(d))
            .for_each(|(out, row)| {
                distances(row, &centers, |j, score| out[j] = score);
            });
    }
    drop(ids);
    drop(buf);
    let mut gaps = vec![0.; n];
    let mut counts = vec![0usize; k];
    let mut top = vec![(0., 0); s + 1];
    for (row, gap) in base.chunks_exact(k).zip(&mut gaps) {
        top.fill((f32::INFINITY, 0));
        for (j, &v) in row.iter().enumerate() {
            insert(&mut top, j, v);
        }
        *gap = top[s].0 - top[s - 1].0;
        for &(_, j) in &top[..s] {
            counts[j as usize] += 1;
        }
    }
    gaps.sort_unstable_by(f32::total_cmp);
    let mut gap = (gaps[(n - 1) / 2] as f64 + gaps[n / 2] as f64) * 0.5;
    if gap == 0. {
        gap = gaps.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
        if gap == 0. {
            return Ok(Router { centers, offsets });
        }
    }
    drop(gaps);
    let workers = rayon::current_num_threads();
    let mut counters: Vec<_> = base
        .chunks(n.div_ceil(workers) * k)
        .map(|chunk| Counter::new(chunk, k, s))
        .collect();
    for round in 0..400 {
        if *counts.iter().max().unwrap() as f64 <= target {
            break;
        }
        let rate = 0.5 * schedule(round as f64 / 400.) * gap;
        let mut movement = 0.0_f32;
        for (j, v) in offsets.iter_mut().enumerate() {
            let ratio = (counts[j] as f64 / target - 1.).clamp(-1., 1.);
            let old = *v;
            *v = (*v + (rate * ratio) as f32).max(0.);
            movement = movement.max((*v - old).abs());
            require(*v < f32::MAX / 2., "FP32 capacity offset overflow")?;
        }
        // Round movement up and the per-row remaining allowance down.
        counters
            .par_iter_mut()
            .for_each(|part| part.recount(&offsets, s, movement.next_up()));
        counts.fill(0);
        for part in &counters {
            for (count, n) in counts.iter_mut().zip(&part.counts) {
                *count += n;
            }
        }
    }
    Ok(Router { centers, offsets })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_counts_match_full_sort_across_offset_changes() {
        let mut rng = ChaCha8Rng::seed_from_u64(23);
        let k = 11;
        for spill in 1..=5 {
            let mut scores = Vec::new();
            for j in 0..64 {
                for i in 0..k {
                    scores.push(match j % 5 {
                        0 => f32::from_bits(1.0f32.to_bits() + i as u32),
                        1 => f32::from_bits(i as u32),
                        2 => (i % 3) as f32,
                        3 => f32::from_bits(1e25f32.to_bits() + i as u32),
                        _ => rng.gen_range(0.0..20.0),
                    });
                }
            }
            let mut counter = Counter::new(&scores, k, spill);
            assert_eq!(counter.cache.is_empty(), spill > 4);
            let mut offsets = vec![0.0_f32; k];
            for step in 0..400 {
                let mut movement = 0.0_f32;
                let scale = [0., f32::from_bits(1), f32::EPSILON, 0.005, 1.][step / 80];
                for v in &mut offsets {
                    let old = *v;
                    *v = (*v + scale * rng.gen_range(-1.0..1.0)).max(0.);
                    movement = movement.max((*v - old).abs());
                }
                counter.recount(&offsets, spill, movement.next_up());
                let mut exact = vec![0; k];
                for row in scores.chunks_exact(k) {
                    let mut ids: Vec<_> = (0..k).collect();
                    ids.sort_by(|&a, &b| (row[a] + offsets[a]).total_cmp(&(row[b] + offsets[b])));
                    for &id in &ids[..spill] {
                        exact[id] += 1;
                    }
                }
                assert_eq!(counter.counts, exact, "spill={spill}, step={step}");
            }
        }
    }

    #[test]
    fn wide_cluster_ids_use_full_recount() {
        let k = u16::MAX as usize + 2;
        let mut scores = vec![2.; k];
        scores[k - 1] = 0.;
        let mut counter = Counter::new(&scores, k, 1);
        counter.recount(&vec![0.; k], 1, 0.);
        assert!(counter.cache.is_empty());
        assert_eq!(counter.counts[k - 1], 1);
    }
}
