//! Product quantization with one byte per contiguous subspace. Centroids
//! are dimension-major for vectorizing the 256 distances of one subspace.
use super::*;
use rayon::prelude::*;

const K: usize = 256;
const SAMPLE: usize = 32768;
const STEPS: usize = 16;
const BLOCK: usize = 4096;

// Subspaces can differ in width by one. The boundaries are implicit in
// (dim, parts), so neither the index nor a searcher needs an offsets array.
fn bounds(part: usize, d: usize, m: usize) -> std::ops::Range<usize> {
    part * d / m..(part + 1) * d / m
}

pub(crate) fn workspace(n: usize, d: usize, m: usize, threads: usize) -> io::Result<usize> {
    require(d >= m, "PQ requires at least one dimension per byte")?;
    // Each worker holds a subspace sample and Lloyd accumulators. Reserve
    // both the assembled model and its in-progress pieces, then an output block.
    let width = d.div_ceil(m);
    Ok(4 * (2 * K * d + m.min(threads) * (width * (n.min(SAMPLE) + K) + 3 * K)) + BLOCK * m)
}

#[inline]
fn distances(x: &[f32], centers: &[f32], out: &mut [f32; K]) {
    out.fill(0.);
    for (&v, col) in x.iter().zip(centers.as_chunks::<K>().0) {
        for (s, &c) in out.iter_mut().zip(col) {
            let diff = v - c;
            *s += diff * diff;
        }
    }
}

#[inline]
fn nearest(x: &[f32], centers: &[f32]) -> u8 {
    let mut scores = [0.; K];
    distances(x, centers, &mut scores);
    let mut best = 0;
    for i in 1..K {
        if scores[i] < scores[best] {
            best = i;
        }
    }
    best as u8
}

fn fit(data: &[f32], d: usize, cols: std::ops::Range<usize>) -> Vec<f32> {
    let width = cols.len();
    let n = data.len() / d;
    let sample = n.min(SAMPLE);
    // Even spacing in logical input order, independent of physical layout.
    let mut points = Vec::with_capacity(sample * width);
    for i in 0..sample {
        let start = (i as u128 * n as u128 / sample as u128) as usize * d;
        points.extend_from_slice(&data[start + cols.start..start + cols.end]);
    }
    let mut centers = vec![0.; width * K];
    for c in 0..K {
        let start = (c * sample / K) * width;
        for j in 0..width {
            centers[j * K + c] = points[start + j];
        }
    }
    let mut sums = vec![0.; centers.len()];
    for _ in 0..STEPS {
        let mut counts = [0u32; K];
        sums.fill(0.);
        for row in points.chunks_exact(width) {
            let c = nearest(row, &centers) as usize;
            counts[c] += 1;
            for (j, &x) in row.iter().enumerate() {
                sums[j * K + c] += x;
            }
        }
        // Retain the previous representative for empty clusters.
        for (i, v) in centers.iter_mut().enumerate() {
            let count = counts[i % K];
            if count > 0 {
                *v = sums[i] / count as f32;
            }
        }
    }
    centers
}

pub(super) fn encode(
    dir: &Path,
    info: &mut IndexInfo,
    data: &[f32],
    order: Option<&[u64]>,
    m: usize,
) -> io::Result<()> {
    let d = info.dim;
    let centers = (0..m)
        .into_par_iter()
        .map(|i| fit(data, d, bounds(i, d, m)))
        .collect::<Vec<_>>()
        .concat();
    require(
        centers.iter().all(|x| x.is_finite()),
        "PQ centroid overflow",
    )?;
    storage::write(dir, &mut info.files, "centroids.f32", &centers)?;
    let mut codes = Writer::new(dir, "codes.u8")?;
    let mut rows = order.map(|_| Writer::new(dir, "rows.f32")).transpose()?;
    let row = |i: usize| {
        let id = order.map_or(i, |o| o[i] as usize);
        &data[id * d..(id + 1) * d]
    };
    let mut block = vec![0; BLOCK * m];
    for start in (0..info.rows).step_by(BLOCK) {
        let count = BLOCK.min(info.rows - start);
        let output = &mut block[..count * m];
        output.par_chunks_mut(m).enumerate().for_each(|(i, code)| {
            let x = row(start + i);
            for (p, c) in code.iter_mut().enumerate() {
                let r = bounds(p, d, m);
                *c = nearest(&x[r.clone()], &centers[r.start * K..r.end * K]);
            }
        });
        codes.append(output)?;
        if let Some(w) = &mut rows {
            for i in start..start + count {
                w.append(row(i))?;
            }
        }
    }
    codes.finish(&mut info.files)?;
    if let Some(mut w) = rows {
        let bytes = size_of_val(data);
        w.append(&vec![
            0u8;
            bytes.next_multiple_of(storage::ROW_ALIGNMENT) - bytes
        ])?;
        w.finish(&mut info.files)?;
    }
    Ok(())
}

// Asymmetric distance computation. The query is never quantized.
pub(super) fn prepare(q: &[f32], centers: &[f32], m: usize, lut: &mut Vec<f32>) -> io::Result<()> {
    lut.resize(m * K, 0.);
    for (i, scores) in lut.as_chunks_mut::<K>().0.iter_mut().enumerate() {
        let r = bounds(i, q.len(), m);
        distances(&q[r.clone()], &centers[r.start * K..r.end * K], scores);
    }
    require(
        lut.iter().all(|x| x.is_finite()),
        "PQ query distance overflow",
    )
}

#[inline]
pub(super) fn distance(lut: &[f32], row: &[u8]) -> f32 {
    let mut sums = [0.; 8];
    for (i, (&code, scores)) in row.iter().zip(lut.as_chunks::<K>().0).enumerate() {
        sums[i % 8] += scores[code as usize];
    }
    sums.into_iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asymmetric_distance_matches_reconstruction() -> io::Result<()> {
        let d = 197;
        let centers: Vec<_> = (0..d * K)
            .map(|i| ((i * 17 % 103) as f32 - 50.) / 103.)
            .collect();
        let query: Vec<_> = (0..d).map(|i| (i % 13) as f32 / 13.).collect();
        let mut lut = Vec::new();
        for m in [32, 64, 96] {
            prepare(&query, &centers, m, &mut lut)?;
            let code: Vec<_> = (0..m).map(|i| (255 - 2 * i) as u8).collect();
            let mut exact = 0.;
            for (i, &c) in code.iter().enumerate() {
                for j in i * d / m..(i + 1) * d / m {
                    exact += (query[j] - centers[j * K + c as usize]).powi(2);
                }
            }
            assert!((distance(&lut, &code) - exact).abs() < 1e-4);
        }
        Ok(())
    }
}
