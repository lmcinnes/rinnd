//! Mapped traversal codes. Scalar layout and query correction match
//! rinnd_core::distance::affine. Product codes use a per-query distance table.

use crate::storage::{self, Mapped, Writer};
use crate::{require, IndexInfo, Metric, Quantization};
use rinnd_core::distance::affine::DEFAULT_SQ4_CLIP_QUANTILE;
use rinnd_core::distance::int_dot::{dot_u4, dot_u8, AlignedBytes, Kernel};
use std::io;
use std::path::Path;
use std::sync::Arc;

#[cfg(feature = "bench-cold")]
pub(crate) mod cold;
pub(crate) mod pq;

fn ranges(
    data: &[f32],
    dim: usize,
    quant: Quantization,
    physical: Option<&[u64]>,
) -> (Vec<f32>, Vec<f32>) {
    let mut lo = vec![f32::INFINITY; dim];
    let mut hi = vec![f32::NEG_INFINITY; dim];
    if quant == Quantization::Sq8 {
        for row in data.chunks_exact(dim) {
            for j in 0..dim {
                lo[j] = lo[j].min(row[j]);
                hi[j] = hi[j].max(row[j]);
            }
        }
    } else {
        // Match the core's evenly spaced 100k-row sample, gathering only
        // sixteen columns at a time, including the partial last block.
        let n = data.len() / dim;
        let step = n.div_ceil(100_000);
        let count = n.div_ceil(step);
        let rank = |q: f64| (q * (count - 1) as f64).round() as usize;
        let q = f64::from(DEFAULT_SQ4_CLIP_QUANTILE);
        let mut cols = vec![0.; count * 16.min(dim)];
        for start in (0..dim).step_by(16) {
            let width = 16.min(dim - start);
            for (i, logical) in (0..n).step_by(step).enumerate() {
                let id = physical.map_or(logical, |p| p[logical] as usize);
                let row = &data[id * dim..(id + 1) * dim];
                for j in 0..width {
                    cols[j * count + i] = row[start + j];
                }
            }
            for (j, col) in cols.chunks_exact_mut(count).take(width).enumerate() {
                hi[start + j] = *col.select_nth_unstable_by(rank(1. - q), f32::total_cmp).1;
                lo[start + j] = *col.select_nth_unstable_by(rank(q), f32::total_cmp).1;
            }
        }
    }
    let levels = if quant == Quantization::Sq4 {
        15.
    } else {
        255.
    };
    for (scale, &offset) in hi.iter_mut().zip(&lo) {
        *scale = (*scale - offset) / levels;
        if *scale == 0. {
            *scale = 1.;
        }
    }
    (lo, hi)
}

fn position(packed: bool, stride: usize, j: usize) -> usize {
    if packed {
        (j & 1) * stride + (j >> 1)
    } else {
        j
    }
}

/// Fit in logical order, then emit codes, norms and (when reordering) FP32
/// rows together. This preserves the SQ4 sample even for large datasets.
pub(crate) fn encode(
    dir: &Path,
    info: &mut IndexInfo,
    data: &[f32],
    order: Option<&[u64]>,
) -> io::Result<()> {
    if let Some(m) = info.quantization.parts() {
        return pq::encode(dir, info, data, order, m);
    }
    encode_ordered(dir, info, data, order, order.is_some())
}

/// A shared row store keeps global ID order even when codes follow a local chain.
pub(crate) fn encode_ordered(
    dir: &Path,
    info: &mut IndexInfo,
    data: &[f32],
    order: Option<&[u64]>,
    write_rows: bool,
) -> io::Result<()> {
    let table = Table {
        dim: info.dim,
        quantization: info.quantization,
        metric: info.metric,
    };
    table.encode(dir, &mut info.files, data, order, None, write_rows)
}

/// Table shape is independent of any local graph. Shared data is already
/// physically ordered, so only SQ4's logical training sample needs an inverse.
pub(crate) struct Table {
    pub dim: usize,
    pub quantization: Quantization,
    pub metric: Metric,
}

impl Table {
    pub(crate) fn encode(
        &self,
        dir: &Path,
        files: &mut storage::Components,
        data: &[f32],
        order: Option<&[u64]>,
        physical: Option<&[u64]>,
        write_rows: bool,
    ) -> io::Result<()> {
        let (dim, stride) = (self.dim, self.quantization.stride(self.dim));
        let count = data.len() / dim;
        let packed = self.quantization == Quantization::Sq4;
        let (offsets, scales) = ranges(data, dim, self.quantization, physical);
        let inverse: Vec<_> = scales.iter().map(|s| s.recip()).collect();
        require(
            inverse.iter().all(|&v| v.is_finite() && v > 0.),
            "unsupported feature range",
        )?;
        let mut sums = vec![0u64; self.quantization.width(dim)];
        let mut codes = Writer::new(dir, "codes.u8")?;
        let mut rows = write_rows
            .then(|| Writer::new(dir, "rows.f32"))
            .transpose()?;
        let mut norms = (self.metric != Metric::Cosine)
            .then(|| Writer::new(dir, "norms.f32"))
            .transpose()?;
        let mut buf = vec![0u8; stride];
        for physical in 0..count {
            let id = order.map_or(physical, |ids| ids[physical] as usize);
            let row = &data[id * dim..(id + 1) * dim];
            if let Some(out) = &mut rows {
                out.append(row)?;
            }
            buf.fill(0);
            let mut norm = 0.;
            let mut lanes = [0.; 16];
            let whole = if packed { 0 } else { dim / 16 * 16 };
            for j in 0..dim {
                let c = (row[j] - offsets[j]) * inverse[j];
                let code = if packed {
                    let v = (c.clamp(0., 15.) + 0.5) as u8;
                    buf[j >> 1] |= v << (4 * (j & 1));
                    v
                } else {
                    buf[j] = c.clamp(0., 255.).round_ties_even() as u8;
                    buf[j]
                };
                sums[position(packed, stride, j)] += u64::from(code);
                if norms.is_some() {
                    let x = scales[j] * scales[j] * f32::from(code) * f32::from(code);
                    if j < whole {
                        lanes[j % 16] += x;
                        if j + 1 == whole {
                            norm = lanes.iter().sum();
                        }
                    } else {
                        norm += x;
                    }
                }
            }
            codes.append(&buf)?;
            if let Some(out) = &mut norms {
                require(norm.is_finite(), "row norm overflow")?;
                out.append(&[norm])?;
            }
        }
        codes.finish(files)?;
        if let Some(mut out) = rows {
            let bytes = size_of_val(data);
            out.append(&vec![
                0u8;
                bytes.next_multiple_of(storage::ROW_ALIGNMENT) - bytes
            ])?;
            out.finish(files)?;
        }
        if let Some(out) = norms {
            out.finish(files)?;
        }
        let means: Vec<_> = sums
            .iter()
            .map(|&s| (s as f64 / count as f64) as f32)
            .collect();
        storage::write(dir, files, "affine.f32", &[offsets, scales, means].concat())
    }

    pub(crate) fn open(
        &self,
        dir: &Path,
        files: &storage::Components,
        n: usize,
        verify: bool,
    ) -> io::Result<Arc<Codes>> {
        let stride = self.quantization.stride(self.dim);
        let stats = files.map::<f32>(
            dir,
            "affine.f32",
            2 * self.dim + self.quantization.width(self.dim),
            true,
        )?;
        require(
            stats.iter().all(|x| x.is_finite()),
            "invalid quantization parameters",
        )?;
        let norms = self.metric != Metric::Cosine;
        require(
            files.sizes().count() == 2 + usize::from(norms),
            "invalid shared code components",
        )?;
        Ok(Arc::new(Codes {
            bytes: files.map(dir, "codes.u8", n * stride, verify)?,
            stats,
            norms: norms
                .then(|| files.map(dir, "norms.f32", n, verify))
                .transpose()?,
            stride,
            product: false,
            packed: self.quantization == Quantization::Sq4,
            kernel: Kernel::detect(),
        }))
    }
}

pub(crate) struct Codes {
    bytes: Mapped<u8>,
    stats: Mapped<f32>,
    norms: Option<Mapped<f32>>,
    stride: usize,
    product: bool,
    packed: bool,
    kernel: Kernel,
}

#[derive(Default)]
pub(crate) struct Query {
    raw: Vec<f32>,
    weights: AlignedBytes,
    offset: f32,
    scale: f32,
}

impl Codes {
    pub fn open(
        dir: &Path,
        info: &IndexInfo,
        files: &mut storage::SearchFiles<'_>,
    ) -> io::Result<Self> {
        let stride = info.code_stride;
        let product = info.quantization.parts().is_some();
        let (name, len) = if product {
            ("centroids.f32", 256 * info.dim)
        } else {
            (
                "affine.f32",
                2 * info.dim + info.quantization.width(info.dim),
            )
        };
        let stats = info.map::<f32>(dir, name, len, true)?;
        require(
            stats.iter().all(|x| x.is_finite()),
            "invalid quantization parameters",
        )?;
        Ok(Self {
            bytes: files.map("codes.u8", info.rows * stride)?,
            stats,
            norms: (!product && info.metric != Metric::Cosine)
                .then(|| files.map("norms.f32", info.rows))
                .transpose()?,
            stride,
            product,
            packed: info.quantization == Quantization::Sq4,
            kernel: Kernel::detect(),
        })
    }

    pub fn prepare(&self, q: &[f32], out: &mut Query) -> io::Result<()> {
        if self.product {
            return pq::prepare(q, &self.stats, self.stride, &mut out.raw);
        }
        let (offsets, rest) = self.stats.split_at(q.len());
        let (scales, means) = rest.split_at(q.len());
        out.raw.resize(means.len(), 0.);
        out.weights.reset_zeroed(means.len());
        let mut total = 0.;
        let mut max = 0f32;
        for (j, &x) in q.iter().enumerate() {
            let delta = if self.norms.is_some() {
                let e = x - offsets[j];
                total += e * e;
                e
            } else {
                total += x * offsets[j];
                x
            };
            let u = delta * scales[j];
            out.raw[position(self.packed, self.stride, j)] = u;
            max = max.max(u.abs());
        }
        let step = if max > 0. { max / 127. } else { 1. };
        let inverse = step.recip();
        let mut correction = 0.;
        for ((w, &u), &mean) in out
            .weights
            .as_mut_i8_slice()
            .iter_mut()
            .zip(&out.raw)
            .zip(means)
        {
            let rounded = (u * inverse).round();
            *w = rounded as i8;
            correction += (step * rounded - u) * mean;
        }
        (out.offset, out.scale) = if self.norms.is_some() {
            (total + 2. * correction, -2. * step)
        } else {
            (1. - total + correction, -step)
        };
        require(
            out.offset.is_finite() && out.scale.is_finite(),
            "query exceeds affine scoring range",
        )
    }

    #[inline]
    pub fn distance(&self, q: &Query, id: usize) -> f32 {
        let row = self.row(id);
        if self.product {
            return pq::distance(&q.raw, row);
        }
        let w = q.weights.as_i8_slice();
        let dot = if self.packed {
            dot_u4(self.kernel, row, w)
        } else {
            dot_u8(self.kernel, row, w)
        };
        self.decode(q, id, dot)
    }

    #[inline]
    fn row(&self, id: usize) -> &[u8] {
        &self.bytes[id * self.stride..(id + 1) * self.stride]
    }

    #[inline]
    fn decode(&self, q: &Query, id: usize, dot: i32) -> f32 {
        let value = q.offset + q.scale * dot as f32;
        if let Some(norms) = &self.norms {
            value + norms[id]
        } else {
            value
        }
    }

    #[inline(always)]
    pub fn distance_four(&self, q: &Query, ids: [usize; 4]) -> [f32; 4] {
        use rinnd_core::distance::int_dot::{dot4_u4, dot4_u8};
        let rows = ids.map(|id| self.row(id));
        if self.product {
            return rows.map(|row| pq::distance(&q.raw, row));
        }
        let w = q.weights.as_i8_slice();
        let dots = if self.packed {
            dot4_u4(self.kernel, rows, w)
        } else {
            dot4_u8(self.kernel, rows, w)
        };
        std::array::from_fn(|i| self.decode(q, ids[i], dots[i]))
    }

    /// Hint at most 1 KiB of a new candidate's code and its optional norm.
    #[inline(always)]
    pub fn prefetch(&self, id: usize) {
        use rinnd_core::distance::int_dot::LINE;
        #[inline(always)]
        fn hint(ptr: *const u8) {
            // SAFETY: callers supply a byte within a live code or norm slice.
            #[cfg(target_arch = "aarch64")]
            unsafe {
                core::arch::asm!("prfm pldl1keep, [{addr}]", addr = in(reg) ptr,
                    options(nostack, preserves_flags, readonly));
            }
            #[cfg(target_arch = "x86_64")]
            unsafe {
                use core::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
                _mm_prefetch(ptr.cast(), _MM_HINT_T0);
            }
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            let _ = ptr;
        }
        for line in self.row(id).as_chunks::<LINE>().0.iter().take(16) {
            hint(line.as_ptr());
        }
        if let Some(norms) = &self.norms {
            hint(std::ptr::from_ref(&norms[id]).cast());
        }
    }
}

/// Graph IDs remain local throughout the walk, including the heap tie breaks.
/// Routed shards can translate them into slots of a common affine table.
pub(crate) struct CodeAccess {
    table: Arc<Codes>,
    slots: Slots,
}

enum Slots {
    Local,
    Compact(Mapped<u32>),
    Wide(Mapped<u64>),
}

impl CodeAccess {
    // Benchmark-only gathered codes. Unit cosine has no per-ID norms.
    #[cfg(feature = "bench-cache")]
    pub(crate) fn benchmark_scores(&self, q: &Query, bytes: &[u8], out: &mut [f32]) {
        use rinnd_core::distance::int_dot::{dot4_u4, dot4_u8};
        let table = &self.table;
        debug_assert!(table.norms.is_none());
        if table.product {
            for (score, code) in out.iter_mut().zip(bytes.chunks_exact(table.stride)) {
                *score = pq::distance(&q.raw, code);
            }
            return;
        }
        let weights = q.weights.as_i8_slice();
        let mut rows = bytes.chunks_exact(table.stride);
        let (groups, tail) = out.as_chunks_mut::<4>();
        for scores in groups {
            let batch = std::array::from_fn(|_| rows.next().unwrap());
            let dots = if table.packed {
                dot4_u4(table.kernel, batch, weights)
            } else {
                dot4_u8(table.kernel, batch, weights)
            };
            *scores = dots.map(|dot| table.decode(q, 0, dot));
        }
        for (score, row) in tail.iter_mut().zip(rows) {
            let dot = if table.packed {
                dot_u4(table.kernel, row, weights)
            } else {
                dot_u8(table.kernel, row, weights)
            };
            *score = table.decode(q, 0, dot);
        }
    }

    pub fn open(
        dir: &Path,
        info: &IndexInfo,
        files: &mut storage::SearchFiles<'_>,
        shared: Option<&Arc<Codes>>,
        #[cfg(feature = "bench-cold")] layout: Option<&cold::Layout>,
    ) -> io::Result<Self> {
        #[cfg(feature = "bench-cold")]
        if let Some(layout) = layout {
            if let Some((table, n)) = &layout.shared {
                let map =
                    Mapped::<u32>::raw(std::fs::File::open(dir.join("slots.u32"))?, info.rows)?;
                require(
                    map.iter().all(|&i| (i as usize) < *n),
                    "invalid shared code slot",
                )?;
                return Ok(Self {
                    table: Arc::clone(table),
                    slots: Slots::Compact(map),
                });
            }
            if layout.replicated {
                return Ok(Self {
                    table: Arc::new(cold::common(dir, info.rows, info.dim, info.quantization)?),
                    slots: Slots::Local,
                });
            }
        }
        if let Some(table) = shared {
            let n = table.bytes.len() / table.stride;
            let slots = if n <= u32::MAX as usize {
                let map = info.map::<u32>(dir, "slots.u32", info.rows, true)?;
                require(
                    map.iter().all(|&i| (i as usize) < n),
                    "invalid shared code slot",
                )?;
                Slots::Compact(map)
            } else {
                let map = info.map::<u64>(dir, "slots.u64", info.rows, true)?;
                require(
                    map.iter().all(|&i| (i as usize) < n),
                    "invalid shared code slot",
                )?;
                Slots::Wide(map)
            };
            Ok(Self {
                table: Arc::clone(table),
                slots,
            })
        } else {
            Ok(Self {
                table: Arc::new(Codes::open(dir, info, files)?),
                slots: Slots::Local,
            })
        }
    }

    #[inline]
    fn slot(&self, i: usize) -> usize {
        match &self.slots {
            Slots::Local => i,
            Slots::Compact(map) => map[i] as usize,
            Slots::Wide(map) => map[i] as usize,
        }
    }

    pub fn prepare(&self, q: &[f32], out: &mut Query) -> io::Result<()> {
        self.table.prepare(q, out)
    }

    #[inline]
    pub fn distance(&self, q: &Query, i: usize) -> f32 {
        self.table.distance(q, self.slot(i))
    }

    #[inline]
    pub fn distance_four(&self, q: &Query, ids: [usize; 4]) -> [f32; 4] {
        self.table.distance_four(q, ids.map(|i| self.slot(i)))
    }

    #[inline]
    pub fn prefetch(&self, i: usize) {
        self.table.prefetch(self.slot(i))
    }
}
