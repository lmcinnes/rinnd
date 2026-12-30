use crate::{norm, require, Metric};
use bytemuck::{cast_slice, cast_slice_mut};
use npyz::AutoSerialize;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, Read, Seek};
use std::path::Path;

/// C-order, little-endian, two-dimensional float32 input.
#[derive(Clone, Copy)]
pub enum PartitionSource<'a> {
    /// An immutable snapshot with its original ordered FP32 digest.
    Staged(&'a crate::StagedRows),
    Npy(&'a Path),
    Raw {
        path: &'a Path,
        dim: usize,
    },
    Slice {
        values: &'a [f32],
        dim: usize,
    },
}

enum Data<'a> {
    File(File, u64),
    Slice(&'a [f32]),
}

pub(crate) struct Rows<'a> {
    data: Data<'a>,
    expected_digest: Option<&'a str>,
    pub len: usize,
    pub dim: usize,
    cosine: bool,
}

impl<'a> Rows<'a> {
    pub fn open(source: PartitionSource<'a>, metric: Metric) -> io::Result<Self> {
        require(
            cfg!(all(target_endian = "little", target_pointer_width = "64")),
            "partitioning requires a little-endian 64-bit host",
        )?;
        let mut expected_digest = None;
        let (data, dim, bytes) = match source {
            PartitionSource::Staged(snapshot) => {
                let file = snapshot.file()?;
                expected_digest = Some(snapshot.data_sha256());
                (
                    Data::File(file, 0),
                    snapshot.dim(),
                    (snapshot.rows() * snapshot.dim() * 4) as u64,
                )
            }
            PartitionSource::Slice { values, dim } => {
                (Data::Slice(values), dim, size_of_val(values) as u64)
            }
            PartitionSource::Raw { path, dim } => {
                let file = File::open(path)?;
                let meta = file.metadata()?;
                require(meta.is_file(), "expected a regular file")?;
                (Data::File(file, 0), dim, meta.len())
            }
            PartitionSource::Npy(path) => {
                let mut file = File::open(path)?;
                let mut prefix = [0u8; 12];
                file.read_exact(&mut prefix)?;
                if matches!(prefix[6], 2 | 3) {
                    require(
                        u32::from_le_bytes(prefix[8..].try_into().unwrap()) <= 65536,
                        "oversized NPY header",
                    )?;
                }
                file.rewind()?;
                let header = npyz::NpyHeader::from_reader(&mut file)?;
                require(
                    header.shape().len() == 2
                        && header.order() == npyz::Order::C
                        && header.dtype() == f32::default_dtype(),
                    "expected a C-order 2-D float32 NPY",
                )?;
                let start = file.stream_position()?;
                let bytes = file.metadata()?.len() - start;
                let dims = header.shape();
                require(
                    dims[0].checked_mul(dims[1]).and_then(|n| n.checked_mul(4)) == Some(bytes),
                    "incorrect NPY length",
                )?;
                (Data::File(file, start), dims[1] as usize, bytes)
            }
        };
        require(
            (1..=65536).contains(&dim)
                && bytes > 0
                && bytes <= i64::MAX as u64
                && bytes % (dim as u64 * 4) == 0,
            "invalid shape or partial FP32 row",
        )?;
        Ok(Self {
            data,
            expected_digest,
            len: bytes as usize / (dim * 4),
            dim,
            cosine: metric == Metric::Cosine,
        })
    }

    fn read_raw(&self, start: usize, out: &mut [f32]) -> io::Result<()> {
        let first = start * self.dim;
        match &self.data {
            Data::Slice(values) => out.copy_from_slice(&values[first..first + out.len()]),
            Data::File(file, offset) => {
                crate::storage::read_at(file, cast_slice_mut(out), *offset + (first * 4) as u64)?;
            }
        }
        Ok(())
    }

    pub fn validate(&self, block: usize) -> io::Result<String> {
        self.scan(block, |_| Ok(()))
    }

    /// Hash original bytes before normalization, then stream the checked rows.
    pub(crate) fn scan(
        &self,
        block: usize,
        mut visit: impl FnMut(&mut [f32]) -> io::Result<()>,
    ) -> io::Result<String> {
        let mut digest = Sha256::new();
        let block = block.min((512 * 1024 / self.dim).max(1));
        let mut buf = vec![0.; self.dim * block];
        for start in (0..self.len).step_by(block) {
            let part = &mut buf[..(self.len - start).min(block) * self.dim];
            self.read_raw(start, part)?;
            // The digest is ordered. Validate rows concurrently on the same
            // immutable block without allocating another input buffer.
            let (_, valid) = rayon::join(
                || digest.update(cast_slice::<_, u8>(part)),
                || {
                    part.par_chunks_exact(self.dim).try_for_each(|row| {
                        let length = norm(row)?;
                        if self.cosine {
                            require(length > 0., "cosine requires nonzero rows")
                        } else {
                            require(
                                length < (f32::MAX as f64 / 8.).sqrt(),
                                "FP32 squared distance overflow",
                            )
                        }
                    })
                },
            );
            valid?;
            visit(part)?;
        }
        let result = crate::staging::digest_hex(digest);
        require(
            self.expected_digest
                .is_none_or(|expected| expected == result),
            "staged row digest mismatch",
        )?;
        Ok(result)
    }

    pub fn read(&self, start: usize, out: &mut [f32]) -> io::Result<()> {
        self.read_raw(start, out)?;
        self.normalize(out)
    }

    pub(crate) fn normalize(&self, out: &mut [f32]) -> io::Result<()> {
        normalize(out, self.dim, self.cosine)
    }

    /// B1 stores ascending IDs. Coalesce nearby file reads, skip long gaps
    /// and normalize only the selected rows, exactly as in the B1 writer.
    pub fn load_sorted(&self, ids: &[i64]) -> io::Result<Vec<f32>> {
        let mut values = vec![0.; ids.len() * self.dim];
        let window = (256 << 10) / (4 * self.dim);
        let mut scratch = vec![0.; window * self.dim];
        let mut i = 0;
        while i < ids.len() {
            let first = ids[i] as usize;
            let end = i + ids[i..].partition_point(|&id| (id as usize) < first + window);
            let last = ids[end - 1] as usize;
            let part = &mut scratch[..(last - first + 1) * self.dim];
            self.read_raw(first, part)?;
            for j in i..end {
                let offset = (ids[j] as usize - first) * self.dim;
                values[j * self.dim..(j + 1) * self.dim]
                    .copy_from_slice(&part[offset..offset + self.dim]);
            }
            i = end;
        }
        self.normalize(&mut values)?;
        Ok(values)
    }

    /// Sort the physical reads while preserving the shuffled mini-batch order.
    pub fn gather(&self, ids: &[usize], out: &mut [f32]) -> io::Result<()> {
        let mut order: Vec<_> = (0..ids.len()).collect();
        order.sort_unstable_by_key(|&i| ids[i]);
        for i in order {
            self.read(ids[i], &mut out[i * self.dim..(i + 1) * self.dim])?;
        }
        Ok(())
    }
}

pub(super) fn normalize(out: &mut [f32], dim: usize, cosine: bool) -> io::Result<()> {
    if cosine {
        for row in out.chunks_exact_mut(dim) {
            let length = norm(row)?;
            for x in row {
                *x = (*x as f64 / length) as f32;
            }
        }
    }
    Ok(())
}
