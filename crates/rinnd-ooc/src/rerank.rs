//! Score rows in physical order on the caller. Either borrow them from a
//! read-only mapping or coalesce pages and issue bounded positioned reads.

use crate::storage::{read_at, Mapped};
use crate::{invalid, IndexInfo, OpenOptions};
use memmap2::MmapMut;
use rayon::prelude::*;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::Arc;

pub(crate) type ReadPool = Option<Arc<rayon::ThreadPool>>;

pub(crate) fn read_pool(options: OpenOptions) -> io::Result<ReadPool> {
    crate::require(
        (1..=64).contains(&options.read_depth),
        "read_depth must be in 1..=64",
    )?;
    crate::require(
        !(options.mmap_rows && options.direct_io),
        "mmap_rows and direct_io are mutually exclusive",
    )?;
    if options.read_depth == 1 || options.mmap_rows {
        return Ok(None);
    }
    Ok(Some(Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(options.read_depth)
            .build()
            .map_err(io::Error::other)?,
    )))
}

pub(crate) enum Rows {
    Mapped(Mapped<f32>),
    Positioned(Reader),
}

impl Rows {
    pub fn open(
        dir: &Path,
        info: &IndexInfo,
        options: OpenOptions,
        pool: ReadPool,
    ) -> io::Result<Self> {
        let file = info.rows_file(dir, options.verify)?;
        Self::from_file(file, info.dim, options, pool)
    }

    pub fn from_file(
        file: File,
        dim: usize,
        options: OpenOptions,
        pool: ReadPool,
    ) -> io::Result<Self> {
        if options.mmap_rows {
            // Length and optional CRC include the trailing alignment padding.
            let count = file.metadata()?.len() as usize / size_of::<f32>();
            return Ok(Self::Mapped(Mapped::raw(file, count)?));
        }
        Reader::new(file, dim, pool, options.direct_io).map(Self::Positioned)
    }

    pub fn scratch_bytes(&self, count: usize) -> io::Result<usize> {
        match self {
            Self::Mapped(_) => Ok(0),
            Self::Positioned(reader) => reader.scratch_bytes(count),
        }
    }

    pub fn workspace(&self, n: usize, dim: usize, scratch: usize) -> io::Result<Reranker<'_>> {
        Ok(match self {
            Self::Mapped(rows) => Reranker::Mapped {
                rows: &rows[..n * dim],
                dim,
            },
            Self::Positioned(reader) => Reranker::Positioned {
                reader,
                scratch: MmapMut::map_anon(scratch)?,
            },
        })
    }
}

pub(crate) enum Reranker<'a> {
    #[cfg(feature = "bench-cache")]
    Benchmark {
        reader: Box<dyn crate::BenchmarkReader>,
        buffer: Vec<f32>,
        dim: usize,
    },
    Mapped {
        rows: &'a [f32],
        dim: usize,
    },
    Positioned {
        reader: &'a Reader,
        scratch: MmapMut,
    },
}

impl Reranker<'_> {
    /// Visit sorted physical IDs in input order even when reads run concurrently.
    pub fn visit(
        &mut self,
        ids: &[usize],
        mut score: impl FnMut(usize, &[f32]) -> io::Result<()>,
    ) -> io::Result<()> {
        match self {
            #[cfg(feature = "bench-cache")]
            Self::Benchmark {
                reader,
                buffer,
                dim,
            } => {
                let data = &mut buffer[..ids.len() * *dim];
                reader.read(ids, bytemuck::cast_slice_mut(data))?;
                for (&id, row) in ids.iter().zip(data.chunks_exact(*dim)) {
                    score(id, row)?;
                }
                Ok(())
            }
            Self::Mapped { rows, dim } => {
                let dim = *dim;
                for &id in ids {
                    // The walk has already checked the physical ID.
                    let start = id * dim;
                    score(id, &rows[start..start + dim])?;
                }
                Ok(())
            }
            Self::Positioned { reader, scratch } => reader.visit(ids, scratch, score),
        }
    }
}

pub(crate) struct Reader {
    file: File,
    pool: ReadPool,
    page: usize,
    stride: usize,
}

#[cfg(target_os = "macos")]
pub(crate) fn direct(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    for (cmd, value) in [(libc::F_NOCACHE, 1), (libc::F_RDAHEAD, 0)] {
        // SAFETY: both operations take a single integer flag.
        if unsafe { libc::fcntl(file.as_raw_fd(), cmd, value) } < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
pub(crate) fn direct(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let fd = file.as_raw_fd();
    // SAFETY: F_GETFL takes no argument and F_SETFL takes integer flags.
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        if flags < 0 || libc::fcntl(fd, libc::F_SETFL, flags | libc::O_DIRECT) < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub(crate) fn direct(_: &File) -> io::Result<()> {
    Err(io::ErrorKind::Unsupported.into())
}

impl Reader {
    fn new(file: File, dim: usize, pool: ReadPool, direct_io: bool) -> io::Result<Self> {
        let page = crate::storage::page_size()?;
        if direct_io {
            direct(&file)?;
        }
        Ok(Self {
            file,
            pool,
            page,
            stride: dim * 4,
        })
    }

    pub fn scratch_bytes(&self, count: usize) -> io::Result<usize> {
        count
            .checked_mul(self.stride.next_multiple_of(self.page) + self.page)
            .ok_or_else(|| invalid("rerank scratch size overflow"))
    }

    pub fn visit(
        &self,
        mut ids: &[usize],
        scratch: &mut MmapMut,
        mut score: impl FnMut(usize, &[f32]) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut space = &mut scratch[..];
        let mut runs = Vec::with_capacity(ids.len());
        while !ids.is_empty() {
            let (count, start, end) = next_run(ids, self.stride, self.page);
            let (buf, rest) = space.split_at_mut(end - start);
            runs.push((start, buf, &ids[..count]));
            space = rest;
            ids = &ids[count..];
        }
        if let Some(pool) = &self.pool {
            pool.install(|| {
                runs.par_iter_mut()
                    .with_max_len(1)
                    .try_for_each(|(start, buf, _)| read_at(&self.file, buf, *start as u64))
            })?;
        }
        for (start, buf, candidates) in runs {
            if self.pool.is_none() {
                read_at(&self.file, buf, start as u64)?;
            }
            for &id in candidates {
                let offset = id * self.stride - start;
                score(id, bytemuck::cast_slice(&buf[offset..offset + self.stride]))?;
            }
        }
        Ok(())
    }
}

fn next_run(ids: &[usize], stride: usize, page: usize) -> (usize, usize, usize) {
    let start = ids[0] * stride / page * page;
    let mut end = start;
    for (i, &id) in ids.iter().enumerate() {
        let offset = id * stride;
        if offset / page * page > end {
            return (i, start, end);
        }
        end = (offset + stride).next_multiple_of(page);
    }
    (ids.len(), start, end)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn coalesces_shared_and_adjacent_pages() {
        assert_eq!(next_run(&[1, 2, 4, 12], 3072, 4096), (3, 0, 16384));
        assert_eq!(next_run(&[1, 2, 4, 12], 3072, 16384), (3, 0, 16384));
        assert_eq!(next_run(&[1, 2], 8192, 4096), (2, 8192, 24576));
    }

    #[test]
    fn concurrent_runs_keep_row_order_and_propagate_short_reads() -> io::Result<()> {
        let depth = crate::OpenOptions::default().read_depth;
        assert_eq!(depth, 4);
        let rows: Vec<_> = (0..256 * 768).map(|i| i as f32).collect();
        let mut file = tempfile::tempfile()?;
        file.write_all(bytemuck::cast_slice(&rows))?;
        let reader = Reader::new(file, 768, read_pool(OpenOptions::default())?, false)?;
        let ids = [0, 1, 2, 7, 64, 127, 205, 255];
        let mut scratch = MmapMut::map_anon(reader.scratch_bytes(ids.len())?)?;
        let mut seen = vec![];
        reader.visit(&ids, &mut scratch, |id, row| {
            assert_eq!(row, &rows[id * 768..(id + 1) * 768]);
            seen.push(id);
            Ok(())
        })?;
        assert_eq!(seen, ids);
        let error = reader
            .visit(&[256], &mut scratch, |_, _| unreachable!())
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        Ok(())
    }
}
