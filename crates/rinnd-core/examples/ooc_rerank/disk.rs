//! Private scratch file for cache-bypassed reads and a warm mmap control.

use memmap2::{Mmap, MmapMut};
use rayon::prelude::*;
use rayon::ThreadPool;
use std::fs::{self, File};
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

pub fn page_size() -> usize {
    // SAFETY: sysconf has no pointer arguments.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    assert!(size > 0);
    size as usize
}

#[cfg(target_os = "macos")]
pub fn bytes_read() -> io::Result<u64> {
    let mut usage = std::mem::MaybeUninit::<libc::rusage_info_v2>::uninit();
    // SAFETY: the buffer matches the requested version and is only read on success.
    unsafe {
        if libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V2,
            usage.as_mut_ptr().cast(),
        ) != 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(usage.assume_init().ri_diskio_bytesread)
    }
}

#[cfg(target_os = "linux")]
pub fn bytes_read() -> io::Result<u64> {
    fs::read_to_string("/proc/self/io")?
        .lines()
        .find_map(|s| s.strip_prefix("read_bytes: ")?.parse().ok())
        .ok_or_else(|| io::Error::other("missing read_bytes"))
}

#[cfg(target_os = "macos")]
fn bypass(file: &File, on: bool) -> io::Result<()> {
    for (cmd, flag) in [(libc::F_NOCACHE, on), (libc::F_RDAHEAD, !on)] {
        // SAFETY: both commands take a single integer argument.
        if unsafe { libc::fcntl(file.as_raw_fd(), cmd, flag as libc::c_int) } < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn bypass(file: &File, on: bool) -> io::Result<()> {
    // SAFETY: F_GETFL has no argument and F_SETFL takes an integer bitmask.
    unsafe {
        let fd = file.as_raw_fd();
        let flags = libc::fcntl(fd, libc::F_GETFL);
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        let next = if on {
            flags | libc::O_DIRECT
        } else {
            flags & !libc::O_DIRECT
        };
        if libc::fcntl(fd, libc::F_SETFL, next) < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

pub struct RerankFile {
    file: File,
    page: usize,
    scratch: MmapMut,
}

impl RerankFile {
    pub fn create(dir: &Path, rows: &[f32], dim: usize, width: usize) -> io::Result<Self> {
        let page = page_size();
        let path = dir.join(format!("rerank-{}.tmp", std::process::id()));
        let mut file = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)?;
        // Only this process can access the file. Closing the descriptor reclaims it.
        fs::remove_file(path)?;
        #[cfg(target_os = "macos")]
        bypass(&file, true)?;
        file.write_all(bytemuck::cast_slice(rows))?;
        file.set_len((std::mem::size_of_val(rows).div_ceil(page) * page) as u64)?;
        file.sync_all()?;
        #[cfg(target_os = "linux")]
        bypass(&file, true)?;
        let scratch = MmapMut::map_anon(width * ((dim * 4).div_ceil(page) + 1) * page)?;
        Ok(Self {
            file,
            page,
            scratch,
        })
    }

    pub fn visit(
        &mut self,
        ids: &[i32],
        dim: usize,
        pool: Option<&ThreadPool>,
        mut score: impl FnMut(i32, &[f32]),
    ) -> io::Result<usize> {
        let stride = dim * 4;
        if let Some(pool) = pool {
            return parallel_reads(
                &self.file,
                &mut self.scratch,
                self.page,
                ids,
                stride,
                pool,
                score,
            );
        }
        // Depth one keeps the original caller-thread read/score loop.
        let mut todo = ids;
        while !todo.is_empty() {
            let (count, start, end) = next_run(todo, stride, self.page);
            let buf = &mut self.scratch[..end - start];
            self.file.read_exact_at(buf, start as u64)?;
            for &id in &todo[..count] {
                let offset = id as usize * stride - start;
                score(id, bytemuck::cast_slice(&buf[offset..offset + stride]));
            }
            todo = &todo[count..];
        }
        Ok(usize::from(!ids.is_empty()))
    }

    pub fn into_warm_map(self) -> io::Result<Mmap> {
        bypass(&self.file, false)?;
        // SAFETY: this file was created exclusively, unlinked and will never be
        // written or truncated again. The mapping outlives the descriptor.
        let map = unsafe { Mmap::map(&self.file)? };
        for chunk in map.chunks(self.page) {
            std::hint::black_box(chunk[0]);
        }
        Ok(map)
    }
}

// One work item per coalesced range. Each item owns disjoint, page-aligned
// scratch space. A free worker can take the next range immediately, without
// waiting for all the other reads in a batch to complete.
fn parallel_reads(
    file: &File,
    mut scratch: &mut [u8],
    page: usize,
    mut ids: &[i32],
    stride: usize,
    pool: &ThreadPool,
    mut score: impl FnMut(i32, &[f32]),
) -> io::Result<usize> {
    let mut runs = Vec::with_capacity(ids.len());
    while !ids.is_empty() {
        let (count, start, end) = next_run(ids, stride, page);
        let (buf, rest) = scratch.split_at_mut(end - start);
        runs.push((start, buf, &ids[..count]));
        scratch = rest;
        ids = &ids[count..];
    }

    // This measures overlapping positioned read calls, not hardware occupancy.
    let active = AtomicUsize::new(0);
    let peak = AtomicUsize::new(0);
    pool.install(|| {
        runs.par_iter_mut()
            .with_max_len(1)
            .try_for_each(|(start, buf, _)| {
                let concurrent = active.fetch_add(1, Relaxed) + 1;
                peak.fetch_max(concurrent, Relaxed);
                let result = file.read_exact_at(buf, *start as u64);
                active.fetch_sub(1, Relaxed);
                result
            })
    })?;
    // Only the I/O is parallel. The calling thread scores in physical ID order.
    for (start, buf, candidates) in runs {
        for &id in candidates {
            let offset = id as usize * stride - start;
            score(id, bytemuck::cast_slice(&buf[offset..offset + stride]));
        }
    }
    Ok(peak.into_inner())
}

// Input is sorted by physical ID. Merge overlapping or adjacent page ranges.
fn next_run(ids: &[i32], stride: usize, page: usize) -> (usize, usize, usize) {
    let start = ids[0] as usize * stride / page * page;
    let mut end = start;
    for (i, &id) in ids.iter().enumerate() {
        let offset = id as usize * stride;
        if offset / page * page > end {
            return (i, start, end);
        }
        end = (offset + stride).div_ceil(page) * page;
    }
    (ids.len(), start, end)
}

pub fn footprint(mut ids: &[i32], dim: usize, page: usize) -> (usize, usize) {
    let (mut pages, mut reads) = (0, 0);
    while !ids.is_empty() {
        let (count, start, end) = next_run(ids, dim * 4, page);
        pages += (end - start) / page;
        reads += 1;
        ids = &ids[count..];
    }
    (pages, reads)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn crossing_shared_adjacent_and_separate_pages() {
        assert_eq!(footprint(&[1], 768, 4096), (2, 1));
        assert_eq!(footprint(&[0, 1, 2, 3, 12], 768, 4096), (4, 2));
        assert_eq!(footprint(&[0, 1, 2, 3, 12], 768, 16384), (2, 2));
        assert_eq!(footprint(&[0, 1], 2048, 4096), (4, 1));
        assert_eq!(footprint(&[], 768, 4096), (0, 0));
    }

    #[test]
    fn footprint_matches_union_of_individual_pages() {
        use std::collections::BTreeSet;
        for dim in [128, 200, 768, 1024, 1536, 5000] {
            for page in [4096, 16384] {
                let ids = [0, 1, 2, 5, 9, 10, 11, 55, 99, 100];
                let pages: BTreeSet<_> = ids
                    .iter()
                    .flat_map(|&id| {
                        let start = id as usize * dim * 4;
                        start / page..=(start + dim * 4 - 1) / page
                    })
                    .collect();
                let runs = pages
                    .iter()
                    .filter(|&&p| p == 0 || !pages.contains(&(p - 1)))
                    .count();
                assert_eq!(footprint(&ids, dim, page), (pages.len(), runs));
            }
        }
    }

    #[test]
    fn parallel_reads_keep_order_across_shared_pages_and_gaps() {
        use std::io::{Seek, SeekFrom};
        let page = page_size();
        let dim = page / 4 * 3 / 4;
        let rows: Vec<f32> = (0..dim * 64).map(|i| i as f32).collect();
        let path = std::env::temp_dir().join(format!("rinnd-test-{}.tmp", std::process::id()));
        let mut file = File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        fs::remove_file(path).unwrap();
        file.write_all(bytemuck::cast_slice(&rows)).unwrap();
        file.seek(SeekFrom::Start(1)).unwrap();
        let mut buf = MmapMut::map_anon(rows.len() * 4).unwrap();
        let ids = [0, 1, 2, 7, 12, 17, 22, 27, 32, 37, 42, 49, 63];
        for depth in [2, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(depth)
                .build()
                .unwrap();
            let mut seen = Vec::new();
            let peak = parallel_reads(&file, &mut buf, page, &ids, dim * 4, &pool, |id, row| {
                let offset = id as usize * dim;
                assert_eq!(row, &rows[offset..offset + dim]);
                seen.push(id);
            })
            .unwrap();
            assert_eq!(seen, ids);
            assert!((1..=depth).contains(&peak));
            assert_eq!(file.stream_position().unwrap(), 1);
            let err = parallel_reads(
                &file,
                &mut buf,
                page,
                &[64],
                dim * 4,
                &pool,
                |_, _| panic!(),
            )
            .unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        }
    }
}
