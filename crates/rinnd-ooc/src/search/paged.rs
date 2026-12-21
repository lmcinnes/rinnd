//! A shared, capacity-bounded LRU for native CSR neighbor lists. Only offsets
//! are mapped. The directory scales with retained pages, not the graph size.
use crate::{invalid, require, storage, IndexInfo, OpenOptions};
use memmap2::MmapMut;
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::ops::Range;
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

mod ahead;
#[cfg(feature = "bench-cache")]
mod refill;
#[cfg(feature = "bench-cache")]
pub(super) use refill::Refill;

/// Counts application page requests and positioned reads, not physical SSD I/O.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct GraphCacheStats {
    pub page_bytes: usize,
    pub capacity_pages: usize,
    pub resident_pages: usize,
    pub requests: u64,
    pub misses: u64,
    pub bytes: u64,
    /// Additional graph pages read speculatively. Bytes include these reads.
    pub prefetched: u64,
    /// Speculative pages used before eviction, counted on first use.
    pub prefetch_hits: u64,
    /// Maximum overlapping read calls observed within one batch.
    pub peak_reads: usize,
    #[cfg(feature = "bench-cache")]
    pub joined: u64,
    #[cfg(feature = "bench-cache")]
    pub refills: u64,
}

pub(crate) struct PagedEdges {
    file: File,
    length: usize,
    page: usize,
    capacity: usize,
    cache: Mutex<Cache>,
    queue: Option<rayon::ThreadPool>,
    #[cfg(feature = "bench-cache")]
    refill: bool,
}

impl PagedEdges {
    pub(super) fn open(
        dir: &Path,
        info: &IndexInfo,
        options: OpenOptions,
        budget: usize,
    ) -> io::Result<Self> {
        let length = info
            .edges
            .checked_mul(8)
            .ok_or_else(|| invalid("edge file overflow"))?;
        let file = info.checked_file(dir, "neighbors.u64", length, options.verify)?;
        if options.direct_io {
            crate::rerank::direct(&file)?;
        }
        Self::new(file, length, budget)
    }

    fn new(file: File, length: usize, budget: usize) -> io::Result<Self> {
        let page = storage::page_size()?;
        let pages = (budget / page).min(length.div_ceil(page));
        let capacity = pages
            .checked_mul(page)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| invalid("graph cache size overflow"))?;
        let cache = Cache {
            stats: GraphCacheStats {
                page_bytes: page,
                capacity_pages: pages,
                ..Default::default()
            },
            data: (capacity > 0)
                .then(|| MmapMut::map_anon(capacity))
                .transpose()?,
            by_page: HashMap::new(),
            slots: Vec::new(),
            oldest: 0,
        };
        Ok(Self {
            file,
            length,
            page,
            capacity,
            cache: Mutex::new(cache),
            queue: None,
            #[cfg(feature = "bench-cache")]
            refill: false,
        })
    }

    pub(super) fn capacity(&self) -> usize {
        self.capacity
    }
    pub(super) fn scratch_bytes(&self) -> usize {
        #[cfg(feature = "bench-cache")]
        if self.refill {
            return self.page;
        }
        if let Some(pool) = &self.queue {
            return self.page * pool.current_num_threads();
        }
        self.page
    }
    pub(super) fn stats(&self) -> GraphCacheStats {
        self.lock().stats
    }

    fn lock(&self) -> MutexGuard<'_, Cache> {
        self.cache.lock().expect("poisoned graph cache")
    }

    // Warm a deterministic, evenly spaced sample without a page-ID list.
    pub(crate) fn prefill(&self) -> io::Result<u64> {
        let count = self.capacity / self.page;
        if count == 0 {
            return Ok(0);
        }
        let pages = self.length.div_ceil(self.page);
        let mut scratch = MmapMut::map_anon(self.page)?;
        for i in 0..count {
            let page = (i as u128 * pages as u128 / count as u128) as usize;
            self.fetch(page, 0..0, &mut scratch, None)?;
        }
        Ok(self.stats().bytes)
    }

    pub(super) fn parts(
        &self,
        range: Range<usize>,
    ) -> io::Result<impl Iterator<Item = (usize, Range<usize>)> + '_> {
        require(
            range.start <= range.end && range.end <= self.length / 8,
            "invalid CSR offset",
        )?;
        let mut start = range.start * 8;
        let end = range.end * 8;
        Ok(std::iter::from_fn(move || {
            if start == end {
                return None;
            }
            let page = start / self.page;
            let within = start % self.page;
            let n = (self.page - within).min(end - start);
            start += n;
            Some((page, within..within + n))
        }))
    }

    pub(super) fn fetch(
        &self,
        page: usize,
        part: Range<usize>,
        scratch: &mut [u8],
        walk: Option<(&super::Searcher<'_>, f32)>,
    ) -> io::Result<()> {
        {
            let mut cache = self.lock();
            cache.stats.requests += 1;
            if cache.copy(page, part, scratch) {
                return Ok(());
            }
            cache.stats.misses += 1;
        }
        if let (Some(pool), Some((worker, bound))) = (&self.queue, walk) {
            return self.read_batch(pool, page, scratch, worker, bound);
        }
        let len = self.read_page(page, &mut scratch[..self.page])?;
        let mut cache = self.lock();
        cache.stats.peak_reads = cache.stats.peak_reads.max(1);
        cache.stats.bytes += len as u64;
        cache.insert(page, &scratch[..len]);
        Ok(())
    }

    fn read_page(&self, page: usize, scratch: &mut [u8]) -> io::Result<usize> {
        Self::positioned(&self.file, self.length, page, scratch)
    }

    fn positioned(
        file: &File,
        length: usize,
        page: usize,
        scratch: &mut [u8],
    ) -> io::Result<usize> {
        // Misses by independent searchers may overlap. Publish a page only
        // after its entire valid prefix has arrived, including a short tail.
        let offset = page * scratch.len();
        let len = scratch.len().min(length - offset);
        #[cfg(target_os = "linux")]
        {
            // O_DIRECT needs a page-aligned request even at a nonaligned EOF.
            use std::os::unix::fs::FileExt;
            let got = loop {
                match file.read_at(scratch, offset as u64) {
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    result => break result?,
                }
            };
            if got != len {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
        }
        #[cfg(not(target_os = "linux"))]
        storage::read_at(file, &mut scratch[..len], offset as u64)?;
        Ok(len)
    }
}

struct Slot {
    speculative: bool,
    page: usize,
    prev: usize,
    next: usize,
}

struct Cache {
    data: Option<MmapMut>,
    by_page: HashMap<usize, usize>,
    slots: Vec<Slot>,
    // Circular doubly linked list. The predecessor of oldest is newest.
    oldest: usize,
    stats: GraphCacheStats,
}

impl Cache {
    fn copy(&mut self, page: usize, part: Range<usize>, scratch: &mut [u8]) -> bool {
        let Some(slot) = self.lookup(page) else {
            return false;
        };
        if std::mem::take(&mut self.slots[slot].speculative) {
            self.stats.prefetch_hits += 1;
        }
        let offset = slot * self.stats.page_bytes;
        scratch[part.clone()]
            .copy_from_slice(&self.data.as_ref().unwrap()[offset + part.start..offset + part.end]);
        true
    }

    fn lookup(&mut self, page: usize) -> Option<usize> {
        let &slot = self.by_page.get(&page)?;
        if slot == self.oldest {
            self.oldest = self.slots[slot].next;
        } else if self.slots[slot].next != self.oldest {
            let prev = self.slots[slot].prev;
            let next = self.slots[slot].next;
            self.slots[prev].next = next;
            self.slots[next].prev = prev;
            self.newest(slot);
        }
        Some(slot)
    }

    fn newest(&mut self, slot: usize) {
        let tail = self.slots[self.oldest].prev;
        self.slots[slot].prev = tail;
        self.slots[slot].next = self.oldest;
        self.slots[tail].next = slot;
        self.slots[self.oldest].prev = slot;
    }

    fn insert(&mut self, page: usize, bytes: &[u8]) {
        // A concurrent miss may already have installed this immutable page.
        if self.data.is_none() || self.lookup(page).is_some() {
            return;
        }
        let slot = if self.slots.len() < self.stats.capacity_pages {
            let slot = self.slots.len();
            self.slots.push(Slot {
                speculative: false,
                page,
                prev: slot,
                next: slot,
            });
            if slot != 0 {
                self.newest(slot);
            }
            self.stats.resident_pages += 1;
            slot
        } else {
            let slot = self.oldest;
            self.oldest = self.slots[slot].next;
            self.by_page.remove(&self.slots[slot].page);
            self.slots[slot].page = page;
            self.slots[slot].speculative = false;
            slot
        };
        let offset = slot * self.stats.page_bytes;
        self.data.as_mut().unwrap()[offset..offset + bytes.len()].copy_from_slice(bytes);
        self.by_page.insert(page, slot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    // Deliberately non-page-aligned length and IDs above u32::MAX.
    fn fixture(capacity: usize) -> io::Result<(PagedEdges, Vec<u64>)> {
        let page = storage::page_size()?;
        let data: Vec<_> = (0..page / 8 * 4 + 7)
            .map(|i| (1u64 << 33) + i as u64)
            .collect();
        let mut file = tempfile::tempfile()?;
        file.write_all(bytemuck::cast_slice(&data))?;
        Ok((PagedEdges::new(file, data.len() * 8, capacity)?, data))
    }

    fn read(pages: &PagedEdges, range: Range<usize>) -> io::Result<Vec<u64>> {
        let mut buf = MmapMut::map_anon(pages.scratch_bytes())?;
        let mut ids = Vec::new();
        for (page, part) in pages.parts(range)? {
            pages.fetch(page, part.clone(), &mut buf, None)?;
            ids.extend_from_slice(bytemuck::cast_slice(&buf[part]));
        }
        Ok(ids)
    }

    #[test]
    fn cross_page_and_short_tail() -> io::Result<()> {
        let page = storage::page_size()?;
        let per_page = page / 8;
        for budget in [0, page - 1, page, 2 * page + 5, usize::MAX] {
            let (pages, data) = fixture(budget)?;
            assert!(read(&pages, 4..4)?.is_empty());
            assert!(read(&pages, 1..data.len() + 1).is_err());
            for _ in 0..2 {
                let range = per_page - 3..data.len();
                assert_eq!(read(&pages, range.clone())?, data[range]);
            }
            let stats = pages.stats();
            assert_eq!(stats.capacity_pages, (budget / page).min(5));
            assert_eq!(stats.resident_pages, stats.capacity_pages);
            assert_eq!(stats.requests, 10);
            let passes = if stats.capacity_pages == 5 { 1 } else { 2 };
            assert_eq!(stats.misses, 5 * passes);
            assert_eq!(stats.bytes, passes * (data.len() * 8) as u64);
        }
        Ok(())
    }

    #[test]
    fn promotion_and_concurrent_eviction() -> io::Result<()> {
        let page = storage::page_size()?;
        let (pages, data) = fixture(3 * page)?;
        let per_page = page / 8;
        for id in [0, 1, 2, 0, 2, 3, 0, 1] {
            let i = id * per_page;
            assert_eq!(read(&pages, i..i + 1)?, [data[i]]);
        }
        assert_eq!(pages.stats().misses, 5);
        std::thread::scope(|scope| {
            for start in 0..4 {
                let (pages, data) = (&pages, &data);
                scope.spawn(move || {
                    for i in 0..40 {
                        let begin = ((start + i) % 4) * per_page + 10;
                        let range = begin..begin + per_page;
                        let range = range.start..range.end.min(data.len());
                        assert_eq!(read(pages, range.clone()).unwrap(), data[range]);
                    }
                });
            }
        });
        assert_eq!(pages.stats().resident_pages, 3);
        Ok(())
    }

    #[test]
    fn failed_fill_does_not_publish_or_evict() -> io::Result<()> {
        let (pages, data) = fixture(storage::page_size()?)?;
        pages.prefill()?;
        pages.file.set_len(0)?;
        let last = data.len() - 1;
        for _ in 0..2 {
            assert_eq!(
                read(&pages, last..last + 1).unwrap_err().kind(),
                io::ErrorKind::UnexpectedEof
            );
            assert_eq!(read(&pages, 0..1)?, [data[0]]);
        }
        assert_eq!(pages.stats().misses, 3);
        assert_eq!(pages.stats().bytes, pages.page as u64);
        Ok(())
    }
}
