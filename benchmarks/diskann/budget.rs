//! A single-caller, bounded file-page cache shared by the two benchmark adapters.
//! The warmup and timed requests see only the cache and an uncached file handle.
use anyhow::{Result, ensure};
use diskann_disk::search::provider::aligned_file_reader::AlignedRead;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::{
    fs::File,
    io,
    os::{fd::AsRawFd, unix::fs::FileExt},
    path::Path,
    sync::{Arc, Mutex},
};

const PAGE: usize = 16_384;
const ABSENT: usize = usize::MAX;
const BATCH: usize = 128; // 64 records, each spanning at most two pages.

struct Slot {
    id: usize,
    next: usize,
    prev: usize,
}

struct Lru {
    file: File,
    length: usize,
    pool: Arc<rayon::ThreadPool>,
    by_id: Vec<usize>,
    slots: Vec<Slot>,
    head: usize,
    capacity: usize,
    data: memmap2::MmapMut,
    pending: Vec<(usize, usize)>,
    requests: u64,
    misses: u64,
    bytes: u64,
}

impl Lru {
    fn new(
        seed: &Path,
        live: &Path,
        capacity: usize,
        pool: Arc<rayon::ThreadPool>,
    ) -> Result<Self> {
        use std::os::unix::fs::MetadataExt;
        let file = File::open(live)?;
        let source = File::open(seed)?;
        let length = file.metadata()?.len() as usize;
        ensure!(
            source.metadata()?.ino() != file.metadata()?.ino()
                && source.metadata()?.len() == length as u64
        );
        for (cmd, val) in [(libc::F_NOCACHE, 1), (libc::F_RDAHEAD, 0)] {
            // SAFETY: each flag takes one integer argument on a live FD.
            if unsafe { libc::fcntl(file.as_raw_fd(), cmd, val) } < 0 {
                return Err(io::Error::last_os_error().into());
            }
        }
        let pages = length.div_ceil(PAGE);
        let capacity = capacity.min(pages);
        ensure!(
            capacity == 0 || capacity >= BATCH,
            "cache cannot hold a single batch"
        );
        // Without cache space, use only an I/O batch and forget it after copying.
        let n = capacity.max(BATCH);
        let mut by_id = vec![ABSENT; pages];
        let mut slots = Vec::with_capacity(n);
        let mut data = memmap2::MmapMut::map_anon(n * PAGE)?;
        for i in 0..n {
            // Uniformly spaced initial pages, independent of the query set.
            // Read the seed inode once and close it before serving any requests.
            let id = if let Some(id) = (i * pages).checked_div(capacity) {
                let offset = id * PAGE;
                source.read_exact_at(
                    &mut data[i * PAGE..i * PAGE + PAGE.min(length - offset)],
                    offset as u64,
                )?;
                by_id[id] = i;
                id
            } else {
                ABSENT
            };
            slots.push(Slot {
                id,
                next: (i + 1) % n,
                prev: (i + n - 1) % n,
            });
        }
        Ok(Self {
            file,
            length,
            pool,
            by_id,
            slots,
            data,
            head: 0,
            capacity,
            pending: Vec::with_capacity(BATCH),
            requests: 0,
            misses: 0,
            bytes: 0,
        })
    }

    fn touch(&mut self, id: usize) {
        self.requests += 1;
        let mut slot = self.by_id[id];
        if slot == ABSENT {
            self.misses += 1;
            slot = self.head;
            let victim = &mut self.slots[slot];
            if victim.id != ABSENT {
                self.by_id[victim.id] = ABSENT;
            }
            victim.id = id;
            self.by_id[id] = slot;
            let offset = id * PAGE;
            self.bytes += PAGE.min(self.length - offset) as u64;
            self.pending.push((slot, offset));
        }
        // Circular list, oldest at head. Move the touched slot to the tail.
        if slot == self.head {
            self.head = self.slots[slot].next;
        } else {
            let (prev, next) = (self.slots[slot].prev, self.slots[slot].next);
            self.slots[prev].next = next;
            self.slots[next].prev = prev;
            let tail = self.slots[self.head].prev;
            self.slots[tail].next = slot;
            self.slots[self.head].prev = slot;
            self.slots[slot].prev = tail;
            self.slots[slot].next = self.head;
        }
    }

    fn fetch(&mut self, ranges: impl Iterator<Item = (usize, usize)>) -> io::Result<()> {
        let mut count = 0;
        for (offset, len) in ranges {
            if len == 0 || offset > self.length || len > self.length - offset {
                return Err(io::ErrorKind::UnexpectedEof.into());
            }
            for id in offset / PAGE..=(offset + len - 1) / PAGE {
                count += 1;
                if count > BATCH {
                    return Err(io::ErrorKind::InvalidInput.into());
                }
                self.touch(id);
            }
        }
        if self.pending.is_empty() {
            return Ok(());
        }
        // Fill distinct slots directly in the page-aligned slab. Sorting lets
        // us split safe, disjoint slices without moving any cached payload.
        if let [(slot, offset)] = self.pending.as_slice() {
            let start = slot * PAGE;
            self.file.read_exact_at(
                &mut self.data[start..start + PAGE.min(self.length - *offset)],
                *offset as u64,
            )?;
        } else {
            self.pending.sort_unstable();
            let mut reads = Vec::with_capacity(self.pending.len());
            let mut tail = &mut self.data[..];
            let mut end = 0;
            for &(slot, offset) in &self.pending {
                let start = slot * PAGE;
                let (buf, rest) = tail[start - end..].split_at_mut(PAGE);
                reads.push((offset, &mut buf[..PAGE.min(self.length - offset)]));
                tail = rest;
                end = start + PAGE;
            }
            self.pool.install(|| {
                reads
                    .into_par_iter()
                    .with_max_len(1)
                    .try_for_each(|(offset, buf)| self.file.read_exact_at(buf, offset as u64))
            })?;
        }
        self.pending.clear();
        Ok(())
    }

    fn copy(&self, mut offset: usize, mut out: &mut [u8]) {
        while !out.is_empty() {
            let data = &self.data[self.by_id[offset / PAGE] * PAGE..];
            let start = offset % PAGE;
            let n = out.len().min(PAGE - start);
            out[..n].copy_from_slice(&data[start..start + n]);
            offset += n;
            out = &mut out[n..];
        }
    }

    fn finish(&mut self) {
        if self.capacity == 0 {
            for slot in &mut self.slots {
                if slot.id != ABSENT {
                    self.by_id[slot.id] = ABSENT;
                    slot.id = ABSENT;
                }
            }
        }
    }
}

#[derive(Clone)]
pub struct Cache(Arc<Mutex<Lru>>);

impl Cache {
    pub fn sectors(&self, reads: &mut [AlignedRead<u8>]) -> io::Result<()> {
        let mut c = self.0.lock().unwrap();
        c.fetch(
            reads
                .iter()
                .map(|r| (r.offset() as usize, r.aligned_buf().len())),
        )?;
        for r in reads {
            c.copy(r.offset() as usize, r.aligned_buf_mut());
        }
        c.finish();
        Ok(())
    }
    fn counters(&self, reset: bool) -> Value {
        let mut c = self.0.lock().unwrap();
        let stats = json!({"capacity_pages":c.capacity,"requests":c.requests,"misses":c.misses,"bytes":c.bytes});
        if reset {
            c.misses = 0;
            c.requests = 0;
            c.bytes = 0;
        }
        stats
    }
}

impl rinnd_ooc::BenchmarkReader for Cache {
    fn read(&mut self, ids: &[usize], out: &mut [u8]) -> io::Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let stride = out.len() / ids.len();
        let mut c = self.0.lock().unwrap();
        // Long PQ shortlists can exceed the scratch slab. At most two
        // pages per record. Keep the same four readers for every batch.
        for (ids, buf) in ids
            .chunks(BATCH / 2)
            .zip(out.chunks_mut(BATCH / 2 * stride))
        {
            c.fetch(ids.iter().map(|&id| (id * stride, stride)))?;
            for (&id, dst) in ids.iter().zip(buf.chunks_exact_mut(stride)) {
                c.copy(id * stride, dst);
            }
            c.finish();
        }
        Ok(())
    }
}

pub struct Plan {
    pub codes: Option<Cache>,
    pub payload: Cache,
    pub graph_cache_bytes: Option<usize>,
    fixed: usize,
    limit: usize,
}

impl Plan {
    pub fn new(root: &Path, seed: &Path, limit: usize, disk: bool, paged: bool) -> Result<Self> {
        ensure!(libc_page_size() == PAGE && limit.is_multiple_of(PAGE));
        let payload = if disk { "index_disk.index" } else { "rows.f32" };
        let mut fixed = 0;
        let mut code_size = 0;
        let mut graph_size = 0;
        for entry in root.read_dir()? {
            let entry = entry?;
            let name = entry.file_name();
            let bytes = (entry.metadata()?.len() as usize).next_multiple_of(PAGE);
            if paged && name == "neighbors.u64" {
                graph_size = bytes;
            } else if !paged && name == "codes.u8" {
                code_size = bytes;
            } else if name != payload {
                fixed += bytes;
            }
        }
        ensure!(fixed <= limit, "budget below fixed index footprint");
        ensure!(!paged || graph_size > 0, "missing global adjacency file");
        let graph_cache_bytes = paged.then(|| graph_size.min(limit - fixed));
        let pool = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(4).build()?);
        let make = |name: &str, bytes: usize| -> Result<Cache> {
            Ok(Cache(Arc::new(Mutex::new(Lru::new(
                &seed.join(name),
                &root.join(name),
                bytes / PAGE,
                pool.clone(),
            )?))))
        };
        let codes = if code_size <= limit - fixed {
            fixed += code_size;
            None
        } else {
            Some(make("codes.u8", limit - fixed)?)
        };
        let remaining = if codes.is_some() {
            0
        } else {
            limit - fixed - graph_cache_bytes.unwrap_or(0)
        };
        let cache = make(payload, remaining)?;
        Ok(Self {
            codes,
            payload: cache,
            graph_cache_bytes,
            fixed,
            limit,
        })
    }
    pub fn report(&self, reset: bool) -> Value {
        json!({"limit_bytes":self.limit,"fixed_bytes":self.fixed,"page_bytes":PAGE,
            "codes":self.codes.as_ref().map(|c| c.counters(reset)),
            "payload":self.payload.counters(reset)})
    }
}

fn libc_page_size() -> usize {
    // SAFETY: sysconf takes a constant parameter and no pointers.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rinnd_ooc::BenchmarkReader;
    use std::fs;

    fn fixture(capacity: usize) -> (Cache, Vec<u8>) {
        // 130 pages including a short last page. Even prefill leaves 64 and
        // 129 on disk with a 128-page cache.
        let data = (0..PAGE * 129 + 512)
            .map(|i| ((i / PAGE + 3 * i) % 251) as u8)
            .collect::<Vec<_>>();
        let root = std::env::temp_dir().join(format!(
            "rinnd-lru-{}-{:?}-{capacity}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir(&root).unwrap();
        let (live, seed) = (root.join("live"), root.join("seed"));
        for p in [&live, &seed] {
            fs::write(p, &data).unwrap();
        }
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap(),
        );
        let state = Lru::new(&seed, &live, capacity, pool).unwrap();
        // Open file descriptors remain valid after unlink on macOS.
        fs::remove_file(live).unwrap();
        fs::remove_file(seed).unwrap();
        fs::remove_dir(root).unwrap();
        (Cache(Arc::new(Mutex::new(state))), data)
    }

    #[test]
    fn promotion_eviction_and_short_last_page() {
        let (cache, data) = fixture(BATCH);
        let mut lru = cache.0.lock().unwrap();
        lru.fetch(
            [
                (0, 1),
                (64 * PAGE - 4, 12),
                (129 * PAGE, 512),
                (64 * PAGE, 1),
            ]
            .into_iter(),
        )
        .unwrap();
        assert_eq!(lru.misses, 2);
        assert_eq!(lru.bytes, PAGE as u64 + 512);
        assert_ne!(lru.by_id[0], ABSENT);
        assert_eq!(lru.by_id[1], ABSENT);
        assert_eq!(lru.by_id[2], ABSENT);
        for (at, size) in [(64 * PAGE - 4, 12), (129 * PAGE, 512)] {
            let mut buf = vec![0; size];
            lru.copy(at, &mut buf);
            assert_eq!(buf, &data[at..at + size]);
        }
        lru.fetch([(PAGE, 1), (2 * PAGE, 1)].into_iter()).unwrap();
        assert_eq!(lru.misses, 4);
        assert!(lru.fetch([(data.len(), 1)].into_iter()).is_err());
    }

    #[test]
    fn zero_capacity_coalesces_only_within_batch() {
        let (mut cache, data) = fixture(0);
        let mut out = vec![0; 3 * 3072];
        for n in 1..=2 {
            cache.read(&[5, 4, 5], &mut out).unwrap();
            for (id, chunk) in [5, 4, 5].into_iter().zip(out.as_chunks::<3072>().0) {
                assert_eq!(chunk, &data[id * 3072..(id + 1) * 3072]);
            }
            assert_eq!(cache.counters(false)["misses"], n * 2);
        }
    }

    #[test]
    fn long_shortlist_uses_bounded_batches() {
        let (mut cache, data) = fixture(0);
        let ids: Vec<_> = (0..512).collect();
        let mut out = vec![0; ids.len() * 3072];
        cache.read(&ids, &mut out).unwrap();
        assert_eq!(out, &data[..out.len()]);
        assert_eq!(cache.counters(false)["misses"], 96);
    }
}
