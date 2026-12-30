//! Benchmark-only depth-two pipeline. A searcher owns two I/O buffers and
//! rejoins all outstanding work at the end of each walk, including on error.
use super::{MmapMut, PagedEdges};
use crate::search::{Edges, GlobalIndex, Searcher};
use std::fs::File;
use std::io;
use std::ops::Range;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    mpsc::{self, Receiver, Sender},
    Arc,
};

impl GlobalIndex {
    #[doc(hidden)]
    pub fn benchmark_graph_refill(&mut self) -> io::Result<()> {
        self.benchmark_graph_depth(2)?;
        if let Edges::Paged(pages) = &mut self.graph.edges {
            pages.refill = true;
        }
        Ok(())
    }
}

impl PagedEdges {
    pub(in crate::search) fn refilling(&self) -> bool {
        self.refill
    }
}

struct Completion {
    id: usize,
    speculative: bool,
    data: MmapMut,
    len: io::Result<usize>,
    concurrent: usize,
}

pub(in crate::search) struct Refill<'a> {
    pages: &'a PagedEdges,
    file: Arc<File>,
    idle: Vec<MmapMut>,
    pending: Vec<usize>,
    tx: Sender<Completion>,
    rx: Receiver<Completion>,
    active: Arc<AtomicUsize>,
    replaceable: bool,
}

impl<'a> Refill<'a> {
    pub(in crate::search) fn new(pages: &'a PagedEdges) -> io::Result<Self> {
        let (tx, rx) = mpsc::channel();
        Ok(Self {
            pages,
            file: Arc::new(pages.file.try_clone()?),
            idle: vec![
                MmapMut::map_anon(pages.page)?,
                MmapMut::map_anon(pages.page)?,
            ],
            pending: Vec::with_capacity(2),
            tx,
            rx,
            active: Arc::new(AtomicUsize::new(0)),
            replaceable: false,
        })
    }

    fn submit(&mut self, id: usize, speculative: bool) {
        let mut data = self.idle.pop().unwrap();
        let length = self.pages.length;
        let (file, tx, active) = (self.file.clone(), self.tx.clone(), self.active.clone());
        if std::mem::take(&mut self.replaceable) {
            self.pages.lock().stats.refills += 1;
        }
        self.pending.push(id);
        self.pages.queue.as_ref().unwrap().spawn(move || {
            let concurrent = active.fetch_add(1, Ordering::Relaxed) + 1;
            let len = PagedEdges::positioned(&file, length, id, &mut data);
            active.fetch_sub(1, Ordering::Relaxed);
            let _ = tx.send(Completion {
                id,
                data,
                len,
                concurrent,
                speculative,
            });
        });
    }

    fn complete(&mut self, done: Completion) -> io::Result<()> {
        let Completion {
            id,
            data,
            len,
            concurrent,
            speculative,
        } = done;
        let slot = self.pending.iter().position(|&p| p == id).unwrap();
        self.pending.swap_remove(slot);
        // Count only replacements while another request remains outstanding.
        self.replaceable = !self.pending.is_empty();
        self.idle.push(data);
        let len = len?;
        let mut cache = self.pages.lock();
        cache.stats.peak_reads = cache.stats.peak_reads.max(concurrent);
        cache.stats.bytes += len as u64;
        cache.stats.prefetched += u64::from(speculative);
        if !cache.by_page.contains_key(&id) {
            cache.insert(id, &self.idle.last().unwrap()[..len]);
            let slot = cache.by_page[&id];
            cache.slots[slot].speculative = speculative;
        }
        Ok(())
    }

    fn fill(&mut self, worker: &Searcher<'_>, bound: f32) {
        if self.idle.is_empty() {
            return;
        }
        let n = self.pending.len();
        let mut ids = [0; 2];
        ids[..n].copy_from_slice(&self.pending);
        let end = self.pages.select(&mut ids, n, worker, bound);
        for &id in &ids[n..end] {
            self.submit(id, true);
        }
    }

    pub(in crate::search) fn fetch(
        &mut self,
        page: usize,
        part: Range<usize>,
        scratch: &mut [u8],
        worker: &Searcher<'_>,
        bound: f32,
    ) -> io::Result<()> {
        while let Ok(done) = self.rx.try_recv() {
            self.complete(done)?;
        }
        {
            let mut cache = self.pages.lock();
            cache.stats.requests += 1;
            if cache.copy(page, part.clone(), scratch) {
                drop(cache);
                self.fill(worker, bound);
                return Ok(());
            }
            if self.pending.contains(&page) {
                cache.stats.joined += 1;
            } else {
                cache.stats.misses += 1;
            }
        }
        if !self.pending.contains(&page) {
            // A new best candidate can supersede both predictions.
            if self.idle.is_empty() {
                self.complete(self.rx.recv().unwrap())?;
            }
            self.submit(page, false);
        }
        // Refill a vacated slot even while the demanded read is outstanding.
        // Limit reissues against a stale frontier during an unusually slow read.
        let mut extra = 0;
        loop {
            if extra < 2 {
                let before = self.pending.len();
                self.fill(worker, bound);
                extra += self.pending.len() - before;
            }
            let done = self.rx.recv().unwrap();
            let ready = done.id == page;
            if ready && done.len.is_ok() {
                scratch[part.clone()].copy_from_slice(&done.data[part.clone()]);
            }
            let used = ready && done.speculative;
            self.complete(done)?;
            if ready {
                if used {
                    let mut cache = self.pages.lock();
                    if let Some(&slot) = cache.by_page.get(&page) {
                        if std::mem::take(&mut cache.slots[slot].speculative) {
                            cache.stats.prefetch_hits += 1;
                        }
                    }
                }
                // Overlap reads with scoring and the next frontier update.
                self.fill(worker, bound);
                return Ok(());
            }
        }
    }

    pub(in crate::search) fn drain(&mut self) -> io::Result<()> {
        let mut result = Ok(());
        while !self.pending.is_empty() {
            result = result.and(self.complete(self.rx.recv().unwrap()));
        }
        result
    }
}
