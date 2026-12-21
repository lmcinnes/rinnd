//! Batched page reads for a native 64-bit graph. A batch can warm pages
//! for nearby heap entries, but never expands or removes a vertex.
use super::PagedEdges;
use crate::search::{Edges, GlobalIndex, OpenOptions, Searcher};
use crate::{invalid, require};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

const MAX_DEPTH: usize = 8;
const WINDOW: usize = 32;

impl GlobalIndex {
    /// Open a native paged graph with serial (1) or batched (2) graph reads.
    /// Depth two requires room for two adjacency pages. FP32 depth is independent.
    pub fn open_paged_with_depth(
        path: impl AsRef<Path>,
        options: OpenOptions,
        graph_cache_bytes: usize,
        graph_read_depth: usize,
    ) -> io::Result<Self> {
        require(
            matches!(graph_read_depth, 1 | 2),
            "graph_read_depth must be 1 or 2",
        )?;
        let mut index = Self::open_paged(path, options, graph_cache_bytes)?;
        index.configure_depth(graph_read_depth)?;
        Ok(index)
    }

    #[cfg(feature = "bench-cache")]
    #[doc(hidden)]
    pub fn benchmark_graph_depth(&mut self, depth: usize) -> io::Result<()> {
        self.configure_depth(depth)
    }

    fn configure_depth(&mut self, depth: usize) -> io::Result<()> {
        let Edges::Paged(pages) = &mut self.graph.edges else {
            return Err(invalid("graph read depth requires a paged index"));
        };
        require(matches!(depth, 1 | 2 | 4 | 8), "invalid graph read depth")?;
        pages.queue = if depth == 1 {
            None
        } else {
            require(
                pages.capacity / pages.page >= depth,
                "graph cache and neighbor file must both span at least the requested graph_read_depth in pages",
            )?;
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(depth)
                    .build()
                    .map_err(io::Error::other)?,
            )
        };
        #[cfg(feature = "bench-cache")]
        {
            pages.refill = false;
        }
        Ok(())
    }

    #[cfg(feature = "bench-cache")]
    /// Start tracking peak overlapping calls after warmup.
    #[doc(hidden)]
    pub fn benchmark_reset_graph_peak(&self) {
        if let Edges::Paged(pages) = &self.graph.edges {
            pages.lock().stats.peak_reads = 0;
        }
    }
}

impl PagedEdges {
    pub(super) fn select(
        &self,
        ids: &mut [usize],
        mut n: usize,
        worker: &Searcher<'_>,
        bound: f32,
    ) -> usize {
        // A heap's backing slice isn't sorted. Walk its indices best-first
        // with a bounded second heap, leaving all traversal state untouched.
        let heap = worker.frontier.as_slice();
        if n == ids.len() {
            return n;
        }
        let mut next = BinaryHeap::with_capacity(WINDOW + 1);
        if let Some(&first) = heap.first() {
            next.push((first, 0usize));
        }
        for _ in 0..WINDOW {
            let Some((Reverse((score, id)), pos)) = next.pop() else {
                break;
            };
            if score.into_inner() >= bound {
                break;
            }
            for child in [2 * pos + 1, 2 * pos + 2] {
                if let Some(&entry) = heap.get(child) {
                    next.push((entry, child));
                }
            }
            // Defer errors on speculative CSR offsets until a real expansion.
            let Ok(range) = worker.index.graph.range(id) else {
                continue;
            };
            if range.is_empty() {
                continue;
            }
            let page = range.start / (self.page / 8);
            if !ids[..n].contains(&page) && !self.lock().by_page.contains_key(&page) {
                ids[n] = page;
                n += 1;
                if n == ids.len() {
                    break;
                }
            }
        }
        n
    }

    pub(super) fn read_batch(
        &self,
        pool: &rayon::ThreadPool,
        page: usize,
        scratch: &mut [u8],
        worker: &Searcher<'_>,
        bound: f32,
    ) -> io::Result<()> {
        let mut ids = [page; MAX_DEPTH];
        let n = self.select(&mut ids[..pool.current_num_threads()], 1, worker, bound);
        let active = AtomicUsize::new(0);
        let peak = AtomicUsize::new(1);
        let mut lengths = [0; MAX_DEPTH];
        if n == 1 {
            lengths[0] = self.read_page(page, &mut scratch[..self.page])?;
        } else {
            pool.install(|| {
                scratch[..n * self.page]
                    .par_chunks_mut(self.page)
                    .zip(&mut lengths[..n])
                    .enumerate()
                    .with_max_len(1)
                    .try_for_each(|(i, (buf, len))| -> io::Result<()> {
                        let pending = active.fetch_add(1, Ordering::Relaxed) + 1;
                        peak.fetch_max(pending, Ordering::Relaxed);
                        let result = self.read_page(ids[i], buf);
                        active.fetch_sub(1, Ordering::Relaxed);
                        *len = result?;
                        Ok(())
                    })
            })?;
        }
        // No cache lock during I/O. Commit only complete batches in priority
        // order, with the demanded page most recent and still in scratch[0].
        let mut cache = self.lock();
        cache.stats.peak_reads = cache.stats.peak_reads.max(peak.into_inner());
        cache.stats.prefetched += (n - 1) as u64;
        for i in (0..n).rev() {
            let start = i * self.page;
            cache.stats.bytes += lengths[i] as u64;
            if i > 0 && cache.by_page.contains_key(&ids[i]) {
                continue;
            }
            cache.insert(ids[i], &scratch[start..start + lengths[i]]);
            let slot = cache.by_page[&ids[i]];
            cache.slots[slot].speculative = i > 0;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{self, write};
    use crate::{IndexInfo, Metric, OpenOptions, Quantization, SearchOptions};

    // Eight widely spaced seeds, tied PQ scores, lists crossing page
    // boundaries and a short final page even on a 64 KiB page system.
    fn fixture(path: &Path) -> io::Result<()> {
        const N: usize = 256;
        let dir = path.join("index");
        std::fs::create_dir(&dir)?;
        let mut files = storage::Components::default();
        let mut ids = Vec::new();
        let mut offsets = vec![0u64];
        for row in 0..N as u64 {
            ids.extend((0..N as u64).filter(|&i| i != row));
            offsets.push(ids.len() as u64);
        }
        write(&dir, &mut files, "indptr.u64", &offsets)?;
        write(&dir, &mut files, "neighbors.u64", &ids)?;
        write(
            &dir,
            &mut files,
            "seeds.u64",
            &[0u64, 33, 65, 97, 129, 161, 193, 225],
        )?;
        write(&dir, &mut files, "planes.f32", &[0f32; 64])?;
        write(&dir, &mut files, "bias.f32", &[0f32])?;
        write(&dir, &mut files, "children.i32", &[0i32, -8])?;
        write(&dir, &mut files, "codes.u8", &vec![0u8; 64 * N])?;
        write(&dir, &mut files, "centroids.f32", &vec![0f32; 256 * 64])?;
        let rows: Vec<_> = (0..N * 64).map(|i| (i / 64) as f32).collect();
        write(&dir, &mut files, "rows.f32", &rows)?;
        IndexInfo {
            format: storage::NATIVE.into(),
            rows: N,
            dim: 64,
            neighbors: N - 1,
            edges: ids.len(),
            tree_nodes: 1,
            routing_rows: 8,
            quantization: Quantization::Pq64,
            code_stride: 64,
            metric: Metric::SquaredEuclidean,
            unit_cosine: false,
            source_graph: "native".into(),
            source_metric: Metric::SquaredEuclidean,
            data_digest: None,
            min_distance: 0.,
            files,
        }
        .publish(&dir)
    }

    #[test]
    fn demand_order_and_bounds() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        fixture(dir.path())?;
        let page = storage::page_size()?;
        let options = OpenOptions {
            mmap_rows: true,
            ..Default::default()
        };
        let mut mapped = GlobalIndex::open(dir.path(), options)?;
        assert!(mapped.configure_depth(2).is_err());
        let query = [1.; 64];
        let params = SearchOptions {
            candidate_width: Some(64),
            ..Default::default()
        };
        let mut expected = mapped.searcher(params)?;
        let result = expected.query(&query)?;
        for depth in [1, 2, 4, 8] {
            let mut idx = GlobalIndex::open_paged(dir.path(), options, 8 * page)?;
            idx.configure_depth(depth)?;
            let mut searcher = idx.searcher(params)?;
            assert_eq!(searcher.edge_buffer.as_ref().unwrap().len(), page * depth);
            for _ in 0..2 {
                assert_eq!(searcher.query(&query)?, result);
                assert_eq!(searcher.candidates, expected.candidates);
            }
            let stats = idx.graph_cache_stats().unwrap();
            assert_eq!(stats.resident_pages, 8);
            assert!((1..=depth).contains(&stats.peak_reads));
            assert!(stats.prefetched <= stats.misses * (depth - 1) as u64);
            assert_eq!(stats.prefetch_hits > 0, depth > 1);
        }
        let mut idx = GlobalIndex::open_paged(dir.path(), options, page)?;
        for depth in [0, 2, 3, 16] {
            assert!(idx.configure_depth(depth).is_err());
        }
        Ok(())
    }

    #[test]
    fn public_depth_and_workspace_limits() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        fixture(dir.path())?;
        let page = storage::page_size()?;
        let options = OpenOptions {
            mmap_rows: true,
            ..Default::default()
        };
        for invalid in [0, 3, 4, 8] {
            assert!(
                GlobalIndex::open_paged_with_depth(dir.path(), options, 8 * page, invalid).is_err()
            );
        }
        let params = SearchOptions::default();
        let query = [1.; 64];
        let serial = GlobalIndex::open_paged(dir.path(), options, 8 * page)?;
        let batch = GlobalIndex::open_paged_with_depth(dir.path(), options, 8 * page, 2)?;
        assert_eq!(serial.query(&query, params)?, batch.query(&query, params)?);
        assert!(batch.graph_cache_stats().unwrap().prefetched > 0);
        // The same allowance admits one I/O page but not two.
        let allowance = 72 * 1024 + page + 2048;
        assert!(serial.searcher_with_budget(params, allowance, None).is_ok());
        assert!(batch.searcher_with_budget(params, allowance, None).is_err());
        Ok(())
    }

    #[cfg(feature = "bench-cache")]
    #[test]
    fn refill_drains_after_error_and_preserves_candidates() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        fixture(dir.path())?;
        let page = storage::page_size()?;
        let mut idx = GlobalIndex::open_paged(dir.path(), OpenOptions::default(), 8 * page)?;
        idx.benchmark_graph_refill()?;
        let mut worker = idx.searcher(SearchOptions::default())?;
        let query = [1.; 64];
        let path = dir.path().join("index/neighbors.u64");
        let bytes = std::fs::read(&path)?;
        std::fs::write(&path, &bytes[..page])?;
        assert_eq!(
            worker.query(&query).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        assert!(idx.graph_cache_stats().unwrap().resident_pages <= 1);
        std::fs::write(&path, bytes)?;
        let mapped = GlobalIndex::open(dir.path(), OpenOptions::default())?;
        let mut expected = mapped.searcher(SearchOptions::default())?;
        for _ in 0..3 {
            assert_eq!(worker.query(&query)?, expected.query(&query)?);
            assert_eq!(worker.candidates, expected.candidates);
            let stats = idx.graph_cache_stats().unwrap();
            assert!((1..=2).contains(&stats.peak_reads));
            assert!(stats.prefetched > 0 && stats.resident_pages == 8);
        }
        Ok(())
    }

    #[test]
    fn failed_speculative_read_leaves_cache_empty_and_workspace_reusable() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        fixture(dir.path())?;
        let page = storage::page_size()?;
        let mut idx = GlobalIndex::open_paged(dir.path(), OpenOptions::default(), 8 * page)?;
        idx.configure_depth(2)?;
        let mut searcher = idx.searcher(SearchOptions::default())?;
        // Only the demanded page is readable. The file has no live mappings.
        let path = dir.path().join("index/neighbors.u64");
        let bytes = std::fs::read(&path)?;
        std::fs::write(&path, &bytes[..page])?;
        assert_eq!(
            searcher.query(&[1.; 64]).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
        assert_eq!(idx.graph_cache_stats().unwrap().resident_pages, 0);
        std::fs::write(&path, bytes)?;
        assert_eq!(searcher.query(&[1.; 64])?[0].0, 1);
        Ok(())
    }
}
