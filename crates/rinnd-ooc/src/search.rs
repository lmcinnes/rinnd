use crate::quantize::Query;
use crate::quantize::{CodeAccess, Codes};
use crate::rerank::{Reranker, Rows};
use crate::storage::{Mapped, Prewarm, SearchFiles};
use crate::{check_unit, invalid, norm, require, IndexInfo, Metric};
use ordered_float::OrderedFloat;
use rinnd_core::tree::validate_tree_topology;
use rinnd_core::{FastRng, VisitedSet};
use std::borrow::Cow;
use std::collections::HashSet;
use std::io;
use std::path::Path;
use std::time::{Duration, Instant};
use std::{cmp::Reverse, collections::BinaryHeap};

#[cfg(feature = "bench-traversal")]
pub(crate) mod benchmark;
#[cfg(feature = "bench-cache")]
mod cache;
mod paged;
mod traversal;
#[cfg(feature = "bench-cache")]
pub use cache::BenchmarkReader;
pub use paged::GraphCacheStats;
use traversal::{VisitPlan, BLOCK};

#[derive(Clone, Copy, Debug)]
pub struct OpenOptions {
    /// Positioned read workers shared across queries. Depth one reads on the caller.
    pub read_depth: usize,
    /// Budget per search workspace. Mapped pages and OS threads are separate.
    pub memory_budget_bytes: usize,
    /// Read and verify every component's CRC, including the FP32 row file.
    pub verify: bool,
    /// Synchronously warm selected search files. Does not read the FP32 payload.
    pub prewarm: Prewarm,
    /// Request cache bypass on macOS or Linux. Filesystem support is required.
    pub direct_io: bool,
    /// Score FP32 rows directly from a read-only mapping on the caller.
    /// No read workers are created. Incompatible with direct_io.
    pub mmap_rows: bool,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            read_depth: 4,
            memory_budget_bytes: 64 << 20,
            verify: false,
            prewarm: Prewarm::None,
            direct_io: false,
            mmap_rows: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SearchOptions {
    pub k: usize,
    /// Retained heap size for the graph walk.
    pub candidate_width: Option<usize>,
    /// Prefix of the code-ranked candidates to score exactly.
    pub rerank_width: Option<usize>,
    pub epsilon: f32,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            k: 10,
            candidate_width: None,
            rerank_width: None,
            epsilon: 0.1,
        }
    }
}

/// Read-only generation shared across threads. Each searcher owns its
/// visited set, heaps and any positioned-read buffers.
pub struct GlobalIndex {
    info: IndexInfo,
    prewarm: crate::PrewarmReport,
    graph: Graph,
    tree: Tree,
    original: OriginalIds,
    codes: CodeAccess,
    // Only routed shards may defer reranking to a shared global row store.
    rows: Option<Rows>,
    budget: usize,
}

enum OriginalIds {
    Identity,
    Tree(Mapped<i32>),
    Chain(Mapped<u64>),
}

impl OriginalIds {
    #[inline]
    fn get(&self, physical: usize) -> usize {
        match self {
            Self::Identity => physical,
            Self::Tree(map) => map[physical] as usize,
            Self::Chain(map) => map[physical] as usize,
        }
    }
}

struct Graph {
    ptr: Mapped<u64>,
    edges: Edges,
}

enum Edges {
    Compact(Mapped<u32>),
    Wide(Mapped<u64>),
    Paged(Box<paged::PagedEdges>),
}

impl Graph {
    fn range(&self, vertex: usize) -> io::Result<std::ops::Range<usize>> {
        let range = self.ptr[vertex] as usize..self.ptr[vertex + 1] as usize;
        require(
            range.start <= range.end && range.end <= self.ptr[self.ptr.len() - 1] as usize,
            "invalid CSR offset",
        )?;
        Ok(range)
    }
}

struct Tree {
    seeds: Option<Mapped<u64>>,
    planes: Mapped<f32>,
    bias: Mapped<f32>,
    children: Mapped<[i32; 2]>,
}

impl Tree {
    fn leaf(&self, query: &[f32]) -> std::ops::Range<usize> {
        let mut rng = FastRng::new(42);
        let mut node = 0;
        loop {
            let [left, right] = self.children[node];
            if left <= 0 {
                return (-left) as usize..(-right) as usize;
            }
            let start = node * query.len();
            let plane = &self.planes[start..start + query.len()];
            let margin = query.iter().zip(plane).map(|(a, b)| a * b).sum::<f32>() + self.bias[node];
            let side = if margin.abs() < 1e-8 {
                rng.next_bool()
            } else {
                margin > 0.
            };
            node = if side { right } else { left } as usize;
        }
    }
}

impl GlobalIndex {
    /// Open a completed immutable index. Do not modify or truncate its files
    /// while any handle is live. Use verify=true to scan all content on open.
    pub fn open(path: impl AsRef<Path>, options: OpenOptions) -> io::Result<Self> {
        Self::open_global(path.as_ref(), options, None)
    }

    /// Read native u64 adjacency pages on demand. The shared cache holds up
    /// to `graph_cache_bytes` of pages, rounded down. Zero disables retention.
    /// Offsets and codes stay mapped. `direct_io` also applies to these reads.
    pub fn open_paged(
        path: impl AsRef<Path>,
        options: OpenOptions,
        graph_cache_bytes: usize,
    ) -> io::Result<Self> {
        Self::open_global(path.as_ref(), options, Some(graph_cache_bytes))
    }

    fn open_global(
        path: &Path,
        options: OpenOptions,
        graph_cache_bytes: Option<usize>,
    ) -> io::Result<Self> {
        let dir = path.join("index");
        let info = IndexInfo::load(&dir)?;
        if graph_cache_bytes.is_some() {
            require(
                info.routing_rows != 0
                    && info.files.contains("neighbors.u64")
                    && !info.files.contains("neighbors.u32"),
                "paged search requires a native global graph with 64-bit neighbors",
            )?;
        }
        let rows = Rows::open(&dir, &info, options, crate::rerank::read_pool(options)?)?;
        Self::open_local(
            dir,
            info,
            options,
            Some(rows),
            None,
            graph_cache_bytes,
            #[cfg(feature = "bench-cold")]
            None,
        )
    }

    pub(crate) fn open_local(
        dir: std::path::PathBuf,
        info: IndexInfo,
        options: OpenOptions,
        rows: Option<Rows>,
        shared_codes: Option<&std::sync::Arc<Codes>>,
        graph_cache_bytes: Option<usize>,
        #[cfg(feature = "bench-cold")] layout: Option<&crate::quantize::cold::Layout>,
    ) -> io::Result<Self> {
        let (n, d, t) = (info.rows, info.dim, info.tree_nodes);
        require(
            options.memory_budget_bytes >= 16 * d + 4096,
            "memory_budget_bytes too small for query",
        )?;
        let native = info.routing_rows > 0;
        let paged = graph_cache_bytes
            .map(|budget| paged::PagedEdges::open(&dir, &info, options, budget))
            .transpose()?;
        let mut files =
            SearchFiles::new(&dir, &info, options, paged.as_ref().map(|p| p.capacity()))?;
        let ptr = files.map("indptr.u64", n + 1)?;
        let open_edges = || -> io::Result<Edges> {
            Ok(if let Some(pages) = paged {
                files.warmer.warm_graph_cache(|| pages.prefill())?;
                Edges::Paged(Box::new(pages))
            } else if native && !info.files.contains("neighbors.u32") {
                Edges::Wide(files.map("neighbors.u64", info.edges)?)
            } else {
                Edges::Compact(files.map("neighbors.u32", info.edges)?)
            })
        };
        #[cfg(not(feature = "bench-cold"))]
        let edges = open_edges()?;
        #[cfg(feature = "bench-cold")]
        let edges = if layout.is_some_and(|l| l.compact) {
            Edges::Compact(Mapped::raw(
                std::fs::File::open(dir.join("neighbors.u32"))?,
                info.edges,
            )?)
        } else {
            open_edges()?
        };
        let graph = Graph { ptr, edges };
        require(
            graph.ptr[0] == 0 && graph.ptr[n] == info.edges as u64,
            "invalid CSR endpoints",
        )?;
        let tree = Tree {
            seeds: native
                .then(|| info.map(&dir, "seeds.u64", info.routing_rows, true))
                .transpose()?,
            planes: files.map("planes.f32", t * d)?,
            bias: files.map("bias.f32", t)?,
            children: info.map(&dir, "children.i32", t, true)?,
        };
        validate_tree_topology(&tree.children, if native { info.routing_rows } else { n })
            .map_err(invalid)?;
        require(
            tree.children.iter().all(|&[a, b]| a > 0 || a > b),
            "empty seed leaf",
        )?;
        let original = if !native {
            OriginalIds::Tree(files.map("original.i32", n)?)
        } else if info.format == crate::storage::CHAIN {
            OriginalIds::Chain(files.map("original.u64", n)?)
        } else {
            OriginalIds::Identity
        };
        let codes = CodeAccess::open(
            &dir,
            &info,
            &mut files,
            shared_codes,
            #[cfg(feature = "bench-cold")]
            layout,
        )?;
        let prewarm = files.warmer.report;
        drop(files);
        Ok(Self {
            info,
            prewarm,
            graph,
            tree,
            original,
            codes,
            rows,
            budget: options.memory_budget_bytes,
        })
    }

    pub fn info(&self) -> &IndexInfo {
        &self.info
    }

    /// Snapshot shared adjacency counters since open, including any prefill.
    /// Mapped graph handles return None.
    pub fn graph_cache_stats(&self) -> Option<GraphCacheStats> {
        match &self.graph.edges {
            Edges::Paged(pages) => Some(pages.stats()),
            _ => None,
        }
    }

    /// Opening policy and actual prewarm reads for this handle.
    pub fn prewarm_report(&self) -> crate::PrewarmReport {
        self.prewarm
    }

    /// A reusable workspace for a sequence of queries with the same options.
    pub fn searcher(&self, options: SearchOptions) -> io::Result<Searcher<'_>> {
        self.build_searcher(options, None)
    }

    fn build_searcher(
        &self,
        options: SearchOptions,
        force_dense: Option<bool>,
    ) -> io::Result<Searcher<'_>> {
        self.searcher_with_budget(options, self.budget, force_dense)
    }

    pub(crate) fn searcher_with_budget(
        &self,
        options: SearchOptions,
        budget: usize,
        force_dense: Option<bool>,
    ) -> io::Result<Searcher<'_>> {
        let n = self.info.rows;
        let (cw, rw) = options.widths(n)?;
        let SearchOptions { k, epsilon, .. } = options;
        let scratch = self
            .rows
            .as_ref()
            .map_or(Ok(0), |rows| rows.scratch_bytes(rw))?;
        // Reserve all fixed storage before choosing the visited representation.
        let edge_scratch = match &self.graph.edges {
            Edges::Paged(pages) => pages.scratch_bytes(),
            _ => 0,
        };
        #[cfg(feature = "bench-cache")]
        let refill_pages = match &self.graph.edges {
            Edges::Paged(pages) if pages.refilling() => Some(pages),
            _ => None,
        };
        #[cfg(feature = "bench-cache")]
        let refill_bytes = refill_pages.map_or(0, |pages| 2 * pages.scratch_bytes());
        #[cfg(not(feature = "bench-cache"))]
        let refill_bytes = 0usize;
        let fixed = scratch as u128
            + refill_bytes as u128
            + edge_scratch as u128
            + (self.info.quantization.parts().unwrap_or(0) * 256 * size_of::<f32>()) as u128
            + (16 * self.info.dim + 4096 + size_of::<[usize; BLOCK]>()) as u128
            + 32 * cw as u128
            + 128 * rw as u128;
        require(
            fixed < budget as u128,
            "search workspace exceeds memory_budget_bytes",
        )?;
        let fixed = fixed as usize;
        let plan = VisitPlan::new(n, budget - fixed, force_dense);
        require(
            plan.max_visits >= cw,
            "search workspace exceeds memory_budget_bytes",
        )?;
        Ok(Searcher {
            #[cfg(feature = "bench-cache")]
            code_reader: None,
            #[cfg(feature = "bench-cache")]
            refill: refill_pages
                .map(|p| paged::Refill::new(p).map(Box::new))
                .transpose()?,
            edge_buffer: (edge_scratch > 0)
                .then(|| memmap2::MmapMut::map_anon(edge_scratch))
                .transpose()?,
            index: self,
            k,
            rw,
            epsilon,
            max_visits: plan.max_visits,
            epochs: VisitedSet::new(if plan.dense { n } else { 0 }),
            dense_count: 0,
            pending: [0; BLOCK],
            query: Query::default(),
            sparse: HashSet::new(),
            frontier: BinaryHeap::new(),
            best: BinaryHeap::with_capacity(cw),
            cw,
            candidates: Vec::with_capacity(cw),
            shortlist: Vec::with_capacity(rw),
            reranker: self
                .rows
                .as_ref()
                .map(|rows| rows.workspace(n, self.info.dim, scratch))
                .transpose()?,
        })
    }

    /// One query, returning original row IDs and exact distances.
    pub fn query(&self, q: &[f32], options: SearchOptions) -> io::Result<Vec<(i64, f32)>> {
        self.searcher(options)?.query(q)
    }
}

pub struct Searcher<'a> {
    edge_buffer: Option<memmap2::MmapMut>,
    #[cfg(feature = "bench-cache")]
    code_reader: Option<cache::Batch>,
    #[cfg(feature = "bench-cache")]
    refill: Option<Box<paged::Refill<'a>>>,
    index: &'a GlobalIndex,
    k: usize,
    rw: usize,
    epsilon: f32,
    max_visits: usize,
    query: Query,
    // Only the selected representation allocates backing storage.
    epochs: VisitedSet,
    dense_count: usize,
    sparse: HashSet<usize>,
    pending: [usize; BLOCK],
    cw: usize,
    frontier: BinaryHeap<Reverse<(OrderedFloat<f32>, usize)>>,
    best: BinaryHeap<(OrderedFloat<f32>, usize)>,
    candidates: Vec<(f32, usize)>,
    shortlist: Vec<usize>,
    reranker: Option<Reranker<'a>>,
}

/// One query with wall-clock durations for the two stages of search.
#[derive(Debug)]
pub struct ProfiledQuery {
    pub neighbors: Vec<(i64, f32)>,
    /// Input validation and normalization, code preparation and graph walk
    /// through extraction of the sorted candidates.
    pub traversal: Duration,
    /// Shortlist selection, FP32 access, scoring and final output ordering.
    pub rerank: Duration,
}

impl Searcher<'_> {
    fn bound(&self) -> f32 {
        if self.best.len() < self.cw {
            return f32::INFINITY;
        }
        let worst = self.best.peek().unwrap().0.into_inner();
        worst + self.epsilon * (worst - self.index.info.min_distance)
    }

    #[inline]
    fn offer(&mut self, id: usize, score: f32, seed: bool, bound: &mut f32) -> io::Result<()> {
        require(score.is_finite(), "nonfinite code distance")?;
        if seed || score < *bound {
            let entry = (OrderedFloat(score), id);
            self.frontier.push(Reverse(entry));
            if self.best.len() < self.cw {
                self.best.push(entry);
            } else if score < self.best.peek().unwrap().0.into_inner() {
                *self.best.peek_mut().unwrap() = entry;
            } else {
                return Ok(());
            }
            *bound = self.bound();
        }
        Ok(())
    }

    /// True when the workspace uses two-byte epoch stamps per index row.
    /// Otherwise it tracks visited IDs in a bounded sparse hash set.
    pub fn uses_dense_visited(&self) -> bool {
        self.epochs.capacity() != 0
    }

    /// Query one vector. A component with too few reachable neighbors is
    /// padded with (-1, +infinity). Budget and I/O failures return errors.
    pub fn query(&mut self, q: &[f32]) -> io::Result<Vec<(i64, f32)>> {
        let q = self.prepare_and_walk(q)?;
        self.rerank(&q)
    }

    /// Run the same stages as `query` with explicit timing. Ordinary queries
    /// do not read the clock.
    pub fn query_profiled(&mut self, q: &[f32]) -> io::Result<ProfiledQuery> {
        let start = Instant::now();
        let q = self.prepare_and_walk(q)?;
        let split = Instant::now();
        let neighbors = self.rerank(&q)?;
        Ok(ProfiledQuery {
            traversal: split - start,
            rerank: split.elapsed(),
            neighbors,
        })
    }

    fn prepare_and_walk<'q>(&mut self, q: &'q [f32]) -> io::Result<Cow<'q, [f32]>> {
        let q = self.prepare_input(q)?;
        #[cfg(feature = "bench-cache")]
        if self.code_reader.is_some() {
            // Never prefetch the backing mapping when using the benchmark reader.
            self.walk::<true, false, true>(&q)?;
            return Ok(q);
        }
        self.walk::<true, true, true>(&q)?;
        Ok(q)
    }

    fn prepare_input<'q>(&self, q: &'q [f32]) -> io::Result<Cow<'q, [f32]>> {
        let info = &self.index.info;
        prepare_query(q, info.dim, info.metric, info.unit_cosine)
    }

    pub(crate) fn query_prepared(&mut self, q: &[f32]) -> io::Result<Vec<(i64, f32)>> {
        self.walk::<true, true, true>(q)?;
        self.rerank(q)
    }

    pub(crate) fn shortlist_len(&self) -> usize {
        self.shortlist.len()
    }

    /// Return the same local prefix that would enter exact reranking. Translate
    /// physical chain positions before applying the shard's global ID map.
    pub(crate) fn shortlist_prepared(
        &mut self,
        q: &[f32],
    ) -> io::Result<impl Iterator<Item = usize> + '_> {
        self.walk::<true, true, true>(q)?;
        Ok(self
            .candidates
            .iter()
            .take(self.rw)
            .map(|&(_, id)| self.index.original.get(id)))
    }

    fn rerank(&mut self, q: &[f32]) -> io::Result<Vec<(i64, f32)>> {
        let info = &self.index.info;
        self.shortlist.clear();
        self.shortlist
            .extend(self.candidates.iter().take(self.rw).map(|&(_, id)| id));
        self.shortlist.sort_unstable();
        let mut exact = Vec::with_capacity(self.rw);
        let reranker = self
            .reranker
            .as_mut()
            .ok_or_else(|| invalid("shard requires shared reranking"))?;
        reranker.visit(&self.shortlist, |id, row| {
            let logical = self.index.original.get(id);
            require(logical < info.rows, "invalid original ID")?;
            let distance = info.metric.distance(q, row);
            require(distance.is_finite(), "nonfinite exact distance")?;
            exact.push((logical as i64, info.metric.public(distance)));
            Ok(())
        })?;
        exact.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        exact.resize(self.k, (-1, f32::INFINITY));
        Ok(exact)
    }
}

#[cfg(test)]
mod tests;

pub(crate) fn prepare_query(
    q: &[f32],
    dim: usize,
    metric: Metric,
    unit_cosine: bool,
) -> io::Result<Cow<'_, [f32]>> {
    require(q.len() == dim, "query dimension does not match the index")?;
    let q = if unit_cosine {
        check_unit(q)?;
        Cow::Borrowed(q)
    } else if metric == Metric::Cosine {
        let length = norm(q)?;
        require(length > 0., "cosine requires nonzero queries")?;
        Cow::Owned(q.iter().map(|&x| (f64::from(x) / length) as f32).collect())
    } else {
        require(q.iter().all(|x| x.is_finite()), "nonfinite query")?;
        Cow::Borrowed(q)
    };
    Ok(q)
}

impl SearchOptions {
    pub(crate) fn widths(self, n: usize) -> io::Result<(usize, usize)> {
        let SearchOptions {
            k,
            candidate_width,
            rerank_width,
            epsilon,
        } = self;
        let rw = rerank_width.unwrap_or_else(|| k.max(12).min(n).min(candidate_width.unwrap_or(n)));
        let cw = candidate_width.unwrap_or_else(|| rw.max(16).min(n));
        require(
            k > 0 && k <= rw && rw <= cw && cw <= n,
            "require 1 <= k <= rerank_width <= candidate_width <= rows",
        )?;
        require(
            epsilon.is_finite() && epsilon >= 0.,
            "epsilon must be finite and nonnegative",
        )?;
        Ok((cw, rw))
    }
}
