use super::*;
use crate::{rerank, search::prepare_query, GlobalIndex, OpenOptions, Prewarm, SearchOptions};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

enum Local {
    One(i64, Option<Vec<f32>>),
    Graph(Mapped<i64>, Box<GlobalIndex>),
}

/// Counts across all queries. Repeated hits in different queries count separately.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct PartitionedStats {
    /// Total candidates selected from the individual shard walks.
    pub shortlisted: usize,
    /// Exact FP32 distances computed, including candidates outside the final k.
    pub reranked: usize,
}

/// Immutable partitioned index. The cache holds open mappings, never query
/// workspaces. All local readers share a single bounded positioned-read pool.
pub struct PartitionedIndex {
    root: PathBuf,
    info: PartitionedInfo,
    router: Router,
    options: OpenOptions,
    pool: rerank::ReadPool,
    shared: Option<shared::Store>,
    codes: Option<Arc<quantize::Codes>>,
    prewarm: Option<crate::PrewarmReport>,
    limit: usize,
    cache: Mutex<VecDeque<(usize, Arc<Local>)>>,
    #[cfg(feature = "bench-cold")]
    layout: Option<crate::quantize::cold::Layout>,
}

impl PartitionedIndex {
    /// A zero cache limit releases a shard as soon as its group completes.
    /// Shards open lazily even when search files are prewarmed.
    pub fn open(
        path: impl AsRef<Path>,
        mut options: OpenOptions,
        cache_shards: usize,
    ) -> io::Result<Self> {
        let root = path.as_ref().canonicalize()?;
        let info: PartitionedInfo = load(&root, MANIFEST)?;
        let c = &info.identity;
        crate::check_native_shape(c.rows, c.dim, c.neighbors)?;
        require(
            matches!(
                c.format.as_str(),
                PER_SHARD | SHARED | SHARED_CHAIN | COMPACT
            ) && c.compact() == c.layout.is_some()
                && c.quantization.parts().is_none()
                && c.shared_codes() == info.codes.is_some()
                && (!c.shared_codes() || c.shared())
                && c.shared() == info.shared_crc32.is_some()
                && c.chain() == info.physical_crc32.is_some()
                && (!c.shared() || info.shards.iter().all(|s| s.row_bytes == 0))
                && c.clusters <= i32::MAX as usize
                && c.clusters == info.shards.len()
                && c.spill > 0
                && c.spill < c.clusters
                && info
                    .shards
                    .iter()
                    .all(|s| s.rows <= c.rows && s.rows < i32::MAX as usize)
                && info.shard_sizes().map(|n| n as u128).sum::<u128>()
                    == c.rows as u128 * c.spill as u128,
            "invalid routed manifest",
        )?;
        require(
            options.memory_budget_bytes >= 16 * c.dim + 4096,
            "memory_budget_bytes too small for query",
        )?;
        let router = router(&root, c)?;
        let pool = rerank::read_pool(options)?;
        let shared = info
            .shared_crc32
            .map(|crc| {
                shared::Store::open(&root, c, crc, info.physical_crc32, options, pool.clone())
            })
            .transpose()?;
        let codes = info
            .codes
            .as_ref()
            .map(|files| codes::open(&root, c, files, options.verify))
            .transpose()?;
        let prewarm = (options.prewarm != Prewarm::None || options.verify)
            .then(|| prewarm::run(&root, &info, options))
            .transpose()?;
        // Warming is per generation, never per cache miss.
        options.prewarm = Prewarm::None;
        if options.verify {
            for (j, entry) in info.shards.iter().enumerate() {
                validate_local(&root.join(format!("c{j:05}")), entry, c, true)?;
            }
            options.verify = false;
        }
        Ok(Self {
            root,
            info,
            router,
            options,
            pool,
            shared,
            codes,
            prewarm,
            limit: cache_shards,
            cache: Mutex::new(VecDeque::new()),
            #[cfg(feature = "bench-cold")]
            layout: None,
        })
    }

    #[cfg(all(feature = "bench-cold", feature = "python"))]
    pub(crate) fn open_experiment(
        path: &Path,
        compact: bool,
        code_layout: &str,
        mmap_rows: bool,
    ) -> io::Result<Self> {
        let mut index = Self::open(
            path,
            OpenOptions {
                mmap_rows,
                ..Default::default()
            },
            16,
        )?;
        index.layout = Some(crate::quantize::cold::Layout::open(
            &index.root,
            &index.info,
            compact,
            code_layout,
        )?);
        Ok(index)
    }

    pub fn info(&self) -> &PartitionedInfo {
        &self.info
    }
    /// Page-rounded graph and code footprint. For a lazy open, read
    /// shard manifests only when this report is explicitly requested.
    pub fn prewarm_report(&self) -> io::Result<crate::PrewarmReport> {
        if let Some(report) = self.prewarm {
            return Ok(report);
        }
        prewarm::run(&self.root, &self.info, self.options)
    }

    pub fn cached_shards(&self) -> usize {
        self.cache.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    fn acquire(&self, j: usize) -> io::Result<Arc<Local>> {
        let mut cache = self
            .cache
            .lock()
            .map_err(|_| io::Error::other("shard cache poisoned"))?;
        if let Some(i) = cache.iter().position(|(id, _)| *id == j) {
            let pair = cache.remove(i).unwrap();
            let handle = Arc::clone(&pair.1);
            cache.push_front(pair);
            return Ok(handle);
        }
        if cache.len() == self.limit {
            cache.pop_back();
        }
        let path = self.root.join(format!("c{j:05}"));
        let entry = &self.info.shards[j];
        let local = validate_local(&path, entry, &self.info.identity, false)?;
        let id_path = path.join(IDS);
        regular(&id_path)?;
        let ids = Mapped::<i64>::raw(fs::File::open(id_path)?, entry.rows)?;
        let handle = Arc::new(if let Some(info) = local {
            let dir = path.join("index");
            let rows = self
                .shared
                .is_none()
                .then(|| rerank::Rows::open(&dir, &info, self.options, self.pool.clone()))
                .transpose()?;
            let index = GlobalIndex::open_local(
                dir,
                info,
                self.options,
                rows,
                self.codes.as_ref(),
                None,
                #[cfg(feature = "bench-cold")]
                self.layout.as_ref(),
            )?;
            Local::Graph(ids, Box::new(index))
        } else {
            Local::One(
                ids[0],
                self.shared
                    .is_none()
                    .then(|| read_checked(&path.join(ONE), self.info.dim(), entry.payload_crc32))
                    .transpose()?,
            )
        });
        if self.limit != 0 {
            cache.push_front((j, Arc::clone(&handle)));
        }
        Ok(handle)
    }

    fn validate_probes(&self, probes: usize) -> io::Result<()> {
        require(
            probes > 0 && probes <= self.info.n_clusters(),
            "require 1 <= probes <= n_clusters",
        )?;
        require(
            probes <= self.options.memory_budget_bytes / 32,
            "routing exceeds memory_budget_bytes",
        )
    }

    /// Lowest B1 costs in order, including offsets and cluster-ID tie breaks.
    pub fn route(&self, query: &[f32], probes: usize) -> io::Result<Vec<u32>> {
        self.validate_probes(probes)?;
        let q = prepare_query(
            query,
            self.info.dim(),
            self.info.metric(),
            self.info.unit_cosine(),
        )?;
        let mut top = vec![(0., 0); probes];
        self.router.nearest(&q, &mut top);
        require(top[probes - 1].0.is_finite(), "nonfinite routing score")?;
        Ok(top.into_iter().map(|(_, id)| id).collect())
    }

    pub fn query(
        &self,
        query: &[f32],
        probes: usize,
        options: SearchOptions,
    ) -> io::Result<Vec<(i64, f32)>> {
        require(
            query.len() == self.info.dim(),
            "query dimension does not match the index",
        )?;
        Ok(self.query_batch(query, probes, options)?.pop().unwrap())
    }

    /// Flat row-major batch. Group query IDs by shard within bounded blocks.
    pub fn query_batch(
        &self,
        queries: &[f32],
        probes: usize,
        options: SearchOptions,
    ) -> io::Result<Vec<Vec<(i64, f32)>>> {
        self.query_batch_with_stats(queries, probes, options, &mut PartitionedStats::default())
    }

    /// Accumulate candidate and FP32 scoring counts in the supplied counters.
    pub fn query_batch_with_stats(
        &self,
        queries: &[f32],
        probes: usize,
        options: SearchOptions,
        stats: &mut PartitionedStats,
    ) -> io::Result<Vec<Vec<(i64, f32)>>> {
        let d = self.info.dim();
        require(queries.len().is_multiple_of(d), "partial query row")?;
        self.validate_probes(probes)?;
        let (cw, rw) = options.widths(self.info.rows())?;
        let k = options.k;
        require(
            k <= self.options.memory_budget_bytes / 64,
            "merge exceeds memory_budget_bytes",
        )?;
        // Reserve all local shortlist slots before walking. Shard walks and
        // shared reranking run in separate phases and can reuse the budget.
        // Caller inputs and returned result arrays are outside the budget.
        let width = if self.shared.is_some() {
            probes
                .checked_mul(rw)
                .ok_or_else(|| invalid("shortlist size overflow"))?
        } else {
            0
        };
        let per_row = 16 * probes as u128 + 4 * d as u128 + 64 + 8 * width as u128;
        let fixed = 8 * probes as u128 + 64 * k as u128;
        let budget = self.options.memory_budget_bytes as u128;
        require(
            fixed + per_row <= budget,
            "routing shortlist exceeds memory_budget_bytes",
        )?;
        let remaining = (budget - fixed) as usize;
        let per_row = per_row as usize;
        let block = (remaining / 4 / per_row).clamp(1, 256);
        let mut output = Vec::with_capacity(queries.len() / d);
        let mut top = vec![(0., 0); probes];
        for data in queries.chunks(d * block) {
            let first = output.len();
            let mut groups = Vec::with_capacity(data.len() / d * probes);
            let mut rows = Vec::with_capacity(data.len() / d);
            let mut lists = Vec::new();
            if self.shared.is_some() {
                lists.resize_with(data.len() / d, || Vec::with_capacity(width));
            }
            for (i, row) in data.chunks_exact(d).enumerate() {
                let q = prepare_query(row, d, self.info.metric(), self.info.unit_cosine())?;
                self.router.nearest(&q, &mut top);
                require(top[probes - 1].0.is_finite(), "nonfinite routing score")?;
                for &(_, j) in &top {
                    if self.info.shards[j as usize].rows > 0 {
                        groups.push((j as usize, i));
                    }
                }
                rows.push(q);
                output.push(Vec::new());
            }
            let available = remaining - rows.len() * per_row;
            groups.sort_unstable();
            for group in groups.chunk_by(|a, b| a.0 == b.0) {
                let shard = self.acquire(group[0].0)?;
                match &*shard {
                    Local::One(id, vector) => {
                        require((*id as usize) < self.info.rows(), "invalid global shard ID")?;
                        for &(_, i) in group {
                            if let Some(vector) = vector {
                                let metric = self.info.metric();
                                let distance = metric.public(metric.distance(&rows[i], vector));
                                require(distance.is_finite(), "nonfinite exact distance")?;
                                merge(&mut output[first + i], [(*id, distance)], k);
                                stats.shortlisted += 1;
                                stats.reranked += 1;
                            } else {
                                lists[i].push(*id as usize);
                            }
                        }
                    }
                    Local::Graph(ids, index) => {
                        let n = ids.len();
                        let search_options = SearchOptions {
                            k: k.min(n),
                            candidate_width: Some(cw.min(n)),
                            rerank_width: Some(rw.min(n)),
                            epsilon: options.epsilon,
                        };
                        let mut search =
                            index.searcher_with_budget(search_options, available, None)?;
                        for &(_, i) in group {
                            if self.shared.is_some() {
                                for local in search.shortlist_prepared(&rows[i])? {
                                    let &id = ids
                                        .get(local)
                                        .ok_or_else(|| invalid("invalid original ID"))?;
                                    require(
                                        (id as usize) < self.info.rows(),
                                        "invalid global shard ID",
                                    )?;
                                    lists[i].push(id as usize);
                                }
                                continue;
                            }
                            let mut results = search.query_prepared(&rows[i])?;
                            stats.shortlisted += search.shortlist_len();
                            stats.reranked += search.shortlist_len();
                            results.retain(|&(id, _)| id >= 0);
                            for (id, _) in &mut results {
                                *id = ids[*id as usize];
                                require(
                                    (*id as usize) < self.info.rows(),
                                    "invalid global shard ID",
                                )?;
                            }
                            merge(&mut output[first + i], results, k);
                        }
                    }
                }
            }
            if let Some(store) = &self.shared {
                let mut scorer = shared::Scorer::new(store, &self.info, width, available)?;
                for (i, ids) in lists.iter_mut().enumerate() {
                    let exact = scorer.score(&rows[i], ids, stats)?;
                    output[first + i].extend_from_slice(&exact[..k.min(exact.len())]);
                }
            }
            for row in &mut output[first..] {
                row.resize(k, (-1, f32::INFINITY));
            }
        }
        Ok(output)
    }
}

fn merge(best: &mut Vec<(i64, f32)>, next: impl IntoIterator<Item = (i64, f32)>, k: usize) {
    best.extend(next);
    best.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    best.dedup_by_key(|a| a.0);
    best.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    best.truncate(k);
}
