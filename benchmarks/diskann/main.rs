//! Native CCNews comparison. All search paths use the published disk indexes.
mod budget;
mod reader;
use anyhow::Result;
use diskann::graph::config;
use diskann_disk::{
    QuantizationType,
    build::{
        builder::build::DiskIndexBuilder,
        configuration::{DiskIndexBuildConfig, VamanaBuildConfig},
    },
    data_model::AdHoc,
    disk_index_build_parameter::{DISK_SECTOR_LEN, MemoryBudget, NumPQChunks},
    storage::DiskIndexWriter,
};
use diskann_providers::storage::FileStorageProvider;
use diskann_vector::distance::Metric;
use serde_json::json;
use std::time::Instant;

const DIM: usize = 768;
fn build(args: &[String]) -> Result<()> {
    let (data, prefix) = (&args[0], &args[1]);
    let degree = args[2].parse()?;
    let list = args[3].parse()?;
    let pq = args[4].parse()?;
    let metric = Metric::L2;
    let graph = config::Builder::new_with(
        degree,
        config::MaxDegree::default_slack(),
        list,
        metric.into(),
        |b| {
            b.saturate_after_prune(true);
        },
    )
    .build()?;
    let config = DiskIndexBuildConfig::new(
        metric,
        8,
        NumPQChunks::new_with(pq, DIM)?,
        VamanaBuildConfig {
            graph,
            memory_budget: MemoryBudget::try_from_gb(8.0)?,
            build_quantization: QuantizationType::FP,
            prefetch_lookahead: None,
        },
    )
    .with_seed(42);
    let writer = DiskIndexWriter::new(data.clone(), prefix.clone(), None, DISK_SECTOR_LEN)?;
    let mut builder = DiskIndexBuilder::<AdHoc<f32>, _>::new(&FileStorageProvider, config, writer);
    let t = Instant::now();
    builder.build()?;
    println!(
        "{}",
        json!({"engine":"diskann","degree":degree,"l_build":list,"pq":pq,
        "seconds": t.elapsed().as_secs_f64(), "threads":8,"sector_bytes":DISK_SECTOR_LEN})
    );
    Ok(())
}

use anyhow::ensure;
use diskann_disk::{
    data_model::CachingStrategy,
    search::{
        provider::{
            disk_provider::DiskIndexSearcher,
            disk_vertex_provider_factory::DiskVertexProviderFactory,
        },
        search_mode::SearchMode,
    },
    storage::disk_index_reader::DiskIndexReader,
};
use diskann_providers::storage::{get_compressed_pq_file, get_disk_index_file, get_pq_pivot_file};
use rayon::prelude::*;
use rinnd_ooc::{GlobalIndex, OpenOptions, Prewarm, SearchOptions};
use std::{
    path::Path,
    sync::atomic::{AtomicU64, AtomicUsize, Ordering},
};
const K: usize = 10;
type Answer = ([u32; K], u32);

fn disk_bytes() -> u64 {
    let mut r = std::mem::MaybeUninit::<libc::rusage_info_v2>::uninit();
    // SAFETY: macOS fills the requested version of this structure on success.
    unsafe {
        assert_eq!(
            libc::proc_pid_rusage(libc::getpid(), libc::RUSAGE_INFO_V2, r.as_mut_ptr().cast()),
            0
        );
        r.assume_init().ri_diskio_bytesread
    }
}

struct Workload {
    budget: Option<budget::Plan>,
    graph_depth: Option<usize>,
    refill: bool,
    traversal_ns: AtomicU64,
    rerank_ns: AtomicU64,
    candidate_checksum: AtomicU64,
    queries: Vec<f32>,
    truth: Vec<u32>,
    mode: String,
    threads: usize,
    reps: usize,
    pool: rayon::ThreadPool,
    initial_bytes: u64,
}

impl Workload {
    fn load(args: &[String]) -> Result<Self> {
        let root = Path::new(&args[0]);
        let threads = args[2].parse::<usize>()?;
        let reps = args[3].parse::<usize>()?;
        let mode = args[1].clone();
        ensure!(threads > 0 && reps > 0 && matches!(mode.as_str(), "warm" | "cold" | "tune"));
        let queries = std::fs::read(root.join("queries.f32"))?;
        let truth = std::fs::read(root.join("truth.i32"))?;
        ensure!(queries.len() == 1000 * DIM * 4 && truth.len() == 1000 * K * 4);
        Ok(Self {
            budget: None,
            graph_depth: None,
            refill: false,
            traversal_ns: AtomicU64::new(0),
            rerank_ns: AtomicU64::new(0),
            candidate_checksum: AtomicU64::new(0),
            queries: bytemuck::cast_slice(&queries).to_vec(),
            truth: bytemuck::cast_slice(&truth).to_vec(),
            mode,
            threads,
            reps,
            pool: rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()?,
            initial_bytes: disk_bytes(),
        })
    }

    fn run<F>(
        &self,
        mut workers: Vec<F>,
        opened: Instant,
        mut result: serde_json::Value,
        index: Option<&GlobalIndex>,
    ) -> Result<()>
    where
        F: FnMut(&[f32]) -> Result<Answer> + Send,
    {
        let ready = opened.elapsed().as_secs_f64();
        let loaded = disk_bytes();
        let (start, len) = if self.mode == "tune" {
            (0, 300)
        } else {
            (300, 700)
        };
        let run = |workers: &mut [F], offset: usize, n: usize, count: usize| {
            let next = AtomicUsize::new(0);
            self.pool.install(|| {
                workers
                    .par_iter_mut()
                    .map(|query| {
                        let mut batch = Vec::with_capacity(count / self.threads + 1);
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            if i >= count {
                                break;
                            }
                            let row = offset + i % n;
                            let vector = &self.queries[row * DIM..(row + 1) * DIM];
                            let now = Instant::now();
                            let (ids, ios) = query(vector)?;
                            batch.push((i, now.elapsed().as_secs_f64() * 1e6, ids, ios));
                        }
                        Ok(batch)
                    })
                    .collect::<Result<Vec<_>>>()
            })
        };
        if self.mode == "warm" {
            run(&mut workers, 0, 300, 300)?;
        }
        let count = self.reps * len;
        if let Some(plan) = &self.budget {
            result["warmup"] = plan.report(true);
        }
        let graph_before = index.and_then(GlobalIndex::graph_cache_stats);
        if self.graph_depth.is_some() {
            index.unwrap().benchmark_reset_graph_peak();
            self.traversal_ns.store(0, Ordering::Relaxed);
            self.rerank_ns.store(0, Ordering::Relaxed);
            self.candidate_checksum.store(0, Ordering::Relaxed);
        }
        let before = disk_bytes();
        let begin = Instant::now();
        let batches = run(&mut workers, start, len, count)?;
        let elapsed = begin.elapsed().as_secs_f64();
        let search_bytes = disk_bytes() - before;
        if let Some(plan) = &self.budget {
            result["budget"] = plan.report(false);
        }
        if let Some(start) = graph_before {
            let mut end = index.and_then(GlobalIndex::graph_cache_stats).unwrap();
            result["warmup"]["graph"] = json!(start);
            end.requests -= start.requests;
            end.misses -= start.misses;
            end.bytes -= start.bytes;
            end.prefetched -= start.prefetched;
            end.prefetch_hits -= start.prefetch_hits;
            end.joined -= start.joined;
            end.refills -= start.refills;
            result["budget"]["graph"] = json!(end);
            if let Some(depth) = self.graph_depth {
                result["graph_depth"] = json!(depth);
                result["graph_policy"] = json!(if self.refill {
                    "refill"
                } else if depth == 1 {
                    "serial"
                } else {
                    "batch"
                });
                result["mean_traversal_us"] =
                    json!(self.traversal_ns.load(Ordering::Relaxed) as f64 / (count * 1000) as f64);
                result["mean_rerank_us"] =
                    json!(self.rerank_ns.load(Ordering::Relaxed) as f64 / (count * 1000) as f64);
                result["candidate_checksum"] =
                    json!(self.candidate_checksum.load(Ordering::Relaxed));
            }
        }
        let mut answers: Vec<_> = batches.into_iter().flatten().collect();
        ensure!(answers.len() == count);
        answers.sort_unstable_by_key(|x| x.0);
        let mut hits = 0;
        let mut io_sum = 0u64;
        let mut digest = 0u64;
        for &(i, _, ids, ios) in &answers {
            let row = start + i % len;
            let truth = &self.truth[row * K..(row + 1) * K];
            ensure!(
                i < len || ids == answers[i % len].2,
                "non-repeatable query {row}"
            );
            for (j, id) in ids.iter().enumerate() {
                ensure!(
                    *id < 495328 && !ids[..j].contains(id),
                    "bad result for query {row}"
                );
                if i < len {
                    hits += usize::from(truth.contains(id));
                    digest = digest.wrapping_mul(1000003).wrapping_add(*id as u64);
                }
            }
            io_sum += ios as u64;
        }
        let mut samples = answers.iter().map(|x| x.1).collect::<Vec<_>>();
        samples.sort_unstable_by(f64::total_cmp);
        let percentile = |p: usize| samples[(count * p).div_ceil(100) - 1];
        result.as_object_mut().unwrap().extend(
            json!({
                "threads":self.threads,"mode":self.mode,"reps":self.reps,"queries":len,
                "ready_ms":ready*1000.0,"elapsed_s":elapsed,"qps":count as f64/elapsed,
                "open_read_bytes":loaded-self.initial_bytes, "search_read_bytes":search_bytes,
                "first_us":answers[0].1,"mean_us":samples.iter().sum::<f64>()/count as f64,
                "p50_us":percentile(50),"p95_us":percentile(95),"p99_us":percentile(99),
                "hits":hits,"recall":hits as f64/(len*K) as f64,"ordered_id_checksum":digest,
            })
            .as_object()
            .unwrap()
            .clone(),
        );
        if result["engine"] == "diskann" {
            // The provider counts vertices before consulting its node cache.
            result["mean_vertex_requests"] = json!(io_sum as f64 / count as f64);
        }
        println!("{}", result);
        Ok(())
    }

    fn disk(&self, args: &[String]) -> Result<()> {
        let prefix = &args[0];
        let nodes: usize = args[1].parse()?;
        let opened = Instant::now();
        let reader = DiskIndexReader::new(
            get_pq_pivot_file(prefix),
            get_compressed_pq_file(prefix),
            &FileStorageProvider,
        )?;
        let cache = if nodes == 0 {
            CachingStrategy::None
        } else {
            CachingStrategy::StaticCacheWithBfsNodes(nodes)
        };
        let source = match &self.budget {
            Some(plan) => reader::Factory::limited(plan.payload.clone()),
            None => reader::Factory::open(get_disk_index_file(prefix), &args[2])?,
        };
        let factory = DiskVertexProviderFactory::new(source, cache)?;
        let index =
            DiskIndexSearcher::<AdHoc<f32>, _>::new(usize::MAX, &reader, factory, Metric::L2)?;
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        for [list, beam] in args[3..].as_chunks::<2>().0 {
            let list = list.parse()?;
            let beam = beam.parse()?;
            let workers = (0..self.threads)
                .map(|_| {
                    |q: &[f32]| -> Result<Answer> {
                        let found = runtime.block_on(index.search(
                            q,
                            K as u32,
                            list,
                            Some(beam),
                            SearchMode::graph(),
                        ))?;
                        ensure!(found.stats.result_count as usize >= K && found.results.len() >= K);
                        Ok((
                            std::array::from_fn(|i| found.results[i].vertex_id),
                            found.stats.query_statistics.total_io_operations,
                        ))
                    }
                })
                .collect();
            self.run(
                workers,
                opened,
                json!({"engine":"diskann","reader":args[2],"nodes":nodes,"list":list,"beam":beam}),
                None,
            )?;
        }
        Ok(())
    }

    fn rinnd(&self, args: &[String]) -> Result<()> {
        let size: usize = args[1].parse()?;
        let reader = &args[2];
        ensure!(matches!(reader.as_str(), "mmap" | "depth4"));
        ensure!(matches!(args[3].as_str(), "service" | "lazy"));
        let prewarm = if args[3] == "service" {
            Prewarm::Service {
                cache_bytes: 512 << 20,
            }
        } else {
            Prewarm::None
        };
        let opened = Instant::now();
        let options = OpenOptions {
            mmap_rows: reader == "mmap",
            prewarm,
            ..Default::default()
        };
        let mut index = if let Some(bytes) = self.budget.as_ref().and_then(|p| p.graph_cache_bytes)
        {
            GlobalIndex::open_paged_with_depth(
                &args[0],
                OpenOptions {
                    direct_io: true,
                    prewarm: Prewarm::Graph,
                    ..options
                },
                bytes,
                if self.graph_depth == Some(2) && !self.refill {
                    2
                } else {
                    1
                },
            )?
        } else {
            GlobalIndex::open(&args[0], options)?
        };
        if self.refill {
            index.benchmark_graph_refill()?;
        } else if let Some(depth @ (4 | 8)) = self.graph_depth {
            index.benchmark_graph_depth(depth)?;
        }
        let info = index.info();
        ensure!(info.rows == 495328 && info.dim == DIM);
        ensure!(matches!(
            (size, info.quantization),
            (4, rinnd_ooc::Quantization::Sq4)
                | (8, rinnd_ooc::Quantization::Sq8)
                | (32, rinnd_ooc::Quantization::Pq32)
                | (64, rinnd_ooc::Quantization::Pq64)
                | (96, rinnd_ooc::Quantization::Pq96)
        ));
        let options = if size > 8 {
            ensure!(args.len() == 6, "PQ needs candidate and reranking widths");
            SearchOptions {
                k: K,
                candidate_width: Some(args[4].parse()?),
                rerank_width: Some(args[5].parse()?),
                epsilon: 0.,
            }
        } else {
            SearchOptions {
                k: K,
                candidate_width: Some(16),
                rerank_width: Some(if size == 4 { 12 } else { 10 }),
                epsilon: if size == 4 { 0.115 } else { 0.08 },
            }
        };
        let workers = (0..self.threads)
            .map(|_| {
                let mut workspace = index.searcher(options)?;
                if let Some(plan) = &self.budget {
                    workspace.benchmark_readers(
                        plan.codes
                            .clone()
                            .map(|c| Box::new(c) as Box<dyn rinnd_ooc::BenchmarkReader>),
                        Box::new(plan.payload.clone()),
                    )?;
                }
                Ok(move |q: &[f32]| -> Result<Answer> {
                    let found = if self.graph_depth.is_some() {
                        let profile = workspace.query_profiled(q)?;
                        self.traversal_ns
                            .fetch_add(profile.traversal.as_nanos() as u64, Ordering::Relaxed);
                        self.rerank_ns
                            .fetch_add(profile.rerank.as_nanos() as u64, Ordering::Relaxed);
                        let digest = workspace.benchmark_walk().1.fold(0u64, |d, (_, id)| {
                            d.wrapping_mul(1000003).wrapping_add(id as u64)
                        });
                        self.candidate_checksum.fetch_add(digest, Ordering::Relaxed);
                        profile.neighbors
                    } else {
                        workspace.query(q)?
                    };
                    ensure!(found.len() == K);
                    Ok((std::array::from_fn(|i| found[i].0 as u32), 0))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut description = json!({"engine":"rinnd","reader":reader,
            "open":args[3],"epsilon":options.epsilon,"rerank":options.rerank_width,
            "candidate_width":options.candidate_width,
            "cache_bytes":index.prewarm_report().required_cache_bytes});
        description[if size > 8 { "pq_bytes" } else { "bits" }] = json!(size);
        if index.graph_cache_stats().is_some() {
            description["open"] = json!("paged+graph");
        }
        self.run(workers, opened, description, Some(&index))
    }

    // Estimate every possible rerank prefix from a single walk per query.
    // Only the first 300 queries are used here.
    fn tune_pq(&self, root: &str) -> Result<()> {
        let index = GlobalIndex::open(
            root,
            OpenOptions {
                mmap_rows: true,
                ..Default::default()
            },
        )?;
        for cw in [
            16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512,
            640, 768, 896, 1024, 1280, 1536, 1792, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 7168,
            8192,
        ] {
            let mut worker = index.searcher(SearchOptions {
                k: K,
                candidate_width: Some(cw),
                rerank_width: Some(K),
                epsilon: 0.,
            })?;
            let mut hist = vec![0; cw];
            let mut visits = 0;
            for i in 0..300 {
                worker.query(&self.queries[i * DIM..(i + 1) * DIM])?;
                let truth = &self.truth[i * K..(i + 1) * K];
                let (seen, candidates) = worker.benchmark_walk();
                visits += seen;
                for (rank, (_, id)) in candidates.enumerate() {
                    hist[rank] += usize::from(truth.contains(&(id as u32)));
                }
            }
            let mut hits = 0;
            for value in &mut hist {
                hits += *value;
                *value = hits;
            }
            let width = |target| hist.iter().position(|&h| h >= target).map(|i| i + 1);
            println!(
                "{}",
                json!({"candidate_width":cw,"visits":visits,"queries":300,
                "hits":hits,"rw95":width(2850),"rw955":width(2865),"rw96":width(2880)})
            );
            if hits >= 2895 && cw >= 160 {
                break;
            }
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    match args.first().map(String::as_str) {
        Some("pq-build") if args.len() == 4 => {
            use rinnd_ooc::{
                PrepareOptions, PrepareSource, Quantization, RowOrder, StagedRows, prepare_index,
            };
            let work = Path::new(&args[1]);
            let source = StagedRows::open(work.join("source"))?;
            let quantization = match args[3].as_str() {
                "32" => Quantization::Pq32,
                "64" => Quantization::Pq64,
                "96" => Quantization::Pq96,
                _ => anyhow::bail!("invalid PQ size"),
            };
            let t = Instant::now();
            let info = prepare_index(
                PrepareSource::Original(source.source()),
                work.join("global"),
                &args[2],
                PrepareOptions {
                    quantization,
                    unit_cosine: true,
                    threads: 8,
                    row_order: RowOrder::NeighborChain,
                    ..Default::default()
                },
            )?;
            let seconds = t.elapsed().as_secs_f64();
            GlobalIndex::open(
                &args[2],
                OpenOptions {
                    verify: true,
                    ..Default::default()
                },
            )?;
            println!(
                "{}",
                json!({"seconds":seconds, "mapped_bytes":info.mapped_bytes(),"code_bytes":info.code_stride})
            );
            Ok(())
        }
        Some("pq-tune") if args.len() == 3 => {
            Workload::load(&[args[1].clone(), "tune".into(), "1".into(), "1".into()])?
                .tune_pq(&args[2])
        }
        Some("budget") if matches!(args.len(), 7 | 9 | 10) => {
            let disk = args[2] == "disk";
            let root = Path::new(&args[3]);
            let limit = args[5].parse::<usize>()? << 20;
            let mut workload =
                Workload::load(&[args[1].clone(), "warm".into(), "1".into(), "1".into()])?;
            if args.len() == 10 {
                ensure!(args[2].starts_with("paged-"));
                workload.refill = args[9] == "refill";
                let depth = if workload.refill { 2 } else { args[9].parse()? };
                ensure!(matches!(depth, 1 | 2 | 4 | 8));
                workload.graph_depth = Some(depth);
            }
            let dir = if disk {
                root.to_owned()
            } else {
                root.join("index")
            };
            workload.budget = Some(budget::Plan::new(
                &dir,
                Path::new(&args[4]),
                limit,
                disk,
                args[2].starts_with("paged-"),
            )?);
            if disk {
                workload.disk(&[
                    root.join("index").to_string_lossy().into_owned(),
                    "0".into(),
                    "budget".into(),
                    args[6].clone(),
                    "4".into(),
                ])
            } else {
                let mut settings = vec![
                    args[3].clone(),
                    args[6].clone(),
                    "depth4".into(),
                    "lazy".into(),
                ];
                settings.extend_from_slice(&args[7..args.len().min(9)]);
                workload.rinnd(&settings)
            }
        }
        Some("build") if args.len() == 6 => build(&args[1..]),
        Some("disk") if args.len() >= 10 && args.len().is_multiple_of(2) => {
            Workload::load(&args[1..5])?.disk(&args[5..])
        }
        Some("rinnd") if matches!(args.len(), 9 | 11) => {
            Workload::load(&args[1..5])?.rinnd(&args[5..])
        }
        _ => anyhow::bail!("use the CCNews driver in benchmarks/ooc_diskann.py"),
    }
}
