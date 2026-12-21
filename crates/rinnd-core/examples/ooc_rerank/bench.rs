use super::disk::{bytes_read, footprint, page_size, RerankFile};
use rinnd_core::distance::affine::{
    AffineCodes, AffineKind, AffineQuery, DEFAULT_SQ4_CLIP_QUANTILE,
};
use rinnd_core::distance::{DirectNormalizedCosine, Distance};
use rinnd_core::graph::SearchGraph;
use rinnd_core::search::{greedy_search_affine_with_workspace_initialized, SearchWorkspace};
use rinnd_core::tree::{build_hub_tree, FlatTree};
use rinnd_core::FastRng;
use serde_json::json;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::Path;
use std::time::Instant;

const K: usize = 10;
const REPEATS: usize = 6;
const CALIBRATION: usize = 300;
const TARGET: f64 = 0.955; // 0.5 percentage point margin on the tuning split

struct Index {
    dim: usize,
    graph: SearchGraph,
    tree: FlatTree,
    original: Vec<usize>,
    min_distance: f32,
    queries: Vec<f32>,
    truth: Vec<[i32; K]>,
}

fn read<T: bytemuck::Pod>(path: &Path, count: usize) -> io::Result<Vec<T>> {
    let mut f = File::open(path)?;
    assert_eq!(f.metadata()?.len(), (count * size_of::<T>()) as u64);
    let mut out = vec![T::zeroed(); count];
    f.read_exact(bytemuck::cast_slice_mut(&mut out))?;
    Ok(out)
}

impl Index {
    fn load(dir: &Path) -> io::Result<(Self, Vec<f32>)> {
        assert!(cfg!(target_endian = "little"));
        let shape: Vec<usize> = fs::read_to_string(dir.join("shape.txt"))?
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        let [n, dim, nq, k] = shape.try_into().unwrap();
        assert!(nq > CALIBRATION && dim > 0 && k > 0 && n * k * 2 < i32::MAX as usize);
        let data = read::<f32>(&dir.join("train.f32"), n * dim)?;
        let queries = read::<f32>(&dir.join("queries.f32"), nq * dim)?;
        let truth = read::<[i32; K]>(&dir.join("truth.i32"), nq)?;
        let ids = read::<i32>(&dir.join("graph.i32"), n * k)?;
        let mut dist = read::<f32>(&dir.join("graph.f32"), n * k)?;
        assert!(ids.iter().all(|&i| i == -1 || (i as usize) < n));
        // The PyNNDescent output is squared L2 on unit vectors. Convert it to
        // direct cosine before comparing to RINND's pair distances.
        dist.iter_mut().for_each(|d| *d *= 0.5);
        let (mut graph, min_distance) = SearchGraph::from_dense_diversified(
            &ids,
            &dist,
            &data,
            n,
            k,
            dim,
            &DirectNormalizedCosine,
            1.,
            1.,
            false,
            1.5,
            None,
        );
        let mut tree = build_hub_tree(&data, n, dim, &ids, 48, 200, true);
        let original: Vec<_> = tree.indices.iter().map(|&i| i as usize).collect();
        let mut inverse = vec![usize::MAX; n];
        let mut rows = Vec::with_capacity(data.len());
        for (physical, &logical) in original.iter().enumerate() {
            assert_eq!(inverse[logical], usize::MAX);
            inverse[logical] = physical;
            rows.extend_from_slice(&data[logical * dim..(logical + 1) * dim]);
        }
        assert_eq!(rows.len(), data.len());
        tree.remap_indices(&inverse);
        graph.reorder(&original);
        graph.build_padded();
        println!(
            "{}",
            json!({"stage":"fixture","n":n,"dim":dim,"edges":graph.num_edges(),
            "k":k,"queries":nq,"calibration":CALIBRATION,"page_bytes":page_size()})
        );
        Ok((
            Self {
                dim,
                graph,
                tree,
                original,
                min_distance,
                queries,
                truth,
            },
            rows,
        ))
    }

    fn query(&self, i: usize) -> &[f32] {
        &self.queries[i * self.dim..(i + 1) * self.dim]
    }
}

#[derive(Clone, Copy, Debug)]
struct Setting {
    cw: usize,
    rw: usize,
    epsilon: f32,
}

struct Search<'a> {
    index: &'a Index,
    codes: &'a AffineCodes,
    bits: u32,
    workspace: SearchWorkspace,
    prepared: AffineQuery,
}

impl Search<'_> {
    fn candidates(&mut self, i: usize, cw: usize, epsilon: f32) -> (Vec<i32>, Vec<f32>) {
        let q = self.index.query(i);
        self.codes.prepare_query(q, &mut self.prepared);
        let (ids, scores) = greedy_search_affine_with_workspace_initialized(
            q,
            &self.prepared,
            self.codes,
            &self.index.graph,
            std::slice::from_ref(&self.index.tree),
            1,
            cw,
            epsilon,
            self.index.min_distance,
            &mut FastRng::new(42),
            &mut self.workspace,
        );
        assert_eq!(ids.len(), cw);
        (ids, scores)
    }

    // Tune on the first 300 shuffled queries only. With exact reranking,
    // top-10 coverage of a prefix predicts its recall except at ties.
    fn tune(&mut self) -> Setting {
        let mut best = None;
        let page = page_size();
        for cw in [12, 16, 24, 32, 48, 64, 96, 128, 192] {
            for epsilon in [0., 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.30] {
                let start = Instant::now();
                let lists: Vec<_> = (0..CALIBRATION)
                    .map(|i| self.candidates(i, cw, epsilon).0)
                    .collect();
                let walk_us = start.elapsed().as_secs_f64() * 1e6 / CALIBRATION as f64;
                let mut hits = vec![0usize; cw];
                for (ids, truth) in lists.iter().zip(&self.index.truth) {
                    for (rank, &id) in ids.iter().enumerate() {
                        hits[rank] +=
                            truth.contains(&(self.index.original[id as usize] as i32)) as usize;
                    }
                }
                let mut total = 0;
                for (rank, hit) in hits.into_iter().enumerate() {
                    total += hit;
                    let recall = total as f64 / (K * CALIBRATION) as f64;
                    let rw = rank + 1;
                    if rw < K || recall < TARGET {
                        continue;
                    }
                    let reads = lists
                        .iter()
                        .map(|ids| {
                            let mut prefix = ids[..rw].to_vec();
                            prefix.sort_unstable();
                            footprint(&prefix, self.index.dim, page).1
                        })
                        .sum::<usize>() as f64
                        / CALIBRATION as f64;
                    // Pilot measurement of one serial cache-bypassed read on this host.
                    let cost = walk_us + 150. * reads;
                    println!(
                        "{}",
                        json!({"stage":"calibration","bits":self.bits,"cw":cw,"rw":rw,
                        "epsilon":epsilon,"coverage":recall,"walk_us":walk_us,"reads":reads})
                    );
                    if best.is_none_or(|(prev, _)| cost < prev) {
                        best = Some((cost, Setting { cw, rw, epsilon }));
                    }
                    break;
                }
            }
        }
        let chosen = best.expect("no setting met the calibration target").1;
        eprintln!("SQ{} {:?}", self.bits, chosen);
        chosen
    }
}

enum Rows<'a> {
    Codes,
    Cached(&'a [f32]),
    Disk(&'a mut RerankFile, Option<&'a rayon::ThreadPool>),
}

type Neighbors = [(f32, usize); K];

fn rerank(
    index: &Index,
    rows: &mut Rows,
    query: &[f32],
    ids: &mut [i32],
) -> io::Result<(Neighbors, usize)> {
    let mut exact = Vec::with_capacity(ids.len());
    let mut score = |id: i32, row: &[f32]| {
        exact.push((
            DirectNormalizedCosine.distance(query, row),
            index.original[id as usize],
        ));
    };
    ids.sort_unstable();
    let peak = match rows {
        Rows::Codes => unreachable!(),
        Rows::Cached(data) => {
            for &id in ids.iter() {
                let start = id as usize * index.dim;
                score(id, &data[start..start + index.dim]);
            }
            0
        }
        Rows::Disk(file, pool) => file.visit(ids, index.dim, *pool, &mut score)?,
    };
    exact.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    Ok((exact[..K].try_into().unwrap(), peak))
}

struct Trial<'a> {
    search: Search<'a>,
    cfg: Setting,
    // Reference outputs for equality checks only. Never read before timing ends.
    reference: Vec<(Vec<i32>, Neighbors)>,
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[(p * sorted.len() as f64).ceil() as usize - 1]
}

impl Trial<'_> {
    fn measure(&mut self, mode: &str, mut rows: Rows, rep: usize) -> io::Result<()> {
        let Setting { cw, rw, epsilon } = self.cfg;
        let index = self.search.index;
        let page = page_size();
        let count = index.truth.len() - CALIBRATION;
        let mut times = Vec::with_capacity(count);
        let mut histogram = [0usize; K + 1];
        let (mut pages, mut blocks, mut reads) = (0, 0, 0);
        let mut walk_us = 0.;
        let codes_only = matches!(rows, Rows::Codes);
        let depth = match &rows {
            Rows::Disk(_, Some(pool)) => pool.current_num_threads(),
            Rows::Disk(_, None) => 1,
            _ => 0,
        };
        let mut peaks = vec![0usize; depth + 1];
        let rw = if codes_only { 0 } else { rw };
        let baseline = mode == "ram" && rep == 0;
        // Warm the traversal, allocator and CPU with calibration queries only.
        for i in 0..64 {
            let (mut ids, _) = self.search.candidates(i, cw, epsilon);
            if !codes_only {
                std::hint::black_box(rerank(index, &mut rows, index.query(i), &mut ids[..rw])?);
            }
        }
        let mut shortlist = Vec::with_capacity(rw);
        let before = bytes_read()?;
        for i in CALIBRATION..index.truth.len() {
            let start = Instant::now();
            let (ids, scores) = self.search.candidates(i, cw, epsilon);
            let walk = start.elapsed();
            // Keep the original rank order for an exact per-query comparison
            // with the RAM reference. Only the I/O copy is physically sorted.
            shortlist.clear();
            shortlist.extend_from_slice(&ids[..rw]);
            let (result, peak) = if codes_only {
                (
                    std::array::from_fn(|j| (scores[j], index.original[ids[j] as usize])),
                    0,
                )
            } else {
                rerank(index, &mut rows, index.query(i), &mut shortlist)?
            };
            times.push(start.elapsed().as_secs_f64() * 1e6);
            peaks[peak] += 1;
            walk_us += walk.as_secs_f64() * 1e6;
            let truth = &index.truth[i];
            let hits = result
                .iter()
                .filter(|(_, id)| truth.contains(&(*id as i32)))
                .count();
            histogram[hits] += 1;
            let (p, r) = footprint(&shortlist, index.dim, page);
            pages += p;
            reads += r;
            blocks += footprint(&shortlist, index.dim, 4096).0;
            if baseline {
                self.reference.push((ids, result));
            } else if !codes_only {
                assert_eq!((ids, result), self.reference[i - CALIBRATION], "query {i}");
            }
        }
        let disk_bytes = bytes_read()?.saturating_sub(before);
        if mode == "uncached" && disk_bytes < (pages * page) as u64 * 99 / 100 {
            return Err(io::Error::other(
                "OS read count below 99% of requested bytes",
            ));
        }
        let hits: usize = histogram.iter().enumerate().map(|(i, n)| i * n).sum();
        times.sort_by(f64::total_cmp);
        let n = count as f64;
        let mean = times.iter().sum::<f64>() / n;
        println!(
            "{}",
            json!({"stage":"evaluation","mode":mode,"rep":rep,"bits":self.search.bits,
            "depth":depth,"peak_reads_histogram":peaks,
            "cw":cw,"rw":rw,"epsilon":epsilon,"nq":count,"hits":hits,"recall":hits as f64/(n*K as f64),
            "hit_histogram":histogram,
            "walk_us":walk_us/n,"finish_us":mean-walk_us/n,"mean_us":mean,"qps":1e6/mean,
            "p50_us":percentile(&times,0.50),"p95_us":percentile(&times,0.95),"p99_us":percentile(&times,0.99),
            "pages":pages as f64/n,"blocks_4k":blocks as f64/n,"reads":reads as f64/n,
            "requested_bytes":if mode=="uncached" {pages*page} else {0},"os_read_bytes":disk_bytes})
        );
        Ok(())
    }
}

// Rotate which depth runs first and balance carry-over between depths.
const DEPTH_ORDERS: [[usize; 4]; 4] = [[1, 2, 8, 4], [2, 4, 1, 8], [4, 8, 2, 1], [8, 1, 4, 2]];

fn compare_depths(trials: &mut [Trial], file: &mut RerankFile) -> io::Result<()> {
    let mut pools = Vec::new();
    for depth in [2, 4, 8] {
        pools.push(
            rayon::ThreadPoolBuilder::new()
                .num_threads(depth)
                .build()
                .map_err(io::Error::other)?,
        );
    }
    for rep in 0..8 {
        for (i, trial) in trials.iter_mut().enumerate() {
            for depth in DEPTH_ORDERS[(rep + i) % 4] {
                let pool = pools.iter().find(|p| p.current_num_threads() == depth);
                assert_eq!(pool.is_none(), depth == 1);
                trial.measure("uncached", Rows::Disk(file, pool), rep)?;
            }
        }
    }
    Ok(())
}

pub fn run(dir: &Path, replay: bool, depths: bool) -> io::Result<()> {
    let (index, data) = Index::load(dir)?;
    if replay {
        assert_eq!(
            (index.original.len(), index.dim, index.truth.len()),
            (495328, 768, 1000),
            "the --ccnews settings are for the full CCNews fixture"
        );
    }
    let mut trials = Vec::new();
    let encoded = [4, 8].map(|bits| {
        AffineCodes::encode_bits(
            &data,
            index.dim,
            AffineKind::Dot,
            bits,
            (bits == 4).then_some(DEFAULT_SQ4_CLIP_QUANTILE),
        )
    });
    for (bits, codes) in [4, 8].into_iter().zip(&encoded) {
        let new_search = || Search {
            index: &index,
            codes,
            bits,
            workspace: SearchWorkspace::new(index.original.len(), K),
            prepared: AffineQuery::default(),
        };
        // Winners from the original independent calibration split.
        let cfg = match (replay, bits) {
            (true, 4) => Setting {
                cw: 16,
                rw: 12,
                epsilon: 0.10,
            },
            (true, 8) => Setting {
                cw: 16,
                rw: 10,
                epsilon: 0.075,
            },
            _ => new_search().tune(),
        };
        trials.push(Trial {
            search: new_search(),
            cfg,
            reference: Vec::new(),
        });
        if replay && bits == 8 {
            // Equal shortlist control. Rescoring exactly K cannot change recall.
            trials.push(Trial {
                search: new_search(),
                cfg: Setting { rw: 12, ..cfg },
                reference: Vec::new(),
            });
        }
    }
    let mut file = RerankFile::create(
        dir,
        &data,
        index.dim,
        trials.iter().map(|t| t.cfg.rw).max().unwrap(),
    )?;
    for rep in 0..if depths { 1 } else { REPEATS } {
        for trial in &mut trials {
            trial.measure("ram", Rows::Cached(&data), rep)?;
        }
        trials.rotate_left(1);
    }
    drop(data);
    if depths {
        return compare_depths(&mut trials, &mut file);
    }
    for rep in 0..REPEATS {
        for trial in &mut trials {
            trial.measure("uncached", Rows::Disk(&mut file, None), rep)?;
        }
        trials.rotate_left(1);
    }
    let map = file.into_warm_map()?;
    for rep in 0..REPEATS {
        // Interleave the codes-only control with warm queries to reduce CPU
        // frequency drift. Both SQ8 replay settings use the same traversal.
        let mut measured = [false; 9];
        for trial in &mut trials {
            let bits = trial.search.bits as usize;
            if !measured[bits] {
                trial.measure("codes", Rows::Codes, rep)?;
                measured[bits] = true;
            }
            trial.measure("warm_mmap", Rows::Cached(bytemuck::cast_slice(&map)), rep)?;
        }
        trials.rotate_left(1);
    }
    Ok(())
}
