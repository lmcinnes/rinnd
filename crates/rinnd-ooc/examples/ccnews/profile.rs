//! Compare the original prototype with both row backends on the same queries.
//! Keep the phase timers out of the ordinary throughput measurements.

use super::{read, residency, stage, Answer, Trial, CAL, DIM, END};
use rinnd_ooc::{GlobalIndex, OpenOptions, SearchOptions, Searcher};
use serde_json::json;
use std::io;
use std::path::Path;
use std::time::Duration;

type Sample = (Answer, Option<(Duration, Duration)>);

fn search_options(case: &Trial) -> SearchOptions {
    SearchOptions {
        candidate_width: Some(16),
        rerank_width: Some(case.rw),
        epsilon: case.eps,
        ..Default::default()
    }
}

fn sample(worker: &mut Searcher<'_>, q: &[f32], timed: bool) -> io::Result<Sample> {
    let (answer, times) = if timed {
        let p = worker.query_profiled(q)?;
        (p.neighbors, Some((p.traversal, p.rerank)))
    } else {
        (worker.query(q)?, None)
    };
    Ok((
        std::array::from_fn(|j| (answer[j].0 as i32, answer[j].1)),
        times,
    ))
}

fn measure(
    case: &Trial,
    cache: &str,
    depth: usize,
    rep: usize,
    mut query: impl FnMut(usize, bool) -> io::Result<Sample>,
) -> io::Result<()> {
    let timed = cache != "warm";
    let n = END - CAL;
    let mut walks = Vec::with_capacity(n);
    let mut ranks = Vec::with_capacity(n);
    if !matches!(cache, "first" | "cold_rows") {
        for i in 0..64 {
            std::hint::black_box(query(i, timed)?);
        }
    }
    case.pass(
        cache,
        depth,
        rep,
        |i| {
            let (answer, phases) = query(i, timed)?;
            if let Some((walk, rank)) = phases {
                walks.push(walk);
                ranks.push(rank);
            }
            Ok(answer)
        },
        || {},
    )?;
    if timed {
        if matches!(case.engine.as_str(), "original" | "neighbor_chain") {
            // Compute this after timing. The cold-start distribution evolves
            // quickly and a single full-pass percentile can obscure that.
            let mut ranked: Vec<_> = (0..n).collect();
            ranked.sort_unstable_by_key(|&i| std::cmp::Reverse(walks[i] + ranks[i]));
            let mut start = 0;
            let mut windows = Vec::new();
            for end in [10, 25, 35, 50, 100, 200, n] {
                let mean = |v: &[Duration]| {
                    v[start..end].iter().sum::<Duration>().as_secs_f64() * 1e6
                        / (end - start) as f64
                };
                let slow = ranked[..36]
                    .iter()
                    .filter(|&&i| (start..end).contains(&i))
                    .count();
                windows.push(json!([end, mean(&walks), mean(&ranks), slow]));
                start = end;
            }
            let i = ranked[35];
            println!(
                "{}",
                json!({"stage":"tail","windows":windows,"rank36":[i+1,
                walks[i].as_secs_f64()*1e6,ranks[i].as_secs_f64()*1e6]})
            );
        }
        let stats = |mut times: Vec<Duration>| {
            assert_eq!(times.len(), n);
            times.sort_unstable();
            let us = |t: Duration| t.as_secs_f64() * 1e6;
            let p = |pct: usize| us(times[(pct * n).div_ceil(100) - 1]);
            json!({"mean_us":us(times.iter().sum()) / n as f64,
                "p50_us":p(50), "p95_us":p(95), "p99_us":p(99)})
        };
        println!(
            "{}",
            json!({"stage":"profile","sweep":case.sweep,"rep":rep,"bits":case.bits,
            "engine":case.engine,"depth":depth,"cache":cache,"queries":n,
            "traversal":stats(walks),"rerank":stats(ranks)})
        );
    }
    Ok(())
}

// Compare the first access to identical FP32 files, including the original
// prototype's slice scorer. Warm only the non-row files before each pass.
pub(super) fn cold_rows(
    dir: &Path,
    case: &Trial,
    mut prototype: impl FnMut(&[f32], usize, bool) -> io::Result<Sample>,
) -> io::Result<()> {
    let queries = read::<f32>(dir.join("queries.f32"), END * DIM)?;
    let mut run = case.clone();
    let mut order = ["prototype", "mmap", "buffered"];
    for sweep in 1..=3 {
        run.sweep = sweep;
        for engine in order {
            run.engine = engine.into();
            let temp = stage(dir, &run)?;
            let index_dir = temp.path().join("index");
            for entry in std::fs::read_dir(&index_dir)? {
                let entry = entry?;
                if entry.file_name() != "rows.f32" {
                    let mut file = std::fs::File::open(entry.path())?;
                    io::copy(&mut file, &mut io::sink())?;
                }
            }
            residency(temp.path(), &run, "before_rows")?;
            if engine == "prototype" {
                let file = std::fs::File::open(index_dir.join("rows.f32"))?;
                // SAFETY: the staged file is immutable and private to this trial.
                let map = unsafe { memmap2::Mmap::map(&file)? };
                let rows = bytemuck::cast_slice(&map);
                measure(&run, "cold_rows", 0, 0, |i, timed| {
                    prototype(rows, i, timed)
                })?;
            } else {
                let mmap_rows = engine == "mmap";
                let index = GlobalIndex::open(
                    temp.path(),
                    OpenOptions {
                        mmap_rows,
                        ..Default::default()
                    },
                )?;
                let mut worker = index.searcher(search_options(case))?;
                measure(
                    &run,
                    "cold_rows",
                    if mmap_rows { 0 } else { 4 },
                    0,
                    |i, timed| sample(&mut worker, &queries[i * DIM..(i + 1) * DIM], timed),
                )?;
            }
        }
        order.rotate_left(1);
    }
    Ok(())
}

// Each engine occurs equally often at each position and after every other
// engine. Alternate which block (with or without phase timers) runs first.
pub(super) fn interleave(
    dir: &Path,
    case: &Trial,
    mut prototype: impl FnMut(usize, bool) -> io::Result<Sample>,
) -> io::Result<()> {
    let root = dir.join(format!("mapped-sq{}", case.bits));
    let queries = read::<f32>(dir.join("queries.f32"), END * DIM)?;
    let q = |i: usize| &queries[i * DIM..(i + 1) * DIM];
    let depths = [0, 1, 4];
    let indexes = depths.map(|depth| {
        GlobalIndex::open(
            &root,
            OpenOptions {
                mmap_rows: depth == 0,
                read_depth: depth.max(1),
                ..Default::default()
            },
        )
    });
    let indexes = indexes.into_iter().collect::<io::Result<Vec<_>>>()?;
    let mut workers = indexes
        .iter()
        .map(|index| index.searcher(search_options(case)))
        .collect::<io::Result<Vec<_>>>()?;
    for i in 0..END {
        let reference = prototype(i, false)?.0;
        for worker in &mut workers {
            assert_eq!(reference, sample(worker, q(i), false)?.0);
        }
    }

    let orders = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];
    let mut other = case.clone();
    for rep in 0..12 {
        for block in 0..2 {
            let cache = if (block + case.sweep + rep).is_multiple_of(2) {
                "warm"
            } else {
                "profile"
            };
            for which in orders[(rep + block * 2) % 4] {
                if which == 0 {
                    measure(case, cache, 0, rep, &mut prototype)?;
                } else {
                    let depth = depths[which - 1];
                    other.engine = if depth == 0 { "mmap" } else { "buffered" }.into();
                    let worker = &mut workers[which - 1];
                    measure(&other, cache, depth, rep, |i, timed| {
                        sample(worker, q(i), timed)
                    })?;
                }
            }
        }
    }
    Ok(())
}

// A single engine in a fresh process. The first pass includes file faults.
// Repeat on the same handle to measure the warm resident working set.
pub(super) fn startup(dir: &Path, mut case: Trial) -> io::Result<()> {
    let mmap_rows = case.engine == "start_mmap";
    case.engine = if mmap_rows { "mmap" } else { "buffered" }.into();
    let depth = if mmap_rows { 0 } else { 4 };
    let queries = read::<f32>(dir.join("queries.f32"), END * DIM)?;
    let temp = stage(dir, &case)?;
    residency(temp.path(), &case, "before_open")?;
    let index = GlobalIndex::open(
        temp.path(),
        OpenOptions {
            mmap_rows,
            ..Default::default()
        },
    )?;
    let mut worker = index.searcher(search_options(&case))?;
    for cache in ["first", "repeat"] {
        measure(&case, cache, depth, 0, |i, timed| {
            sample(&mut worker, &queries[i * DIM..(i + 1) * DIM], timed)
        })?;
        residency(temp.path(), &case, cache)?;
    }
    Ok(())
}

// Exercise the production selector at two budgets. The small workspace
// cannot fit the CCNews epoch table even with no FP32 page buffers.
pub(super) fn tracking(dir: &Path, mut case: Trial) -> io::Result<()> {
    let queries = read::<f32>(dir.join("queries.f32"), END * DIM)?;
    let q = |i: usize| &queries[i * DIM..(i + 1) * DIM];
    let temp = stage(dir, &case)?;
    for direct_io in [true, false] {
        let depth = if direct_io { 4 } else { 0 };
        let mut indexes = Vec::new();
        for memory_budget_bytes in [OpenOptions::default().memory_budget_bytes, 896 << 10] {
            indexes.push(GlobalIndex::open(
                temp.path(),
                OpenOptions {
                    direct_io,
                    mmap_rows: !direct_io,
                    memory_budget_bytes,
                    ..Default::default()
                },
            )?);
        }
        let mut workers = indexes
            .iter()
            .map(|index| index.searcher(search_options(&case)))
            .collect::<io::Result<Vec<_>>>()?;
        assert!(workers[0].uses_dense_visited());
        assert!(!workers[1].uses_dense_visited());
        for i in 0..END {
            let reference = workers[0].query(q(i))?;
            assert_eq!(reference, workers[1].query(q(i))?);
        }
        let phases: &[&str] = if direct_io {
            &["bypass"]
        } else {
            &["warm", "profile"]
        };
        for rep in 0..12 {
            for &phase in phases {
                let first = (rep + case.sweep) % 2;
                for j in [first, 1 - first] {
                    case.engine = if workers[j].uses_dense_visited() {
                        "dense"
                    } else {
                        "sparse"
                    }
                    .into();
                    measure(&case, phase, depth, rep, |i, timed| {
                        sample(&mut workers[j], q(i), timed)
                    })?;
                }
            }
        }
    }
    Ok(())
}

/// Ten arms including the two unstaged references. All variants share the
/// same mapped generation and the same FP32 scorer.
#[cfg(feature = "bench-traversal")]
pub(super) fn traversal(
    dir: &Path,
    case: &Trial,
    candidates: &[[(f32, i32); 16]],
    mut prototype: impl FnMut(usize, bool) -> io::Result<Sample>,
) -> io::Result<()> {
    use rinnd_ooc::{TraversalBench, TraversalMode};
    let index = GlobalIndex::open(
        dir.join(format!("mapped-sq{}", case.bits)),
        OpenOptions {
            mmap_rows: true,
            ..Default::default()
        },
    )?;
    let queries = read::<f32>(dir.join("queries.f32"), END * DIM)?;
    let q = |i: usize| &queries[i * DIM..(i + 1) * DIM];
    let mut workers = vec![TraversalBench::new(&index, search_options(case), None)?];
    let mut runs = vec![case.clone()];
    let mut other = case.clone();
    other.engine = "stock".into();
    runs.push(other.clone());
    for (mask, name) in [
        "gather",
        "dense",
        "prefetch",
        "dense_prefetch",
        "four",
        "dense_four",
        "prefetch_four",
        "all",
    ]
    .into_iter()
    .enumerate()
    {
        let mode = TraversalMode {
            dense: mask & 1 != 0,
            prefetch: mask & 2 != 0,
            four: mask & 4 != 0,
        };
        other.engine = name.into();
        runs.push(other.clone());
        workers.push(TraversalBench::new(
            &index,
            search_options(case),
            Some(mode),
        )?);
    }

    // Compare every ranked candidate and final answer outside the timers.
    let mut crc = crc32fast::Hasher::new();
    for (i, ranked) in candidates.iter().enumerate() {
        for &(score, id) in ranked {
            crc.update(&id.to_le_bytes());
            crc.update(&score.to_le_bytes());
        }
        let expected = prototype(i, false)?.0;
        for (worker, run) in workers.iter_mut().zip(&runs[1..]) {
            let p = worker.query_profiled(q(i))?;
            assert_eq!(worker.candidates().len(), ranked.len());
            for (&(s, id), &(t, reference)) in worker.candidates().iter().zip(ranked) {
                assert_eq!(
                    (s.to_bits(), id),
                    (t.to_bits(), reference as usize),
                    "{} q{i}",
                    run.engine
                );
            }
            assert_eq!(p.neighbors.len(), expected.len());
            for ((id, d), (j, exact)) in p.neighbors.iter().zip(expected) {
                assert_eq!(
                    (*id, d.to_bits()),
                    (i64::from(j), exact.to_bits()),
                    "{} q{i}",
                    run.engine
                );
            }
        }
    }
    println!(
        "{}",
        json!({"stage":"parity", "bits":case.bits, "sweep":case.sweep,
        "queries":candidates.len(), "width":16, "workers":workers.len(), "candidates_crc":crc.finalize()})
    );

    // Williams design for ten readers. Every arm occurs once in each
    // position and follows every other arm once within each sweep.
    let order = [0, 1, 9, 2, 8, 3, 7, 4, 6, 5];
    for rep in 0..10 {
        for offset in order {
            let which = (rep + offset + case.sweep * 3) % runs.len();
            if which == 0 {
                measure(case, "profile", 0, rep, &mut prototype)?;
            } else {
                let worker = &mut workers[which - 1];
                measure(&runs[which], "profile", 0, rep, |i, _| {
                    let p = worker.query_profiled(q(i))?;
                    let answer =
                        std::array::from_fn(|j| (p.neighbors[j].0 as i32, p.neighbors[j].1));
                    Ok((answer, Some((p.traversal, p.rerank))))
                })?;
            }
        }
    }
    Ok(())
}

/// Compare any two pre-staged B4 and imported generations with identical
/// timing, cache accounting, shortlist widths and held-out query order.
pub(super) fn prepared(
    dir: &Path,
    mut case: Trial,
    root: &Path,
    cache: &str,
    depth: usize,
    prewarm: rinnd_ooc::Prewarm,
) -> io::Result<()> {
    let diagnostic = case.engine == "native_order";
    let startup = case.engine == "prewarm";
    let mut data = read::<f32>(dir.join("queries.f32"), END * DIM)?;
    let queries = data.as_chunks_mut::<DIM>().0;
    let cache = if diagnostic && cache == "reverse" {
        queries[CAL..].reverse();
        case.truth[CAL..].reverse();
        "first"
    } else {
        cache
    };
    let before = super::usage();
    let start = std::time::Instant::now();
    let index = GlobalIndex::open(
        root,
        OpenOptions {
            mmap_rows: depth == 0,
            read_depth: depth.max(1),
            prewarm,
            ..Default::default()
        },
    )?;
    let index_us = start.elapsed().as_secs_f64() * 1e6;
    let info = index.info();
    assert_eq!(
        (info.rows, info.dim, info.unit_cosine),
        (super::N, DIM, true)
    );
    case.engine = info.source_graph.clone();
    let mut worker = index.searcher(search_options(&case))?;
    if startup {
        let ready_us = start.elapsed().as_secs_f64() * 1e6;
        let after = super::usage();
        let peak = super::high_water();
        assert_eq!(info.row_order(), "neighbor_chain");
        case.engine = info.row_order().into();
        // No primers, file probes or output between opening and the first pass.
        measure(&case, "first", depth, 0, |i, timed| {
            sample(&mut worker, &queries[i], timed)
        })?;
        println!(
            "{}",
            json!({"stage":"open", "index_us":index_us, "ready_us":ready_us,
            "open_bytes":after.ri_diskio_bytesread-before.ri_diskio_bytesread,
            "rss_before":before.ri_resident_size,"rss_ready":after.ri_resident_size,
            "footprint_ready":after.ri_phys_footprint,"peak_ready":peak})
        );
        return Ok(());
    }
    if diagnostic {
        let open_us = start.elapsed().as_secs_f64() * 1e6;
        let bytes = super::usage().ri_diskio_bytesread - before.ri_diskio_bytesread;
        assert_eq!(info.source_graph, "native");
        case.engine = info.row_order().into();
        println!(
            "{}",
            json!({"stage":"open","open_us":open_us,"open_bytes":bytes})
        );
        if cache == "warm" {
            for query in &queries[CAL..] {
                std::hint::black_box(worker.query(query)?);
            }
        }
    }
    let reps = if cache == "warm" { 4 } else { 1 };
    for rep in 0..reps {
        measure(&case, cache, depth, rep, |i, timed| {
            sample(&mut worker, &queries[i], timed)
        })?;
    }
    if diagnostic && cache == "warm" {
        measure(&case, "profile", depth, 0, |i, timed| {
            sample(&mut worker, &queries[i], timed)
        })?;
    }
    Ok(())
}

#[cfg(feature = "bench-traversal")]
pub(super) fn ablation(
    dir: &Path,
    mut case: Trial,
    root: &Path,
    cache: &str,
    depth: usize,
) -> io::Result<()> {
    let queries = read::<f32>(dir.join("queries.f32"), END * DIM)?;
    let index = GlobalIndex::benchmark_layout(
        root,
        OpenOptions {
            mmap_rows: depth == 0,
            read_depth: depth.max(1),
            verify: cache == "audit",
            ..Default::default()
        },
    )?;
    let info = index.info();
    assert_eq!(
        (info.rows, info.dim, info.unit_cosine),
        (super::N, DIM, true)
    );
    case.engine = info.source_graph.clone();
    let mut worker = index.searcher(search_options(&case))?;
    if cache == "audit" {
        let mut visits = 0;
        let mut hits = 0;
        let mut candidates = crc32fast::Hasher::new();
        for i in CAL..END {
            let answer = worker.query(&queries[i * DIM..(i + 1) * DIM])?;
            hits += answer
                .iter()
                .filter(|(id, _)| case.truth[i].contains(&(*id as i32)))
                .count();
            let (count, ranked) = worker.benchmark_walk();
            visits += count;
            for (d, id) in ranked {
                candidates.update(&id.to_le_bytes());
                candidates.update(&d.to_le_bytes());
            }
        }
        println!(
            "{}",
            json!({"stage":"audit","bits":case.bits,"engine":case.engine,"hits":hits,
            "visits":visits,"candidates_crc":candidates.finalize(),"mapped_bytes":info.mapped_bytes()})
        );
        return Ok(());
    }
    let run = |cache, rep, worker: &mut Searcher<'_>| {
        measure(&case, cache, depth, rep, |i, timed| {
            sample(worker, &queries[i * DIM..(i + 1) * DIM], timed)
        })
    };
    if cache == "warm" {
        // Prime the actual mappings and workspace for the full query set.
        for q in queries[CAL * DIM..].as_chunks::<DIM>().0 {
            std::hint::black_box(worker.query(q)?);
        }
        for rep in 0..4 {
            run("warm", rep, &mut worker)?;
        }
        run("profile", 0, &mut worker)
    } else {
        run(cache, 0, &mut worker)
    }
}
