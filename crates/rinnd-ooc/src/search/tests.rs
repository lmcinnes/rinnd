use super::*;
use crate::{import_pynndescent, ImportOptions, Quantization};
use npyz::WriterBuilder;
use rinnd_core::distance::affine::{
    AffineCodes, AffineKind, AffineQuery, DEFAULT_SQ4_CLIP_QUANTILE,
};
use rinnd_core::graph::SearchGraph;
use rinnd_core::search::{greedy_search_affine_with_workspace_initialized, SearchWorkspace};
use rinnd_core::tree::build_hub_tree;
use std::fs::{self, File};
use std::io::Write;
use tempfile::tempdir;

fn save<T: npyz::AutoSerialize>(
    dir: &Path,
    name: &str,
    shape: &[u64],
    data: &[T],
) -> io::Result<()> {
    let mut writer = npyz::WriteOptions::new()
        .default_dtype()
        .shape(shape)
        .writer(File::create(dir.join(name))?)
        .begin_nd()?;
    writer.extend(data)?;
    writer.finish()
}

const N: usize = 201;
const D: usize = 67;
const K: usize = 12;

// A completed build with two overlapping shards, an empty shard, a constant
// feature, an odd dimension, and different primary and physical orders.
fn fixture(dir: &Path, metric: Metric) -> io::Result<Vec<f32>> {
    fs::create_dir_all(dir.join("shards"))?;
    let cfg = serde_json::json!({"metric":metric,"n_rows":N,"n_features":D,
        "n_neighbors":K,"n_clusters":3,"spill":2});
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg)?)?;
    fs::write(
        dir.join("final.json"),
        r#"{"graph":"refined","include_self":true}"#,
    )?;
    for phase in [
        "phase1", "phase2a", "phase2b", "phase3", "phase4", "phase5", "final",
    ] {
        fs::write(dir.join(format!("{phase}.done")), "")?;
    }
    let mut rows = Vec::new();
    for i in 0..N {
        let mut row: Vec<f32> = (0..D)
            .map(|j| ((i * D + j) as f32 * 0.3751).sin() * (i + j) as f32)
            .collect();
        row[0] = 0.;
        if metric == Metric::Cosine {
            let length = norm(&row)?;
            for x in &mut row {
                *x = (*x as f64 / length) as f32;
            }
        }
        rows.extend(row);
    }
    let labels: Vec<i32> = (0..N as i32).flat_map(|i| [i % 2, 1 - i % 2]).collect();
    save(dir, "labels.npy", &[N as u64, 2], &labels)?;
    save(dir, "cluster_sizes.npy", &[3], &[N as i64, N as i64, 0])?;
    let ids: Vec<i64> = (0..N as i64).collect();
    for shard in [0, 1] {
        fs::write(
            dir.join(format!("shards/c{shard:05}.ids.bin")),
            bytemuck::cast_slice(&ids),
        )?;
        fs::write(
            dir.join(format!("shards/c{shard:05}.vecs.bin")),
            bytemuck::cast_slice(&rows),
        )?;
    }
    let mut ids = Vec::new();
    let mut dist = Vec::new();
    for (i, x) in rows.as_chunks::<D>().0.iter().enumerate() {
        let mut nearest: Vec<_> = rows
            .as_chunks::<D>()
            .0
            .iter()
            .enumerate()
            .filter(|(j, _)| i != *j)
            .map(|(j, y)| (j as i32, Metric::SquaredEuclidean.distance(x, y)))
            .collect();
        nearest.sort_by(|a, b| a.1.total_cmp(&b.1));
        for (id, d) in nearest.into_iter().take(K) {
            ids.push(id);
            dist.push(d);
        }
    }
    ids[K - 1] = -1;
    dist[K - 1] = f32::INFINITY;
    let shape = [N as u64, K as u64];
    save(dir, "refined_idx.npy", &shape, &ids)?;
    save(dir, "refined_dist.npy", &shape, &dist)?;
    Ok(rows)
}

fn open(path: &Path, depth: usize) -> io::Result<GlobalIndex> {
    GlobalIndex::open(
        path,
        OpenOptions {
            read_depth: depth,
            verify: true,
            ..Default::default()
        },
    )
}

fn open_mapped(path: &Path) -> io::Result<GlobalIndex> {
    GlobalIndex::open(
        path,
        OpenOptions {
            mmap_rows: true,
            verify: true,
            ..Default::default()
        },
    )
}

// Independently prepare the RAM reference using the benchmark's core APIs.
// Compare all CSR edges, ordered code candidates and exact reranked neighbors.
fn compare(
    source: &Path,
    index: &GlobalIndex,
    data: &[f32],
    queries: &[f32],
    options: SearchOptions,
) -> io::Result<Vec<Vec<(i64, f32)>>> {
    let info = index.info();
    let (n, d, k) = (info.rows, info.dim, info.neighbors);
    let shape = [n as u64, k as u64];
    let ids = Mapped::<i32>::npy(
        &source.join(format!("{}_idx.npy", info.source_graph)),
        &shape,
    )?;
    let mut distances = Mapped::<f32>::npy(
        &source.join(format!("{}_dist.npy", info.source_graph)),
        &shape,
    )?
    .to_vec();
    let angular = info.metric == Metric::Cosine;
    if angular {
        distances.iter_mut().for_each(|x| *x *= 0.5);
    }
    let row = |id: i32| &data[id as usize * d..(id as usize + 1) * d];
    let (mut graph, min) = SearchGraph::from_dense_diversified_with(
        &ids,
        &distances,
        n,
        k,
        &|a, b| info.metric.distance(row(a), row(b)),
        1.,
        1.,
        false,
        1.5,
        None,
    );
    let mut tree = build_hub_tree(data, n, d, &ids, 48, 200, angular);
    for (physical, &logical) in tree.indices.iter().enumerate() {
        assert_eq!(index.original.get(physical), logical as usize);
    }
    let order: Vec<_> = tree.indices.iter().map(|&id| id as usize).collect();
    let mut sorted = Vec::with_capacity(data.len());
    for &id in &tree.indices {
        sorted.extend_from_slice(row(id));
    }
    tree.indices = (0..n as i32).collect();
    graph.reorder(&order);
    graph.build_padded();
    assert_eq!(min, info.min_distance);
    assert!(graph
        .indptr
        .iter()
        .map(|&i| i as u64)
        .eq(index.graph.ptr.iter().copied()));
    let Edges::Compact(edges) = &index.graph.edges else {
        panic!("expected imported CSR")
    };
    assert!(graph
        .indices
        .iter()
        .map(|&i| i as u32)
        .eq(edges.iter().copied()));
    let kind = if angular {
        AffineKind::Dot
    } else {
        AffineKind::SquaredEuclidean
    };
    let codes = match info.quantization {
        Quantization::Sq4 => {
            AffineCodes::encode_bits(&sorted, d, kind, 4, Some(DEFAULT_SQ4_CLIP_QUANTILE))
        }
        Quantization::Sq8 => AffineCodes::encode(&sorted, d, kind),
        _ => unreachable!("affine reference requires scalar codes"),
    };
    let mut searcher = index.searcher(options)?;
    let mut ws = SearchWorkspace::new(n, 16);
    let mut prepared = AffineQuery::default();
    let mut results = Vec::new();
    for q in queries.chunks_exact(d) {
        let got = searcher.query(q)?;
        let mut input = q.to_vec();
        if angular && !info.unit_cosine {
            let len = norm(q)?;
            for x in &mut input {
                *x = (*x as f64 / len) as f32;
            }
        }
        codes.prepare_query(&input, &mut prepared);
        let (ranked, scores) = greedy_search_affine_with_workspace_initialized(
            &input,
            &prepared,
            &codes,
            &graph,
            std::slice::from_ref(&tree),
            1,
            16,
            options.epsilon,
            min,
            &mut FastRng::new(42),
            &mut ws,
        );
        assert_eq!(
            searcher.candidates,
            scores
                .into_iter()
                .zip(ranked.iter().map(|&v| v as usize))
                .collect::<Vec<_>>()
        );
        let mut expected: Vec<_> = ranked
            .iter()
            .take(searcher.rw)
            .map(|&id| {
                let logical = order[id as usize];
                (
                    logical as i64,
                    info.metric
                        .public(info.metric.distance(&input, row(logical as i32))),
                )
            })
            .collect();
        expected.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        expected.truncate(options.k);
        assert_eq!(got, expected);
        results.push(got);
    }
    Ok(results)
}

#[cfg(feature = "bench-cache")]
#[test]
fn gathered_benchmark_batches_match_mapped_search() -> io::Result<()> {
    struct Records(Vec<u8>);
    impl BenchmarkReader for Records {
        fn read(&mut self, ids: &[usize], out: &mut [u8]) -> io::Result<()> {
            let width = out.len() / ids.len();
            for (&id, dst) in ids.iter().zip(out.chunks_exact_mut(width)) {
                let record = self
                    .0
                    .get(id * width..(id + 1) * width)
                    .ok_or(io::ErrorKind::UnexpectedEof)?;
                dst.copy_from_slice(record);
            }
            Ok(())
        }
    }

    let tmp = tempdir()?;
    let src = tmp.path().join("build");
    let rows = fixture(&src, Metric::Cosine)?;
    for quantization in [
        Quantization::Sq4,
        Quantization::Sq8,
        Quantization::Pq32,
        Quantization::Pq64,
    ] {
        let dst = tmp.path().join(format!("{quantization:?}"));
        import_pynndescent(
            &src,
            &dst,
            ImportOptions {
                quantization,
                unit_cosine: true,
                ..Default::default()
            },
        )?;
        let idx = open_mapped(&dst)?;
        let mut normal = idx.searcher(SearchOptions::default())?;
        let mut cached = idx.searcher(SearchOptions::default())?;
        let file = |name| -> io::Result<Box<dyn BenchmarkReader>> {
            Ok(Box::new(Records(fs::read(dst.join("index").join(name))?)))
        };
        for codes in [None, Some(file("codes.u8")?)] {
            cached.benchmark_readers(codes, file("rows.f32")?)?;
            for q in rows.as_chunks::<D>().0.iter().take(20) {
                assert_eq!(normal.query(q)?, cached.query(q)?);
                assert_eq!(normal.candidates, cached.candidates);
            }
        }
        cached.benchmark_readers(Some(Box::new(Records(vec![]))), file("rows.f32")?)?;
        assert_eq!(
            cached.query(&rows[..D]).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    }
    Ok(())
}

#[test]
fn both_codes_and_all_metrics_match_core_and_reopen_without_source() -> io::Result<()> {
    for metric in [Metric::Euclidean, Metric::SquaredEuclidean, Metric::Cosine] {
        let tmp = tempdir()?;
        let src = tmp.path().join("build");
        let rows = fixture(&src, metric)?;
        for quantization in [Quantization::Sq4, Quantization::Sq8] {
            let output = tmp.path().join(format!("{quantization:?}"));
            import_pynndescent(
                &src,
                &output,
                ImportOptions {
                    quantization,
                    ..Default::default()
                },
            )?;
            let index = open(&output, 4)?;
            let queries: Vec<_> = rows[..20 * D].iter().map(|x| x * 1.03).collect();
            let expected = compare(&src, &index, &rows, &queries, SearchOptions::default())?;
            drop(index);
            let moved = tmp.path().join("hidden");
            fs::rename(&src, &moved)?;
            let reopened = open(&output, 1)?;
            let mut search = reopened.searcher(SearchOptions::default())?;
            let mapped = open_mapped(&output)?;
            let mut mmap_search = mapped.searcher(SearchOptions::default())?;
            let mut sparse = mapped.build_searcher(SearchOptions::default(), Some(false))?;
            assert!(mmap_search.uses_dense_visited());
            assert!(!sparse.uses_dense_visited());
            #[cfg(feature = "bench-traversal")]
            let mut variants = (0..8)
                .map(|mask| {
                    let mode = crate::TraversalMode {
                        dense: mask & 1 != 0,
                        prefetch: mask & 2 != 0,
                        four: mask & 4 != 0,
                    };
                    crate::TraversalBench::new(&mapped, SearchOptions::default(), Some(mode))
                })
                .collect::<io::Result<Vec<_>>>()?;
            for (query, result) in queries.as_chunks::<D>().0.iter().zip(expected) {
                assert_eq!(search.query(query)?, result);
                assert_eq!(mmap_search.query(query)?, result);
                assert_eq!(mmap_search.query_profiled(query)?.neighbors, result);
                assert_eq!(mmap_search.candidates, search.candidates);
                assert_eq!(sparse.query_profiled(query)?.neighbors, result);
                assert_eq!(sparse.candidates, search.candidates);
                #[cfg(feature = "bench-traversal")]
                for variant in &mut variants {
                    assert_eq!(variant.query_profiled(query)?.neighbors, result);
                    assert_eq!(variant.candidates(), search.candidates);
                }
            }
            fs::rename(&moved, &src)?;
        }
    }
    Ok(())
}

#[test]
fn visit_budget_boundary_preserves_frontier_capacity() {
    let rows = 1_000_000;
    let threshold = 2 * rows * size_of::<u16>();
    let sparse = VisitPlan::new(rows, threshold - 1, None);
    let dense = VisitPlan::new(rows, threshold, None);
    assert!(!sparse.dense && dense.dense);
    assert_eq!(sparse.max_visits, (threshold - 1) / 128);
    assert_eq!(dense.max_visits, threshold / 128);
    assert_eq!(VisitPlan::new(rows, 0, None).max_visits, 0);
    assert_eq!(VisitPlan::new(rows, usize::MAX, None).max_visits, rows);
    assert!(!VisitPlan::new(1_000_000_000, 64 << 20, None).dense);
}

#[test]
fn selection_reserves_rerank_pages_before_epochs() -> io::Result<()> {
    let tmp = tempdir()?;
    let src = tmp.path().join("build");
    let dst = tmp.path().join("out");
    fixture(&src, Metric::Cosine)?;
    import_pynndescent(&src, &dst, ImportOptions::default())?;
    let mut index = open(&dst, 4)?;
    let options = SearchOptions {
        k: 1,
        candidate_width: Some(4),
        rerank_width: Some(2),
        ..Default::default()
    };
    let fixed = 16 * D + 4096 + 32 * 4 + 128 * 2 + size_of::<[usize; BLOCK]>();
    index.budget = fixed + index.rows.as_ref().unwrap().scratch_bytes(2)? + 4 * N;
    assert!(index.searcher(options)?.uses_dense_visited());
    index.budget -= 1;
    assert!(!index.searcher(options)?.uses_dense_visited());
    let narrower = SearchOptions {
        rerank_width: Some(1),
        ..options
    };
    assert!(index.searcher(narrower)?.uses_dense_visited());
    Ok(())
}

#[test]
fn batched_seeds_cover_full_blocks_and_tail_and_reset_after_errors() -> io::Result<()> {
    let tmp = tempdir()?;
    let src = tmp.path().join("build");
    let dst = tmp.path().join("out");
    let data = fixture(&src, Metric::SquaredEuclidean)?;
    import_pynndescent(&src, &dst, ImportOptions::default())?;
    let mut index = open_mapped(&dst)?;
    // An oversized leaf forces three full blocks and a nine-row remainder.
    // Further graph expansions must recognize every ID as a duplicate.
    let mut leaf = tempfile::tempfile()?;
    leaf.write_all(bytemuck::cast_slice(&[0i32, -(N as i32)]))?;
    index.tree.children = Mapped::raw(leaf, 1)?;
    let options = SearchOptions {
        k: N,
        candidate_width: Some(N),
        rerank_width: Some(N),
        ..Default::default()
    };
    let q = &data[..D];
    let mut expected: Vec<_> = data
        .as_chunks::<D>()
        .0
        .iter()
        .enumerate()
        .map(|(i, row)| (i as i64, Metric::SquaredEuclidean.distance(q, row)))
        .collect();
    expected.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    for dense in [false, true] {
        let mut worker = index.build_searcher(options, Some(dense))?;
        worker.max_visits = BLOCK;
        assert!(worker
            .query(q)
            .unwrap_err()
            .to_string()
            .contains("visited set"));
        worker.max_visits = N;
        assert_eq!(worker.query(q)?, expected);
        assert_eq!(worker.query(q)?, expected);
    }
    Ok(())
}

#[test]
#[ignore = "requires benchmarks/ooc_graph.py CCNews fixture and several GiB of RAM and disk"]
fn ccnews_replay() -> io::Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.data/ooc-ccnews");
    let data = Mapped::<f32>::raw(File::open(root.join("train.f32"))?, 495328 * 768)?;
    let queries = Mapped::<f32>::raw(File::open(root.join("queries.f32"))?, 1000 * 768)?;
    let truth = Mapped::<i32>::raw(File::open(root.join("truth.i32"))?, 1000 * 10)?;
    let source = root.join("pynn");
    let tmp = tempfile::tempdir_in(&root)?;
    for (quantization, epsilon, rw) in
        [(Quantization::Sq4, 0.1, 12), (Quantization::Sq8, 0.075, 10)]
    {
        let dest = tmp.path().join(format!("{quantization:?}"));
        import_pynndescent(
            &source,
            &dest,
            ImportOptions {
                quantization,
                unit_cosine: true,
                ..Default::default()
            },
        )?;
        let index = open(&dest, 4)?;
        let options = SearchOptions {
            epsilon,
            rerank_width: Some(rw),
            ..Default::default()
        };
        let results = compare(&source, &index, &data, &queries[300 * 768..], options)?;
        let mapped = open_mapped(&dest)?;
        let mut mmap_search = mapped.searcher(options)?;
        let small = GlobalIndex::open(
            &dest,
            OpenOptions {
                mmap_rows: true,
                memory_budget_bytes: 896 << 10,
                ..Default::default()
            },
        )?;
        let mut sparse = small.searcher(options)?;
        assert!(mmap_search.uses_dense_visited());
        assert!(!sparse.uses_dense_visited());
        for (q, expected) in queries[300 * 768..]
            .as_chunks::<768>()
            .0
            .iter()
            .zip(&results)
        {
            assert_eq!(&mmap_search.query(q)?, expected);
            assert_eq!(&sparse.query(q)?, expected);
            assert_eq!(sparse.candidates, mmap_search.candidates);
        }
        let hits: usize = results
            .iter()
            .zip(truth[3000..].as_chunks::<10>().0.iter())
            .map(|(result, exact)| {
                result
                    .iter()
                    .filter(|(i, _)| exact.contains(&(*i as i32)))
                    .count()
            })
            .sum();
        eprintln!("{quantization:?} {hits}/7000");
        assert!(hits >= 6650);
    }
    Ok(())
}

#[test]
fn reject_incomplete_and_malformed_builds_without_overwriting() -> io::Result<()> {
    let tmp = tempdir()?;
    let src = tmp.path().join("build");
    let output = tmp.path().join("out");
    fixture(&src, Metric::Euclidean)?;
    let import = || import_pynndescent(&src, &output, ImportOptions::default());
    fs::rename(src.join("phase5.done"), src.join("pending"))?;
    assert!(import().is_err());
    fs::rename(src.join("pending"), src.join("phase5.done"))?;
    assert!(import_pynndescent(
        &src,
        &output,
        ImportOptions {
            memory_budget_bytes: 16,
            ..Default::default()
        }
    )
    .is_err());
    assert!(import_pynndescent(
        &src,
        &output,
        ImportOptions {
            unit_cosine: true,
            ..Default::default()
        }
    )
    .is_err());
    let path = src.join("refined_idx.npy");
    let mut malformed = fs::read(&path)?;
    let start = malformed.len() - N * K * 4;
    malformed[start..start + 4].copy_from_slice(&(N as i32).to_le_bytes());
    fs::write(path, malformed)?;
    assert!(import().is_err());
    assert!(!output.exists());
    fs::create_dir(&output)?;
    fs::write(output.join("original"), "keep")?;
    assert_eq!(import().unwrap_err().kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(fs::read_to_string(output.join("original"))?, "keep");
    Ok(())
}

#[test]
fn validate_workspace_queries_lengths_and_checksums() -> io::Result<()> {
    let tmp = tempdir()?;
    let src = tmp.path().join("build");
    let dst = tmp.path().join("out");
    fixture(&src, Metric::Cosine)?;
    import_pynndescent(&src, &dst, ImportOptions::default())?;
    assert!(open(&dst, 0).is_err());
    assert!(GlobalIndex::open_paged(&dst, OpenOptions::default(), 16384).is_err());
    let small = GlobalIndex::open(
        &dst,
        OpenOptions {
            memory_budget_bytes: 8192,
            ..Default::default()
        },
    )?;
    assert!(small.searcher(SearchOptions::default()).is_err());
    drop(small);
    let mmap = OpenOptions {
        mmap_rows: true,
        ..Default::default()
    };
    assert!(GlobalIndex::open(
        &dst,
        OpenOptions {
            direct_io: true,
            ..mmap
        }
    )
    .is_err());
    // Enough for a full traversal, but no room for positioned read buffers.
    let small_mmap = GlobalIndex::open(
        &dst,
        OpenOptions {
            memory_budget_bytes: 24 << 10,
            ..mmap
        },
    )?;
    assert_eq!(small_mmap.rows.as_ref().unwrap().scratch_bytes(12)?, 0);
    assert_eq!(
        small_mmap.query(&[1.; D], SearchOptions::default())?.len(),
        10
    );
    drop(small_mmap);
    let index = open(&dst, 4)?;
    let mut limited = index.searcher(SearchOptions::default())?;
    limited.max_visits = 1;
    assert!(limited
        .query(&[1.; D])
        .unwrap_err()
        .to_string()
        .contains("visited set"));
    limited.max_visits = N;
    assert_eq!(limited.query(&[1.; D])?.len(), 10);
    drop(limited);
    for q in [vec![0.; D], vec![1.; D - 1], vec![f32::NAN; D]] {
        assert!(index.query(&q, SearchOptions::default()).is_err());
    }
    for opts in [
        SearchOptions {
            k: 0,
            ..Default::default()
        },
        SearchOptions {
            epsilon: f32::NAN,
            ..Default::default()
        },
        SearchOptions {
            candidate_width: Some(11),
            rerank_width: Some(12),
            ..Default::default()
        },
    ] {
        assert!(index.searcher(opts).is_err());
    }
    drop(index);
    let dir = dst.join("index");
    File::options()
        .write(true)
        .open(dir.join("rows.f32"))?
        .write_all(&[255; 4])?;
    assert!(open(&dst, 4).is_err());
    assert!(open_mapped(&dst).is_err());
    let row_file = File::options().write(true).open(dir.join("rows.f32"))?;
    let len = row_file.metadata()?.len();
    row_file.set_len(len - 4)?;
    assert!(GlobalIndex::open(&dst, mmap).is_err());
    row_file.set_len(len)?;
    File::options()
        .write(true)
        .open(dir.join("codes.u8"))?
        .set_len(16)?;
    assert!(GlobalIndex::open(&dst, OpenOptions::default()).is_err());
    fs::write(dir.join("manifest.json"), "{}")?;
    assert!(GlobalIndex::open(&dst, OpenOptions::default()).is_err());
    Ok(())
}

#[test]
fn prewarm_imported_index_preserves_results_and_verification() -> io::Result<()> {
    use crate::PrewarmStatus;
    let tmp = tempdir()?;
    let src = tmp.path().join("source");
    let dst = tmp.path().join("index");
    let vectors = fixture(&src, Metric::SquaredEuclidean)?;
    import_pynndescent(
        &src,
        &dst,
        ImportOptions {
            quantization: Quantization::Sq8,
            ..Default::default()
        },
    )?;
    let q = &vectors[..D];
    let opts = SearchOptions::default();
    assert_eq!(OpenOptions::default().prewarm, Prewarm::None);
    let lazy = GlobalIndex::open(&dst, OpenOptions::default())?;
    let expected = lazy.query(q, opts)?;
    let needed = lazy.prewarm_report().required_cache_bytes;
    assert_eq!(lazy.prewarm_report().status, PrewarmStatus::Lazy);
    assert_eq!(lazy.prewarm_report().read_bytes, 0);
    assert!(needed >= lazy.info().mapped_bytes());
    drop(lazy);
    let service = |cache_bytes| OpenOptions {
        prewarm: Prewarm::Service { cache_bytes },
        ..Default::default()
    };
    let small = GlobalIndex::open(&dst, service(needed - 1))?;
    assert_eq!(small.prewarm_report().status, PrewarmStatus::OverBudget);
    assert_eq!(small.prewarm_report().read_bytes, 0);
    drop(small);
    for prewarm in [Prewarm::Graph, Prewarm::Codes, Prewarm::All] {
        // Smaller than the code file. Exercise multiple reads and the final partial block.
        let options = OpenOptions {
            prewarm,
            mmap_rows: true,
            memory_budget_bytes: 24_003,
            ..Default::default()
        };
        let index = GlobalIndex::open(&dst, options)?;
        assert_eq!(index.prewarm_report().status, PrewarmStatus::Prewarmed);
        assert!(index.prewarm_report().read_bytes > 0);
        assert_eq!(index.query(q, opts)?, expected);
    }
    let warm = GlobalIndex::open(&dst, service(needed))?;
    assert_ne!(warm.prewarm_report().status, PrewarmStatus::OverBudget);
    assert_eq!(warm.query(q, opts)?, expected);
    drop(warm);
    let codes = dst.join("index/codes.u8");
    let mut data = fs::read(&codes)?;
    data[0] ^= 1;
    fs::write(&codes, &data)?;
    let verified = OpenOptions {
        verify: true,
        ..service(needed)
    };
    assert!(GlobalIndex::open(&dst, verified)
        .err()
        .unwrap()
        .to_string()
        .contains("checksum"));
    fs::write(codes, &data[1..])?;
    let warm = OpenOptions {
        verify: false,
        ..verified
    };
    assert!(GlobalIndex::open(&dst, warm)
        .err()
        .unwrap()
        .to_string()
        .contains("length"));
    Ok(())
}
