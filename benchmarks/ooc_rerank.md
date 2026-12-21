# SQ4 and SQ8 search with disk-backed FP32 reranking

On CCNews, **SQ8 reached 95.29% recall@10 without reading FP32 rows**. When the caller needs exact scores for those ten approximate neighbors, fetching them from disk cost about 0.92 ms per query. SQ4 reached 90.57% on codes alone at its selected settings and 95.16% after reranking 12 candidates. Its code array uses half the memory, 190.2 MB versus 380.4 MB for SQ8, excluding metadata.

## Single-query results

The graph and codes were in RAM for all runs. The table reports medians across six repetitions of 700 held-out queries. Mean, p50, p95 and p99 are **end-to-end milliseconds per query** inside the Rust benchmark. The data file was on local storage with file caching disabled for the uncached measurements.

| Scoring | Recall@10 | Serial QPS | Mean | p50 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|
| SQ4, 12 uncached FP32 rows | 95.16% | 865 | 1.157 | 1.191 | 1.446 | 1.555 |
| SQ8, 10 uncached FP32 rows | 95.29% | 1,030 | 0.971 | 1.008 | 1.200 | 1.306 |
| SQ8, 12 uncached FP32 rows | 96.09% | 860 | 1.163 | 1.193 | 1.443 | 1.601 |
| SQ4 codes only | 90.57% | 21,327 | 0.047 | 0.039 | 0.097 | 0.144 |
| SQ8 codes only | 95.29% | 20,178 | 0.050 | 0.043 | 0.098 | 0.136 |

The SQ8 ten-row run recomputes distances and ordering for the same ten IDs. Only the twelve-row runs can change which candidates enter the top ten. The disk and both cached controls returned identical final IDs and FP32 distances for every query at each setting. Exact rescoring cannot recover a neighbor missing from the candidate set.

| Configuration | CPU walk, uncached run | FP32 finish, uncached run | Warm mmap QPS | RAM control QPS | Uncached QPS range |
|---|---:|---:|---:|---:|---:|
| SQ4, 12 | 53.6 µs | 1,104 µs | 18,977 | 17,240 | 778–889 |
| SQ8, 10 | 54.7 µs | 917 µs | 18,110 | 16,637 | 943–1,045 |
| SQ8, 12 | 56.8 µs | 1,107 µs | 17,793 | 15,156 | 818–882 |

The RAM control uses the benchmark's scorer on a resident slice. It measures the cost of changing row storage within this harness. Production RINND uses a different optimized reranking path. CPU timings varied with the run, especially for the RAM control. The warm mapping results do not establish an advantage over RAM.

## I/O per query

| Configuration | FP32 payload | Distinct 16 KiB pages | Serial reads after coalescing | OS bytes read | Distinct 4 KiB blocks, modeled |
|---|---:|---:|---:|---:|---:|
| SQ4, 12 | 36 KiB | 12.76 | 10.36 | 204.09 KiB | 17.81 |
| SQ8, 10 | 30 KiB | 10.69 | 8.69 | 171.02 KiB | 14.87 |
| SQ8, 12 | 36 KiB | 12.76 | 10.33 | 204.16 KiB | 17.82 |

All 18 uncached passes reported exactly the requested byte counts. All timed RAM, warm mmap and codes-only passes reported zero OS disk bytes. The 4 KiB column is a count of blocks touched by the same offsets, without a device timing estimate.

**Implication for the port.** At equal rerank width, disk traffic and latency were almost identical. Reranking accounted for roughly 94–95% of uncached latency. Offer an IDs-only path when approximate scores suffice. For FP32 scores, the [concurrent read experiment](ooc_depths.md) compares depths 2, 4 and 8 using the same candidates. The traversal remains unchanged.

**Uncertainty.** The two closest configurations recovered 6,661 and 6,670 of 7,000 true neighbors. These are observed target crossings on one dataset. Approximate 95% intervals from the sample standard deviation of the 700 per-query recalls are 94.52–95.80% for SQ4 with 12 and 94.45–96.12% for SQ8 with 10. SQ8 with 12 recovered 6,726 IDs, with an interval of 95.25–96.92%. The small difference between the two closest configurations is within sampling variation.

[Per-pass results including recall histograms and OS counters](ooc_rerank_results.jsonl)

## What was measured

- RINND 0.5.3 (`15d43b7`) with Rust 1.100.1, release build, on Apple Silicon, macOS, 64 GiB RAM, 16 KiB pages. The Python graph build used PyNNDescent `e8db8ee` from the neighboring checkout. Eight threads were available for preparation. Timed queries ran serially on one calling thread, without CPU pinning.
- The [fixture builder](ooc_graph.py) reads the full normalized VIBE CCNews Nomic HDF5 dataset, 495,328 rows by 768 dimensions. PyNNDescent built 16 overlapping partitions with spill 3 and width 60, then merged them into a self-free 30-neighbor graph. The largest shard held 117,206 rows. The merged graph contained no self or missing entries. The exported distances are squared L2 on unit vectors.
- The [Rust example](../crates/rinnd-core/examples/ooc_rerank/bench.rs) halves those distances for direct cosine, diversifies with RINND, builds one angular hub tree (leaf size 48) and reorders by tree position. The resulting search graph contains 4,717,930 directed edges. It calls RINND's public affine greedy search with a reusable workspace and one leaf. SQ4 uses the default 0.003 clipping quantile. SQ8 uses full ranges. Query times include code preparation, traversal, returning the sorted candidate list, exact scoring where enabled and translation to original IDs.
- All 1,000 top-ten reference sets were independently verified by exhaustive dot products. A fixed NumPy permutation (seed 42) reserves 300 queries for tuning. Recall is the fraction of the remaining 7,000 true IDs recovered across 700 queries. Each repeat uses those same queries. Repeats characterize machine variability and do not increase the recall sample size.
- Calibration sweeps candidate width and epsilon. For each pair it takes the shortest prefix of at least ten candidates covering 95.5% of the true IDs on the tuning set. The 0.5 percentage point margin allows for sampling error. It minimizes measured mean traversal time plus 150 µs per estimated contiguous read, a heuristic from a local pilot. Both selected widths were 16. SQ4 used epsilon 0.10 with 12 finalists (95.70% calibration coverage). SQ8 used 0.075 with 10 finalists (96.23%). A separate SQ8 control keeps 12 finalists with the same traversal. No holdout tuning is needed to replay these settings.
- In the RAM reference and the warm mapping control, the same exact scorer reads contiguous FP32 slices. For uncached queries the original data buffer has been dropped. The benchmark sorts physical IDs, coalesces overlapping or adjacent pages and issues one blocking positioned read per run. It checks candidate sets, final original IDs and exact scores against the RAM reference on every query. The warm control touches every page of that same file before timing.
- The [I/O code](../crates/rinnd-core/examples/ooc_rerank/disk.rs) uses a private temporary file, macOS `F_NOCACHE` with read-ahead disabled, and process read accounting from `proc_pid_rusage`. Linux support uses `O_DIRECT` and `/proc/self/io` and was not exercised here. The volume must support these operations. The benchmark rejects uncached runs with less than 99% of requested bytes accounted for. The OS counters do not measure physical NAND operations.
- Each pass warms up on 64 calibration queries. Six passes rotate the order of the exact-scoring configurations. Codes-only controls are interleaved with warm mapping passes. Per-query timing excludes validation, page accounting and output. QPS is the reciprocal of mean timed latency for serial queries. All reported timings use medians of the six per-pass metrics. The host was shared, so small timing differences between configurations are inconclusive.

## Reproduction

Use a Python environment with NumPy, h5py and a PyNNDescent checkout providing `pynndescent.out_of_core`. From the RINND repository root run

```sh
export PYTHONPATH="$PWD/../pynndescent"
export NUMBA_CACHE_DIR="$PWD/.data/ooc-numba"
export NUMBA_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
export RAYON_NUM_THREADS=8
python benchmarks/ooc_graph.py .data/vibe/ccnews-nomic-768-normalized.hdf5 .data/ooc-ccnews --verify
cargo build --release --locked -p rinnd-core --example ooc_rerank
target/release/examples/ooc_rerank .data/ooc-ccnews --ccnews > .data/ooc-ccnews/replay.jsonl
cargo test --release --locked -p rinnd-core --example ooc_rerank
```

Omit `--ccnews` to calibrate on the first 300 shuffled queries again. Timing noise can change which settings win. The verified fixture and PyNNDescent work directory take about 6.5 GiB, with an additional 1.52 GB temporary FP32 file during the experiment. The data and work directory are ignored by Git.

This experiment isolates reranking. The graph, trees, visited state and quantized codes are resident. The full dataset fits on this host, and preparation and encoding are in memory. No asynchronous I/O, query concurrency, sharded serving, remote storage or end-to-end memory limit was tested. All new Rust code is confined to an example with development dependencies. Production search and its default feature set are unchanged.
