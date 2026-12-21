# Production SQ4 and SQ8 traversal on CCNews

**Warm search improved substantially. Depth 4 remained the fastest option
for cold FP32 rows.** With the default 64 MiB workspace, prefetch,
four-way scoring and adaptive visited tracking increased warm mmap throughput
by 63.5% for SQ4 and 55.6% for SQ8. Warm throughput with the default depth-4
reader increased by about 43% for both precisions.

SQ4 recovered 6,661 of 7,000 held-out neighbors (95.16% recall@10), and
SQ8 recovered 6,670 (95.29%). All 1,012 timed passes across both builds and
both workspace budgets matched the prototype's ordered IDs and FP32
distance checksums at each precision.

## Warm graph, codes and FP32 rows

Each configuration ran 24 ordinary passes and 24 profiled passes.
Every warm pass reported zero OS disk reads. The prototype is an unchanged
control, so its change between runs reflects timing variability. Depth 1 and
depth 4 both use buffered positioned reads in `rinnd-ooc`. Change is
relative throughput, and stage times are for the new run. All times are µs.

| SQ | Reader | Old mean | New mean | New p95 | Old QPS | New QPS | Change | Traversal | Rerank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | Prototype mmap | 55.0 | 53.4 | 105.9 | 18,182 | 18,718 | +3.0% | 46.8 | 6.6 |
| 4 | rinnd-ooc mmap | 99.0 | 60.5 | 118.6 | 10,103 | 16,522 | +63.5% | 51.6 | 6.6 |
| 4 | Depth 4 | 141.5 | 99.0 | 170.5 | 7,066 | 10,106 | +43.0% | 60.6 | 37.8 |
| 4 | Depth 1 | 115.9 | 74.3 | 134.1 | 8,627 | 13,446 | +55.9% | 54.2 | 21.9 |
| 8 | Prototype mmap | 57.1 | 56.4 | 105.6 | 17,511 | 17,736 | +1.3% | 50.7 | 5.7 |
| 8 | rinnd-ooc mmap | 98.7 | 63.5 | 121.6 | 10,127 | 15,757 | +55.6% | 54.0 | 5.6 |
| 8 | Depth 4 | 146.1 | 102.2 | 169.8 | 6,844 | 9,781 | +42.9% | 63.6 | 38.8 |
| 8 | Depth 1 | 113.8 | 77.7 | 137.5 | 8,785 | 12,867 | +46.5% | 55.9 | 18.5 |

With mmap, mean traversal fell from 92.8 to 51.6 µs for SQ4 and 94.2 to
54.0 µs for SQ8. The prototype took 46.8 and 50.7 µs. Reranking stayed
within 0.1 µs of the prototype in this run. The isolated warm repeats
measured process RSS of 389.9 and 548.1 MiB with mmap, and 247.8 and
427.7 MiB with depth 4 for SQ4 and SQ8 respectively. The OS also retains
cached file pages outside process RSS.

## Warm search graph, initially cold FP32 rows

For each of three passes, the driver verified the search files were resident
and the fresh FP32 file had zero resident pages. The OS could retain pages
during the 700 queries. Both mmap paths fault in rows as needed. Depth 4
overlaps positioned reads. Times are µs.

| SQ | Reader | Old mean | New mean | New p95 | Old QPS | New QPS | Change | Traversal | Rerank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | Prototype mmap | 1,481.9 | 1,574.5 | 2,086.5 | 675 | 635 | -5.9% | 58.1 | 1,516.2 |
| 4 | rinnd-ooc mmap | 1,550.8 | 1,592.3 | 2,154.6 | 645 | 628 | -2.6% | 82.4 | 1,509.7 |
| 4 | Depth 4 | 535.2 | 519.8 | 712.5 | 1,868 | 1,924 | +3.0% | 77.4 | 443.4 |
| 8 | Prototype mmap | 1,324.7 | 1,380.0 | 1,867.7 | 755 | 725 | -4.0% | 64.0 | 1,316.0 |
| 8 | rinnd-ooc mmap | 1,427.2 | 1,431.1 | 1,956.3 | 701 | 699 | -0.3% | 103.6 | 1,329.7 |
| 8 | Depth 4 | 517.7 | 477.8 | 703.5 | 1,932 | 2,093 | +8.3% | 93.9 | 384.8 |

Depth 4 read 132.0 MiB for SQ4 and 111.3 MiB for SQ8 per pass. The two
mapping paths read approximately twice those amounts. Depth 4 served
about three times as many queries per second as mmap. Its traversal stage
fell from 115.1 to 77.4 µs for SQ4 and 125.5 to 93.9 µs for SQ8. Most cold
latency still comes from FP32 access. The unchanged prototype also moved
by 4–6% across runs, so small changes in total cold throughput warrant
caution.

## Fully cold starts

These are the first 700 queries after opening a fresh copy with zero pages
resident across graph, codes and rows. Each configuration had four isolated
starts. Open time is excluded. All times are µs.

| SQ | Reader | Old mean | New mean | New p95 | Old QPS | New QPS | Change | Traversal | Rerank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | rinnd-ooc mmap | 3,052.4 | 3,147.4 | 7,973.3 | 328 | 319 | -2.7% | 1,502.6 | 1,642.5 |
| 4 | Depth 4 | 2,002.8 | 2,021.3 | 5,560.0 | 499 | 496 | -0.6% | 1,570.7 | 451.6 |
| 8 | rinnd-ooc mmap | 3,960.1 | 3,974.4 | 13,864.4 | 253 | 252 | -0.4% | 2,628.2 | 1,341.2 |
| 8 | Depth 4 | 3,043.3 | 2,956.9 | 12,513.6 | 329 | 338 | +2.9% | 2,538.9 | 417.8 |

First-pass throughput changed by less than 3% for each configuration.
Depth 4 read 384.5 MiB and 544.9 MiB per pass for SQ4 and SQ8, versus
516.6 MiB and 656.3 MiB for mmap. The prototype builds its graph in memory
and has no equivalent lazy cold start.

## Dense and sparse workspaces

A separate control alternated the default 64 MiB workspace with an
896 KiB workspace for 12 paired passes per precision and cache state.
The driver checked that the same production API selected dense and sparse
tracking respectively. It compared all 1,000 answers before timing. Warm
mmap and uncached depth 4 use independent runs here. Times are µs.

| SQ | Tracking | Reader | Mean | p95 | QPS | Pooled QPS | Traversal | Rerank |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 4 | dense | Warm mmap | 58.4 | 117.3 | 17,112 | 16,881 | 52.0 | 6.7 |
| 4 | sparse | Warm mmap | 62.6 | 126.5 | 15,968 | 15,683 | 56.8 | 6.8 |
| 4 | dense | Uncached depth 4 | 524.2 | 677.5 | 1,908 | 1,752 | 56.9 | 467.1 |
| 4 | sparse | Uncached depth 4 | 526.8 | 681.6 | 1,898 | 1,894 | 58.8 | 468.0 |
| 8 | dense | Warm mmap | 58.1 | 109.7 | 17,201 | 17,025 | 52.5 | 5.4 |
| 8 | sparse | Warm mmap | 60.0 | 115.0 | 16,658 | 16,363 | 54.8 | 5.5 |
| 8 | dense | Uncached depth 4 | 475.2 | 630.3 | 2,104 | 2,098 | 57.4 | 417.8 |
| 8 | sparse | Uncached depth 4 | 479.1 | 632.1 | 2,087 | 1,787 | 59.2 | 419.7 |

The tight budget retained 93% of warm SQ4 throughput and 97% for SQ8.
Uncached depth 4 used `direct_io=true` on fresh files. Every pass read
exactly 146,292,736 bytes for SQ4 or 122,585,088 bytes for SQ8, including
repeated accesses. Median throughput differed by less than 1% between
budgets. One dense SQ4 pass and one sparse SQ8 pass had p99 latency of
22.1 ms and 22.0 ms respectively. Their cause is unknown. Pooled QPS
includes these stalls and divides all queries by total timed duration.

## Budget and correctness

The normal Rust and Python paths now gather up to 64 fresh IDs at a time,
prefetch their quantized rows on Arm64 and x86-64, score groups of four and
finish any remainder with the single-row kernel. They update the heap in the
original visit order. The [traversal experiment](ooc_traversal.md) remains
available for testing the individual optimizations.

Each searcher first reserves code query buffers, heaps, the 256-byte gather
buffer, reranking outputs and any positioned-read buffers. The [selector](../crates/rinnd-ooc/src/search/traversal.rs)
uses a dense two-byte epoch stamp per row if that table takes at most half
the remaining budget. This leaves 32 bytes per allowed visit for frontier
growth. Sparse hashing allows 64 bytes per visit for both the frontier and
visited set. Either mode returns an error if it runs out of visits.
CCNews needs 990,656 bytes for its dense array. The threshold applies per
workspace and excludes mapped files and the OS cache.

## How to reproduce

This uses the [CCNews fixture and mapped indexes](ooc_ccnews.md#reproduction)
from the previous experiment on macOS with 16 KiB pages. Run from the
repository root. The first command validates all three saved files and prints
the tables. The remaining commands build and run the current code in a fresh
output directory, comparing it to the saved baseline.

```sh
python benchmarks/ooc_adaptive.py
cargo build --release --locked -p rinnd-ooc --example ccnews
python benchmarks/ooc_adaptive.py --collect .data/ooc-ccnews --results-dir .data/ooc-ccnews/new-adaptive
cargo test --release --locked -p rinnd-ooc --lib --example ccnews -- --include-ignored
```

- [Previous build](ooc_adaptive_before.jsonl), [promoted build](ooc_adaptive_results.jsonl),
  [workspace comparison](ooc_adaptive_tracking.jsonl) and [validation script](ooc_adaptive.py).
- Both builds used the [same driver](../crates/rinnd-ooc/examples/ccnews/profile.rs)
  and [measurement schedule](ooc_mmap.md#method-and-checks) for the main
  comparison. Both were locked release builds without benchmark features on
  a 64 GiB Apple Silicon Mac running Rust 1.100.1. Preparation used eight
  threads. A single client issued one query at a time without CPU pinning.
  The previous build ran first. Readers and the unchanged prototype were
  interleaved within each build. Between-build timings can include changes
  in host load.
- The shared PyNNDescent index contains 495,328 normalized 768-dimensional
  vectors. The first 300 queries were reserved for calibration and we used
  the remaining 700 with exhaustive top-ten references. Both precisions
  retain 16 candidates. SQ4 uses epsilon 0.10 with 12 FP32 finalists and
  SQ8 uses 0.075 with 10. No recall settings changed between runs.
- Latencies are in µs per query. Each reported statistic is the median
  of the corresponding per-pass measurements unless marked pooled.
  Warm total latency and QPS exclude stage timers. Warm traversal and
  rerank timings come from separate profiled passes. Cold passes include
  stage timers. Stage medians need not sum to the total.
- The benchmark checks OS reads with `proc_pid_rusage` and file residency
  with `mincore`. It uses private copies written without caching for cold
  starts. Device caches, concurrent users and sustained workloads with
  search files larger than RAM are outside the experiment.
