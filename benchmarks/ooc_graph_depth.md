# Concurrent graph page reads on CCNews

**Depth 2 was the best trade-off at 64 MiB.** Throughput rose 22% for
PQ64 and 30% for PQ96 over serial paging. Depth 2 had the lowest p95
for both, with 2% and 5% more total read traffic respectively. DiskANN
delivered 2.04× the throughput of the fastest RINND configuration.

![Throughput, p95 latency and read breakdown by depth](ooc_graph_depth.png)

[Summary CSV](ooc_graph_depth_summary.csv) · [Raw trials](ooc_graph_depth_results.jsonl) ·
[Driver](ooc_graph_depth.py) · [Graph reader](../crates/rinnd-ooc/src/search/paged/ahead.rs)

## Results at ≥95% recall@10

All 45 timed runs matched their reference results. PQ64 reached 95.37%
recall@10 (6,676 hits out of 7,000). PQ96 and DiskANN both reached 95.57%
(6,690 hits). Ordered candidate checksums and FP32 reads matched serial
paging for both PQ widths. Every concurrent run reached the
requested peak number of overlapping positioned reads.

| Index | Graph depth | QPS | p50 ms | p95 ms | Mean walk ms | Mean rerank ms | KiB/query | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PQ64 | Serial | 165.5 | 5.90 | 9.41 | 3.62 | 2.42 | 1,620 | 78.3 |
| PQ64 | 2 | 201.5 | 4.90 | 7.50 | 2.55 | 2.41 | 1,653 | 78.4 |
| PQ64 | 4 | 202.3 | 4.80 | 7.79 | 2.53 | 2.41 | 1,729 | 78.4 |
| PQ64 | 8 | 193.6 | 4.98 | 8.34 | 2.74 | 2.44 | 1,827 | 78.7 |
| PQ96 | Serial | 149.3 | 6.46 | 11.84 | 5.72 | 1.00 | 1,281 | 76.8 |
| PQ96 | 2 | 193.9 | 4.95 | 8.78 | 4.15 | 1.00 | 1,343 | 78.0 |
| PQ96 | 4 | 182.2 | 5.32 | 10.02 | 4.50 | 0.99 | 1,763 | 78.0 |
| PQ96 | 8 | 133.3 | 6.91 | 14.64 | 6.51 | 0.99 | 2,815 | 78.2 |
| DiskANN | — | 413.2 | 2.39 | 2.87 | — | — | 731 | 75.8 |

- **PQ64.** Depth 4 led depth 2 by 0.8 queries/s, well inside the observed
  trial ranges. Depth 2 had lower p95 in all five pairs and read 76 KiB
  less per query. At depth 2, traversal and reranking took about the same
  time. Reranking alone read 1,109 KiB/query.
- **PQ96.** Depth 2 cut mean traversal time from 5.72 to 4.15 ms.
  Its total reads were 19% lower than PQ64 at depth 2. With just 22 graph
  pages available, deeper batches fetched many pages the walk never used
  before eviction. Depth 8 used 2.20× the serial read volume and reduced
  throughput by 11%.
- **DiskANN.** The combined graph and vector reader consumed 731 KiB/query.
  Its p95 was 2.87 ms, compared with 7.50 ms for PQ64 at depth 2.
  One trial fell to 353 QPS. The other four reached 413–422 QPS. The
  reported median includes all five.

## What the extra reads bought

The table counts 16 KiB graph pages per timed query. Each demand miss
starts a batch. A speculative page gets one first use when traversal
first requests it while it is still in the cache. The ratio of first
uses to speculative reads is approximate because a page can cross the
warmup boundary.

| Index | Depth | Demand reads | Speculative reads | First uses | Use ratio |
|---|---:|---:|---:|---:|---:|
| PQ64 | Serial | 31.9 | 0 | 0 | — |
| PQ64 | 2 | 17.6 | 16.4 | 15.2 | 93% |
| PQ64 | 4 | 13.1 | 25.7 | 21.6 | 84% |
| PQ64 | 8 | 12.3 | 32.6 | 24.3 | 75% |
| PQ96 | Serial | 52.2 | 0 | 0 | — |
| PQ96 | 2 | 28.5 | 27.6 | 24.5 | 88% |
| PQ96 | 4 | 22.4 | 60.0 | 34.2 | 57% |
| PQ96 | 8 | 24.0 | 124.1 | 36.6 | 29% |

For every trial the macOS process read counter matched the total bytes
from graph and payload page fills after rounding short reads to 4 KiB
filesystem blocks. The plot apportions graph bytes by page count.
Peak RSS exceeded the retained payload limit by at most 14.9 MiB.

## How the reader works

Depth 2 is now available in the [Rust and Python APIs](../crates/rinnd-ooc/README.md#paged-global-csr).
The [follow-up comparison](ooc_graph_refill.md) tests continuous refill.
Depths 4 and 8 remain behind `rinnd-ooc`'s `bench-cache` feature. The
[graph reader](../crates/rinnd-ooc/src/search/paged/ahead.rs) keeps
64-bit offsets and neighbor IDs. It shares the serial reader's LRU
and expands one vertex at a time.

1. A cache hit uses the ordinary adjacency path. On a miss, the required
   page takes the first slot in the batch.
2. A separate heap of positions examines up to 32 entries from the
   current search frontier in score order. It stops at the current
   distance bound. Each eligible vertex contributes the first page of
   its adjacency list. Skip empty lists, duplicates and resident pages.
3. A dedicated pool issues up to the requested number of synchronous
   positioned reads concurrently. The caller waits for the batch.
   With only one page to fetch, the caller reads it directly.
4. Admit the completed pages to the same LRU, with the required page
   most recent. The walk retains control over expansion order, scoring
   and termination. Speculative pages can be evicted without ever being
   used. All page buffers are charged to query workspace, one per slot.

Depth 1 uses the serial implementation. Depth is a software concurrency
limit. We measured simultaneous calls around positioned reads, separate
from hardware queue occupancy. The experiment uses batches with a wait
between them. A continuously refilled queue could behave differently.

## Controls

- The [64 MiB cache harness](ooc_paged.md#what-the-cache-budget-includes)
  ran on a 64 GiB M2 Max with macOS, APFS and 16 KiB pages. The budget
  covers retained index data. It excludes workspace, I/O scratch, thread
  stacks and bookkeeping. The driver warms resident files and checks for
  zero OS-resident pages in limited files before and after each run.
  The machine can hold the corpus in RAM.
- CCNews contains 495,328 normalized FP32 vectors of dimension 768. We
  rebuilt the D2 Ray graph and both neighbor-chain exports, checked shared
  component lengths and CRCs, and matched the SHA-256 of the training
  rows against the fresh DiskANN input after its 8-byte header.
- All codes and CSR offsets stay resident. PQ64 has 990 graph pages
  (15.47 MiB) and PQ96 has 22 (0.34 MiB). Neither retains FP32 pages
  across batches. The FP32 reranker always uses depth four.
  Candidate/rerank widths were 160/112 and 128/44 respectively,
  with zero epsilon. The [earlier tuning](ooc_pq.md#controls-and-limits)
  used some evaluation queries. We held those settings fixed here.
- The rebuilt [Rust DiskANN](https://github.com/microsoft/DiskANN/tree/b5030451cabbba0bd66cc3f7155a0d99051317ce)
  baseline uses R64, build list 100, 96-byte PQ, search list 38, beam 4
  and no BFS cache. The [macOS adapter](diskann/reader.rs) uses a
  depth-four file reader with one cache for graph sectors and vectors.
  This comparison does not measure the Linux asynchronous I/O backend.
- Five repetitions shuffled the nine configurations independently.
  Each fresh process ran one caller, 300 warmup queries and 700 timed
  queries. Reported numbers are medians across processes. The CSV includes
  p50, p95, p99, throughput range and peak RSS. Stage times average all
  timed queries within a process before taking the median.
- Each run must match its uncapped reference's ordered top-10 checksum
  and hit count. The driver also compares the aggregate checksum of the full
  ordered candidate lists, graph requests, FP32 page requests, misses and
  bytes against serial paging. End-to-end timing includes the RINND stage
  timers and candidate checksum. Prefill and warmup are excluded.
- In a separate check, the ordinary Python wheel returned exactly the
  same IDs and distances for serial paging and mapped graph search
  on the 700 timed queries for both PQ widths.

## Reproduce

With the [baseline environment and build](ooc_cache_budget.md#reproduce),
follow the instructions through the D2 Ray command in a fresh comparison
directory. Use the current standalone harness, then run

```sh
exe=target/ccnews-compare/release/ccnews-diskann
root=.data/ooc-ccnews/diskann-compare
for m in 64 96
do
    "$exe" pq-build "$root/d2/work" "$root/chain$m" "$m"
done
python benchmarks/ooc_graph_depth.py
python benchmarks/ooc_graph_depth.py --summarize
python benchmarks/ooc_graph_depth_plot.py
```

Parallel graph builds can vary. The driver checks the recall threshold
before timing. To regenerate the summary and figure with the saved data,
run

```sh
python benchmarks/ooc_graph_depth.py --summarize --output benchmarks/ooc_graph_depth_results.jsonl
python benchmarks/ooc_graph_depth_plot.py
```

The plot requires Matplotlib. To run the concurrent reader tests use
`cargo test --release -p rinnd-ooc --features bench-cache paged::`.
