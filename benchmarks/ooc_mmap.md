# FP32 mmap reranking on CCNews at 95% recall@10

**Use mmap for frequently reused rows. Keep depth 4 for disk misses.**
With warm caches, mapping FP32 rows increased single-client throughput by
37% for SQ4 and 45% for SQ8 over the default buffered reader. The mapped
reranker came within 0.3 µs of the prototype at both precisions. Traversal
still took about 42–44 µs longer per query.

Set `mmap_rows=True` in Python or `mmap_rows: true` in Rust when
[opening an existing generation](../crates/rinnd-ooc/README.md). The file
format and the production in-memory search code are unchanged.

## Warm results

Times are in **µs per query**. Mean and latency percentiles are end-to-end.
Traversal and rerank means come from separate profiled passes. Each number
except pooled QPS is the median of 24 pass statistics. The stages can sum
to a slightly different total due to independent sampling. A dash means
the caller accesses mapped rows directly.

| SQ | Reader | Depth | Recall | Mean | p50 | p95 | p99 | QPS | Pooled QPS | Traversal | Rerank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | Prototype mmap | — | 95.16% | 53.0 | 45.0 | 102.9 | 147.0 | 18,858 | 18,335 | 45.9 | 6.4 |
| 4 | rinnd-ooc mmap | — | 95.16% | 94.3 | 75.1 | 212.3 | 338.0 | 10,604 | 10,334 | 87.5 | 6.6 |
| 4 | rinnd-ooc buffered | 1 | 95.16% | 111.0 | 92.1 | 237.9 | 361.1 | 9,007 | 8,811 | 89.8 | 22.1 |
| 4 | rinnd-ooc buffered | 4 | 95.16% | 129.0 | 109.6 | 259.8 | 386.0 | 7,748 | 7,470 | 97.0 | 32.3 |
| 8 | Prototype mmap | — | 95.29% | 54.8 | 48.4 | 103.1 | 140.9 | 18,227 | 17,832 | 48.9 | 5.4 |
| 8 | rinnd-ooc mmap | — | 95.29% | 97.0 | 80.7 | 210.0 | 299.6 | 10,310 | 10,221 | 92.6 | 5.6 |
| 8 | rinnd-ooc buffered | 1 | 95.29% | 110.5 | 94.2 | 228.1 | 316.8 | 9,045 | 8,988 | 91.3 | 18.7 |
| 8 | rinnd-ooc buffered | 4 | 95.29% | 140.3 | 124.0 | 260.1 | 356.1 | 7,121 | 7,098 | 101.7 | 38.9 |

All warm passes reported zero OS disk reads. The prototype beat the new
mapping in all 48 paired throughput comparisons. The new mapping beat
depth 4 in all 48 and depth 1 in 46. Pooled QPS divides all timed queries
by total wall time, including slower passes.

### Where the time goes

- SQ4 spent 87.47 µs traversing and 6.61 µs reranking with the new mapping.
  The prototype spent 45.91 µs and 6.44 µs. SQ8 spent 92.57 µs and 5.61 µs
  versus 48.87 µs and 5.40 µs.
- The mapping removed most of the warm FP32 cost. At depth 4 the reranker
  consumed 32.33 µs for SQ4 and 38.95 µs for SQ8. Traversal also varied
  across readers despite using the same search function. The timings do
  not establish the cause of that variation.
- The [prototype traversal](../crates/rinnd-core/src/search/greedy.rs)
  uses a dense visited set, prefetches code rows and scores four neighbors
  at a time. The [out-of-core traversal](../crates/rinnd-ooc/src/search.rs)
  uses a bounded sparse hash set, checks inputs and scores neighbors one by
  one. These differences suggest experiments with batched scoring, prefetch
  and visited tracking within the out-of-core memory budget. This profile
  measures their combined stage and cannot attribute the gap to any one of them.

## Warm search graph, cold FP32 rows

Times are in **µs per query**, including stage timers. Three passes per
configuration rotated engine order. Each started with all search files
resident and zero FP32 pages resident, verified with `mincore`. For this
test the original prototype's slice scorer uses the same row layout as
the new mapping, with a fresh private file for every pass. All three
implementations can cache pages during the pass.

| SQ | Reader | Mean | p95 | QPS | Traversal | Rerank | OS read MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 | Prototype mmap | 1593.3 | 2086.1 | 628 | 62.5 | 1530.7 | 263.9 |
| 4 | rinnd-ooc mmap | 1683.0 | 2272.3 | 594 | 134.3 | 1548.5 | 263.9 |
| 4 | rinnd-ooc depth 4 | 555.5 | 773.8 | 1,800 | 107.6 | 447.9 | 132.0 |
| 8 | Prototype mmap | 1313.8 | 1773.8 | 761 | 67.1 | 1247.7 | 222.7 |
| 8 | rinnd-ooc mmap | 1462.2 | 2028.7 | 684 | 163.9 | 1298.1 | 222.7 |
| 8 | rinnd-ooc depth 4 | 514.8 | 738.9 | 1,942 | 120.2 | 394.4 | 111.3 |

Both mappings read roughly twice the bytes of the buffered reader on
this machine. The caller waits for page faults while scoring the mapped
rows. Depth 4 can overlap positioned reads and delivered 3.0× the new
mapping's SQ4 throughput and 2.8× its SQ8 throughput. This measures an
initially cold file. The [earlier cache-bypass experiment](ooc_ccnews.md)
forced disk reads even on repeated accesses.

## Fully cold index and warm memory

Times are in **ms per query**. Each row summarizes four isolated processes
opening a fresh copy with no resident file pages. The first pass times
the 700 held-out queries after open and includes page faults. RSS is
measured after a subsequent warm repeat. The prototype prepares the search
graph in memory, so it has no equivalent lazy startup.

| SQ | Reader | Mean | p95 | QPS | Traversal | Rerank | OS read MiB | Warm RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | rinnd-ooc mmap | 3.035 | 6.468 | 330 | 1.525 | 1.509 | 516.5 | 389.3 |
| 4 | rinnd-ooc depth 4 | 1.934 | 5.207 | 517 | 1.490 | 0.443 | 384.6 | 246.7 |
| 8 | rinnd-ooc mmap | 3.857 | 12.890 | 259 | 2.542 | 1.307 | 656.3 | 547.0 |
| 8 | rinnd-ooc depth 4 | 2.941 | 11.949 | 340 | 2.530 | 0.411 | 544.9 | 426.7 |

Mapped rows increase process RSS as they are touched. The OS also keeps
file pages outside RSS. After the repeat, `mincore` counted 286.1 MiB of
resident FP32 file pages for SQ4 and 241.4 MiB for SQ8 with mmap. For the
buffered reader those counts were 143.1 and 120.7 MiB. Mapped page counts
overlap process RSS. Broader workloads can retain more pages.

## Method and checks

- The [CCNews fixture and calibrated settings](ooc_ccnews.md#matched-recall-and-timing)
  are unchanged. The PyNNDescent graph covers 495,328 normalized 768-dimensional
  vectors. The first 300 queries are reserved for calibration. The remaining
  700 have exhaustive top-ten references. Both precisions retain 16 candidates.
  SQ4 uses epsilon 0.10 and 12 exact rows. SQ8 uses 0.075 and 10 exact rows.
- The [Rust driver](../crates/rinnd-ooc/examples/ccnews/profile.rs) uses the
  original prototype's candidate generation and FP32 scorer and the new
  crate's public `Searcher`. Before warm timing it compares every ordered
  answer across engines for all 1,000 queries. Across all 434 measured
  passes, each precision matched the prototype's ordered ID and FP32 score
  checksums. SQ4 recovered 6,661 of 7,000 held-out neighbors and SQ8 recovered
  6,670. Repeats characterize timing variability on those same queries.
- Traversal starts before query preparation and ends with sorted code
  candidates. It includes the new crate's unit-vector check. Reranking
  includes selecting the prefix, sorting physical IDs, accessing rows,
  rescoring, translating IDs and selecting the final ordered neighbors.
  Warm end-to-end latency and QPS use ordinary queries without stage timers.
  Per-query validation and reporting are outside the timed pass.
- Two sweeps reversed precision order. Within each sweep 12 unprofiled
  and 12 profiled warm passes per reader rotated the four readers through
  balanced orders. Each warm pass used 64 calibration queries for warmup.
  The prototype pre-touches its entire mapping. The new readers prime the
  query working set. Only the isolated runs supply RSS measurements.
- The host was a 64 GiB Apple Silicon Mac with 16 KiB pages, Rust 1.100.1,
  release builds and eight preparation threads. One client ran at a time
  without CPU pinning. Fresh cold files used uncached writes, disabled
  read-ahead during staging, CRC checks and file sync. OS read counters
  measure file traffic. Device caching and larger-than-RAM steady-state
  performance were outside the experiment.

## Reproduction

To validate and summarize the [saved measurements](ooc_mmap_results.jsonl),
run the following from the repository root with standard Python 3.

```sh
python benchmarks/ooc_mmap.py benchmarks/ooc_mmap_results.jsonl
```

To collect a new run on macOS, use the [existing setup](ooc_ccnews.md#reproduction)
to create both persistent indexes and the fixture. The [collector](ooc_mmap.py)
requires a new output filename and temporary space for a private index copy.

```sh
cargo build --release --locked -p rinnd-ooc --example ccnews
python benchmarks/ooc_mmap.py --collect .data/ooc-ccnews .data/ooc-ccnews/new-mmap.jsonl
```

In the raw data, `warm` and `profile` are interleaved warm measurements.
`cold_rows` starts with an empty FP32 cache. `first` and `repeat` are the
two isolated passes. Depth zero represents mapped access. A `profile`
stage record contains the per-phase mean and percentiles for the matching
pass, identified by precision, reader, depth, cache state, sweep and repetition.
