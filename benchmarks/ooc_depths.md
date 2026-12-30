# Concurrent disk reads for SQ4 and SQ8 reranking

**Start with depth 4 for this workload.** It cut mean query latency by 59–62% and raised single-query throughput 2.44–2.62× over serial reads. Depth 8 delivered the best typical throughput, another 9–10% over depth 4, with twice the I/O workers and two slow passes. Median p99 changed by less than 0.013 ms between depths 4 and 8 across all configurations.

## Results

Each row covers 16 passes of 700 held-out CCNews queries across two complete sweeps. All times include the graph walk and exact FP32 reranking. The latency and QPS columns give medians across passes. Speedup divides median QPS by the corresponding new depth-1 result. Pooled QPS divides all 11,200 queries per configuration and depth by their combined timed duration, including slow passes.

| SQ | Rows | Depth | Mean ms | p50 ms | p95 ms | p99 ms | QPS | Speedup | Pooled QPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SQ4 | 12 | 1 | 1.186 | 1.223 | 1.503 | 1.624 | 844 | 1.00× | 849 |
| SQ4 | 12 | 2 | 0.650 | 0.659 | 0.813 | 0.897 | 1,538 | 1.82× | 1,540 |
| SQ4 | 12 | 4 | 0.452 | 0.445 | 0.592 | 0.670 | 2,213 | 2.62× | 2,217 |
| SQ4 | 12 | 8 | 0.409 | 0.393 | 0.577 | 0.680 | 2,445 | 2.90× | 2,428 |
| SQ8 | 10 | 1 | 1.003 | 1.031 | 1.269 | 1.386 | 997 | 1.00× | 993 |
| SQ8 | 10 | 2 | 0.557 | 0.561 | 0.699 | 0.767 | 1,797 | 1.80× | 1,790 |
| SQ8 | 10 | 4 | 0.411 | 0.407 | 0.540 | 0.624 | 2,432 | 2.44× | 2,427 |
| SQ8 | 10 | 8 | 0.379 | 0.364 | 0.535 | 0.636 | 2,641 | 2.65× | 2,635 |
| SQ8 | 12 | 1 | 1.182 | 1.213 | 1.505 | 1.629 | 846 | 1.00× | 849 |
| SQ8 | 12 | 2 | 0.650 | 0.660 | 0.815 | 0.884 | 1,539 | 1.82× | 1,535 |
| SQ8 | 12 | 4 | 0.453 | 0.449 | 0.594 | 0.686 | 2,207 | 2.61× | 2,204 |
| SQ8 | 12 | 8 | 0.411 | 0.396 | 0.574 | 0.684 | 2,432 | 2.87× | 1,996 |

The original serial run measured 865, 1,030 and 860 QPS respectively for SQ4/12, SQ8/10 and SQ8/12. The fresh serial medians were within 3.3% of those results. Using the original serial numbers as the baseline gives depth-8 speedups of 2.83×, 2.56× and 2.83×.

**Variability.** In the first sweep, SQ8/12 at depth 8 had one pass at 535 QPS with a p99 of 15.525 ms. That lowered its pooled throughput to 1,996 QPS, below depth 4 at 2,204. In the second sweep, SQ4/12 at depth 8 had one pass with a p99 of 3.824 ms. Both slow passes are included. The counters show unchanged byte counts. They do not establish the cause of the stalls. Depth 8 beat depth 4 on throughput in 46 of 48 paired passes, and depth 4 beat serial in all 48.

## What stayed fixed

| Configuration | Recall@10 | FP32 rows | Coalesced reads/query | KiB/query | Reached depth 4 | Reached depth 8 |
|---|---:|---:|---:|---:|---:|---:|
| SQ4 | 95.16% | 12 | 10.36 | 204.09 | 98.9% | 90.8% |
| SQ8 | 95.29% | 10 | 8.69 | 171.02 | 97.9% | 82.4% |
| SQ8 | 96.09% | 12 | 10.33 | 204.16 | 98.9% | 89.7% |

All 134,400 timed disk queries matched their RAM references for ranked candidate IDs, final IDs and exact scores. All 192 disk passes had the same I/O footprint as the corresponding serial configuration. Process disk bytes matched requested bytes exactly. The last two columns show the fraction of queries reaching the specified number of overlapping read calls at least once. At depth 8 some shortlists coalesce to fewer than eight reads. Repeated passes measure timing variation on the same 700 queries.

## Method

The [serial experiment](ooc_rerank.md) describes the CCNews graph, precision settings, ground truth and file layout. This run reuses that fixture without further tuning. SQ4 uses epsilon 0.10 and 12 candidates for FP32 reranking. SQ8 uses epsilon 0.075 and either 10 or 12. Scoring exactly ten candidates preserves the ten returned IDs and updates their distances and order. The twelve-row comparison allows both precisions to change the top ten.

- Each configuration gets a RAM reference for every held-out query. Each timed query reruns the same RINND traversal to capture end-to-end latency. A separate copy of the shortlist is sorted by physical ID for the I/O pass. After timing, the benchmark checks the entire ranked list of 16 IDs, final top ten original IDs and FP32 distances against the reference. Any mismatch aborts the run.
- Depth 1 uses the original serial positioned reads on the calling thread. Depths 2, 4 and 8 use dedicated persistent Rayon pools with that many workers. Each coalesced page range is a task. A worker can start another range as soon as its read finishes. The caller scores the FP32 rows in physical ID order after the reads finish. Dispatch, synchronization and scoring are included. The pools live only in the benchmark process.
- One query is in flight. QPS is the reciprocal of mean per-query time for each pass. It measures how many such queries the caller could complete per second, excluding benchmark checks. Measuring saturated service throughput would require concurrent clients. No kernel queue telemetry was collected. Peak overlap counts the simultaneous positioned read calls observed in each query.
- Each pass uses 64 calibration queries for warm-up, then the same 700 held-out queries. Within each sweep, eight repetitions balance the order of the four depths so that each runs first twice for each configuration. Tables report medians of per-pass measurements. Each percentile is computed within a pass before taking its median. Medians of different columns can come from different passes.
- All runs use the same local file on the Apple Silicon Mac, 16 KiB pages, cache bypass and disabled read-ahead. The graph, trees and codes remain resident. The full vector file would fit on this machine. Linux direct reads were not tested. The benchmark is isolated from production in-memory search.

## Reproduction

Use the [existing graph preparation instructions](ooc_rerank.md#reproduction) if the local fixture is absent. From the repository root run

```sh
cargo build --release --locked -p rinnd-core --example ooc_rerank
RAYON_NUM_THREADS=8 target/release/examples/ooc_rerank .data/ooc-ccnews --ccnews --depths > .data/ooc-ccnews/depths.jsonl
RAYON_NUM_THREADS=8 target/release/examples/ooc_rerank .data/ooc-ccnews --ccnews --depths > .data/ooc-ccnews/depths-repeat.jsonl
python benchmarks/summarize_ooc_depths.py .data/ooc-ccnews/depths.jsonl .data/ooc-ccnews/depths-repeat.jsonl
cargo test --release --locked -p rinnd-core --example ooc_rerank
```

The [first sweep](ooc_depths_results.jsonl) and [second sweep](ooc_depths_repeat.jsonl) each include a fixture record, three RAM reference passes and 96 uncached passes. The index of each `peak_reads_histogram` bin gives the peak number of concurrent calls, and its value gives the number of queries with that peak. The [I/O implementation](../crates/rinnd-core/examples/ooc_rerank/disk.rs) and [runner](../crates/rinnd-core/examples/ooc_rerank/bench.rs) are benchmark examples.
