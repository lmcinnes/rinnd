# CCNews search at 95% recall@10

On the same PyNNDescent graph, **all three implementations returned matching ordered IDs and FP32 score checksums** at each precision. SQ4 recovered 6,661 of 7,000 held-out neighbors (95.16%) and SQ8 recovered 6,670 (95.29%). The new index used substantially less process memory. With FP32 reads forced to disk, its median throughput at depth 4 was 19% below the prototype for SQ4 and 20% below for SQ8.

## One query at a time

Latencies are in **µs per query**. Each statistic is the median of 12 passes of the same 700 queries. Pooled QPS includes the full duration of all passes, including stalls. The two disk implementations ran in alternating order to reduce bias from machine load. RAM ran in isolation. All paths return exact distances for the selected neighbors.

| SQ | Engine and cache state | Mean | p50 | p95 | p99 | QPS | Pooled QPS |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 | RINND in RAM, warm | 51.6 | 43.5 | 105.2 | 151.9 | 19,379 | 19,252 |
| 4 | Prototype, warm mmap | 55.7 | 47.4 | 110.9 | 157.0 | 17,937 | 17,965 |
| 4 | rinnd-ooc, warm, depth 4 | 144.4 | 121.8 | 286.3 | 418.1 | 6,923 | 6,985 |
| 4 | Prototype, cold rows, depth 4 | 460.3 | 456.9 | 599.1 | 676.8 | 2,172 | 2,173 |
| 4 | rinnd-ooc, cold rows, depth 4 | 569.9 | 559.9 | 770.6 | 926.1 | 1,754 | 1,634 |
| 8 | RINND in RAM, warm | 56.4 | 48.3 | 108.0 | 151.6 | 17,702 | 17,698 |
| 8 | Prototype, warm mmap | 55.7 | 48.6 | 104.2 | 144.1 | 17,948 | 17,939 |
| 8 | rinnd-ooc, warm, depth 4 | 130.3 | 113.2 | 250.0 | 350.5 | 7,670 | 7,663 |
| 8 | Prototype, cold rows, depth 4 | 413.4 | 410.4 | 544.9 | 623.5 | 2,419 | 2,418 |
| 8 | rinnd-ooc, cold rows, depth 4 | 519.2 | 513.9 | 714.0 | 798.2 | 1,926 | 1,640 |

**Warm** means zero observed OS disk reads. The prototype directly accesses a pre-touched FP32 mapping. The new crate still schedules positioned reads and copies cached data. It achieved 39% and 43% of the prototype's warm QPS. At depth 1, warm throughput rose to **8,455 QPS** for SQ4 (118.2 µs mean, 261.0 µs p95) and **8,813 QPS** for SQ8 (113.4 µs mean, 233.4 µs p95), gains of 22% and 15%.

**Cold rows** keeps the search graph and codes resident and bypasses the OS cache for every FP32 read. Both engines read 204.1 KiB/query for SQ4 and 171.0 KiB/query for SQ8. The prototype was faster in all 24 depth-4 cold pairs and all 24 warm comparisons. In one interleaved cold pass per precision, `rinnd-ooc` p99 reached 21.8 ms and 22.1 ms respectively. The cause of these stalls is unknown.

**Recommendation.** Keep depth 4 for disk misses. It more than doubled median throughput over serial reads in the isolated tests. For warm workloads, try a mapped FP32 option within `rinnd-ooc` and time traversal and reranking separately. The warm gap persists at depth 1, so worker dispatch alone cannot explain it. The benchmark leaves production code and defaults unchanged.

## Serving memory

Values are median MiB measured at the end of a pass with one index per process. RSS includes resident mappings and memory retained after preparation. Live heap is the allocator's in-use count. These measures overlap. Neither is a limit on OS file cache growth.

| Engine and cache state | SQ4 RSS | SQ8 RSS | SQ4 live heap | SQ8 live heap |
|---|---:|---:|---:|---:|
| RINND in RAM, shared graph | 2,259.7 | 2,324.1 | 2,027.7 | 2,172.4 |
| Prototype, warm mmap | 2,261.2 | 2,335.6 | 441.0 | 599.1 |
| rinnd-ooc, warm, depth 4 | 247.0 | 427.1 | 5.5 | 5.5 |
| Prototype, cold rows, depth 4 | 810.3 | 884.7 | 453.3 | 603.8 |
| rinnd-ooc, cold rows, depth 4 | 247.2 | 427.1 | 3.6 | 7.4 |

Warm `rinnd-ooc` RSS was 89% lower for SQ4 and 82% lower for SQ8 than in-memory RINND on the same graph. With cold FP32 reads it used 69% and 52% less RSS than the prototype. The prototype's warm benchmark deliberately touches the full 1,451.2 MiB row file.

The new index maps 300.2 MiB for SQ4 or 481.6 MiB for SQ8 and reads FP32 rows separately. After warm repeats, `mincore` found 255.7 and 436.7 MiB of resident search files, plus **143.1 and 120.7 MiB of FP32 cache outside process RSS**. Total resident file data was 398.8 and 557.4 MiB. The mapped portion overlaps RSS. With forced cold reads the FP32 cache stayed empty. A wider query distribution may keep many more pages resident.

## Starting with empty file caches

Only `rinnd-ooc` opens a persistent graph and codes lazily. These are the first 700 queries on a fresh copy of the default buffered index at depth 4, averaged across two isolated starts. **All timings here are in ms**. Open includes creating the searcher and is excluded from QPS. Cache residency starts at zero and increases during the pass.

| SQ | Open | First query | Mean | p50 | p95 | p99 | Median QPS | Pooled QPS | OS read MiB | End RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2.79 | 37.69 | 2.041 | 0.806 | 6.038 | 34.977 | 490 | 490 | 384.6 | 244.7 |
| 8 | 1.80 | 33.22 | 3.481 | 1.361 | 12.994 | 38.438 | 296 | 287 | 544.9 | 424.4 |

Mean latency fell from 16.34 to 0.68 ms for SQ4 and from 24.12 to 1.07 ms for SQ8 between the first and last 50 queries. SQ4's smaller mapping helped during startup. SQ8 led once the search files were warm and it read two fewer FP32 rows per query.

The prototype prepares its search structure in RAM. In-memory RINND also holds the FP32 rows there, so a disk-cold query has no equivalent. As a separate diagnostic, touching a 128 MiB buffer between requests raised shared-graph RAM means to 69.4 µs for SQ4 and 69.7 µs for SQ8 (14,428 and 14,366 effective QPS over two passes). The sweep encourages CPU cache eviction without guaranteeing it. Its time and memory are excluded.

## Independent checks

A separately built RINND graph with 4,550,121 edges measures the normal build-and-search workflow. This control had its own calibration because the graph changes which neighbors are reachable. Its RSS includes allocator retention from construction.

| Native RINND, warm | Epsilon | Recall@10 | Mean µs | p95 µs | QPS | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
| SQ4 | 0.125 | 95.56% | 63.0 | 145.8 | 15,857 | 3,128.0 |
| SQ8 | 0.0875 | 95.81% | 59.2 | 121.5 | 16,895 | 3,086.6 |

The isolated disk runs below also measured the original serial prototype and a serial `rinnd-ooc` reader. Timings varied more across these processes. Five SQ4 cold depth-4 passes of the new crate in the second sweep ran at only 485–623 QPS. All passes are included. The interleaved runs above compare engines closer together in time.

| Isolated run | SQ4 mean µs | SQ4 QPS | SQ4 pooled | SQ8 mean µs | SQ8 QPS | SQ8 pooled |
|---|---:|---:|---:|---:|---:|---:|
| Prototype, warm mmap | 57.5 | 17,386 | 17,529 | 59.2 | 16,885 | 17,001 |
| rinnd-ooc, warm, depth 4 | 153.2 | 6,585 | 6,297 | 163.0 | 6,227 | 3,706 |
| rinnd-ooc, warm, depth 1 | 119.8 | 8,345 | 8,319 | 120.1 | 8,321 | 8,200 |
| Prototype, cold rows, depth 1 | 1,161.9 | 861 | 855 | 960.1 | 1,041 | 1,041 |
| Prototype, cold rows, depth 4 | 518.8 | 1,943 | 1,671 | 473.6 | 2,111 | 1,624 |
| rinnd-ooc, cold rows, depth 1 | 1,286.4 | 780 | 774 | 1,090.6 | 918 | 910 |
| rinnd-ooc, cold rows, depth 4 | 601.4 | 1,663 | 926 | 541.5 | 1,847 | 1,812 |

## Matched recall and timing

- The [fixture](ooc_rerank.md) has 495,328 normalized CCNews Nomic vectors with 768 features. It has 1,000 shuffled, exhaustively checked top-ten ID sets. We reserve 300 for calibration and time the same remaining 700 queries. Repetitions measure timing variability. They do not add new recall samples.
- The shared graph is the local PyNNDescent spill build at revision `e8db8ee`. All three engines use a 30-neighbor graph, one angular hub tree with leaves of up to 48, 4,717,930 diversified directed edges in tree order, cosine on unit inputs, 16 traversal candidates and FP32 reranking. SQ4 uses 12 rows and epsilon 0.10. SQ8 uses 10 rows and epsilon 0.075. These were the [previously calibrated settings](ooc_depths.md). Rescoring ten rows can change the order and distances within the top ten.
- The [Rust driver](../crates/rinnd-ooc/examples/ccnews/bench.rs) calls the original prototype's preparation, candidate generation, disk reader and reranker directly. For the production RAM control it loads the frozen graph into the public arrays of an unprepared `NNDescentIndex`, validates the index, calls `prepare()` and uses the unmodified `query_one_affine_with_workspace` method. The standalone native control builds its own index on the same rows with 11 trees, 30 neighbors, seed 42 and eight preparation threads. It selects the first epsilon in 0.0125 steps meeting 95.5% on the calibration set. Both RAM controls retain FP32 rows and the original k-NN arrays.
- Each timed query includes query preparation, traversal, exact scoring, original IDs and distances. The driver checks recall and output checksums after timing. The serial client submits one query at a time, with concurrency inside the reranker only. QPS divides 700 by the timed wall duration of the pass, excluding setup, validation and cache measurements. Pooled QPS divides all queries by total timed duration. The CPU cache diagnostic excludes its buffer sweep.
- This run used a 64 GiB Apple Silicon Mac, macOS, 16 KiB pages, Rust 1.100.1, a locked release build and no CPU pinning. The base repository is `15d43b7` with the local Milestone A crate and prototype. One process ran at a time. Two sweeps reversed the order of ten isolated processes, with six steady passes per configuration per sweep. A timing control then alternated cold depth-4 implementations and rotated all six orders of the three warm implementations twice per precision. It kept multiple indexes open, so its memory samples are excluded.
- Before each mapped run, the driver streams fresh private copies of the index files with `F_NOCACHE` and read-ahead disabled, checks the data CRCs and syncs the files. `mincore` showed zero resident pages before opening. There was no global cache flush. The default buffered reader and a separate `direct_io=True` reader each ran an unprimed first pass, then warmed up on 64 calibration queries. All cached repeats reported zero disk bytes. All forced cold-row repeats reported exactly 146,292,736 bytes for SQ4 or 122,585,088 bytes for SQ8 via `proc_pid_rusage`. The prototype uses a newly written, uncached scratch file and then touches its full mapping before warm trials. Counters measure OS reads. Device-level caching was outside this test.
- Results target a local, single-client search workload. The corpus fits on this host. They do not measure saturated multi-client service, build performance, or steady traversal when the working set exceeds physical RAM.

## Reproduction

Use macOS with 16 KiB pages for the saved I/O checks. From the repository root, create the [benchmark fixture](ooc_rerank.md#reproduction) and install [rinnd-ooc](../crates/rinnd-ooc/README.md). To create the two search indexes if missing, run

```python
from pathlib import Path
import rinnd_ooc

root = Path(".data/ooc-ccnews")
for quantization in ("sq4", "sq8"):
    output = root / f"mapped-{quantization}"
    if not output.exists():
        rinnd_ooc.import_pynndescent(
            root / "pynn", output, quantization=quantization,
            unit_cosine=True, threads=8,
        )
```

Use a new output filename for each run. The Python driver sets `RAYON_NUM_THREADS=8` for each child. The extra scratch files are temporary.

```sh
cargo build --release --locked -p rinnd-ooc --example ccnews
python benchmarks/ooc_ccnews.py --collect .data/ooc-ccnews .data/ooc-ccnews/new-run.jsonl
python benchmarks/ooc_ccnews.py benchmarks/ooc_ccnews_results.jsonl
```

The last command validates the [saved measurements](ooc_ccnews_results.jsonl) and prints all tables without running searches. In the raw records, `ram` uses the shared graph, `native` builds its own, `ooc` uses the buffered reader, and `direct` bypasses the FP32 cache. Depth 0 means the caller directly accesses resident or mapped memory. Sweeps 1 and 2 are isolated, and sweep 3 is the interleaved control.
