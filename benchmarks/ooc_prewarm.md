# Prewarming chain-ordered CCNews indexes

For a service starting with cold files, **prewarm both graph and codes
before accepting traffic** if the search files fit in cache. With the
default depth-4 FP32 reader, p95 fell from 4.75 to 0.655 ms for SQ4 and
from 12.38 to 0.643 ms for SQ8. This includes all 700 requests after open,
with zero warm-up queries. The improvement held in all four paired sweeps.
The tradeoff is time spent in open, especially for a client issuing one query.

For an already cached index, keep lazy opening. The combined scan added
about 15 ms for SQ4 and 25 ms for SQ8 on this machine with little benefit
to p95. Prewarming is opt-in via [the Python and Rust APIs](../crates/rinnd-ooc/README.md#prewarm-search-files).

## Service startup policy

Use `GlobalIndex.open(path, service_cache_bytes=512 << 20)` for a service
that can devote 512 MiB to search files. The reader checks the full
page-rounded footprint and skips resident windows. Leave the argument out
for short-lived clients. The timings below compare forced scans and lazy
opening. The following separate check tests the service policy.

| Chain index | Cache required on 16 KiB pages | Cold open | Warm reopen reads | Held-out recall@10 |
|---|---:|---|---:|---:|
| SQ4 | 234.9 MiB | All search pages resident | 0 bytes | 6,699 / 7,000 |
| SQ8 | 416.3 MiB | All search pages resident | 0 bytes | 6,681 / 7,000 |

With exactly the required budget, the new service mode warmed the graph,
codes and supporting files. Zero FP32 pages were resident at readiness.
With one byte less than required, both indexes skipped the scan. Exact
distances and ordered IDs were identical across service, warm reopen
and lazy queries. The service report counts explicit reads, which can be
lower than cache growth when the OS reads ahead.

## Cold startup and latency

All numbers below are medians of four fresh processes per condition on
an Apple M2 Max with 64 GiB of RAM and 16 KiB pages, using local APFS.
Both precisions used the [native neighbor-chain layout](ooc_chain.md),
banded routing with 49,635 seeds, 4,718,469 directed edges and 495,328
normalized 768-dimensional FP32 rows.

Ready includes opening and creating the search workspace. First answer
adds the first query to startup. The last column includes startup and
all 700 queries. p95 and QPS measure querying alone. Each aggregate time
is computed per run before taking its median.

| SQ | Prewarm | Ready ms | First answer ms | p95 ms | QPS | Ready + 700 ms |
|---|---|---:|---:|---:|---:|---:|
| 4 | None | 2.57 | 42.85 | 4.753 | 549 | 1,278 |
| 4 | Graph | 14.14 | 47.30 | 3.533 | 670 | 1,059 |
| 4 | Codes | 36.36 | 41.70 | 1.550 | 1,560 | 485 |
| 4 | Both | 44.11 | 44.79 | 0.655 | 2,515 | 322 |
| 8 | None | 2.79 | 37.61 | 12.377 | 351 | 1,996 |
| 8 | Graph | 15.40 | 46.02 | 10.122 | 395 | 1,786 |
| 8 | Codes | 65.59 | 69.85 | 1.753 | 1,635 | 494 |
| 8 | Both | 74.18 | 74.89 | 0.643 | 2,649 | 339 |

The first SQ4 answer was similar with lazy and full prewarming, with
overlapping ranges of 40.0–51.5 ms and 44.4–47.0 ms. For SQ8 it took
about twice as long with both groups prewarmed. Once ready, median time
for the first query fell from 39.63 to 0.68 ms for SQ4 and 34.77 to 0.70 ms
for SQ8. For the entire workload, including startup, full prewarming
reduced elapsed time by 75% and 83%, respectively.

Codes account for most of the initial traversal cost. Warming them first
brought mean traversal down from 1,487 to 325 µs for SQ4 and 2,540 to
334 µs for SQ8. Adding the graph reduced that further to 83 and 97 µs.
The remaining cold delay is mostly reranking. No mode requests FP32 data
during open. All enabled modes include the routing tree and original-ID map.

## Memory and read traffic

File cache and RSS answer different questions. The prewarmer streams each
selected file through a shared buffer of at most 1 MiB and releases it at
open. File pages stay in the reclaimable OS cache. Mapped pages enter the
process's resident set as search accesses them. **Do not add RSS and
cached bytes** because they can refer to the same pages. Cold start,
depth-4 reader, all sizes in MiB.

| SQ | Prewarm | Search pages cached at ready | RSS at ready | Peak RSS through query pass | Read at open | Read during queries |
|---|---|---:|---:|---:|---:|---:|
| 4 | None | 0.5 | 6.3 | 240.1 | 0.5 | 318.0 |
| 4 | Graph | 53.5 | 6.8 | 241.2 | 53.5 | 265.2 |
| 4 | Codes | 195.2 | 7.3 | 241.2 | 195.1 | 123.6 |
| 4 | Both | 234.9 | 6.9 | 241.2 | 234.9 | 83.8 |
| 8 | None | 0.5 | 5.7 | 416.3 | 0.5 | 485.5 |
| 8 | Graph | 53.5 | 7.8 | 417.4 | 53.5 | 432.7 |
| 8 | Codes | 376.6 | 7.7 | 417.3 | 376.5 | 110.6 |
| 8 | Both | 416.3 | 7.3 | 417.3 | 416.3 | 70.9 |

The scan moves almost all search I/O to startup. Total read volume for
the pass changed little. The independent residency checks found all
requested pages cached and zero of 92,876 FP32 pages resident after open,
including when the FP32 file was mapped. On a machine under cache pressure,
the OS may evict pages even before the scan finishes.

## Reader and cache controls

The following pairs show lazy → both. Cold FP32 means the search files
were already resident. Warm means every file was resident before opening.
In every case the worker and its mappings are new. These measurements
include first accesses, unlike repeated steady-state query passes.

| Initial cache | SQ | FP32 reader | Ready ms | p95 ms | Peak RSS MiB |
|---|---|---|---:|---:|---:|
| Cold | 4 | mmap | 1.89 → 44.31 | 5.760 → 2.027 | 323.4 → 324.4 |
| Cold | 8 | mmap | 2.94 → 73.94 | 12.897 → 1.748 | 486.7 → 487.6 |
| Cold FP32 | 4 | Depth 4 | 0.41 → 14.13 | 0.651 → 0.636 | 240.1 → 241.2 |
| Cold FP32 | 8 | Depth 4 | 0.42 → 24.80 | 0.649 → 0.649 | 416.3 → 417.4 |
| Cold FP32 | 4 | mmap | 0.36 → 14.55 | 2.152 → 2.073 | 323.4 → 324.4 |
| Cold FP32 | 8 | mmap | 0.36 → 24.91 | 1.744 → 1.751 | 486.6 → 487.6 |
| Warm | 4 | Depth 4 | 0.42 → 14.96 | 0.257 → 0.255 | 240.2 → 241.2 |
| Warm | 8 | Depth 4 | 0.44 → 25.74 | 0.333 → 0.321 | 416.3 → 417.3 |
| Warm | 4 | mmap | 0.36 → 14.12 | 0.203 → 0.210 | 323.3 → 324.3 |
| Warm | 8 | mmap | 0.35 → 24.99 | 0.249 → 0.232 | 486.5 → 487.5 |

## Recall and method

The first 300 queries selected the first epsilon recovering at least
2,850 of 3,000 neighbors on a grid with step 0.005. All searches used
16 candidates and direct cosine. Only the next 700 queries were timed.
Ordered IDs, ID sets and exact score checksums were identical within
each precision across all 160 timed passes.

| SQ | Grid start | Selected ε | Rerank width | Calibration hits | Held-out hits | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 0.100 | 0.115 | 12 | 2,852 | 6,699 / 7,000 | 95.70% |
| 8 | 0.075 | 0.080 | 10 | 2,861 | 6,681 / 7,000 | 95.44% |

Each sweep rotated prewarm modes through the run order and alternated
precisions and readers. The driver used fresh APFS clones and checked
initial page residency with `mincore`. Separate clones measured post-open
residency without inserting a probe before the first timed request. The
device cache was uncontrolled. A single client timed Rust open and workspace
creation, then one pass of profiled queries. Process launch, loading the
query and truth arrays, staging, result checks and printing are excluded.
Reads use OS process counters. Variation across four runs on one host
limits conclusions about small differences.

## Reproduction

The [summary CSV](ooc_prewarm_summary.csv) includes all 40 conditions.
Depth 0 means mmap. The [raw data](ooc_prewarm_results.jsonl) includes
per-pass times, RSS, file-cache probes, calibration and checksums. Run the
[driver](ooc_prewarm.py) from the repository root to check the archive
and regenerate the summary.

```sh
python benchmarks/ooc_prewarm.py > /tmp/prewarm.csv
```

To collect fresh runs on macOS/APFS use the [chain benchmark's indexes](ooc_chain.md#method-and-reproduction)
in a root containing `neighbor_chain-sq4/index` and `neighbor_chain-sq8/index`.
Use a fresh output path.

```sh
python -m pip install ./crates/rinnd-ooc
cargo build --release --locked -p rinnd-ooc --example ccnews
python benchmarks/ooc_prewarm.py --collect .data/ooc-ccnews \
    --root .data/ooc-ccnews/order-b4 --results /tmp/prewarm.jsonl > /tmp/prewarm-new.csv
```

To check the service policy against those same indexes without a timing sweep, run

```sh
python benchmarks/ooc_prewarm.py --check-service .data/ooc-ccnews
```
