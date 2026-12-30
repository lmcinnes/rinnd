# Cold graph and code reads in routed CCNews search

For the public API and v4 measurements, see the
[production routed storage benchmark](ooc_routed_storage.md).
The experiments below used the earlier v3 fixtures.

**Scalar codes dominate cold I/O.** In the current layout, starting
with only the codes cold caused 4.6× as much read traffic as starting
with only the graph cold for SQ4, and 9.2× for SQ8. Storing one set
of codes across the overlapping shards produced the largest saving.
Narrowing local neighbor IDs saved another 52 MiB at either precision.

For a long-lived process with spare cache, try reading the existing
graphs and codes sequentially before accepting requests. This alone
brought p95 below 3.1 ms for both precisions. For a smaller cache or
a workload that cannot pay that startup cost, the compact graph plus
shared codes is the strongest cold layout tested. It does have a
first-query penalty. The results below separate these effects.

## Fully cold, lazy opening

All files start cold. The table reports query-time I/O for 700 requests,
newly resident pages in the two main file groups and peak worker RSS.
All timed cases reached at least 95% recall@10.

| SQ | Layout | Mean µs | p95 µs | QPS | Read MiB | Graph pages | Code pages | RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SQ4 | Baseline | 5,045 | 22,217 | 198 | 879.4 | 7,464 | 34,637 | 763 |
| SQ4 | Compact | 4,731 | 20,254 | 211 | 827.3 | 4,132 | 34,636 | 716 |
| SQ4 | Control | 5,056 | 22,569 | 198 | 876.9 | 7,486 | 34,655 | 767 |
| SQ4 | Shared | 2,896 | 9,701 | 345 | 522.6 | 7,487 | 11,978 | 424 |
| SQ4 | Both | 2,558 | 7,191 | 391 | 470.1 | 4,130 | 11,978 | 374 |
| SQ8 | Baseline | 8,224 | 37,323 | 122 | 1,383.8 | 7,453 | 68,178 | 1,231 |
| SQ8 | Compact | 7,944 | 37,007 | 126 | 1,331.9 | 4,129 | 68,178 | 1,185 |
| SQ8 | Control | 8,234 | 37,275 | 121 | 1,384.5 | 7,464 | 68,236 | 1,236 |
| SQ8 | Shared | 4,002 | 16,035 | 250 | 686.6 | 7,465 | 23,566 | 600 |
| SQ8 | Both | 3,705 | 14,933 | 270 | 634.5 | 4,129 | 23,566 | 552 |

Compact IDs alone reduced mean latency by 6.2% for SQ4 and 3.4% for
SQ8. Sharing codes alone reduced it by 42.6% and 51.3%. Together they
cut mean latency by **49.3% and 54.9%**, p95 by **67.6% and 60.0%**,
and read traffic by 46.5% and 54.1%. The first query went the other
way, from 54.0 to 61.5 ms and from 56.4 to 66.0 ms. A workload that
only runs a few queries may see less benefit.

## Isolating cold reads

Only the indicated files start cold. Graph includes CSR offsets and
neighbor IDs. Codes include the scalar table, affine parameters and
any slot maps. Tree includes the shard trees, seed lists and B1 router.
All other files, including FP32 rows, start resident. Latency covers
the entire request in each condition. The times cannot be added to
predict fully cold latency.

| SQ | Cold files | Layout | Mean µs | p95 µs | Read MiB | New pages |
|---|---|---|---:|---:|---:|---:|
| SQ4 | Graph | Baseline | 963 | 4,079 | 116.5 | 7,464 |
| SQ4 | Graph | Compact | 600 | 2,696 | 64.4 | 4,132 |
| SQ4 | Graph | Shared | 914 | 4,053 | 116.8 | 7,487 |
| SQ4 | Graph | Both | 576 | 2,270 | 64.3 | 4,130 |
| SQ4 | Codes | Baseline | 3,386 | 16,637 | 541.1 | 34,636 |
| SQ4 | Codes | Compact | 3,388 | 16,708 | 541.1 | 34,636 |
| SQ4 | Codes | Control | 3,460 | 16,214 | 541.4 | 34,655 |
| SQ4 | Codes | Shared | 1,264 | 3,636 | 187.1 | 11,978 |
| SQ4 | Codes | Both | 1,261 | 3,649 | 187.1 | 11,978 |
| SQ4 | Tree | Baseline | 655 | 1,452 | 84.1 | 5,405 |
| SQ4 | Tree | Both | 624 | 1,240 | 84.1 | 5,405 |
| SQ8 | Graph | Baseline | 996 | 4,081 | 116.3 | 7,454 |
| SQ8 | Graph | Compact | 681 | 2,757 | 64.3 | 4,129 |
| SQ8 | Graph | Shared | 939 | 3,914 | 116.5 | 7,466 |
| SQ8 | Graph | Both | 599 | 2,461 | 64.3 | 4,129 |
| SQ8 | Codes | Baseline | 6,567 | 32,030 | 1,065.1 | 68,174 |
| SQ8 | Codes | Compact | 6,546 | 31,679 | 1,065.1 | 68,176 |
| SQ8 | Codes | Control | 6,602 | 31,512 | 1,066.1 | 68,237 |
| SQ8 | Codes | Shared | 2,377 | 10,541 | 368.1 | 23,566 |
| SQ8 | Codes | Both | 2,376 | 10,552 | 368.1 | 23,566 |
| SQ8 | Tree | Baseline | 718 | 1,547 | 84.1 | 5,404 |
| SQ8 | Tree | Both | 646 | 1,357 | 84.1 | 5,405 |

The replicated control and shared variant score the same codes. With
only codes cold, sharing reduced reads from 541.4 to 187.1 MiB for
SQ4 and from 1,066.1 to 368.1 MiB for SQ8. That isolates the gain
from removing repeated storage. With only graph files cold, compact
IDs reduced reads by about 45% at each precision with identical search
results. Router and tree reads remained about 84 MiB.

## Preloading from a cold start

The harness sequentially reads the selected files for all 16 shards
using a 1 MiB buffer before opening the index. Shards still open
lazily. The table separates preload cost and first call latency.
Total time includes preload, open and all 700 calls. Total MiB
includes all three phases. Each column is a separate median. The
baseline preload cases ran in a follow-up series on the same machine.

| SQ | Layout | Preloaded | Preload ms | First ms | Mean µs | p95 µs | Total ms | Total MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| SQ4 | Baseline | None | 0.0 | 54.0 | 5,045 | 22,217 | 3,532 | 879.5 |
| SQ4 | Both | None | 0.0 | 61.5 | 2,558 | 7,191 | 1,792 | 470.2 |
| SQ4 | Baseline | Graph | 36.5 | 45.7 | 4,317 | 19,446 | 3,059 | 880.5 |
| SQ4 | Both | Graph | 24.3 | 53.3 | 2,174 | 5,576 | 1,547 | 470.3 |
| SQ4 | Baseline | Codes | 107.1 | 18.4 | 1,856 | 6,325 | 1,406 | 882.8 |
| SQ4 | Both | Codes | 34.9 | 18.9 | 1,503 | 4,694 | 1,088 | 470.2 |
| SQ4 | Baseline | Both | 142.2 | 11.3 | 1,135 | 2,754 | 937 | 883.9 |
| SQ4 | Both | Both | 58.9 | 10.3 | 1,130 | 2,786 | 851 | 470.3 |
| SQ8 | Baseline | None | 0.0 | 56.4 | 8,224 | 37,323 | 5,758 | 1,383.8 |
| SQ8 | Both | None | 0.0 | 66.0 | 3,705 | 14,933 | 2,595 | 634.6 |
| SQ8 | Baseline | Graph | 36.6 | 50.0 | 7,378 | 33,200 | 5,203 | 1,385.1 |
| SQ8 | Both | Graph | 24.9 | 54.8 | 3,266 | 12,773 | 2,312 | 634.7 |
| SQ8 | Baseline | Codes | 195.3 | 19.0 | 1,864 | 6,115 | 1,501 | 1,407.3 |
| SQ8 | Both | Codes | 64.7 | 20.2 | 1,500 | 5,117 | 1,116 | 634.9 |
| SQ8 | Baseline | Both | 231.4 | 11.8 | 1,173 | 3,024 | 1,054 | 1,408.6 |
| SQ8 | Both | Both | 87.4 | 10.4 | 1,121 | 2,868 | 873 | 635.0 |

Preloading both file groups left similar query times on the two
layouts. The difference is how much each process has to load and
retain. The graph and code files together occupy about 662 MiB
versus 251 MiB for SQ4 and 1,206 MiB versus 433 MiB for SQ8.
Preloading does little to reduce total read volume. It shifts many
scattered reads to sequential startup I/O. Including preload and open,
the median time to the first result on the combined layout was 70.2 ms
for SQ4 and 98.7 ms for SQ8, up from 63.3 and 67.7 ms with lazy opening.
On the existing layout, preloading both took time to first result from
54.7 to 154.4 ms and from 57.1 to 243.8 ms.

This is a harness experiment.
The routed API still opens lazily and has no service prewarming flag.

## Warm caches

All query loops below recorded zero disk reads. Both variants of the
FP32 reader use the same routed graph traversal.

| SQ | Layout | Depth 4 mean µs | p95 µs | QPS | mmap mean µs | p95 µs | QPS |
|---|---|---:|---:|---:|---:|---:|---:|
| SQ4 | Baseline | 154.7 | 241 | 6,464 | 103.2 | 176 | 9,694 |
| SQ4 | Compact | 155.1 | 233 | 6,447 | 100.3 | 168 | 9,967 |
| SQ4 | Control | 163.3 | 263 | 6,124 | 111.8 | 200 | 8,944 |
| SQ4 | Shared | 166.4 | 275 | 6,008 | 107.7 | 192 | 9,283 |
| SQ4 | Both | 162.4 | 270 | 6,158 | 107.6 | 193 | 9,291 |
| SQ8 | Baseline | 191.1 | 316 | 5,233 | 135.9 | 245 | 7,358 |
| SQ8 | Compact | 185.4 | 300 | 5,393 | 133.4 | 236 | 7,495 |
| SQ8 | Control | 193.3 | 325 | 5,174 | 138.1 | 251 | 7,243 |
| SQ8 | Shared | 175.9 | 291 | 5,686 | 119.5 | 218 | 8,365 |
| SQ8 | Both | 171.7 | 287 | 5,824 | 116.2 | 215 | 8,605 |

With depth-four reads, the combined layout was 5.0% slower for SQ4
and 10.2% faster for SQ8 by median mean latency. Across nine sweeps
SQ4 was slower in all nine. The replicated control had a similar
slowdown, so the extra slot lookup alone does not explain it. SQ8 was
faster in eight of nine. Its combined run means ranged from 163.6
to 220.4 µs versus 186.0 to 200.9 µs for the baseline. With warm
FP32 mmap, the combined layout was 4.3% slower for SQ4 and 14.5%
faster for SQ8.

For latency-sensitive warm SQ4, keep locally fitted codes. Compact
neighbors remain worth testing for either precision because they
preserve scores and reduce the graph footprint. Shared SQ8 is a
candidate for a future opt-in serving format. Verify recall on the
intended workload before selecting a common quantizer.

## What changed

CCNews has 495,328 unit-normalized 768-dimensional FP32 vectors. Each
appears in three of 16 B1 shards. All layouts use the same router,
B2 edges and local neighbor-chain order. All share one 1,451.19 MiB
neighbor-chain FP32 file. The search trees and router occupy 138.65 MiB
and the ID maps occupy 26.45 MiB.

- **Baseline** uses 64-bit neighbor IDs and locally fitted scalar codes.
- **Compact** narrows local neighbor IDs to 32 bits after checking the
  range and every round trip. CSR offsets stay 64-bit. The graphs shrink
  from 117.45 to 64.39 MiB without changing their traversal order.
- **Shared** uses one code per global row, stored in shared FP32 order.
  A 32-bit slot per membership translates the local ID for scoring and
  prefetching. The search heaps still use local IDs. Including the slots
  and affine parameters, codes shrink from 544.32 to 187.07 MiB for SQ4
  and from 1,088.51 to 368.47 MiB for SQ8.
- **Both** combines 32-bit neighbors with shared codes.
- **Control** keeps the wide graph and replicates the common quantizer's
  codes in each shard's local order. This isolates the storage effect
  of sharing from the effect of changing the quantizer.

The common quantizer comes from the B4 index. Preparation checks the
permutation and every FP32 row bit-for-bit before reusing its codes.
The global graph plays no role in routed search. These private layouts
use the `bench-cold` feature of `rinnd-ooc`, with a single reader build
for all variants. The temporary clones use the source manifests with
alternate payloads. They are suitable only for the experiment. The
serving format, default settings and in-memory RINND are unchanged.

## Recall and comparability

One client probes two shards with candidate width 16, reranking up to
12 candidates per shard for SQ4 or 10 for SQ8. The shared FP32 reader
deduplicates candidates and uses depth-four positioned reads unless
marked mmap. The 16-slot cache holds all opened shards.

| Precision | Quantizer | Epsilon | Calibration hits / 3,000 | Test hits / 7,000 | Recall@10 | Exact scores |
|---|---|---:|---:|---:|---:|---:|
| SQ4 | Local | 0.065 | 2,881 | 6,678 | 95.40% | 10,646 |
| SQ4 | Common | 0.080 | 2,884 | 6,656 | 95.09% | 10,136 |
| SQ8 | Local | 0.060 | 2,881 | 6,695 | 95.64% | 8,492 |
| SQ8 | Common | 0.065 | 2,890 | 6,691 | 95.59% | 8,427 |

Following the [two-probe operating point](ooc_shared_order.md), the
first 300 queries select the smallest epsilon in steps of 0.005
reaching 96% calibration recall. The 700 remaining queries provide
the timed test. Shared SQ4 cleared 95% by only six hits. The separate
three-probe grid used the earlier 95% calibration threshold. Common
SQ8 reached 6,643/7,000 (94.90%) at epsilon 0.030. All timing therefore
uses two probes. The archive includes both grids.

Compact and baseline reproduce the previous run's result IDs and
distance checksums. Sharing changes the fitted quantizer, search paths
and candidate sets. The control, shared and combined layouts agree on
result checksums, shortlist size and exact score count at each precision.
Every timed worker checks hits and both output checksums.

## Measurement and reproduction

Apple M2 Max, 64 GiB RAM, local APFS, release Python extension.
Tables give medians of three cold or nine warm runs per condition.
We extended the warm series after seeing variation in the first three
sweeps. Each run uses a new process and fresh APFS clones. The harness
checks each group's initial residency with `mincore` before starting the worker. Warm runs
start fully resident and issue 300 untimed queries. Cold runs start
with zero resident pages in the selected groups and no warm-up.
Files can warm across the 700 calls. The device cache is uncontrolled.

Query timing covers the Python call, routing, lazy shard opens, workspace
setup, traversal, candidate merging and exact reranking. QPS is 700
divided by summed call time. Open and preload time are separate.
Read MiB come from macOS process I/O counters. A second measurement
counts 16 KiB file pages resident after the run for each initially cold
group. These counts include read-ahead and can miss evictions. They
measure the resulting cache footprint.
The CSV also includes p50, p99, first query, open time, peak process
RSS, total reads and page counts for the ID maps, FP32 and metadata.
The `open_to_first_ms` column includes any synchronous preload,
index open and the first measured request. Warm runs omit the untimed
warm-up from this sum.

Start with the [shared neighbor-chain indexes](ooc_shared_order.md)
and [B4 neighbor-chain indexes](ooc_chain.md) under `.data/ooc-ccnews`.
Run the following from the repository root in an activated environment
on macOS with APFS. Preparation creates `cold-search` and `cold-control`
alongside the source indexes. Current source indexes use compact v4
graphs, so preparation also writes an equivalent v3 index with 64-bit
neighbors to `cold-baseline`. Retained v3 sources serve as the baseline
directly. Reuse the preparation records when repeating a run on those
same files.

```sh
maturin develop --release --manifest-path crates/rinnd-ooc/Cargo.toml --features python,bench-cold
python benchmarks/ooc_cold_search.py --prepare > /tmp/cold-build.jsonl
python benchmarks/ooc_cold_search.py --calibrate > /tmp/cold-cal.jsonl
cat /tmp/cold-build.jsonl /tmp/cold-cal.jsonl > /tmp/cold-refs.jsonl
python benchmarks/ooc_cold_search.py --run /tmp/cold-refs.jsonl > /tmp/cold-passes.jsonl
cat /tmp/cold-refs.jsonl /tmp/cold-passes.jsonl > /tmp/cold-all.jsonl
python benchmarks/ooc_cold_search.py --summarize /tmp/cold-all.jsonl
```

Run [the driver](ooc_cold_search.py) with no arguments to check the
[archived runs](ooc_cold_search_results.jsonl) and reproduce the
[summary CSV](ooc_cold_search_summary.csv) without loading CCNews.
