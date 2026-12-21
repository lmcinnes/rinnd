# Partition-routed search and the global graph on CCNews

This report describes C1 with `row_store="per_shard"`. New routed indexes
default to a [shared FP32 store with deduplication](ooc_shared.md).

**Use the global graph for interactive search on this dataset.** At
95% recall@10, two local searches cost more than one global walk. They
also issue up to twice as many FP32 rerank requests. Partition search
lets a batch client limit how many shards it keeps open and avoid the
global merge. With a one-shard cache, grouping queries by shard makes
a substantial difference.

Both paths use the same 495,328 normalized 768-dimensional CCNews
rows, B1 assignments and B2 graphs. Both use neighbor-chain ordering,
banded hub-tree samples, direct cosine scoring, 16 traversal candidates
and FP32 reranking. SQ4 reranks 12 candidates and SQ8 reranks 10.
Those widths apply **per probed shard**. Each shard uses its own quantizer.
Only exact distances enter the cross-shard merge.

## Routing coverage and recall

The first 300 queries calibrate search effort and the remaining 700
measure performance. The lowest-cost shards under B1's offset-adjusted
squared L2 determine which exact top-10 neighbors are reachable. The
coverage calculation uses the original B1 labels for each true neighbor.
The Rust router also reproduced all three stored memberships, in order,
for a sample of training vectors.

| Shards probed | Calibration coverage | Evaluation coverage | Reachable neighbors / 7,000 |
|---:|---:|---:|---:|
| 1 | 96.63% | 95.23% | 6,666 |
| 2 | 99.57% | 98.60% | 6,902 |
| 3 | 99.97% | 99.54% | 6,968 |
| 4 | 100% | 99.81% | 6,987 |
| 6 | 100% | 99.97% | 6,998 |
| 8 | 100% | 99.99% | 6,999 |
| 16 | 100% | 100% | 7,000 |

We swept epsilon from 0 through 0.250 in steps of 0.005 and stopped at
the first point with at least 2,850 calibration hits out of 3,000.
SQ4 with one probe never reached that target. The table includes its
last setting. With two probes both precisions fell short on evaluation.
We then repeated calibration for two probes with a 96% target. This
follow-up used the observed misses to choose a safety margin, so the
two-probe result is exploratory. The original three-probe comparison
clears 95% on both splits without that adjustment.

| SQ | Path | Epsilon | Calibration hits | Evaluation hits | Recall@10 |
|---|---|---:|---:|---:|---:|
| 4 | Global | 0.115 | 2,852 | 6,699 | 95.70% |
| 4 | One probe | 0.250 | 2,808 | 6,514 | 93.06% |
| 4 | Two probes, initial | 0.055 | 2,856 | 6,645 | 94.93% |
| 4 | Two probes, follow-up | 0.065 | 2,881 | 6,678 | 95.40% |
| 4 | Three probes | 0.035 | 2,858 | 6,690 | 95.57% |
| 8 | Global | 0.080 | 2,861 | 6,681 | 95.44% |
| 8 | One probe | 0.150 | 2,850 | 6,567 | 93.81% |
| 8 | Two probes, initial | 0.045 | 2,855 | 6,616 | 94.51% |
| 8 | Two probes, follow-up | 0.060 | 2,881 | 6,695 | 95.64% |
| 8 | Three probes | 0.030 | 2,859 | 6,678 | 95.40% |

## Single queries and batches

Only configurations that reached 95% on the evaluation queries are timed.
Two probes use the follow-up settings throughout. Cache means the maximum
number of open shard handles. A cache of 16 can retain the entire routed
index. One is the default. RSS includes the Python worker and resident
mappings. All sizes below use MiB.

### Warm files with FP32 mmap

| SQ | Path | Cache | Mean µs | p95 µs | QPS | Batch QPS | Peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 | Global | — | 85.5 | 195.0 | 11,691 | 14,229 | 393.0 |
| 4 | 2 probes | 16 | 112.7 | 189.2 | 8,872 | 11,927 | 1017.8 |
| 4 | 2 probes | 1 | 1362.4 | 2156.8 | 734 | 3,824 | 98.5 |
| 4 | 3 probes | 16 | 152.6 | 220.9 | 6,552 | 9,240 | 1156.9 |
| 8 | Global | — | 77.4 | 147.6 | 12,918 | 16,423 | 552.7 |
| 8 | 2 probes | 16 | 150.0 | 265.5 | 6,666 | 9,864 | 1482.4 |
| 8 | 2 probes | 1 | 1535.3 | 2543.2 | 651 | 2,687 | 131.7 |
| 8 | 3 probes | 16 | 180.0 | 277.2 | 5,555 | 7,972 | 1627.8 |

### Warm files with depth-4 positioned reads

| SQ | Path | Cache | Mean µs | p95 µs | QPS | Batch QPS | Peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 | Global | — | 124.1 | 231.4 | 8,060 | 9,858 | 275.2 |
| 4 | 2 probes | 16 | 205.1 | 315.2 | 4,876 | 6,435 | 782.6 |
| 4 | 2 probes | 1 | 1349.8 | 2066.4 | 741 | 3,425 | 93.6 |
| 4 | 3 probes | 16 | 257.2 | 361.0 | 3,888 | 5,276 | 805.9 |
| 8 | Global | — | 114.3 | 191.6 | 8,751 | 10,169 | 454.2 |
| 8 | 2 probes | 16 | 227.3 | 372.9 | 4,400 | 5,971 | 1283.0 |
| 8 | 2 probes | 1 | 1557.4 | 2526.1 | 642 | 2,334 | 128.0 |
| 8 | 3 probes | 16 | 284.5 | 409.8 | 3,515 | 4,598 | 1328.7 |

### Only FP32 rows cold, depth four

| SQ | Path | Cache | Mean µs | p95 µs | QPS | Reads MiB | Peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 | Global | — | 440.2 | 720.0 | 2,272 | 83.8 | 273.6 |
| 4 | 2 probes | 16 | 831.7 | 1316.5 | 1,202 | 166.3 | 757.8 |
| 4 | 2 probes | 1 | 1940.3 | 2961.3 | 515 | 166.4 | 55.5 |
| 4 | 3 probes | 16 | 1221.9 | 1818.8 | 818 | 249.2 | 784.5 |
| 8 | Global | — | 423.3 | 720.7 | 2,363 | 70.9 | 449.6 |
| 8 | 2 probes | 16 | 874.5 | 1480.8 | 1,144 | 141.4 | 1226.1 |
| 8 | 2 probes | 1 | 2206.6 | 3367.5 | 453 | 141.4 | 56.8 |
| 8 | 3 probes | 16 | 1187.7 | 1884.0 | 842 | 211.9 | 1283.7 |

### All files cold, depth four

| SQ | Path | Cache | Mean µs | p95 µs | QPS | Reads MiB | Peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| 4 | Global | — | 1936.4 | 5475.1 | 516 | 318.0 | 273.4 |
| 4 | 2 probes | 16 | 5659.2 | 23586.7 | 177 | 930.8 | 757.8 |
| 4 | 2 probes | 1 | 6854.8 | 25486.3 | 146 | 930.8 | 55.5 |
| 4 | 3 probes | 16 | 6023.1 | 27670.2 | 166 | 1033.0 | 784.5 |
| 8 | Global | — | 3032.8 | 13592.9 | 330 | 485.5 | 449.7 |
| 8 | 2 probes | 16 | 8866.6 | 39662.8 | 113 | 1429.8 | 1226.2 |
| 8 | 2 probes | 1 | 10156.8 | 39571.9 | 98 | 1429.9 | 56.8 |
| 8 | 3 probes | 16 | 9305.6 | 42487.2 | 107 | 1530.9 | 1283.9 |

Each cold pass starts with a fresh cache state. Pages can warm over the
700 requests. The one-shard limit reduces peak RSS by releasing mappings
between groups. The OS may retain those files in its page cache. A
single query with two probes and one cache slot usually reopens both
shards, whereas a batch amortizes opens across queries routed to each
shard. More cached shards help single queries at the cost of memory.
The search files and FP32 copies still consume disk space even if no
shard is open.

## Preparation and disk use

The existing [native build](ooc_native.md) used 16 ID-only shards,
spill three, width 30, build width 60, seed 42 and a 130,000-row cap.
Preparing the 16 retained graphs used eight threads and took 18.23 s
for SQ4 and 14.87 s for SQ8 in one run each, including input validation
and publication. This excludes B1, B2 and post-build verification.
It used neither B3 nor an additional NN-Descent build.

| SQ | Path | Search payloads MiB | FP32 MiB | Total GiB |
|---|---|---:|---:|---:|
| 4 | Global | 234.9 | 1,451.2 | 1.65 |
| 4 | Routed | 823.1 | 4,353.9 | 5.06 |
| 8 | Global | 416.3 | 1,451.2 | 1.82 |
| 8 | Routed | 1,367.3 | 4,353.9 | 5.59 |

The routed totals include the B1 router, ID maps, one hub tree per shard,
CSR and codes. Each of 1,485,984 memberships gets an FP32 copy in the
corresponding shard. Totals exclude metadata, filesystem overhead and
the original build inputs.

## Method and reproduction

The [driver](ooc_routed.py) uses the public Python API for both engines
on an Apple M2 Max with 64 GiB RAM and local APFS. It includes Python
binding overhead, workspace creation, routing, traversal, reranking and
merging. Earlier Rust timings with reused workspaces are not directly
comparable. A single client measured each call separately and timed
one 700-query batch for warm files. Batch search groups up to 256
queries at a time. Single-query QPS is the reciprocal of the arithmetic
mean call duration. Tables show medians of three fresh workers per
condition, with order rotated between sweeps. Each p95 is first computed
over the 700 requests in that worker. RSS is the process high-water mark
through the individual calls, before the batch measurement.

Each worker used independent APFS clones. The driver checked initial
residency with `mincore`. Warm passes ran the calibration batch once
before timing. Cold passes had no warm-up. Both paths used lazy opening.
Open time is separate, so opening a routed shard on demand counts toward
query latency. Read volume uses macOS process counters over individual
queries. The device cache was uncontrolled. All worker output IDs and
exact scores matched the calibration run's evaluation checksums within
each configuration. All batch results matched the individual calls.

Use the [B1 and B2 artifacts](ooc_native.md#reproduction) under
`.data/ooc-ccnews/b4/work` and [global neighbor-chain indexes](ooc_chain.md#method-and-reproduction)
under `.data/ooc-ccnews/order-b4`. Preparation creates a new `c1/sq4`
and `c1/sq8` under the same fixture. Skip that command to reuse already
prepared shards.

```sh
python -m pip install ./crates/rinnd-ooc
python benchmarks/ooc_routed.py --prepare > /tmp/routed-build.jsonl
python benchmarks/ooc_routed.py --calibrate > /tmp/routed-cal.jsonl
python benchmarks/ooc_routed.py --run /tmp/routed-cal.jsonl > /tmp/routed-passes.jsonl
cat /tmp/routed-{build,cal,passes}.jsonl > /tmp/routed.jsonl
python benchmarks/ooc_routed.py --summarize /tmp/routed.jsonl
```

Run `python benchmarks/ooc_routed.py` to check the [archived observations](ooc_routed_results.jsonl)
and regenerate the [summary CSV](ooc_routed_summary.csv). The CSV uses zero
probes and zero cache slots to denote global search.
