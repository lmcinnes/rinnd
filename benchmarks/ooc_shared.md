# Shared FP32 reranking on CCNews

This comparison uses the original ID order for shared rows. The
[FP32 ordering experiment](ooc_shared_order.md) measures neighbor-chain
placement on the same shortlists.

**Use shared storage when serving retained shards.** The new layout
eliminated two of the three FP32 copies on this dataset. It returned
the same ordered IDs and exact scores as C1 across all 1,000 queries.
The global graph had the lowest mean latency in each cache condition
on this machine. For routed clients with tight memory limits, use
positioned reads to keep the shared FP32 mapping out of process RSS.

At two probes, the mean latency of warm depth-4 positioned reads fell
by 3.1% for SQ4 and 15.4% for SQ8 versus C1.
At three probes, the reductions were 29.0% and 33.0%.
Two-probe SQ4 varied from 143 to 207 µs with shared storage and 195
to 227 µs with C1. The small difference between their medians is
inconclusive.

Shared storage removes duplicate exact scoring and combines the read
requests from all probed shards. Each probed graph still requires a walk.
With warm mmap, two-probe means differ by only about 1–2%. With
cold files, both the physical layout and the number of candidates
affect how many pages the reader needs.

## Accuracy and exact work

We froze the [C1 settings](ooc_routed.md#routing-coverage-and-recall)
and timed all three paths again with the same release build. The first
300 queries were used for the original calibration. The remaining
700 supply the recall and score counts below. In C1, two probes initially
missed 95% on evaluation. We then raised the calibration target to 96%. Those settings remain exploratory. The three-probe and global
settings passed the original 95% target without that follow-up. We
did no further tuning for shared storage.

| SQ | Path | Epsilon | Recall@10 | C1 scores | Shared scores | Avoided |
|---:|---|---:|---:|---:|---:|---:|
| 4 | Global | 0.115 | 95.70% | — | — | — |
| 4 | 2 probes | 0.065 | 95.40% | 16,800 | 10,646 | 36.6% |
| 4 | 3 probes | 0.035 | 95.57% | 25,200 | 14,247 | 43.5% |
| 8 | Global | 0.080 | 95.44% | — | — | — |
| 8 | 2 probes | 0.060 | 95.64% | 14,000 | 8,492 | 39.3% |
| 8 | 3 probes | 0.030 | 95.40% | 21,000 | 11,520 | 45.1% |

Each walk retains 16 candidates and selects the best 12 for SQ4 or
10 for SQ8. Each local quantizer selects its own shortlist. C1 reranks
those lists separately and merges the exact results. Shared search
takes their union by original ID before scoring. In both cases the
per-shard widths stay fixed. Global search uses one walk with the
same widths. The full C1 and shared output arrays matched at two and
three probes. All three paths reached at least 95% recall@10.

## Storage

| SQ | Path | Search MiB | FP32 MiB | Total GiB | Saved vs C1 |
|---:|---|---:|---:|---:|---:|
| 4 | Global | 234.9 | 1,451.2 | 1.65 | — |
| 4 | C1 | 823.1 | 4,353.9 | 5.06 | — |
| 4 | Shared | 823.1 | 1,451.2 | 2.22 | 56.1% |
| 8 | Global | 416.3 | 1,451.2 | 1.82 | — |
| 8 | C1 | 1,367.3 | 4,353.9 | 5.59 | — |
| 8 | Shared | 1,367.3 | 1,451.2 | 2.75 | 50.7% |

Search bytes include the graph, codes, trees and ID maps, plus the B1
router for routed search. Totals exclude manifests, filesystem overhead
and build inputs. Global and shared search each have 495,328 FP32 rows.
C1 has 1,485,984 memberships across 16 shards with spill three. Each
precision was prepared as a standalone index. Shared storage eliminates
duplication across shards within that index. The graph and code bytes
still scale with the number of memberships.

## Single-query latency and throughput

Routed rows in these tables allow all 16 shard handles to remain
open, with lazy acquisition. QPS is for individual requests from a
single client. Batch QPS uses a single call with 700 queries. Peak RSS
is the worker process high-water mark before that batch. Reads are
total MiB over the 700 individual requests. All warm runs recorded
zero query disk reads.

### Warm files, depth-4 positioned reads

| SQ | Path | Probes | Mean µs | p95 µs | QPS | Batch QPS | Peak RSS MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | Global | — | 141.3 | 246.9 | 7,076 | 8,653 | 276.8 |
| 4 | C1 | 2 | 196.4 | 299.2 | 5,092 | 6,323 | 783.3 |
| 4 | Shared | 2 | 190.3 | 281.8 | 5,256 | 7,416 | 783.6 |
| 4 | C1 | 3 | 293.3 | 406.1 | 3,410 | 4,195 | 806.6 |
| 4 | Shared | 3 | 208.3 | 280.3 | 4,802 | 6,211 | 807.1 |
| 8 | Global | — | 123.3 | 204.7 | 8,112 | 10,696 | 455.2 |
| 8 | C1 | 2 | 231.1 | 362.6 | 4,327 | 6,055 | 1,283.2 |
| 8 | Shared | 2 | 195.5 | 320.2 | 5,114 | 7,982 | 1,283.5 |
| 8 | C1 | 3 | 322.7 | 466.0 | 3,099 | 4,462 | 1,329.7 |
| 8 | Shared | 3 | 216.2 | 313.9 | 4,625 | 6,354 | 1,330.4 |

### Cold files, depth-4 positioned reads

| SQ | Path | Probes | Mean ms | p95 ms | QPS | Reads MiB | Peak RSS MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | Global | — | 2.05 | 5.50 | 489 | 318.0 | 275.0 |
| 4 | C1 | 2 | 5.78 | 24.22 | 173 | 930.8 | 758.5 |
| 4 | Shared | 2 | 5.37 | 22.25 | 186 | 938.5 | 758.6 |
| 4 | C1 | 3 | 5.99 | 26.96 | 167 | 1,032.9 | 785.1 |
| 4 | Shared | 3 | 5.70 | 27.86 | 175 | 1,010.8 | 785.3 |
| 8 | Global | — | 2.89 | 12.93 | 346 | 485.5 | 449.9 |
| 8 | C1 | 2 | 8.48 | 37.54 | 118 | 1,429.7 | 1,226.6 |
| 8 | Shared | 2 | 8.51 | 36.84 | 117 | 1,429.7 | 1,226.8 |
| 8 | C1 | 3 | 9.42 | 45.72 | 106 | 1,530.9 | 1,284.3 |
| 8 | Shared | 3 | 8.75 | 41.85 | 114 | 1,506.1 | 1,284.6 |

### Warm files, FP32 mmap

| SQ | Path | Probes | Mean µs | p95 µs | QPS | Batch QPS | Peak RSS MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | Global | — | 78.9 | 160.7 | 12,675 | 16,116 | 393.6 |
| 4 | C1 | 2 | 117.0 | 199.3 | 8,549 | 11,683 | 1,018.2 |
| 4 | Shared | 2 | 115.4 | 186.0 | 8,666 | 12,260 | 1,023.9 |
| 4 | C1 | 3 | 142.8 | 206.0 | 7,002 | 9,807 | 1,157.6 |
| 4 | Shared | 3 | 138.5 | 203.6 | 7,221 | 10,022 | 1,115.9 |
| 8 | Global | — | 78.8 | 149.9 | 12,688 | 16,906 | 554.4 |
| 8 | C1 | 2 | 149.6 | 264.9 | 6,685 | 10,226 | 1,483.3 |
| 8 | Shared | 2 | 147.4 | 258.1 | 6,786 | 10,252 | 1,479.0 |
| 8 | C1 | 3 | 176.4 | 280.7 | 5,667 | 7,884 | 1,628.7 |
| 8 | Shared | 3 | 169.8 | 274.2 | 5,888 | 8,478 | 1,585.5 |

### Cold files, FP32 mmap

| SQ | Path | Probes | Mean ms | p95 ms | QPS | Reads MiB | Peak RSS MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | Global | — | 2.58 | 6.05 | 388 | 401.1 | 357.5 |
| 4 | C1 | 2 | 7.05 | 25.24 | 142 | 1,091.8 | 924.6 |
| 4 | Shared | 2 | 7.21 | 26.92 | 139 | 1,112.7 | 932.3 |
| 4 | C1 | 3 | 8.01 | 30.22 | 125 | 1,274.9 | 1,033.9 |
| 4 | Shared | 3 | 7.93 | 31.65 | 126 | 1,237.8 | 1,011.7 |
| 8 | Global | — | 3.55 | 13.33 | 282 | 556.1 | 520.5 |
| 8 | C1 | 2 | 9.93 | 40.02 | 101 | 1,566.7 | 1,367.7 |
| 8 | Shared | 2 | 9.91 | 39.13 | 101 | 1,571.0 | 1,367.9 |
| 8 | C1 | 3 | 11.71 | 47.25 | 85 | 1,737.0 | 1,496.1 |
| 8 | Shared | 3 | 11.20 | 46.10 | 89 | 1,693.3 | 1,471.3 |

## How physical ordering affects reads

Local graphs and codes follow the same neighbor chains in both routed
indexes. C1 places each shard's FP32 rows along its chain. The shared
file uses original ID order, which makes deduplication and address
calculation straightforward but can separate rows that C1 reads together.

An [untimed replay](ooc_shared_pages.py) requested each C1 graph's full
local shortlist by setting the output count to its rerank width. It
reconstructed both the local physical positions and the global IDs.
It checked the resulting union size against the native counters and
reproduced all exact top-10 IDs and scores. The table counts distinct
16 KiB file pages touched by those FP32 rows across 700 queries, including
rows straddling a page boundary. The last two columns are measured OS
read volumes with only the FP32 files cold.

| SQ | Probes | C1 pages | Shared pages | C1 touched MiB | Shared touched MiB | C1 read MiB | Shared read MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 10,646 | 11,143 | 166.3 | 174.1 | 166.3 | 174.1 |
| 4 | 3 | 15,946 | 14,528 | 249.2 | 227.0 | 249.2 | 227.0 |
| 8 | 2 | 9,051 | 9,044 | 141.4 | 141.3 | 141.4 | 141.3 |
| 8 | 3 | 13,565 | 11,979 | 212.0 | 187.2 | 212.0 | 187.2 |

At two probes, SQ4 touched 4.7% more pages despite scoring 36.6% fewer
rows. SQ8 read about the same volume. Three probes gave
more overlap, reducing FP32 read volume for both precisions. Even then,
the larger graph and code working set accounts for most of the reads
when everything starts cold.

### Only FP32 rows cold, depth-4 positioned reads

| SQ | Path | Probes | Mean ms | p95 ms | QPS | Reads MiB | Peak RSS MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | Global | — | 0.40 | 0.65 | 2,487 | 83.8 | 274.1 |
| 4 | C1 | 2 | 0.78 | 1.23 | 1,290 | 166.3 | 758.6 |
| 4 | Shared | 2 | 0.73 | 1.13 | 1,377 | 174.1 | 758.6 |
| 4 | C1 | 3 | 1.12 | 1.62 | 891 | 249.2 | 785.1 |
| 4 | Shared | 3 | 0.88 | 1.33 | 1,137 | 227.0 | 785.2 |
| 8 | Global | — | 0.40 | 0.64 | 2,500 | 70.9 | 450.1 |
| 8 | C1 | 2 | 0.93 | 1.64 | 1,070 | 141.4 | 1,226.6 |
| 8 | Shared | 2 | 0.74 | 1.15 | 1,349 | 141.3 | 1,227.0 |
| 8 | C1 | 3 | 1.13 | 1.69 | 888 | 212.0 | 1,284.4 |
| 8 | Shared | 3 | 0.87 | 1.36 | 1,153 | 187.2 | 1,284.3 |

## Limiting the cache to one open shard

The default one-shard cache releases shard mappings between groups.
With positioned reads this keeps peak RSS low. The shared FP32 mapping
stays open across evictions in mmap mode, so its resident pages can
accumulate. Grouping queries into batches amortizes shard opening costs.
The OS page cache is independent of the handle limit. See the
[complete table](ooc_shared_summary.csv) for cold one-shard runs.

### Warm files, one shard, depth-4 positioned reads

| SQ | Path | Probes | Mean µs | p95 µs | QPS | Batch QPS | Peak RSS MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | C1 | 2 | 1,353.2 | 2,054.8 | 739 | 2,785 | 94.2 |
| 4 | Shared | 2 | 1,351.6 | 2,100.6 | 740 | 3,604 | 93.7 |
| 8 | C1 | 2 | 1,471.3 | 2,276.2 | 680 | 2,348 | 128.6 |
| 8 | Shared | 2 | 1,365.0 | 2,186.3 | 733 | 2,696 | 128.1 |

### Warm files, one shard, FP32 mmap

| SQ | Path | Probes | Mean µs | p95 µs | QPS | Batch QPS | Peak RSS MiB |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | C1 | 2 | 1,292.5 | 2,030.7 | 774 | 3,976 | 99.0 |
| 4 | Shared | 2 | 1,113.8 | 1,792.8 | 898 | 4,348 | 290.9 |
| 8 | C1 | 2 | 1,501.4 | 2,482.3 | 666 | 2,733 | 132.5 |
| 8 | Shared | 2 | 1,345.4 | 2,234.8 | 743 | 2,936 | 245.6 |

## Method and reproduction

The fixture contains 495,328 unit-normalized CCNews vectors of dimension
768 and exact top-10 neighbors for 1,000 queries. The indexes share the
same B1 assignments and B2 graphs. They use banded hub-tree samples,
neighbor-chain ordering for graph traversal, and direct cosine scoring.
The driver verifies payload checksums, matching B1 and B2 identities and
identical C1 and shared local search manifests after excluding FP32 files.

Results are medians of three fresh workers per condition on an Apple
M2 Max with 64 GiB of RAM and local APFS. The driver rotates order and
uses independent APFS clones. It checks requested initial page residency
with `mincore`. Warm passes run 300 calibration queries before timing.
Cold passes start with no resident pages in the selected files and skip
warm-up. Pages can warm during the 700 requests. Device cache state is
uncontrolled. macOS process counters measure reads. Timing starts after
index open and includes Python overhead, workspace construction, lazy
shard opens, traversal, reranking and result assembly. Each p95 comes from
one worker's 700 requests before taking the median. Each worker checks
both ID and distance checksums and recall. Warm workers also check batch
output against individual replies.

Start with the [C1 fixtures and global indexes](ooc_routed.md#method-and-reproduction).
The shared prepare command creates `c1-shared/sq4` and `c1-shared/sq8`
alongside C1. Skip preparation for indexes already present. The
[benchmark driver](ooc_routed.py) uses the C1 archive for frozen settings
when `--shared --calibrate` is selected.

```sh
python -m pip install ./crates/rinnd-ooc
python benchmarks/ooc_routed.py --shared --prepare > /tmp/shared-build.jsonl
python benchmarks/ooc_routed.py --shared --calibrate > /tmp/shared-checks.jsonl
python benchmarks/ooc_routed.py --shared --run /tmp/shared-checks.jsonl > /tmp/shared-passes.jsonl
python benchmarks/ooc_shared_pages.py --checks /tmp/shared-checks.jsonl > /tmp/shared-pages.jsonl
cat /tmp/shared-{build,checks,passes,pages}.jsonl > /tmp/shared.jsonl
python benchmarks/ooc_routed.py --shared --summarize /tmp/shared.jsonl
```

Run `python benchmarks/ooc_routed.py --shared` to validate the
[archived runs](ooc_shared_results.jsonl) and reproduce the
[CSV](ooc_shared_summary.csv). Counts of shortlisted and reranked rows
cover the evaluation queries only. The global rows leave these routed
counters blank.
