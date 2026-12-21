# Native neighbor-chain ordering on CCNews

**Opt in for a resident search graph and codes.** With B4's banded routing,
chain order raised warm mmap throughput **17.6% for SQ4** and **12.5% for SQ8**.
With only FP32 rows cold, depth-4 throughput rose **39.5%** and **32.5%**
while reads fell about 40%. For an entirely cold index the first 700
queries finished faster on average, but **depth-4 p95 increased from
2.24 to 4.79 ms for SQ4 and from 11.27 to 12.56 ms for SQ8**. Keep
original order if cold-start p95 is critical and prewarming is impractical.

These runs use the production reader and [B4 preparation API](../crates/rinnd-ooc/README.md#prepare-a-merged-graph-for-search).
Pass `row_order="neighbor_chain"` to `build` or `prepare_index`. The
default is `"original"`. Both use the same banded routing policy.
The earlier [B+ experiment](ooc_bplus.md) used private fixtures, a
narrower ID map and different common search settings.

## Recall and controls

The two layouts used the same native B3 graph on 495,328 normalized
768-dimensional CCNews rows, direct cosine, 30 B3 neighbors, 49,635
routing seeds, 3,237 tree nodes and 4,718,469 CSR edges. We checked
the permutation, every remapped edge and its order, every seed, FP32 row
and code, and checksums for the routing planes and affine parameters.
The original-order manifests matched the previous [B4 build](ooc_native.md)
byte for byte. Physical IDs can break approximate-score ties differently.
All returned IDs are original row numbers.

| Precision | Order | Epsilon | Rerank width | Calibration hits / 3,000 | Held-out hits / 7,000 | Recall@10 |
|---|---|---:|---:|---:|---:|---:|
| SQ4 | Original | 0.115 | 12 | 2,852 | 6,700 | 95.71% |
| SQ4 | Chain | 0.115 | 12 | 2,852 | 6,699 | 95.70% |
| SQ8 | Original | 0.080 | 10 | 2,862 | 6,681 | 95.44% |
| SQ8 | Chain | 0.080 | 10 | 2,861 | 6,681 | 95.44% |

All searches retained 16 candidates. The first 300 queries selected the
first epsilon passing 95% on a grid starting at 0.100 for SQ4 and 0.075
for SQ8 in 0.005 increments. Both layouts independently selected the
same settings per precision. Only the remaining 700 queries were timed.

## Search results

Single-client medians across passes. Reads are OS-reported MiB during one
pass. RSS includes mapped pages. Walk includes routing and query preparation.
Warm phase timings use separate profiled passes, so the medians need not sum.

### Warm files

| SQ | Reader | Order | Mean µs | p95 µs | QPS | Walk µs | Rerank µs | Reads MiB | Peak RSS MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | mmap | Original | 73.4 | 167.6 | 13,606 | 66.4 | 7.3 | 0.0 | 387.9 |
| 4 | mmap | Chain | 62.5 | 144.5 | 15,997 | 56.4 | 4.9 | 0.0 | 330.8 |
| 4 | Depth 4 | Original | 115.8 | 222.5 | 8,630 | 69.4 | 42.1 | 0.0 | 237.3 |
| 4 | Depth 4 | Chain | 97.5 | 196.9 | 10,252 | 63.0 | 34.0 | 0.0 | 240.7 |
| 8 | mmap | Original | 66.2 | 131.0 | 15,105 | 59.5 | 5.9 | 0.0 | 545.3 |
| 8 | mmap | Chain | 58.8 | 120.2 | 16,989 | 54.0 | 4.1 | 0.0 | 493.8 |
| 8 | Depth 4 | Original | 108.5 | 182.7 | 9,213 | 67.1 | 41.4 | 0.0 | 418.6 |
| 8 | Depth 4 | Chain | 92.0 | 167.1 | 10,862 | 59.7 | 31.5 | 0.0 | 417.6 |

### Only FP32 rows cold

| SQ | Reader | Order | Mean µs | p95 µs | QPS | Walk µs | Rerank µs | Reads MiB | Peak RSS MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | mmap | Original | 1,802.2 | 2,190.7 | 555 | 100.3 | 1,701.5 | 279.0 | 375.7 |
| 4 | mmap | Chain | 1,072.4 | 2,036.4 | 932 | 86.8 | 985.4 | 166.8 | 323.5 |
| 4 | Depth 4 | Original | 564.9 | 750.9 | 1,770 | 98.2 | 465.7 | 139.5 | 236.9 |
| 4 | Depth 4 | Chain | 405.0 | 659.3 | 2,469 | 85.3 | 319.5 | 83.8 | 240.3 |
| 8 | mmap | Original | 1,557.8 | 1,984.2 | 642 | 111.2 | 1,446.2 | 235.3 | 535.2 |
| 8 | mmap | Chain | 922.2 | 1,737.4 | 1,084 | 99.6 | 822.4 | 141.4 | 486.7 |
| 8 | Depth 4 | Original | 512.1 | 731.0 | 1,953 | 107.2 | 404.7 | 117.6 | 418.2 |
| 8 | Depth 4 | Chain | 386.6 | 640.0 | 2,587 | 98.8 | 287.6 | 70.9 | 416.5 |

### All files cold at open

| SQ | Reader | Order | Mean µs | p95 µs | QPS | Walk µs | Rerank µs | Reads MiB | Peak RSS MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | mmap | Original | 3,204.4 | 3,635.4 | 312 | 1,510.5 | 1,694.1 | 509.4 | 375.8 |
| 4 | mmap | Chain | 2,500.2 | 5,992.9 | 400 | 1,486.1 | 1,011.3 | 401.0 | 323.5 |
| 4 | Depth 4 | Original | 1,947.0 | 2,239.5 | 514 | 1,489.1 | 455.1 | 369.9 | 236.8 |
| 4 | Depth 4 | Chain | 1,834.1 | 4,792.7 | 545 | 1,488.8 | 341.7 | 318.0 | 240.3 |
| 8 | mmap | Original | 4,011.3 | 12,162.0 | 249 | 2,562.3 | 1,443.9 | 647.1 | 535.3 |
| 8 | mmap | Chain | 3,395.4 | 12,858.5 | 295 | 2,534.2 | 839.9 | 556.0 | 486.8 |
| 8 | Depth 4 | Original | 2,988.2 | 11,270.6 | 335 | 2,584.0 | 409.2 | 529.4 | 418.2 |
| 8 | Depth 4 | Chain | 2,857.0 | 12,562.4 | 350 | 2,554.3 | 304.5 | 485.5 | 416.4 |

## Why cold-start p95 rises

The evidence points to **search pages warming over more queries**. Chain
order touches fewer distinct pages early on. This reduces the stall on the
first few queries, but subsequent traversals continue to incur cold reads
for longer. Reranking actually got faster in both fully cold runs.

A 700-query pass has its nearest-rank p95 at the 36th slowest query.
The following table compares mean traversal time per query in the first
ten and in queries 36–50 with the percentage of pages resident after 35
queries. Residency comes from an independent untimed depth-4 replay with
`mincore`. CSR includes both offsets and edges.

| SQ | Order | Walk 1–10 ms | Walk 36–50 ms | Code pages resident | CSR pages resident |
|---|---|---:|---:|---:|---:|
| 4 | Original | 75.32 | 1.63 | 98.7% | 93.6% |
| 4 | Chain | 49.19 | 4.52 | 87.4% | 69.9% |
| 8 | Original | 69.33 | 11.48 | 82.7% | 82.6% |
| 8 | Chain | 42.96 | 13.39 | 60.9% | 54.7% |

All 36 slowest queries by combined phase time for each cold chain
depth-4 pass occurred in the first 100. By the last 50, mean end-to-end
latency favored Chain at 374 versus 503 µs for SQ4 and 370 versus 461 µs
for SQ8. Reversing the query order reproduced the penalty. SQ4 depth-4
p95 went from 2.44 to 5.31 ms and SQ8 from 10.30 to 12.55 ms. Both
readers showed a higher cold p95 in every paired sweep in normal order.

### Selective prewarming

These depth-4 runs kept FP32 cold and varied which search files were
resident before open. Small files include routing, affine parameters,
the manifest and the chain ID map when present. Staging time includes
residency checks over all files. The cold control therefore has nonzero
staging cost. Neither staging nor open is included in query timings.

| Files warm | SQ4 p95 original / chain ms | SQ8 p95 original / chain ms | Chain warm MiB SQ4 / SQ8 | Chain staging ms SQ4 / SQ8 |
|---|---:|---:|---:|---:|
| None | 2.24 / 4.79 | 11.27 / 12.56 | 0 / 0 | 44 / 48 |
| Small only | 1.90 / 4.57 | 10.86 / 11.96 | 13.8 / 13.8 | 49 / 51 |
| Small + CSR | 1.43 / 3.38 | 9.94 / 10.16 | 53.5 / 53.5 | 57 / 61 |
| Small + codes | 1.21 / 1.56 | 1.78 / 1.77 | 195.2 / 376.5 | 80 / 117 |
| All search files | 0.75 / 0.66 | 0.73 / 0.64 | 234.9 / 416.3 | 89 / 123 |

Warming the codes had the largest effect of the individual treatments.
Warming the remaining 39.8 MiB of CSR brought both chain p95s below
0.7 ms. This shifts I/O to startup and depends on enough cache capacity.
This experiment staged files externally. The production reader now offers
[budgeted service prewarming](../crates/rinnd-ooc/README.md#prewarm-search-files)
and keeps ordinary opens lazy.

## Build cost and restart

Each observation covers B4 only, using eight threads, the same B3 files,
a 512 MiB owned-workspace budget and local FP32 input. Build cache state
was uncontrolled. Peak RSS is the process high-water mark, cumulative
across these four builds in the order shown. Treat the durations as
indicative. The order checkpoint added around 145 ms per precision.

| SQ | Order | Seconds | Mapped excluding FP32 MiB | OS writes MiB | Peak RSS MiB |
|---|---|---:|---:|---:|---:|
| 4 | Original | 5.10 | 231.1 | 1,828 | 1,993 |
| 4 | Chain | 5.83 | 234.9 | 3,287 | 2,014 |
| 8 | Chain | 5.28 | 416.3 | 3,469 | 2,026 |
| 8 | Original | 4.67 | 412.5 | 2,010 | 2,028 |

Each chain index adds a 3.78 MiB uint64 physical-to-original map.
Preparation uses a file-backed bitset and inverse permutation. It temporarily
retains the logical FP32 file until it has committed the reordered rows
and codes together. This explains the extra writes. Only one FP32 file
is published. The workspace budget excludes mapped pages, cache and stacks.

A separate SQ4 run with a 12 MiB workspace paused at the order checkpoint.
No index was published. It resumed at routing and verified the same
permutation, graph, codes, affine and FP32 checksums as the 512 MiB run.
The smaller budget reduced the routing sample to 873. Its search quality
was outside the timed comparison.

## Method and reproduction

The benchmark ran on an Apple M2 Max with 64 GiB RAM, macOS/APFS and
16 KiB pages. Four sweeps paired layouts in alternating order. Every
worker used fresh file clones and checked full or zero page residency
before open. Cold files could warm during a pass. The device cache was
uncontrolled. Each warm worker primed all held-out queries before four
ordinary passes and a profiled pass. Each warm pass also primed 64
calibration queries. There were 16 ordinary warm passes and four cold
passes per condition. Cold timings include phase clocks. Open, workspace
creation and recall scoring are excluded. Ordered result ID and exact
score checksums matched across readers, sweeps and cache states within
each precision, layout and query order.

See the [summary CSV](ooc_chain_summary.csv), [raw records](ooc_chain_results.jsonl)
and [driver](ooc_chain.py). In the CSV, depth 0 means mmap, `first` means
fully cold and `reverse` means fully cold in reverse query order. The
`walk_*` columns are per-query means in microseconds for the indicated
positions. To validate the archive and regenerate the summary, run

```sh
python benchmarks/ooc_chain.py > /tmp/chain.csv
```

To collect new measurements on macOS/APFS, install the local wheel and
use the [CCNews fixture](ooc_rerank.md#reproduction) and a completed
[native merge](ooc_native.md#reproduction). Supply fresh output paths.

```sh
python -m pip install ./crates/rinnd-ooc
cargo build --release --locked -p rinnd-ooc --example ccnews
RAYON_NUM_THREADS=8 python benchmarks/ooc_chain.py --collect .data/ooc-ccnews \
    --merged .data/ooc-ccnews/b4/work/global --root .data/chain-run \
    --results /tmp/chain.jsonl > /tmp/chain-new.csv
```
