# Paged 64-bit global CSR on CCNews

**At 64 MiB, paging the neighbor lists tripled PQ64 throughput and reduced
p95 latency from 33.00 to 9.50 ms.** DiskANN was still 2.68× faster by
throughput. With 128 or 192 MiB, the full graph and codes fit. Use the
default mapped reader with PQ96 there. It delivered 840 and 880 queries/s
respectively, compared with 462 for DiskANN at both budgets.
The [follow-up sweep](ooc_graph_depth.md) tests concurrent graph reads
at 64 MiB while preserving the order of vertex expansions.

![CCNews throughput, p95 and disk read breakdown by budget](ooc_paged.png)

[Summary CSV](ooc_paged_summary.csv) · [Raw trials](ooc_paged_results.jsonl) ·
[Driver](ooc_cache_budget.py) · [Rust and Python usage](../crates/rinnd-ooc/README.md#paged-global-csr)

## Matched results

Each cell is the median of three fresh processes. Read volume is KiB per
timed query. Peak RSS is MiB per process. The paged and mapped readers
returned **identical ordered ID checksums** at every budget. Recall@10
ranged from 95.37% to 95.57%.

| Cache MiB | Index | Queries/s | p50 ms | p95 ms | KiB/query | Peak RSS MiB |
|---:|---|---:|---:|---:|---:|---:|
| 64 | PQ64 paged | 166 | 5.92 | 9.50 | 1,620 | 78 |
| 64 | PQ64 resident | 53 | 17.95 | 33.00 | 6,024 | 77 |
| 64 | PQ96 paged | 148 | 6.47 | 11.83 | 1,281 | 77 |
| 64 | PQ96 resident | 59 | 16.26 | 30.77 | 5,735 | 77 |
| 64 | PQ32 paged | 74 | 13.50 | 18.66 | 5,044 | 79 |
| 64 | PQ32 resident | 32 | 29.38 | 55.50 | 9,006 | 79 |
| 64 | DiskANN | 444 | 2.22 | 2.67 | 731 | 76 |
| 128 | PQ64 paged | 397 | 2.55 | 3.34 | 1,061 | 140 |
| 128 | PQ64 resident | 401 | 2.51 | 3.33 | 1,061 | 139 |
| 128 | PQ96 paged | 839 | 1.19 | 1.64 | 436 | 140 |
| 128 | PQ96 resident | 840 | 1.18 | 1.65 | 436 | 139 |
| 128 | PQ32 paged | 94 | 10.69 | 14.40 | 4,427 | 142 |
| 128 | PQ32 resident | 96 | 10.61 | 14.17 | 4,427 | 141 |
| 128 | DiskANN | 462 | 2.14 | 2.57 | 680 | 140 |
| 192 | PQ64 paged | 418 | 2.42 | 3.23 | 995 | 204 |
| 192 | PQ64 resident | 420 | 2.41 | 3.20 | 995 | 203 |
| 192 | PQ96 paged | 846 | 1.16 | 1.62 | 409 | 204 |
| 192 | PQ96 resident | 880 | 1.13 | 1.57 | 409 | 203 |
| 192 | PQ32 paged | 100 | 10.07 | 13.76 | 4,146 | 206 |
| 192 | PQ32 resident | 99 | 10.14 | 13.74 | 4,146 | 205 |
| 192 | DiskANN | 462 | 2.15 | 2.54 | 646 | 204 |

## Where the time goes at 64 MiB

With a resident graph, each PQ index spent most of the budget on the
same graph and metadata. A query needed 267–331 code page fills.
With a paged graph, every code was resident. Only 19–52 graph page
fills were needed per query. FP32 reads were identical within each pair.

| PQ | Edge cache MiB | Graph requests/query | Graph fills/query | FP32 fills/query | QPS gain | Read reduction |
|---|---:|---:|---:|---:|---:|---:|
| PQ32 | 30.58 | 516.3 | 19.3 | 296.0 | 2.30× | 44% |
| PQ64 | 15.47 | 165.8 | 31.9 | 69.3 | 3.11× | 73% |
| PQ96 | 0.34 | 132.7 | 52.2 | 27.8 | 2.50× | 78% |

PQ64 was fastest among the paged indexes. PQ96 read fewer bytes overall,
but only 22 graph pages fit alongside its codes. PQ96 had to wait for
20 more synchronous graph fills per query than PQ64. The FP32 reranker
can overlap reads. PQ32's 512-row shortlist made reranking alone cost
4,736 KiB per query. DiskANN fetched about 46 pages per query containing
both graph data and exact vectors.

At 128 and 192 MiB the paged reader had **zero timed graph misses**.
Its median throughput stayed within 4% of the resident graph for every
pair. One of the three 192 MiB paged PQ96 runs had a 51.37 ms p99 and
420 queries/s. The other two had p99s of 1.84 and 1.75 ms and delivered
846 and 860 queries/s. All three read the same bytes. The cause of the
spike is unknown. All trials are included.

## What the cache budget includes

These measurements use [the existing cache harness](ooc_cache_budget.md#how-the-limit-works)
on an M2 Max with 64 GiB of RAM, macOS and APFS. A budget limits retained
index payload, charged per file in whole 16 KiB pages. Process RSS also
includes the executable, cache bookkeeping, thread stacks, I/O buffers and
query workspace. System-wide memory pressure and Linux direct I/O were
outside this experiment.

- **Resident graph.** Map and warm all CSR edges and offsets, routing,
  permutation and fixed metadata. Spend the rest on codes, then FP32.
  At 64 MiB only 9.69 MiB remains for codes. The benchmark reads missing
  codes through a depth-four cache.
- **Paged graph.** Keep all codes and offsets resident. Use the production
  [64-bit neighbor reader](../crates/rinnd-ooc/src/search/paged.rs) with
  the remaining space, up to the full 2,305 pages. Read graph misses
  synchronously. Give any surplus to FP32. Each PQ pair uses the same
  exact row cache, with up to four concurrent reads and batches of up to
  64 rows. At 64 MiB neither reader retains FP32 pages between batches.
- **DiskANN.** Use Microsoft's [Rust DiskANN 0.64.0](https://github.com/microsoft/DiskANN/tree/b5030451cabbba0bd66cc3f7155a0d99051317ce)
  with degree 64, build list 100, 96-byte PQ codes and no BFS cache.
  The [macOS reader](diskann/reader.rs) substitutes positioned reads for
  the stock full-file copy. It caches sectors containing neighbors and
  vectors together, using the same page size and depth-four read pool
  as the RINND FP32 cache. This comparison applies to this adapter.

The production `graph_cache_bytes` option caps the neighbor cache alone.
The harness separately manages code and FP32 residency to enforce the
three total budgets. Peak RSS exceeded the payload budget by at most
15.7 MiB. The harness warms fixed files, fills bounded caches with
evenly spaced pages, and uses fresh APFS clones with cache bypass and
read-ahead disabled for the limited files. They had zero OS-resident
pages before and after each trial. Timed bytes come from the macOS
process read counter and exclude initialization, prefill and warmup.
For all 63 trials they exactly matched the cache miss bytes after rounding
short final reads to 4 KiB blocks.

## Search settings and controls

The CCNews fixture contains 495,328 normalized FP32 vectors with 768
dimensions. The SHA-256 of DiskANN's training vectors after the header
matched the D2 source and each exported manifest. All three PQ exports
reuse the same D2 Ray merge and neighbor-chain order. The driver compares
the lengths and CRCs of all
shared components, including 4,718,625 neighbors, routing data, ID
translation and exact rows. Each pair opens the same export.

| Index | Candidate width | Rerank width | Hits / 7,000 | Recall@10 |
|---|---:|---:|---:|---:|
| PQ32 | 512 | 512 | 6,689 | 95.56% |
| PQ64 | 160 | 112 | 6,676 | 95.37% |
| PQ96 | 128 | 44 | 6,690 | 95.57% |
| DiskANN R64 | List 38 | Beam 4 | 6,688 | 95.54% |

PQ uses zero epsilon. We fixed the widths from the
[earlier PQ sweep](ooc_pq.md#controls-and-limits) before these runs.
That sweep used the evaluation queries for some parameter choices, so
these recalls describe this query set. DiskANN was rebuilt and retimed.

Each fresh process ran one caller through 300 warmup queries, then the
other 700 exactly once. Three sweeps used descending, ascending and
shuffled budget orders, with randomized engine order at each level.
The driver checks each run against the ordered ID checksum and hit
count from an unlimited mmap search on its own index. It also checks
FP32 page requests, misses, bytes and capacity between paired readers.
Separately, the Python wheel with a 22-page cache returned exactly the same
IDs and distances as the mapped reader on all 700 queries for each PQ width.

The [sparse-file test](../crates/rinnd-ooc/tests/test_native.py) exercises
IDs and edge offsets above 2³² in both native row orders. It touches two
reachable vertices. The throughput figures apply only to CCNews. Paging
the neighbors still leaves an 8-byte offset per row plus the code table
and, in chain order, an 8-byte original ID per row to budget for.

## Reproduce

To validate the saved results and regenerate the CSV and plot, run

```sh
python benchmarks/ooc_cache_budget.py --paged --summarize --output benchmarks/ooc_paged_results.jsonl
python benchmarks/ooc_pq_plot.py --paged
```

For new timings, follow the [baseline setup](ooc_cache_budget.md#reproduce)
through the D2 Ray command in a fresh comparison directory. Build the
current standalone Rust harness with the indicated flags. Then run

```sh
exe=target/ccnews-compare/release/ccnews-diskann
root=.data/ooc-ccnews/diskann-compare
for m in 32 64 96
do
    "$exe" pq-build "$root/d2/work" "$root/chain$m" "$m"
done
python benchmarks/ooc_cache_budget.py --paged
python benchmarks/ooc_cache_budget.py --paged --summarize
python benchmarks/ooc_pq_plot.py --paged
```

Parallel builds can vary. The driver stops if any setting misses 95%
recall@10. Matplotlib is needed only for the chart.
