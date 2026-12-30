# Product quantization for CCNews graph traversal

**PQ96 was fastest at both 128 and 192 MiB. DiskANN won at 64 MiB.**
At 128 MiB, PQ96 handled 9.3× as many queries per second as SQ4 and
1.77× as many as DiskANN, with a p95 of 1.56 ms. The smaller PQ codes
saved cache space but needed many more FP32 reads to reach the recall target.
The [follow-up experiment](ooc_paged.md) keeps 64-bit IDs and pages the
neighbor lists to leave more room for traversal codes.

![Throughput, p95 and read breakdown for all three cache sizes](ooc_pq.png)

[Summary CSV](ooc_pq_summary.csv) · [All runs](ooc_pq_results.jsonl) ·
[Width sweep](ooc_pq_tuning.csv) · [Driver](ooc_cache_budget.py) ·
[PQ implementation](../crates/rinnd-ooc/src/quantize/pq.rs)

## Results

All figures are medians of three fresh processes. Reads are bytes attributed
to the timed process by macOS, converted to KiB per query. The last two
columns count 16 KiB page fills per query. Payload means FP32 rows for
RINND and graph sectors containing both edges and vectors for DiskANN.
A zero in the code column means the complete code table was resident.

| MiB | Index | QPS | p50 ms | p95 ms | KiB/query | Code fills | Payload fills |
|---:|---|---:|---:|---:|---:|---:|---:|
| 192 | PQ96 | 908 | 1.09 | 1.52 | 409 | 0.0 | 25.6 |
| 192 | PQ64 | 426 | 2.38 | 3.18 | 995 | 0.0 | 62.2 |
| 192 | PQ32 | 103 | 9.78 | 13.05 | 4,146 | 0.0 | 259.1 |
| 192 | SQ4 | 211 | 3.74 | 11.39 | 1,059 | 58.3 | 7.9 |
| 192 | DiskANN | 503 | 1.97 | 2.34 | 646 | 0.0 | 40.4 |
| 128 | PQ96 | 868 | 1.15 | 1.56 | 436 | 0.0 | 27.2 |
| 128 | PQ64 | 408 | 2.48 | 3.28 | 1,061 | 0.0 | 66.3 |
| 128 | PQ32 | 99 | 10.33 | 13.32 | 4,427 | 0.0 | 276.7 |
| 128 | SQ4 | 93 | 7.45 | 29.29 | 3,511 | 211.6 | 7.9 |
| 128 | DiskANN | 490 | 2.02 | 2.37 | 680 | 0.0 | 42.5 |
| 64 | PQ96 | 60 | 16.10 | 30.33 | 5,735 | 330.7 | 27.8 |
| 64 | PQ64 | 55 | 17.44 | 32.02 | 6,024 | 307.2 | 69.3 |
| 64 | PQ32 | 33 | 28.54 | 53.10 | 9,006 | 267.1 | 296.0 |
| 64 | SQ4 | 60 | 11.15 | 49.01 | 6,588 | 403.9 | 7.9 |
| 64 | DiskANN | 466 | 2.12 | 2.50 | 731 | 0.0 | 45.7 |

## How much space does each format need?

| Index | Resident traversal data¹ | Candidate width | FP32 rerank | Hits / 7,000 | Recall@10 |
|---|---:|---:|---:|---:|---:|
| SQ4 | 234.98 MiB | 16 | 12 | 6,695 | 95.64% |
| PQ32 | 69.44 MiB | 512 | 512 | 6,689 | 95.56% |
| PQ64 | 84.55 MiB | 160 | 112 | 6,676 | 95.37% |
| PQ96 | 99.67 MiB | 128 | 44 | 6,690 | 95.57% |
| DiskANN R64 | 46.13 MiB | List 38, beam 4 | During expansion | 6,692 | 95.60% |

¹ RINND includes the entire graph, routing tree, original ID map, metadata
and codes. DiskANN includes its PQ representation and reads the graph on
demand. Each file is charged in whole cache pages. For RINND, the FP32 file
is separate. Each PQ index has 0.75 MiB of centroids, irrespective of the
number of subspaces. The [native and Python APIs](../crates/rinnd-ooc/README.md#product-quantization)
keep SQ4 as the default. PQ is opt-in for global indexes.

- **128 and 192 MiB.** All three PQ tables fit with the graph. The remaining
  budget caches FP32 rows. At 128 MiB, PQ96 filled about 27 pages per
  query for its 44 candidates. PQ64 filled 66, and PQ32 filled 277.
  SQ4 required about 212 code pages in addition to its eight rerank pages.
- **64 MiB.** The graph and fixed files leave only 9.69 MiB for PQ codes.
  PQ96 needed about 331 code fills per query. PQ32 needed fewer code fills
  (267), but its much larger shortlist required another 296 FP32 fills.
  DiskANN kept all PQ codes resident and read about 46 pages per query.
- **Implication.** For this graph, saving space on edges is worth testing
  before making the codes smaller. With 4,718,625 edges, replacing 64-bit
  neighbors with 32-bit IDs would save about 18 MiB. That would bring
  PQ32 under 64 MiB. PQ64 would need another 2.6 MiB of savings, and
  PQ96 would need another 17.7 MiB.
  This is a file-size estimate. We did not benchmark that layout here.

## In-memory comparison

With the full index in RAM, SQ4 was fastest on the same M2 Max.
In a separate experiment, we ran the PQ96 trainer and distance function
in a temporary copy of the `rinnd-core` search loop. All three formats
used the same native 30-neighbor graph, hub tree and FP32 reranker.
The operating system reported no disk reads during the timed passes.

| Format | Recall@10 | Search width | Rerank | Mean µs | p95 µs | QPS | Index MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| SQ4 | 95.64% | 16 | 16 | 42.4 | 75.9 | 23,575 | 1,956 |
| SQ8 | 95.11% | 13 | 11 | 46.4 | 88.3 | 21,568 | 2,138 |
| PQ96 | 95.49% | 72 | 64 | 127.5 | 180.5 | 7,843 | 1,821 |

PQ96 saved 6.9% of the estimated index size relative to SQ4 because
the index retained 1,451 MiB of FP32 rows. Building its lookup table
took 25.7 µs per query. Traversal took another 88.1 µs, more than twice
the complete SQ4 query. This result supports keeping SQ4 and SQ8 for
in-memory search.

The [measurements](ooc_pq_in_memory_summary.csv) include stage timings,
eight-thread throughput and recall at a common search width. Single-query
figures are medians of 12 interleaved warm passes. We tuned on 300 queries
and used the other 700 to select and time configurations reaching 95%.
Recall therefore describes the selected settings on this sample. Index
sizes count retained arrays including the original graph and FP32 rows,
excluding allocator slack and query workspaces.

## Controls and limits

- The CCNews fixture has 495,328 normalized 768-dimensional FP32 rows.
  All RINND exports use the same D2 Ray merge and neighbor-chain order.
  The driver checked component lengths and CRCs for the CSR graph, routing
  data, permutation and exact rows against SQ4. The two engines received
  identical training vectors. We rebuilt and timed both baselines in this sweep.
  A second preparation of each PQ index reproduced every component CRC.
  The ordinary Python wheel also reproduced all three ordered result
  checksums on the 700 queries.
- Each PQ code contains one index into each of 32, 64 or 96 independent
  codebooks. Subspaces are contiguous, respectively 24, 12 and 8 dimensions.
  Training uses 16 Lloyd iterations with 256 centers and 32,768 evenly
  spaced training rows. The query stays in FP32. Traversal sums squared
  L2 distances to the selected centroids. Exact reranking returns cosine
  distances. SQ4 uses epsilon 0.115 and all PQ searches use zero.
- Initial tuning used the first 300 queries. When the proposed widths
  fell below 95% recall on the other 700, we [swept additional width
  pairs](ooc_pq_tuning.csv) on those 700 and selected points close to
  the baseline recalls. We fixed these widths before timing.
  The comparison uses the evaluation queries for parameter selection,
  so it does not give an independent estimate of generalization.
- One caller, up to four concurrent reads, one fresh process for each
  of 45 runs. Each process used 300 warmup queries and one timed pass
  over the other 700. The sweeps used descending, ascending and shuffled
  budget order, with randomized engine order. No startup costs are timed.
  Every trial matched the ordered ID checksum and recall of an uncapped
  mmap search on its own index.
- We used the [same explicit cache](ooc_cache_budget.md#how-the-limit-works)
  on the 64 GiB M2 Max as before. Each budget limits retained index bytes.
  Process RSS also includes the program, metadata, I/O buffers and query
  workspace. Peak RSS exceeded retained payload by less than 15 MiB.
  This machine can hold the entire dataset in RAM. System-wide memory
  pressure, multiple callers and Linux direct I/O may change the rankings.
- The [custom macOS reader](diskann/reader.rs) replaces the stock
  full-file copy for Microsoft's [Rust DiskANN 0.64.0](https://github.com/microsoft/DiskANN/tree/b5030451cabbba0bd66cc3f7155a0d99051317ce).
  It uses the same 16 KiB LRU page cache and positioned reads as RINND.
  DiskANN uses degree 64, build list 100, 96-byte codes and no BFS cache.
  RINND keeps graph files resident and prioritizes codes over FP32 pages.
  Long shortlists are read in batches of at most 64 rows.
- The uncached backing files had zero resident pages before and after
  every trial. The process read counter matched the miss bytes in all 45 runs after
  rounding the last partial code-file page to 4 KiB blocks.
  This excludes cache initialization and SSD-internal transfers.

## Reproduce

Follow the [baseline setup](ooc_cache_budget.md#reproduce) through
`python benchmarks/ooc_diskann.py chain`, using this version of the
standalone Rust harness. Keep the same working directory and exports.

```sh
exe=target/ccnews-compare/release/ccnews-diskann
root=.data/ooc-ccnews/diskann-compare
for m in 32 64 96
do
    "$exe" pq-build "$root/d2/work" "$root/chain$m" "$m"
    "$exe" pq-tune .data/ooc-ccnews "$root/chain$m" > "$root/tune$m.jsonl"
done
python benchmarks/ooc_cache_budget.py --pq
python benchmarks/ooc_cache_budget.py --pq --summarize
python benchmarks/ooc_pq_plot.py
```

`pq-tune` reports coverage and the narrowest rerank prefixes reaching
95%, 95.5% and 96% on the first 300 queries. To evaluate a specific
pair on the other 700, run
`"$exe" rinnd .data/ooc-ccnews warm 1 1 "$root/chain96" 96 mmap lazy 128 44`.
The driver uses the fixed `PQ_WIDTHS` and rejects a rebuilt graph that
misses the target. Parallel graph builds can vary.

To regenerate the summary from the saved measurements alone, run
`python benchmarks/ooc_cache_budget.py --pq --summarize --output benchmarks/ooc_pq_results.jsonl`.
The plot also needs Matplotlib.
