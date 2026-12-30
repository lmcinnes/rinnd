# CCNews search as the index cache shrinks

**240 MiB was the smallest tested cache where SQ4 beat DiskANN on both
throughput and p95.** At 256 MiB, SQ4 delivered 4.3× DiskANN's
throughput and read about
one fifth as many bytes. With 192 MiB or less, DiskANN led both RINND
formats on throughput and p95. At 224 MiB for SQ4 and 384 MiB for SQ8, throughput
and tail latency favored different engines.

![Throughput, p95 latency and disk reads for three indexes as the cache shrinks from 2 GiB to 64 MiB](ooc_cache_budget.png)

[Summary CSV](ooc_cache_budget_summary.csv) · [All trials and ID checks](ooc_cache_budget_results.jsonl)
· [Python driver](ooc_cache_budget.py) · [Cache reader](diskann/budget.rs)

## Throughput and tail latency

At 95.41–95.64% recall@10, all 126 limited runs returned the same ordered
neighbor IDs as the corresponding unlimited reference, checked by checksum.
The numbers below are medians across three runs. The budget covers index data
retained for search. Peak process RSS is reported separately.

| Cache MiB | SQ4 QPS | SQ8 QPS | DiskANN QPS | SQ4 p95 ms | SQ8 p95 ms | DiskANN p95 ms |
|---:|---:|---:|---:|---:|---:|---:|
| 2,048 | 16,557 | 17,018 | 6,448 | 0.14 | 0.12 | 0.20 |
| 1,024 | 3,456 | 3,064 | 636 | 0.48 | 0.53 | 1.97 |
| 512 | 2,213 | 2,275 | 491 | 0.67 | 0.63 | 2.42 |
| 448 | 2,127 | 2,209 | 499 | 0.69 | 0.65 | 2.40 |
| 416 | 2,139 | 1,942 | 501 | 0.67 | 0.77 | 2.39 |
| 384 | 2,081 | 612 | 496 | 0.68 | 3.28 | 2.42 |
| 352 | 2,034 | 338 | 471 | 0.71 | 6.21 | 2.54 |
| 320 | 2,030 | 235 | 464 | 0.71 | 9.05 | 2.59 |
| 256 | 2,003 | 155 | 467 | 0.72 | 14.53 | 2.54 |
| 240 | 1,961 | 144 | 476 | 0.72 | 15.22 | 2.48 |
| 224 | 725 | 138 | 470 | 3.03 | 16.29 | 2.51 |
| 192 | 217 | 120 | 454 | 11.38 | 19.22 | 2.67 |
| 128 | 94 | 96 | 455 | 29.63 | 24.49 | 2.58 |
| 64 | 61 | 81 | 434 | 47.68 | 29.70 | 2.69 |

- **SQ4** beat DiskANN on throughput at 224 MiB, but its p95 was higher.
  At 192 MiB, DiskANN won both measures. The graph and all SQ4 codes fit
  at 235 MiB. Of the measured budgets, 240 MiB was the smallest where SQ4
  clearly led on both measures. At 448 and 512 MiB, SQ8 had a small
  advantage over SQ4 on both median measures.
- **SQ8** beat DiskANN on throughput at 384 MiB, but its p95 was higher.
  At 352 MiB, DiskANN won both. The full graph and codes take 416.375 MiB.
  Even 416 MiB worked well, with just 43 code misses across 700 queries.
- **DiskANN** needed roughly 46 MiB for its resident PQ data and could use
  the rest of every budget for graph sectors. From 512 to 64 MiB, throughput
  declined by 12% for DiskANN, 97% for SQ4 and 96% for SQ8. At 2 GiB
  every index fit completely and searches did no disk reads.

These are measured brackets. The exact crossover depends on the query
distribution, graph, page size and read latency.

## Why the crossover happens

The key difference is how much data traversal needs from disk.
With the graph and codes resident, RINND reads only the exact rerank
shortlist. When codes no longer fit, each visit can instead require a
page read before the search can choose the next vertex. DiskANN keeps
its PQ data resident at every tested budget and reads sectors as it
expands graph vertices.

| Cache MiB | SQ4 KiB/query | SQ8 KiB/query | DiskANN KiB/query | SQ4 code misses/query | SQ8 code misses/query |
|---:|---:|---:|---:|---:|---:|
| 2,048 | 0 | 0 | 0 | 0.00 | 0.00 |
| 1,024 | 58 | 62 | 332 | 0.00 | 0.00 |
| 512 | 104 | 98 | 512 | 0.00 | 0.00 |
| 448 | 108 | 103 | 535 | 0.00 | 0.00 |
| 416 | 110 | 107 | 547 | 0.00 | 0.06 |
| 384 | 113 | 298 | 559 | 0.00 | 11.96 |
| 352 | 115 | 599 | 573 | 0.00 | 30.81 |
| 320 | 118 | 969 | 586 | 0.00 | 53.90 |
| 256 | 124 | 1,808 | 615 | 0.00 | 106.36 |
| 240 | 126 | 2,041 | 622 | 0.00 | 120.90 |
| 224 | 261 | 2,279 | 629 | 8.41 | 135.81 |
| 192 | 1,059 | 2,765 | 646 | 58.28 | 166.16 |
| 128 | 3,511 | 3,808 | 680 | 211.55 | 231.33 |
| 64 | 6,588 | 4,911 | 731 | 403.86 | 300.30 |

Between 240 and 192 MiB, SQ4's FP32 reads stayed near 8 pages per query
while code misses rose from 0 to 58. That change alone added about
932 KiB of reads per query. The p95 increase starts before the crossover
in total bytes. At 224 MiB, SQ4 read less than half as much data as
DiskANN but had to wait for code pages during traversal.

At 256 MiB, SQ4 needed about 8 FP32 page fills per query. SQ8 needed
about 106 additional code page fills per query on top of its FP32 reads.
At 64 MiB, SQ4 incurred more code misses than SQ8 despite smaller codes.
SQ4's fixed search parameters generated about 777 code page references
per query, versus 518 for SQ8, including references that hit or cross
pages. At that limit, both spent most of their I/O on scalar codes.

In all 126 trials, the OS disk-read count in bytes exactly matched the
sum of the bytes requested on cache misses. The uncached backing files
had zero resident pages before and after each run. Peak process RSS
exceeded the reserved index payload by less than 15 MiB. For example,
with a 256 MiB cache, median peak RSS was 266.2 MiB for SQ4, 268.9 MiB
for SQ8 and 268.2 MiB for DiskANN.

The [product quantization follow-up](ooc_pq.md) tests a smaller traversal
representation and measures the extra FP32 reads needed for matched recall.

## How the limit works

The [benchmark driver](ooc_cache_budget.py) charges the pages available
to search against the same byte limit for each engine. It runs one caller
and up to four concurrent reads on the same M2 Max with 64 GiB RAM and
APFS as the [unconstrained comparison](ooc_diskann.md). It uses an explicit
[16 KiB page cache](diskann/budget.rs). A smaller prewarming allowance alone
would still let the OS cache every file touched by subsequent requests.

| Index | Always charged | Next allocation | Remaining space |
|---|---:|---|---|
| SQ4 | 53.58 MiB graph, routing, ID map and metadata | 181.41 MiB codes | FP32 pages |
| SQ8 | 53.58 MiB graph, routing, ID map and metadata | 362.80 MiB codes | FP32 pages |
| DiskANN R64 | 46.13 MiB PQ pivots and compressed codes | Graph sectors with FP32 vectors | Same store |

The SQ4 and SQ8 indexes use neighbor-chain order. All fixed files are
charged in full, rounded up per file. With space for all scalar codes,
RINND uses its normal mapped traversal. Otherwise it keeps the graph in
cache, spends all remaining space on code pages and retains no FP32 pages
between batches. A [benchmark-only feature](../crates/rinnd-ooc/src/search/cache.rs)
gathers those code batches for the same four-way dot products and heap
updates. It disables mmap prefetch on that path. FP32 reranking uses the
same cache reader at every budget. The ordinary build and in-memory
library have no cache benchmark hooks enabled.

The [stock macOS reader](ooc_diskann.md#diskann-reader-and-platform)
copies the graph into RAM. To limit that cache, we ran DiskANN's
upstream graph search with beam four and the
[aligned reader adapter](diskann/reader.rs). Each 16 KiB page holds four
4 KiB DiskANN sectors. The optional BFS cache is off to avoid double
budgeting. The PQ files always fit, including at 64 MiB. This benchmark
tests a common physical page size on macOS. Linux direct I/O with smaller
reads, different admission policies or a different graph can move the
crossovers.

**Initialization and I/O controls**

1. For each trial, create fresh APFS clones. Stage the fixed files and
   check all their pages are resident. Verify that the files behind the
   bounded reader have zero resident pages.
2. Initialize each bounded cache with evenly spaced pages throughout
   its file, up to capacity, without using any query IDs. Read this
   initial sample from the source inode and close it. Only the cloned
   files serve misses. During search, evict the least recently used page.
   One batch can reuse a page even at zero retained capacity.
3. Run the first 300 queries as warmup. Reset the cache counters, then
   time one pass over the other 700 queries. There is no timed repetition
   of those 700 queries within a process. Opening, initial population,
   warmup and recall calculations are excluded.
4. Use positioned reads with `F_NOCACHE` and read-ahead disabled. Compare
   miss bytes to the process disk-read delta from `proc_pid_rusage` and
   check the backing files again with `mincore` after the process exits.
   These counters measure reads attributed to the process by macOS.
   SSD-internal transfers are outside their scope.

The limit covers retained index payload. It excludes process code, LRU
metadata, allocator overhead, query workspace, temporary I/O buffers and
thread stacks. Process RSS includes touched mappings and can omit pages
in the system cache. The seed files can remain in the OS cache, but they
are unavailable to the timed reader. This isolates cache capacity on a
machine where the dataset fits in RAM. It does not impose a machine-wide
RAM cap or emulate all effects of a larger-than-RAM workload.

## Search settings and checks

The [CCNews fixture](ooc_rerank.md) has 495,328 normalized FP32 vectors
of dimension 768. The DiskANN input after its 8-byte header matched the
D2 staged vectors byte for byte by SHA-256
(`cf89640292bd66ab14a6a75214464977ce3e425d7f0583600f4d2ea3890da710`).
The D2 Ray build used automatic shuffle, 16 shards,
overlap three and 30 graph neighbors. Both exports reuse the same B3 graph.
DiskANN is Microsoft's [Rust implementation at b5030451](https://github.com/microsoft/DiskANN/tree/b5030451cabbba0bd66cc3f7155a0d99051317ce),
built at degree 64, list 100, full precision with 96-byte PQ search codes.
R64 was the faster of the two DiskANN graphs on cold positioned reads in
the previous experiment. Search settings are fixed from that experiment.
Concurrent construction produced a slightly different DiskANN graph
on this rebuild. The driver aborts if a rebuilt index misses 95% recall.

| Index | Fixed search parameters | Hits / 7,000 | Recall@10 |
|---|---|---:|---:|
| SQ4 | Candidate width 16, epsilon 0.115, rerank 12 | 6,695 | 95.64% |
| SQ8 | Candidate width 16, epsilon 0.080, rerank 10 | 6,679 | 95.41% |
| DiskANN R64 | Search list 38, beam 4, unlimited I/O count | 6,689 | 95.56% |

The native harness verifies ten distinct in-range IDs per answer. Every
limited trial must match the recall count and ordered ID checksum of an
unlimited mmap run on its own index. The three sweeps use descending,
ascending and shuffled budgets, with randomized engine order at each level.
Tables report the median of three processes per case. The CSV includes
min/max QPS, mean, p50, p95, p99, bytes, miss counts and peak process RSS.

## Reproduce

To validate the saved measurements and regenerate the CSV without
rebuilding the indexes, run the following with Python and NumPy.

```sh
python benchmarks/ooc_cache_budget.py --summarize --output benchmarks/ooc_cache_budget_results.jsonl
```

For a new sweep, start with the [DiskANN checkout, CCNews fixture, Python wheel and thread
settings](ooc_diskann.md#reproduce) on 16 KiB-page macOS/APFS. Use a new
`.data/ooc-ccnews/diskann-compare` directory. No host cache flush or
privileged memory pressure is required.

```sh
export CARGO_TARGET_DIR="$PWD/target/ccnews-compare"
export RUSTFLAGS="-C target-cpu=native" RAYON_NUM_THREADS=8
cargo build --release --locked --manifest-path benchmarks/diskann/Cargo.toml
export PYTHONPATH="$PWD/benchmarks:$PYTHONPATH"
python -c 'import ooc_diskann as b; b.ROOT.mkdir(); b.build(64)'
root=.data/ooc-ccnews/diskann-compare
RAYON_NUM_THREADS=1 python benchmarks/ooc_distributed.py ray "$root/d2" --shuffle --spill-stats > "$root/d2.json"
python benchmarks/ooc_diskann.py chain
python benchmarks/ooc_cache_budget.py
python benchmarks/ooc_cache_budget.py --summarize
# Optional, with matplotlib installed
python benchmarks/ooc_cache_budget_plot.py
```

The Rust harness builds under its own manifest. Run its cache tests with
`cargo test --release --locked --manifest-path benchmarks/diskann/Cargo.toml`.
The RINND reader parity test runs under
`cargo test --release -p rinnd-ooc --features bench-cache`.
