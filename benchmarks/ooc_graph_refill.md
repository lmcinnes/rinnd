# Batched versus continuously refilled graph reads on CCNews

**Use depth-two batches at 64 MiB.** They improved throughput over serial
paging by 24% for PQ64 and 43% for PQ96. Continuous refill was slightly
slower for PQ64. It gained 0.7% throughput for PQ96 while adding 12.4%
more disk traffic. DiskANN still served about twice as many queries per
second as the fastest RINND configuration.

![Throughput, tail latency and disk reads by graph scheduling policy](ooc_graph_refill.png)

[Summary CSV](ooc_graph_refill_summary.csv) · [Raw trials](ooc_graph_refill_results.jsonl) ·
[Driver](ooc_graph_depth.py) · [Public Rust and Python APIs](../crates/rinnd-ooc/README.md#paged-global-csr)

## Results

All 35 trials matched their reference hit counts and ordered ID checksums.
PQ64 reached 95.37% recall@10 (6,676/7,000), PQ96 reached 95.57%
(6,690/7,000), and DiskANN reached 95.56% (6,689/7,000).
Both depth-two variants reached two simultaneous positioned reads in
every timed process. Reported times are in milliseconds.

| Index | Graph reads | QPS | p50 | p95 | Mean walk | Mean rerank | KiB/query | Peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PQ64 | Serial | 164.8 | 5.96 | 9.56 | 3.63 | 2.43 | 1,620 | 78.1 |
| PQ64 | Batch | 203.8 | 4.84 | 7.37 | 2.49 | 2.41 | 1,653 | 78.3 |
| PQ64 | Refill | 200.5 | 4.83 | 7.57 | 2.56 | 2.42 | 1,723 | 78.4 |
| PQ96 | Serial | 144.6 | 6.57 | 12.29 | 5.89 | 1.02 | 1,281 | 77.6 |
| PQ96 | Batch | 207.3 | 4.67 | 8.36 | 3.84 | 0.99 | 1,343 | 77.8 |
| PQ96 | Refill | 208.7 | 4.58 | 8.37 | 3.80 | 1.00 | 1,509 | 76.8 |
| DiskANN | — | 416.4 | 2.38 | 2.81 | — | — | 732 | 75.7 |

- **PQ64** had the lowest RINND p95 with batches. They won all five
  paired comparisons against refill on throughput and p95, with 70 KiB
  fewer reads per query. The mean walk and FP32 rerank each cost about
  2.5 ms.
- **PQ96** used the fewest bytes among the concurrent configurations
  with batches. Refill increased median throughput from 207.3 to 208.7
  queries/s. The p95 changed by 0.01 ms, and read volume increased
  by 166 KiB/query.
- **DiskANN** combined neighbor and vector reads in 732 KiB/query.
  Its p95 was 2.81 ms, compared with 7.37 ms for the best RINND tail
  latency. Peak RSS exceeded the cache budget by at most 14.6 MiB
  across all configurations.

## Why keeping both slots busy had limited benefit

Graph read counts below are per query. A demand read starts a fresh
read for a requested page. A join waits on a prediction already in flight
and adds no disk read. A first use counts the first demand for an admitted
speculative page before eviction, including joins. A refill replaces a
completed request while a second one is still outstanding.

| Index | Mode | Demand reads | Speculative reads | First uses | Joins | Refills |
|---|---|---:|---:|---:|---:|---:|
| PQ64 | Batch | 17.60 | 16.38 | 15.22 | — | — |
| PQ64 | Refill | 10.57 | 27.77 | 23.94 | 7.42 | 31.13 |
| PQ96 | Batch | 28.48 | 27.63 | 24.45 | — | — |
| PQ96 | Refill | 15.40 | 51.12 | 38.76 | 16.57 | 63.11 |

The walk issued fewer new demand reads with continuous refill, yet it
often still had to wait for a pending page. PQ96 issued 23.5 additional
speculative reads per query to save 13.1 demand reads. The total number
of graph pages read grew by about 19%. FP32 page requests, misses and
bytes matched for all three schedules within each PQ width. The macOS
process read counter matched graph and payload bytes in all 35 processes
after rounding final partial reads to 4 KiB filesystem blocks.

## How the two schedules differ

Both have two graph read slots per query, 64-bit CSR, a shared LRU and
the same selection rule. They look at up to 32 frontier entries in score
order, skipping duplicates, resident pages and vertices outside the
distance bound. Only traversal chooses which vertex to expand next.

- **[Batched](../crates/rinnd-ooc/src/search/paged/ahead.rs).** A demand miss
  triggers a read of that page and at most one predicted page. Wait for
  the batch and insert both pages into the LRU. This is the new opt-in
  `graph_read_depth=2` path. Serial paging remains the default.
- **[Continuous](../crates/rinnd-ooc/src/search/paged/refill.rs).** Submit
  reads independently to a two-thread pool. Process completions at page
  requests and while waiting. Refill free slots from the frontier, including
  on cache hits and just before scoring. If a page is already pending,
  join its read. If a new demand supersedes both predictions, wait for the
  first free slot. While blocked on a demand, limit additional predictions
  against that unchanged frontier to two. Drain pending reads on success
  and error before returning from traversal. This includes the drain time
  and bytes in the measurement. This variant requires `bench-cache`.

Both use the same cache space for speculative and demand pages. Batched
reads charge two aligned pages to the search workspace. Continuous refill
uses two worker buffers and a third page for the traversal thread.
The cache limit covers retained index payload. It excludes workspace,
I/O buffers, thread stacks and bookkeeping.

## Measurement and verification

- We rebuilt the D2 Ray graph on 495,328 normalized 768-dimensional
  CCNews vectors and prepared neighbor-chain PQ64 and PQ96 exports.
  Their shared graph, routing, ID and row components matched by length
  and CRC. The SHA-256 of DiskANN's input after the header matched the
  D2 source and both exported manifests.
- The [64 MiB harness](ooc_paged.md#what-the-cache-budget-includes)
  ran on a 64 GiB M2 Max, macOS and APFS. Codes and offsets were
  resident. PQ64 had 990 adjacency pages and PQ96 had 22, with 16 KiB
  per page. The depth-four FP32 reader retained no pages across batches.
  The limited files had zero OS-resident pages before and after each
  run. Host-wide memory pressure and Linux I/O were outside this test.
- The fresh [DiskANN R64 comparison](ooc_graph_depth.md#controls)
  uses the same macOS adapter, 96-byte codes, build list 100, search
  list 38, beam 4 and no BFS cache. DiskANN caches combined graph and
  vector sectors. The RINND candidate and rerank widths were 160/112
  for PQ64 and 128/44 for PQ96, with zero epsilon. We reused the
  [previous tuning](ooc_pq.md#controls-and-limits), which included
  these evaluation queries.
- Each pass shuffled seven configurations. A fresh process ran one
  caller through 300 warmup queries and 700 timed queries. Each cell
  is the median of five processes. Stage times are per-process means
  before taking medians. Open, prefill and warmup costs are excluded.
  The chart divides graph read bytes by the share of demand and
  speculative page fills.
- The driver checks hit counts and ordered top-10 checksums against
  unrestricted mmap search. For each PQ width, candidate checksums,
  graph page requests and all FP32 counters must match serial search.
  The harness checks in-flight calls around positioned reads. This
  measures software concurrency independently of SSD queue occupancy.
- In an independent check, the ordinary Python wheel with
  `graph_read_depth=2` reached two overlapping reads on both PQ indexes
  and returned exactly the same IDs and distances as mapped graph
  traversal on all 700 timed queries.

## Reproduce

Use the [depth experiment setup](ooc_graph_depth.md#reproduce) to build
the current Rust harness, D2 Ray merge, both PQ exports and DiskANN.
Run the following in place of the original depth sweep.

```sh
python benchmarks/ooc_graph_depth.py --refill
python benchmarks/ooc_graph_depth.py --refill --summarize
python benchmarks/ooc_graph_depth_plot.py --refill
```

To check the saved measurements without rebuilding, run

```sh
python benchmarks/ooc_graph_depth.py --refill --summarize --output benchmarks/ooc_graph_refill_results.jsonl
```

The plot requires Matplotlib. Run the Rust reader tests with
`cargo test --release -p rinnd-ooc --features bench-cache paged::`.
