# B+ routing samples and physical row order on CCNews

**Keep B4's banded routing and try neighbor-chain row order first.** On
this CCNews graph, changing only the order increased warm mmap throughput
by **15.0% for SQ4** and **12.8% for SQ8**. With resident graph and codes,
cold FP32 rows and depth-4 reads, the gains were **38.7%** and **36.4%**.
Both precisions reached **95.84% recall@10** in chain order. The main
tradeoff was higher p95 latency when the entire index started cold.

### Isolating the two changes

The baseline uses Band routing and Original row order. Cover selects seeds
to cover more training neighborhoods. Chain places nearby rows together.
This table compares single-client QPS at fixed search parameters within
each precision. The [full matrix](#all-combinations) also tests uniform
sampling, routing over every row and placement in tree order.

| SQ | Change from baseline | Recall@10 | Warm mmap | Cold rows, depth 4 | Cold start, depth 4 |
|---|---|---:|---:|---:|---:|
| 4 | Baseline | 95.86% | 13,214 | 1,751 | 490 |
| 4 | Cover only | 95.90% | 13,990 | 1,774 | 495 |
| 4 | Chain only | 95.84% | 15,196 | 2,428 | 550 |
| 4 | Cover + Chain | 95.89% | 15,238 | 2,389 | 537 |
| 8 | Baseline | 95.84% | 14,255 | 1,833 | 324 |
| 8 | Cover only | 96.07% | 14,008 | 1,848 | 321 |
| 8 | Chain only | 95.84% | 16,076 | 2,499 | 340 |
| 8 | Cover + Chain | 96.07% | 16,146 | 2,481 | 338 |

Chain beat Original in **32 of 32** paired warm mmap comparisons and
**32 of 32** paired cold-row depth-4 comparisons. Each pair compares
the same selector, precision and sweep, taking the median of the four
ordinary passes for warm QPS. With Band, warm gains ranged from 11.7%
to 17.8% for SQ4 and 5.6% to 21.8% for SQ8. The headline percentages
compare medians across all passes. The pairing check matters because
host speed drifted over the run.

Cover improved held-out recall by 3 neighbors for SQ4 and 16 for SQ8
over Band in original order at common epsilon. Adding Cover to Chain
moved warm mmap throughput by less than 0.5% in either precision.
Full visited fewer rows but its larger routing tree did not deliver
a consistent throughput gain. Tree order gave smaller improvements
than Chain and barely reduced cold-row depth-4 traffic.

### Why the order helps

For a layout-only check, take exactly the same ten ground-truth IDs per
held-out query. Count distinct 16 KiB pages overlapped by their 3,072-byte
FP32 rows, including rows that cross page boundaries. Original needed
11.27 pages per query, Tree 10.68 and Chain **6.78**. Across all queries
these orders touched 7,531, 7,121 and 4,588 different pages respectively.
This check uses no search results or timing data and played no role in
constructing the orders.

In measured Band searches, Chain cut cold FP32 traffic by about 40% for
both precisions. Warm savings came from traversal as well as reranking.
The following table uses microseconds per query and MiB per 700-query
pass. Walk and rerank are medians from phase timers, so they need not
sum to the median end-to-end time.

| SQ | Cache and reader | Order | Mean µs | p95 µs | Walk µs | Rerank µs | Reads MiB | Peak RSS MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 4 | Warm mmap | Original | 75.6 | 174.1 | 68.8 | 7.2 | 0 | 387.9 |
| 4 | Warm mmap | Chain | 65.8 | 155.6 | 62.2 | 5.0 | 0 | 329.0 |
| 8 | Warm mmap | Original | 70.1 | 142.0 | 64.5 | 6.3 | 0 | 545.5 |
| 8 | Warm mmap | Chain | 62.2 | 132.2 | 56.2 | 4.0 | 0 | 492.0 |
| 4 | Cold rows, depth 4 | Original | 571.3 | 767.1 | 97.1 | 467.0 | 139.5 | 236.8 |
| 4 | Cold rows, depth 4 | Chain | 411.9 | 677.8 | 87.5 | 324.3 | 83.8 | 238.3 |
| 8 | Cold rows, depth 4 | Original | 545.5 | 797.6 | 115.3 | 427.4 | 117.6 | 418.2 |
| 8 | Cold rows, depth 4 | Chain | 400.3 | 680.5 | 104.8 | 295.3 | 70.8 | 414.8 |
| 4 | Cold start, depth 4 | Original | 2,040.4 | 2,454.6 | 1,570.3 | 469.8 | 369.9 | 236.8 |
| 4 | Cold start, depth 4 | Chain | 1,820.1 | 4,657.7 | 1,493.3 | 326.7 | 316.1 | 238.3 |
| 8 | Cold start, depth 4 | Original | 3,088.5 | 10,522.4 | 2,671.9 | 422.3 | 529.4 | 418.2 |
| 8 | Cold start, depth 4 | Chain | 2,944.1 | 12,618.4 | 2,637.0 | 304.9 | 483.8 | 414.8 |

With a cold start, traversal dominated. Band + Chain improved mean latency
but **increased p95 in all four sweeps for both precisions and both readers**.
With mmap, p95 rose from 3.43 to 5.33 ms for SQ4 and from 12.00 to
13.02 ms for SQ8. Services with a cold-start latency objective should
check this cost before adopting the layout.

### At individually calibrated settings

This second comparison reuses the B4 epsilon for Band. It allows each
selector to use its first qualifying calibration setting, so both routing
and search effort can change. Uniform failed the held-out floor at its
first settings. The table focuses on the Band baseline and the most
promising alternative for each precision.

| SQ | Routing | Order | ε | Recall@10 | Warm mmap QPS | Warm depth-4 QPS | Cold rows depth-4 QPS |
|---|---|---|---:|---:|---:|---:|---:|
| 4 | Band | Original | 0.115 | 95.71% | 13,386 | 8,922 | 1,858 |
| 4 | Band | Chain | 0.115 | 95.70% | 15,902 | 10,479 | 2,558 |
| 4 | Full | Chain | 0.115 | 95.60% | 15,902 | 10,386 | 2,533 |
| 8 | Band | Original | 0.080 | 95.44% | 15,066 | 9,759 | 1,955 |
| 8 | Band | Chain | 0.080 | 95.44% | 16,747 | 10,944 | 2,548 |
| 8 | Cover | Original | 0.075 | 95.36% | 15,797 | 10,166 | 1,954 |
| 8 | Cover | Chain | 0.075 | 95.36% | 17,712 | 11,286 | 2,641 |

SQ8 Cover + Chain had the highest calibrated warm throughput. It used
475.8 visits per query versus 502.8 for Band + Chain. At these different
epsilons it recovered six fewer held-out neighbors, leaving only 25 hits
above the floor. Confirm that tradeoff on more queries before adopting
the more expensive selector.

## All combinations

Single-client QPS at common epsilon. The two columns for each cache state
use the optional mmap reader and the default depth-4 reader, respectively.

| SQ | Routing | Order | Recall@10 | Warm mmap | Warm D4 | Cold rows mmap | Cold rows D4 | Cold start mmap | Cold start D4 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | Band | Original | 95.86% | 13,214 | 8,470 | 544 | 1,751 | 312 | 490 |
| 4 | Band | Chain | 95.84% | 15,196 | 9,797 | 926 | 2,428 | 399 | 550 |
| 4 | Band | Tree | 95.84% | 13,838 | 9,196 | 607 | 1,740 | 333 | 505 |
| 4 | Uniform | Original | 95.69% | 12,740 | 8,013 | 536 | 1,718 | 305 | 489 |
| 4 | Uniform | Chain | 95.67% | 15,159 | 9,209 | 912 | 2,459 | 411 | 549 |
| 4 | Uniform | Tree | 95.67% | 14,113 | 8,620 | 609 | 1,764 | 330 | 504 |
| 4 | Cover | Original | 95.90% | 13,990 | 7,939 | 546 | 1,774 | 312 | 495 |
| 4 | Cover | Chain | 95.89% | 15,238 | 9,985 | 939 | 2,389 | 409 | 537 |
| 4 | Cover | Tree | 95.89% | 14,143 | 8,936 | 603 | 1,725 | 329 | 520 |
| 4 | Full | Original | 95.73% | 13,155 | 8,336 | 538 | 1,758 | 296 | 454 |
| 4 | Full | Chain | 95.71% | 15,087 | 9,510 | 925 | 2,463 | 379 | 483 |
| 4 | Full | Tree | 95.71% | 13,635 | 9,178 | 603 | 1,807 | 312 | 474 |
| 8 | Band | Original | 95.84% | 14,255 | 8,751 | 619 | 1,833 | 245 | 324 |
| 8 | Band | Chain | 95.84% | 16,076 | 9,949 | 1,034 | 2,499 | 289 | 340 |
| 8 | Band | Tree | 95.84% | 14,371 | 9,743 | 700 | 1,877 | 261 | 336 |
| 8 | Uniform | Original | 95.56% | 14,157 | 9,135 | 621 | 1,848 | 243 | 317 |
| 8 | Uniform | Chain | 95.56% | 15,851 | 9,939 | 1,069 | 2,474 | 290 | 343 |
| 8 | Uniform | Tree | 95.56% | 15,042 | 9,492 | 706 | 1,789 | 254 | 340 |
| 8 | Cover | Original | 96.07% | 14,008 | 8,816 | 615 | 1,848 | 246 | 321 |
| 8 | Cover | Chain | 96.07% | 16,146 | 10,630 | 1,062 | 2,481 | 294 | 338 |
| 8 | Cover | Tree | 96.07% | 14,670 | 8,960 | 699 | 1,830 | 257 | 328 |
| 8 | Full | Original | 95.94% | 14,312 | 9,149 | 618 | 1,857 | 236 | 293 |
| 8 | Full | Chain | 95.94% | 16,240 | 10,621 | 1,052 | 2,565 | 276 | 318 |
| 8 | Full | Tree | 95.94% | 14,597 | 9,114 | 706 | 1,816 | 243 | 314 |

## What changed in the experiment

All 24 combinations used the [native B4 indexes](ooc_native.md) for
495,328 normalized 768-dimensional rows, with the same 4,718,469 directed
edges. Both SQ4 and SQ8 used direct normalized cosine. This experiment
only changes private fixtures in the CCNews example. It leaves native index
defaults and in-memory RINND unchanged.

The first three selectors each chose 49,635 seeds. The full reference used
every row of this same native graph. Coverage counts training rows that
were selected or had a selected neighbor among their 30 pre-pruning B3
neighbors. It measures access to a nearby seed, regardless of whether a
query actually routes to that seed.

| Routing | Selection | Coverage | Tree nodes | Selection ms | Tree ms |
|---|---|---:|---:|---:|---:|
| Band | Highest in-degree per equal-sized ID band, as in B4 | 99.14% | 3,237 | 0.8 | 90 |
| Uniform | Random without replacement, seed 42 | 96.06% | 3,189 | 4.6 | 81 |
| Cover | Greedily maximize additional rows covered | 100% | 3,245 | 401 | 89 |
| Full | All 495,328 rows | 100% | 32,077 | 0.3 | 986 |

Each tree used the same hub builder, leaf size 48 and in-degree votes capped
at 256. The Band routing files matched the B4 CRCs. Full added 88.2 MiB
of mapped routing data over Band. These preparation times are single
observations excluding sample gathering and file publication. The example
materializes CCNews in memory to build the references and peaked at 3.44 GiB
RSS for the entire planner. The production B4 memory budget does not apply
to this experimental planner.

Each selector ran with all three physical orders.

- **Original** keeps B4 row IDs and needs no translation.
- **Chain** follows the nearest unplaced B3 neighbor until stuck, then
  restarts at the lowest remaining logical ID. Computing and writing the
  permutation took 56 ms.
- **Tree** uses the Full tree's leaf order, fixed across all selectors.
  Deriving it from each sample separately would mix the two effects.

Each permutation moves the existing FP32 rows, quantized codes and CSR rows
together. It remaps edge targets and routing seeds, preserving logical
neighbor order, tree planes and code calibration. The driver checks row
bytes and edge remapping, then verifies the files with the Rust reader.
Translation back to logical IDs is timed and uses a 1.89 MiB mapped i32
array on CCNews. A production implementation would need wide IDs and
bounded-memory permutation and publication.

Physical IDs break ties in the search heaps. Ranked candidate checksums
can therefore change with layout. At fixed routing and epsilon the primary
runs differed by at most one hit out of 7,000 for SQ4 and zero hits for SQ8.
Within each variant and setting, the checksums of ordered logical IDs,
ID sets and FP32 scores matched across cache states, rerankers and sweeps.

## Recall and search settings

The first 300 queries selected the first epsilon with at least 2,850 of
3,000 hits in original order. The grid started at 0.100 for SQ4 and 0.075
for SQ8, with increments of 0.005. All measurements used the remaining
700 queries, k = 10, 16 candidates and exact reranking of 12 rows for SQ4
or 10 for SQ8. The target was at least 6,650 of 7,000 held-out neighbors.
The primary comparison used the largest calibration epsilon per precision
to hold the search parameter fixed. Every combination passed at those
settings. The tables give measured recall without interpolation.

| SQ | Routing | First passing ε | Held-out recall there | Common ε | Held-out recall at common ε | Visits/query at common ε |
|---|---|---:|---:|---:|---:|---:|
| 4 | Band | 0.115 | 95.71% | 0.120 | 95.86% | 817.7 |
| 4 | Uniform | 0.100 | **94.73%** | 0.120 | 95.69% | 822.6 |
| 4 | Cover | 0.120 | 95.90% | 0.120 | 95.90% | 820.9 |
| 4 | Full | 0.115 | 95.61% | 0.120 | 95.73% | 799.5 |
| 8 | Band | 0.080 | 95.44% | 0.085 | 95.84% | 531.9 |
| 8 | Uniform | 0.075 | **94.67%** | 0.085 | 95.56% | 534.2 |
| 8 | Cover | 0.075 | 95.36% | 0.085 | 96.07% | 532.9 |
| 8 | Full | 0.085 | 95.94% | 0.085 | 95.94% | 509.6 |

The table uses original order. Uniform missed the recall floor on the
holdout at both of its initial settings. Those two settings are recorded
in the audit and excluded from the throughput comparison. The CSV includes
additional runs at the individual settings for qualifying variants where
they differ from the common setting.

## Measurement and reproduction

One client on an Apple M2 Max with 64 GiB RAM, macOS/APFS and 16 KiB
pages ran four sweeps. Each pair used a fresh random order of treatments
and its reverse. Each worker opened its own APFS clones. The driver used
`mincore` to confirm that all pages of each warm component were resident
and no pages of cold components were resident before open.

- **Warm** covers all files. Each worker primed the workspace with all
  held-out queries, then ran four ordinary passes and a separate profiled
  pass. The harness also primes 64 calibration queries before each warm
  pass. Warm searches recorded zero OS read bytes.
- **Cold rows** starts with resident search files and cold FP32 rows.
- **Cold start** starts with all index files cold. Opening the index
  touches some metadata and routing data before query timing begins.

Every cold pass started on fresh files and could warm over 700 queries.
The device cache was uncontrolled. Read traffic is the operating system's
per-process counter over a pass. RSS includes mapped pages. Staging,
index open, workspace creation and recall scoring are excluded. Cold
passes include phase timers. Numbers are medians of per-pass metrics
across 16 ordinary warm or four cold passes. Warm phase times come from
four additional passes. Small differences on this shared host are
inconclusive. All passes were retained. In particular, SQ8 Cover + Chain
had one cold-row mmap pass at 110 QPS versus 1,042–1,089 QPS in the other
three, and one cold-start depth-4 pass at 159 QPS versus 329–357 QPS.

The [raw runs](ooc_bplus_results.jsonl) include calibration, audits, cache
checks and profiles. The [summary CSV](ooc_bplus_summary.csv) includes
per-variant recall, visits, latency, QPS, traversal, reranking, reads and
peak RSS. Depth 0 means mmap and depth 4 means four concurrent positioned
reads. In the CSV, `first` means cold start and `calibrated` denotes the
additional per-selector runs.

To check and summarize the archived results, run from the repository root
with Python and NumPy.

```sh
python benchmarks/ooc_bplus.py > /tmp/bplus.csv
```

To collect new measurements on macOS/APFS, use the [CCNews fixture](ooc_rerank.md#reproduction)
and the local `rinnd_ooc` wheel. Supply the [B4 directory](ooc_native.md#reproduction)
containing `work/global`, `native-sq4/index` and `native-sq8/index`.
The example and its private index reader require `bench-traversal`.
Use a fresh results path. The driver removes its scratch clones on exit.

```sh
cargo build --release --locked -p rinnd-ooc --example ccnews --features bench-traversal
RAYON_NUM_THREADS=8 python benchmarks/ooc_bplus.py --collect .data/ooc-ccnews \
    --b4 .data/ooc-ccnews/b4 --results /tmp/bplus.jsonl > /tmp/bplus-new.csv
```
