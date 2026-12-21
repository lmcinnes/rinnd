# D2 global search versus DiskANN on CCNews

**RINND led on warm search. DiskANN used less process memory with buffered
positioned reads and had a much shorter cold tail than lazy SQ8.** The
default-order D2 exports delivered 1.99× (SQ4) and 2.14× (SQ8) the
single-caller throughput of the faster DiskANN mmap configuration.
Neighbor-chain order plus service prewarming cut the time from cold open
through 700 answers to 310–340 ms, versus 1,496 ms for DiskANN's fastest
end-to-end cold configuration.

These results apply to one M2 Max, 64 GiB RAM, 16 KiB pages and local APFS.
The entire corpus fits in memory. The [macOS reader limitation](#diskann-reader-and-platform)
is important. This experiment measures a warm working set and the transition
from cold files. It leaves sustained SSD search with a dataset larger than
RAM and Linux native asynchronous I/O unmeasured.

The [cache budget follow-up](ooc_cache_budget.md) uses explicit page
limits and uncached reads on this same machine to isolate the effect of
shrinking index memory.

[Summary CSV](ooc_diskann_summary.csv) · [Raw builds, recall curves and search trials](ooc_diskann_results.jsonl)
· [Driver](ooc_diskann.py) · [Native harness](diskann/main.rs)

## Warm search

Medians of three fresh processes per case. All files were page-resident.
Both engines accessed full vectors via mmap in this table. The single-caller
QPS range shows the minimum and maximum of the three trials. Latencies are
in microseconds. RSS is the single-caller process high-water mark in MiB.

| Index | Recall@10 | QPS | QPS range | p50 | p95 | 8 callers QPS | RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| DiskANN R32 | 95.44% | 6,984 | 6,834–7,065 | 140 | 189 | 48,972 | 714 |
| DiskANN R64 | 95.50% | 6,415 | 6,208–6,435 | 155 | 209 | 43,256 | 617 |
| D2 SQ4 original | 95.66% | 13,876 | 13,392–14,251 | 59 | 160 | 105,459 | 435 |
| D2 SQ8 original | 95.41% | 14,956 | 14,118–15,906 | 58 | 127 | 119,043 | 586 |
| D2 SQ4 chain | 95.64% | 16,116 | 15,526–16,755 | 49 | 143 | 125,584 | 361 |
| D2 SQ8 chain | 95.41% | 17,689 | 16,944–17,905 | 48 | 114 | 129,917 | 523 |

The gap narrows with positioned reads. RINND's default depth-4 pool
improves overlap on cold FP32 reads but adds work for already cached rows.
The DiskANN positioned reader issues one synchronous read per sector at
beam one. The stock macOS control uses a private copy of the disk graph.

| Warm reader | QPS | p95 µs | 8 callers QPS | Peak RSS MiB |
|---|---:|---:|---:|---:|
| DiskANN R32 positioned | 6,103 | 206 | 20,247 | 56 |
| DiskANN R64 positioned | 5,648 | 228 | 23,555 | 56 |
| DiskANN R32 stock RAM | 7,505 | 168 | — | 1,991 |
| DiskANN R64 stock RAM | 6,813 | 189 | — | 1,991 |
| D2 SQ4 original depth 4 | 8,077 | 229 | 36,657 | 241 |
| D2 SQ8 original depth 4 | 8,768 | 187 | 39,882 | 422 |

Process RSS includes touched mappings. Buffered reads can leave substantial
data in the OS page cache outside process RSS. A 56 MiB process does not
mean the workload ran in a 56 MiB system cache. For this dataset, the
DiskANN PQ codes and pivots occupy about 46 MiB. RINND's original-order
search files including the graph occupy about 231 MiB for SQ4 and 413 MiB
for SQ8, before FP32 reranking. This is a meaningful scaling difference.

## Cold search

All index files started at zero resident pages. No queries were run before
measurement. Depth four means parallel sector reads within DiskANN beam
four and the production depth-4 FP32 pool for RINND. RINND always maps
the graph and scalar codes. Ready and total times are ms. QPS and p95
exclude opening. Total includes opening and all 700 queries. Reads are
macOS process disk-read deltas in MiB for open and search, respectively.

| Index | Ready | QPS | p95 ms | p99 ms | Total | Reads MiB | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| DiskANN R32 | 9 | 397 | 3.09 | 3.79 | 1,774 | 46 + 499 | 57 |
| DiskANN R64 | 9 | 471 | 2.55 | 2.84 | 1,496 | 46 + 419 | 57 |
| DiskANN R32 cached | 1,457 | 517 | 2.41 | 2.93 | 2,811 | 772 + 292 | 232 |
| DiskANN R64 cached | 1,475 | 593 | 2.10 | 2.37 | 2,650 | 774 + 246 | 240 |
| D2 SQ4 original lazy | 2 | 527 | 2.02 | 22.24 | 1,330 | <1 + 370 | 240 |
| D2 SQ8 original lazy | 3 | 331 | 11.89 | 59.92 | 2,120 | <1 + 529 | 421 |
| D2 SQ4 original service | 48 | 1,908 | 0.67 | 1.07 | 415 | 231 + 140 | 241 |
| D2 SQ8 original service | 83 | 1,974 | 0.71 | 1.15 | 437 | 413 + 118 | 421 |
| D2 SQ4 chain service | 50 | 2,694 | 0.60 | 0.81 | 310 | 235 + 83 | 243 |
| D2 SQ8 chain service | 85 | 2,749 | 0.60 | 0.83 | 340 | 416 + 70 | 420 |

- **Cold tail.** Lazy SQ4 had higher QPS than uncached R64 but much worse
  p99. Lazy SQ8 was 30% behind R64 on QPS and 4.7× slower at p95.
  A 512 MiB service allowance let both D2 indexes warm graph and codes
  before serving. The FP32 store remained cold.
- **Comparable RSS.** The 55,000-node breadth-first DiskANN cache brought
  R64 close to chain SQ4 in process memory. Its extra startup I/O outweighed
  the savings over 700 requests. The uncached R64 build needed about
  50.6 vertex requests per query versus 62.3 for R32. RINND traverses
  mapped scalar codes and reranks only 12 or 10 full vectors.
- **Sensitivity.** With lazy mmap throughout, cold QPS was 168/192 for
  R32/R64 and 312/243 for original SQ4/SQ8. Serial positioned reads on R64
  reached 246 QPS. The comparison above uses the faster parallel readers.

## Build and storage

Each index was built once from the same ordered, normalized 495,328 × 768
FP32 training set. The SHA-256 of the DiskANN input after its eight-byte
header matched the staged D2 vectors. D2 used the [optimized Ray shuffle](ooc_shuffle_memory.md),
two four-thread shard jobs, 16 partitions with overlap three, 30 neighbors
and build width 60. It rebuilt the same graph checksums with zero spill.
DiskANN used eight threads, full-precision Vamana construction, build list
100, an 8 GiB budget, seed 42 for PQ training and medoid sampling, 96
PQ chunks and 4 KiB sectors. The R32 and R64 graphs fit one node per sector.

| Build | Time s | Build memory GiB | Published GiB |
|---|---:|---|---:|
| DiskANN R32 | 73.84 | 1.79 process peak | 1.935 |
| DiskANN R64 | 130.17 | 1.97 process peak | 1.935 |
| D2 Ray to original SQ4 | 68.79 | 3.57 driver, 11.32 summed tree | 1.643 |
| D2 original SQ8 export | +4.65 | reused graph | 1.820 |
| D2 chain SQ4 / SQ8 exports | +5.24 / +4.81 | reused graph | 1.647 / 1.824 |

D2 time includes input staging, excludes 4.32 s of scheduler startup and
uses the existing Python release wheel. Its 200 ms process-tree samples
can double-count shared pages. DiskANN ran as a single native process with
a prepared binary input, excluding the initial format conversion. These
are contextual build observations. Search uses the same native binary for
both engines and runs after Ray shutdown.

## Recall and measurement protocol

We used the [CCNews fixture](ooc_rerank.md) and exact top-10 IDs. Squared
L2 and cosine induce the same ranking on these unit vectors. D2 reused the
prior calibration settings, width 16 and epsilon 0.115/0.080 with 12/10
reranks for SQ4/SQ8. DiskANN used unfiltered graph search with unlimited
I/O. We swept even list sizes 16 through 52 at beams one and four.

**The main comparison matches observed recall on the last 700 queries.**
The first 300 calibration queries alone slightly undershot the 95% goal
on evaluation. The table shows both outcomes. For each graph and beam,
we used the list closest to 95.5% among evaluation points at or above
95%. This is a descriptive comparison along a measured recall curve.
It is not a blind estimate of recall on new data.

| Graph / beam | First list reaching 95% on calibration | Evaluation recall there | Matched list | Matched hits / 7,000 | Recall |
|---|---:|---:|---:|---:|---:|
| R32 / 1 | 40 | 94.66% | 48 | 6,681 | 95.44% |
| R32 / 4 | 40 | 94.77% | 46 | 6,688 | 95.54% |
| R64 / 1 | 36 | 94.84% | 40 | 6,685 | 95.50% |
| R64 / 4 | 36 | 94.99% | 38 | 6,680 | 95.43% |

We queried 39 configurations three times each in randomized order within
each group. Every timed trial used a fresh process. Warm trials first
verified full page residency, then ran the 300 calibration queries as
warmup. Timed warm searches recorded zero disk-read bytes. They timed
three passes of 700 queries for a single caller and
eight passes for eight callers. Cold trials used fresh APFS clones checked
by `mincore` and timed one pass. The first 700 requests progressively warm
the cache. Cold results are not per-request eviction measurements.

The harness uses the same scheduling and wall clock for both engines,
checks result counts, uniqueness, ID bounds and repeated results, and
scores recall after timing. Ordered-ID checksums matched across reader,
cache and concurrency choices for each graph and search configuration.
DiskANN's `total_io_operations` counts requested vertices before node-cache
hits, reported as `mean_vertex_requests`. Actual process disk bytes use
`proc_pid_rusage`. The CSV includes min/max QPS, independent medians and
the median of startup plus query time for cold runs.

## DiskANN reader and platform

We used [Microsoft DiskANN 0.64.0](https://github.com/microsoft/DiskANN/tree/b5030451cabbba0bd66cc3f7155a0d99051317ce)
without editing upstream. Its [macOS factory](https://github.com/microsoft/DiskANN/blob/b5030451cabbba0bd66cc3f7155a0d99051317ce/diskann-disk/src/search/provider/aligned_file_reader/factory/file.rs)
uses a [reader that copies the file into RAM](https://github.com/microsoft/DiskANN/blob/b5030451cabbba0bd66cc3f7155a0d99051317ce/diskann-disk/src/search/provider/aligned_file_reader/reader/storage_provider.rs).
The [benchmark-only adapter](diskann/reader.rs) implements its public reader
traits with a read-only file mapping or buffered positioned reads. A
four-thread pool serves multi-sector batches in parallel. The same upstream
builder, PQ distance computation, traversal, node cache and result ordering
are used throughout. The Linux `io_uring` path and legacy C++ implementation
were not tested.

## Reproduce

Use a fresh `.data/ooc-ccnews/diskann-compare` directory on macOS/APFS,
the [D2 environment](ooc_shuffle_memory.md#reproduce), Python 3.12 and
Rust 1.100.1. Allow 16 GiB of scratch space. The benchmark has an isolated
Cargo workspace. It adds no dependencies to either RINND library.

```sh
git clone https://github.com/microsoft/DiskANN.git target/diskann-upstream
git -C target/diskann-upstream checkout --detach b5030451cabbba0bd66cc3f7155a0d99051317ce
export CARGO_TARGET_DIR="$PWD/target/ccnews-compare"
export RUSTFLAGS="-C target-cpu=native"
cargo build --release --locked --manifest-path benchmarks/diskann/Cargo.toml
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export RAY_USAGE_STATS_ENABLED=0 RAY_DATA_DISABLE_PROGRESS_BARS=1
export RAYON_NUM_THREADS=8
python benchmarks/ooc_diskann.py build
root=.data/ooc-ccnews/diskann-compare
RAYON_NUM_THREADS=1 python benchmarks/ooc_distributed.py ray "$root/d2" --shuffle --spill-stats > "$root/d2.json"
python benchmarks/ooc_diskann.py chain
python benchmarks/ooc_diskann.py curve
python benchmarks/ooc_diskann.py run
python benchmarks/ooc_diskann.py extra
python benchmarks/ooc_diskann.py summarize
```

The last command regenerates the tracked CSV and JSONL. Concurrent graph
construction can vary, so each reproduction selects its own curve points.
