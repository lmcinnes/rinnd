# Native streaming partitioning on CCNews

This report describes the original B1 implementation. See the
[follow-up benchmark](ooc_partition_speed.md) for current runtimes and
the comparison against the original build.

The native file reader partitioned 495,328 vectors in **4.51 seconds** at
**76 MiB peak process RSS**. PyNNDescent took **3.31 seconds** at **3,521 MiB**.
Native partitioning kept 99.58% of sampled exact top-30 training neighbors
together in at least one shard, compared with 99.51% for PyNNDescent.
Both implementations wrote exactly three memberships per row.

This is a comparison of partitioning through shard publication. Graph
construction, graph merging, query traversal and reranking are outside the
measurement. The coverage figures measure routing quality before building a
graph. They cannot predict global search recall.

## Time and memory

Each row gives the arithmetic mean of three independent runs, one each with
seeds 42, 43 and 44. Throughput divides the input row count by mean elapsed
time. Peak RSS includes the interpreter, libraries and resident mapped pages.

| Implementation and input | Time (s) | Range (s) | Input rows/s | Peak RSS (MiB) | Output (GiB) |
|---|---:|---:|---:|---:|---:|
| rinnd-ooc, streamed file | 4.513 | 4.436–4.599 | 109,749 | 76.2 | 4.268 |
| rinnd-ooc, NumPy memmap | 3.975 | 3.844–4.053 | 124,621 | 1,527.3 | 4.268 |
| PyNNDescent, NumPy memmap | 3.305 | 3.278–3.319 | 149,867 | 3,520.8 | 4.268 |

The native file reader took 36.6% longer than PyNNDescent. With the same
memmap input, the native implementation took 20.3% longer and used 56.6%
less peak RSS. The 1,451 MiB input mapping accounts for most of the
difference between the two native modes. Pre-run peak RSS averaged 31.6 MiB
for the native workers and 247.8 MiB for the PyNNDescent workers. OS file
cache outside the process is excluded. The corpus fits in RAM on this machine.

The native 64 MiB workspace plan reserved a conservative 63.14 MiB for owned
arrays, including blocks of 8,192 rows. The PyNNDescent row cap controls shard
size, while PyNNDescent manages its own sampling and write buffers. Both
implementations use the same row cap. Only rinnd-ooc takes an additional
workspace byte limit. Native output includes checksums, file syncs and atomic
checkpoints. The reference uses its usual phase markers and append buffers.
Output bytes count logical file lengths. The native writer appends directly
to the shard files, with just the next small manifest staged during publication.

### Native phase times

| Input | Validate and open (s) | Train (s) | Balance (s) | Assign and count (s) | Write shards (s) |
|---|---:|---:|---:|---:|---:|
| Streamed file | 0.871 | 0.369 | 0.732 | 0.293 | 2.228 |
| NumPy memmap | 0.848 | 0.177 | 0.597 | 0.164 | 2.170 |

Validation and writing accounted for 69% of streamed wall time. The first
stage includes the ordered SHA-256 input hash and row validation. Assignment
writes all labels and checks the full shard counts before materialization.
The last stage includes a second ordered scan, grouping, checksums and durable
checkpoints. Phase totals omit small costs such as publishing the router.

## Capacity and neighbor coverage

All runs wrote 1,485,984 memberships across 16 shards with a mean of 92,874
rows per shard. Both implementations applied a 10% headroom target to the
130,000-row cap. Sample fitting targets 117,000 rows per shard at most.
Actual counts can exceed that soft target.

| Implementation | Seed | Smallest | Largest | Size CV | Training top 30 shared | Held-out top 10 covered by three probes |
|---|---:|---:|---:|---:|---:|---:|
| rinnd-ooc | 42 | 981 | 117,597 | 0.407 | 99.56% | 99.54% |
| PyNNDescent | 42 | 475 | 117,206 | 0.339 | 99.55% | 99.60% |
| rinnd-ooc | 43 | 5,194 | 117,496 | 0.328 | 99.65% | 99.56% |
| PyNNDescent | 43 | 47,488 | 117,413 | 0.203 | 99.41% | 99.50% |
| rinnd-ooc | 44 | 22,530 | 118,129 | 0.326 | 99.52% | 99.34% |
| PyNNDescent | 44 | 15 | 117,464 | 0.322 | 99.57% | 99.53% |

The largest native shard had 11,871 rows to spare under the hard limit.
Native shard sizes varied more across the 16 clusters in all three runs.
The coefficient of variation (population standard deviation divided by mean)
averaged 0.353 for native and 0.288 for PyNNDescent. Offset training penalizes
overloaded clusters and permits very small ones. Scheduling shard builds by
actual size will matter for the next stage.

| Mean fraction of exact neighbors covered | rinnd-ooc | PyNNDescent |
|---|---:|---:|
| Training top 10 sharing a shard | 99.72% | 99.68% |
| Training top 30 sharing a shard | 99.58% | 99.51% |
| Held-out top 10 in one probed shard | 95.08% | 94.48% |
| Held-out top 10 in three probed shards | 99.48% | 99.54% |

Training coverage uses 1,000 randomly sampled training rows (seed 2026),
exhaustive blocked FP32 squared-L2 comparisons against the entire corpus and
self exclusion. A pair counts if the two stored membership lists intersect.
This bounds recall for a graph assembled solely from within-shard candidates
on those rows. Held-out coverage uses the same 700 evaluation queries and
7,000 external truth IDs as the search benchmarks. A hit requires the true
neighbor to appear in one of the query's lowest-cost clusters under squared
L2 plus offset. No within-shard search is run. The seeds match across
implementations, but their random number generators and sampled IDs differ.
Three runs provide limited evidence for small coverage differences.

## Recovery and correctness

- At seed 42, reducing the native workspace to 32 MiB reduced the block size
  to 2,925 rows, retained all 100,000 balancing rows and gave 50.8 MiB peak
  RSS in 4.496 s. The partition was identical to the 64 MiB build.
- A separate worker was killed during native shard writing. The next process
  verified and resumed from 196,608 committed input rows, skipped training,
  balancing and assignment, and finished in 2.329 s. Verification took
  0.996 s. This measures restart through completion, excluding work before
  the interruption.
- Every run checked all labels for range and uniqueness, checked every sorted
  shard ID against membership, and compared every stored vector byte with
  its input row. Native file and memmap builds at each seed had matching
  SHA-256 digests over centers, offsets, labels, IDs and vectors. The smaller
  budget and interrupted runs matched the clean seed-42 digest as well.

## Reproduce

Use the [CCNews fixture](ooc_rerank.md), the separate release wheel and a
PyNNDescent checkout at revision `e8db8ee`. Run from the repository root.

```sh
python -m pip install ./crates/rinnd-ooc
PYTHONPATH=../pynndescent python benchmarks/ooc_partition.py .data/ooc-ccnews \
    --interrupt > benchmarks/ooc_partition_results.jsonl
```

The [driver](ooc_partition.py) rotates run order, uses a fresh process and
temporary output directory per case, and warms PyNNDescent's Numba kernels
before timing. Its executor stops the real local builder at the first phase 3
task after checking the phase 2b marker. Wall time starts after imports and
input setup and includes validation, model training and all partition writes.
Quality checks, digest comparisons and cleanup run afterward. Input pages
were warm from the exhaustive scan. Each native worker uses eight Rayon
threads. The PyNNDescent worker requests eight jobs and sets Numba and BLAS
thread limits to eight.

The [raw results](ooc_partition_results.jsonl) were collected on an Apple
Silicon Mac with 64 GiB RAM, Rust 1.100.1, Python 3.12.13, NumPy 2.5.5 and
Numba 0.68.1. Input was the normalized 495,328 × 768 CCNews FP32 file.
Both routers used squared L2, two e-means epochs, mass revival and 100,000
training rows. The input hash matched the original PyNNDescent build.
