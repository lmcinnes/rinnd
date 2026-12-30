# CCNews global graph merge

The native B3 merge reached **99.49% graph recall@30** and PyNNDescent
reached **99.46%** on the same 1,000 training rows. The difference was
eight neighbors out of 30,000. With identical input candidates both mergers
reached 99.49% and returned identical sorted FP32 distances across all
495,328 rows.

With a 64 MiB workspace, the native merge took **390.5 ms cold** and
**272.8 ms warm**. PyNNDescent's default merge took **665.2 ms cold**
and **220.9 ms warm**. The native implementation took 41.3% less time
cold and 23.5% more time warm. It used substantially less process memory,
while its 64-bit neighbor IDs increased disk traffic.

## Recall

| Shard graphs | Merge implementation | Recall@10 | Recall@30 |
|---|---|---:|---:|
| Native B2 | rinnd-ooc | 9,963 / 10,000 (99.63%) | 29,847 / 30,000 (99.49%) |
| PyNNDescent | PyNNDescent phase 4 | 9,965 / 10,000 (99.65%) | 29,839 / 30,000 (99.46%) |
| Native B2 | PyNNDescent phase 4 | 9,963 / 10,000 (99.63%) | 29,847 / 30,000 (99.49%) |

The driver chose 1,000 distinct training rows with NumPy seed 2026, as in
the [partition coverage check](ooc_partition.md). For each probe it computed
exhaustive squared L2 distances to all CCNews training rows in FP64 blocks,
excluding self. A neighbor counts if its recomputed score is at or below
the exact kth distance with an absolute tolerance of 1e-12. One probe tied
at the tenth distance and two at the thirtieth. All saved scores on sampled
rows were checked against direct FP64 differences. This measures global
**graph** recall before search preparation. It gives no held-out query
recall estimate.

All full graphs had 30 distinct, in-range neighbors per row, no self
edges, and finite nonnegative scores in ascending order. The native graph
was byte-identical across cache states, budgets, checkpoint frequencies
and the restart test. In the same-candidate comparison, 56 of 495,328
top-30 sets differed. Every score matched, and every (ID, distance) pair
strictly below the last distance matched. Native ties use ascending
global ID. The two original pipelines used different partitions and local
builders. The small recall gap gives little evidence of a quality advantage
for either pipeline.

## Merge wall time and memory

Means over four fresh workers per case and cache condition. Times are
milliseconds and process peak RSS is in MiB. All cases used eight threads.
The controls use the same B2 candidates as the first row.

| Merger and inputs | Ranges | Warm time | Cold time | Warm peak RSS | Cold peak RSS |
|---|---:|---:|---:|---:|---:|
| Native, 64 MiB | 11 | 272.8 | 390.5 | 98.0 | 98.2 |
| Native, 8 MiB | 91 | 315.5 | 518.9 | 42.0 | 41.9 |
| Native, 64 MiB, sync every range | 11 | 430.0 | 497.2 | 98.2 | 98.2 |
| PyNNDescent, own shards, default | 1 | 220.9 | 665.2 | 691.3 | 690.3 |
| PyNNDescent, native candidates, default | 1 | 202.5 | 679.8 | 544.0 | 544.4 |
| PyNNDescent, native candidates, 45,609-row ranges | 11 | 272.9 | 848.9 | 397.3 | 394.5 |

The native default ranged from 266.5 to 278.4 ms warm and 385.2 to
395.3 ms cold. PyNNDescent on its own shards ranged from 213.9 to
233.3 ms warm and 648.9 to 686.5 ms cold. Giving PyNNDescent the same
45,609-row range size and the same candidates made the warm times nearly
equal. Equal range sizes do not imply equal memory use.

Peak RSS includes the Python interpreter, imported libraries, resident
mappings and allocator overhead. Pre-merge high-water marks averaged about
33 MiB for the native wheel and 247 MiB for PyNNDescent after warming
Numba. Subtracting these high-water marks gives an approximate increase
of 65 MiB for the native default, 9 MiB at the smaller budget and 444 MiB
for default PyNNDescent on its own shards. The native workspace budget is
for owned merge arrays and metadata. It excludes runtime overhead, stacks
and the OS page cache.

## Disk traffic

Mean process-level macOS disk I/O counters in MiB. Warm reads were below
0.05 MiB per run. Reported writes include metadata and checkpoint activity.

| Merger | Cold reads | Warm writes | Cold writes | Logical output |
|---|---:|---:|---:|---:|
| Native, 64 MiB | 521.60 | 170.11 | 170.11 | 170.06 |
| Native, 8 MiB | 521.60 | 170.12 | 170.12 | 170.06 |
| Native, sync every range | 521.60 | 170.27 | 170.27 | 170.06 |
| PyNNDescent, own or converted shards | 351.55 | 113.41 | 113.41 | 113.37 |

Native B2 and B3 store signed 64-bit global neighbor IDs. PyNNDescent
stores 32-bit neighbor IDs. Both use FP32 distances and 64-bit shard
row IDs. For 44,579,520 input slots and 14,859,840 output slots, the four
extra bytes per neighbor explain about 170 MiB of additional reads and
56.7 MiB of additional writes. File access also differs. Native B3 uses
positioned reads and sequential writes, while PyNNDescent slices memory
maps and flushes its mapped outputs. These results do not isolate the
cost of any one I/O technique or measure physical NAND operations.

## Recovery and workspace

B3 reads the sorted shard ID lists and corresponding neighbor lists in
global row ranges, without opening any training vectors. It tracks one
cursor and three running CRCs per shard. Per row it selects the best
remaining sorted candidate across memberships, suppresses repeated IDs
and retains up to 30 distinct neighbors. A private output lock protects
both output files and the checksummed manifest.

At 64 MiB the planner admitted 45,609 rows per batch. At 8 MiB it admitted
5,500. Both made three durable commits after the initial empty manifest.
The default groups batches until about 64 MiB of output has accumulated
or the merge finishes. Syncing after each of the 11 default-sized batches
instead cost another 157.3 ms warm and 106.7 ms cold.

The driver terminated a worker immediately after its third 32,768-row
checkpoint and appended an incomplete tail to each output file. A fresh
8 MiB worker verified the input and output prefixes, truncated the tails
and resumed at row 98,304. It processed the remaining 397,024 rows in 73
batches in 267.8 ms, including verification. This one recovery run had
uncontrolled cache state and is excluded from the means.

## Method and reproduction

The [driver](ooc_merge.py) uses the normalized 495,328 × 768 CCNews FP32
fixture on Apple Silicon with 64 GiB RAM, 16 KiB pages, local APFS,
macOS 26.5 and release Rust 1.100.1. Both pipelines used seed 42,
16 clusters, spill 3, cap 130,000, a 100,000-row sample, build width 60
and output width 30. The driver checks the source digest and the native
[B2 graph fingerprint](ooc_shard_graphs_results.jsonl).

The timer covers only B3 or PyNNDescent's phase-4 merge, including input
opening, writing and flushing outputs. The native timer also covers source
validation, CRCs and checkpoint publication. B1, B2, interpreter startup,
Numba compilation, conversion, cache staging, scoring and cleanup are
excluded. PyNNDescent uses its actual `_Source` and `_merge_sources` with
the default 1,048,576-row limit or the matched limit. Its same-candidate
control converts the native IDs to int32 after range checks and writes
NumPy headers outside timing. No refinement or self insertion is applied.

The four primary cases rotated their order, reversed between warm and cold.
Small-budget and frequent-checkpoint diagnostics followed them. Each
measurement used a separate process and output directory. Warm inputs were
pre-read. Cold inputs used fresh APFS clone inodes sharing the original
extents. The driver verified 100% or 0% input page residency with
`mincore` before timing. Storage device caches may still be warm. These
are repeated timings on a single host and seed.

Generate the [CCNews fixture](ooc_rerank.md#reproduction) with PyNNDescent
`e8db8ee` and use the same Python environment on macOS/APFS. From the
repository root run

```sh
python -m pip install ./crates/rinnd-ooc
export PYTHONPATH="$PWD/../pynndescent"
export NUMBA_CACHE_DIR="$PWD/.data/ooc-numba"
export NUMBA_NUM_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=8
python benchmarks/ooc_merge.py .data/ooc-ccnews --repeats 4 > benchmarks/ooc_merge_results.jsonl
```

The driver creates or reuses native B1/B2 artifacts in the fixture's
`b3` subdirectory. The [raw results](ooc_merge_results.jsonl) contain the
recovery check and 48 timed runs. To retain a merged graph, use the
[Rust or Python API](../crates/rinnd-ooc/README.md#merge-the-shard-graphs).
