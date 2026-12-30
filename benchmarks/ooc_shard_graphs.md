# CCNews through native per-shard graph construction

**Keep replicated shards as the default for now.** Replication finished
sooner in all four paired runs. ID-only is an effective opt-in when disk
traffic or available storage matters. It cut total writes by **89.1%**
and cold reads by **49.9%**. Both layouts produced byte-identical graphs
for each seed.

The warm source stayed resident across all 16 graphs. A cold ID-only
restart also retained the entire source after its validation pass. That
result supports the feasibility of gathering rows from an immutable
local file on this host. It does not establish that the file will stay
in cache on a larger-than-memory build.

## Runtime

There are eight full builds, two seeds × two layouts × two cache conditions.
Cells below are mean seconds over seeds 42 and 43. B1 covers partitioning
through publication. B2 includes verifying inputs, loading, computing and
checkpointing all local graphs. Total is B1 plus B2. The warm case hands
B1 files directly to B2. The cold case starts each phase with cold files.

| Cache | Layout | B1 | B2 validation | Load | Graph compute | Save | B2 total | B1 + B2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Warm | Replicated | 3.069 | 0.010 | 0.926 | 64.502 | 0.545 | 65.991 | **69.060** |
| Warm | ID-only | 1.354 | 0.836 | 1.662 | 67.213 | 0.536 | 70.255 | 71.609 |
| Cold | Replicated | 4.048 | 0.010 | 1.101 | 65.079 | 0.528 | 66.726 | **70.774** |
| Cold | ID-only | 2.271 | 0.895 | 1.765 | 71.833 | 0.566 | 75.069 | 77.340 |

Replication reduced average total runtime by **3.6% warm** and **8.5%
cold** relative to ID-only. The advantage came from shorter graph
computation in these runs. Outside the graph computation timer, ID-only
took 4.396 s warm and 5.506 s cold, versus 4.558 s and 5.695 s for
replication. Its B1 savings largely paid for verification and gathering.
Graph computation includes the graph-only RINND call, row cleanup, global
ID translation and release of the FP32 buffer.

| Seed | Cache | First layout | Replicated total (s) | ID-only total (s) | Replicated compute (s) | ID-only compute (s) |
|---|---|---|---:|---:|---:|---:|
| 42 | Warm | ID-only | 87.110 | 91.392 | 82.379 | 86.788 |
| 42 | Cold | Replicated | 89.019 | 95.699 | 83.169 | 90.189 |
| 43 | Cold | ID-only | 52.530 | 58.980 | 46.990 | 53.478 |
| 43 | Warm | Replicated | 51.009 | 51.825 | 46.626 | 47.638 |

The two builds in each pair have the same shard contents, order, core
algorithm and worker count. The layout order reverses across seeds for
each cache condition. **The cause of the compute-time difference remains
unresolved.** Run-to-run variation on this shared machine was large,
and changing the seed also changes the individual shards. Two pairs per
cache condition give limited evidence for predicting a speedup elsewhere.
A useful follow-up is to alternate repeated builds of the same individual
shards and track CPU time separately from wall time.

## Memory and disk I/O

All measurements are in MiB. RSS values are means of process peaks.
The combined peak in each run is the B2 peak because workers ran
sequentially. The largest observed B2 peaks were 1,918.7 MiB with ID-only
and 2,046.6 MiB with replicas. The B1 workspace limit applies to B1 owned
arrays only. A complete shard and RINND construction scratch must fit
during B2.

| Cache | Layout | B1 peak RSS | B2 peak RSS | B1 reads | B2 reads | Total reads | B1 writes | B2 writes | Total writes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Warm | Replicated | 53.3 | 1,860.3 | 0.04 | 0.03 | 0.06 | 4,394.18 | 510.30 | 4,904.48 |
| Warm | ID-only | 50.5 | 1,827.3 | <0.01 | 0.00 | <0.01 | 26.49 | 510.30 | 536.79 |
| Cold | Replicated | 52.3 | 1,865.9 | 1,451.18 | 4,364.87 | 5,816.05 | 4,393.78 | 510.30 | 4,904.08 |
| Cold | ID-only | 48.5 | 1,843.2 | 1,451.16 | 1,462.53 | 2,913.68 | 26.49 | 510.30 | 536.79 |

## Resident pages and file sizes

Each ID-only build had **92,874 of 92,874 source pages resident** after
its input check and at every subsequent graph boundary. The cold cases
started at zero. Their source check brought in 1,451.16 MiB, after which
the process read another 11.36 MiB on average, consistent with the ID
files. There was no evidence of repeated full source reads. Warm replicas
began with all 278,629 vector pages resident. Cold replicas began at zero
and reached all 278,629 pages at the last checkpoint. No run lost a
previously resident vector page between successive measurements.

CCNews fits on this machine. Builds with limited page cache or different
storage may see a different outcome. In particular, the earlier
[eviction test](ooc_shard_layouts.md#cold-source-for-every-shard) showed
substantial read amplification for ID-only loading when the worker could
not reuse the source between shards.

| Logical disk use (MiB) | ID-only | Replicated |
|---|---:|---:|
| Partition files | 17.05 | 4,370.52 |
| Committed graph directory | 510.17 | 510.17 |
| New output through B2 | 527.23 | 4,880.70 |
| Including one copy of the original input | 1,978.38 | 6,331.85 |

Each layout produces 44,579,520 neighbor slots, each storing an eight-byte
global ID and a four-byte distance. The table includes manifests and
excludes temporary cache-control clones. The original FP32 file is required
for ID-only construction. Replicated construction can run without it.

## Graph checks

For each seed the same SHA-256 hash covered all 16 graph payload pairs in
both layouts and cache conditions. The driver also checked the B1
fingerprint against the [earlier native build](ooc_partition_speed_results.jsonl)
and verified all ordered ID lists and replicated vectors against the input.
Every saved neighbor was unique within its row, belonged to that shard
and differed from the row itself. All 30 slots per row were filled, with
finite nonnegative distances in sorted order.

An independent check sampled eight rows per shard. It verified the saved
distances directly and counted neighbors within the exhaustive local
top-30 cutoff, allowing 0.00001 in squared distance for FP32 rounding and
ties. The counts were 3,834 of 3,840 for seed 42 and 3,830 of 3,840 for
seed 43. These samples weight shards equally. They measure local graph
quality only. Global graph recall and search recall require later stages.

## What was built

The native [B1 partitioner](ooc_partition_speed.md) produced three
memberships for each of 495,328 normalized CCNews rows with 768 FP32
features. Each build used squared L2, 100,000 samples, two e-means epochs,
16 clusters, a 130,000-row cap with 10% headroom, eight threads and a 64 MiB
B1 workspace. The centroids, offsets, assignments and ordered ID lists were fixed
between layouts for each seed.

The [B2 worker](../crates/rinnd-ooc/src/partition/shards/build.rs)
processed shards one at a time, largest first. Its eight-thread pool
used the existing RINND graph-only builder with width 60. Each shard
used the partition seed plus its cluster ID. One 981-row shard for seed 42 used exact search.
All other shards exceeded the 4,096-row threshold. The output is a self-free 30-neighbor
graph per shard in global ID space. The timed work includes syncing the
graph files and publishing each recovery checkpoint. It stops before
global merging or search preparation.

Both layouts check every sorted ID list against its B1 CRC32. The
replicated reader checks vector CRCs while loading contiguous FP32 files.
The ID-only reader validates the entire immutable source, including a
SHA-256 comparison, once per B2 process. Then it gathers selected rows
using coalesced reads of at most 256 KiB per call. This bounds the process
footprint independently of source length. The [loader-only experiment](ooc_shard_layouts.md)
compared full mmap, windowed mmap and buffered reads separately.

## Cache and resource measurements

The [driver](ooc_shard_graphs.py) ran a fresh native process per phase.
The machine ran macOS 26.5 on Apple Silicon with 64 GiB RAM, 16 KiB pages
and local APFS storage. Rust 1.100.1 built the release binaries. The
corpus fits in the OS cache. No unrelated system-wide cache eviction was
requested.

- **Warm** pre-reads the input before B1 and passes its files directly
  to B2. The driver checks the actual residency of the manifest, IDs
  and required vectors before B2.
- **Cold** starts B1 from a fresh APFS clone and uses fresh clones again
  before B2. Every timed phase starts with zero input pages resident.
  Clones have distinct file identities and share immutable disk extents.
  This tests OS file cache misses. Device caches can still be warm.
- The [Rust worker](../crates/rinnd-ooc/examples/shard_layouts.rs)
  checks residency with `mincore` after validation and after every graph
  checkpoint. It counts pages that were resident at the previous check
  and absent at the next. These probes cannot detect pages evicted and
  read back between samples. Per-process reads provide a second check.
- Total runtime adds B1 and B2 wall time. B2 includes validation, loading,
  construction, graph output, syncs and orchestration. Setup, process
  startup, cache probes, independent correctness checks and cleanup are
  excluded. Per-stage times may sum to slightly less than the total.
- Peak RSS is measured with `getrusage` and excludes the Python driver
  and external file cache. Disk traffic is process-level macOS
  `proc_pid_rusage` accounting, which includes filesystem overhead and
  may include metadata reads. These counts cannot measure physical NAND
  operations.

## Reproduction

Use the [CCNews fixture](ooc_rerank.md#reproduction) on macOS/APFS and
a Python environment with NumPy. Only `train.f32` is needed from that
fixture. Run the following from the repository root.

```sh
cargo build --release --locked -p rinnd-ooc --features bench-shards --example shard_layouts
python benchmarks/ooc_shard_graphs.py .data/ooc-ccnews --seeds 42 43 \
    > benchmarks/ooc_shard_graphs_results.jsonl
```

The [raw results](ooc_shard_graphs_results.jsonl) include the settings,
per-shard timings, checkpoints, cache counts, bytes, RSS and checksums.
The benchmark uses temporary private directories and removes them after
the paired checks. See the [crate guide](../crates/rinnd-ooc/README.md#build-per-shard-graphs)
for Rust and Python calls that retain graph files.
