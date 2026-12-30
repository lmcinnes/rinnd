# CCNews shard layouts for B1 and B2

**Use ID-only shards when B2 can reuse the source across shards. Keep
replication available for workers with little cache or no access to the
source.** On this host, ID-only plus full mmap cut warm partitioning and
loading time by 49.5%. It added about 1,450 MiB of resident pages. A
16 MiB mapping window kept memory close to the replica reader and still
saved 35.5% warm. The outcome changed when the source had to be read from
disk for every shard.

These are times through loading all 16 shards into the existing Rust
builder. B2 graph construction and merging are excluded. All IDs and FP32
buffers matched across layouts. In-memory RINND is unchanged.

## Partitioning

Each cell is a mean over seeds 42–45. B1 includes validation of the input,
training, balancing, assignment and durable publication. Writing is part of
B1. Peak RSS measures the native worker in MiB.

| Source cache | Layout | B1 (s) | Of which writing (s) | Peak RSS (MiB) | OS reads (MiB) |
|---|---|---:|---:|---:|---:|
| Warm | Replicated | 3.320 | 2.421 | 55.8 | 0.33 |
| Warm | ID-only | 1.372 | 0.462 | 46.9 | 0.09 |
| Cold | Replicated | 4.142 | 2.255 | 51.1 | 1,451.16 |
| Cold | ID-only | 2.216 | 0.332 | 47.8 | 1,451.16 |

Skipping the vector writes reduced B1 time by **58.7% warm** and **46.5%
cold**. Both layouts spent about 0.90 s before writing with warm input and
1.88 s with cold input. Most variation came from publishing the shards.

## Time through B2 loading

Times are seconds. The range spans the four paired totals. RSS is the mean
of worker peaks for the loading pass, which was also the higher of the two
phase peaks in every run. The workers run sequentially. RSS counts resident
mappings and allocator overhead but excludes the driver and OS cache outside
the process. The B1 workspace limit applies only to B1 owned arrays.

### Warm B1 and warm B2

| Layout and reader | B1 | B2 load | Total | Total range | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| Replicated, sequential | 3.320 | 0.765 | 4.085 | 3.787–4.440 | 496.1 |
| ID-only, full mmap | 1.372 | 0.693 | **2.065** | 1.865–2.439 | 1,945.1 |
| ID-only, windowed mmap | 1.372 | 1.264 | 2.636 | 2.428–3.059 | 497.2 |
| ID-only, buffered | 1.372 | 1.603 | 2.975 | 2.728–3.423 | 497.0 |
| ID-only, SHA-256 then full mmap | 1.372 | 1.456 | 2.828 | 2.603–3.233 | 1,947.9 |

All warm passes recorded zero B2 disk reads. Every ID-only reader saved
total time on all four seeds, even with a second source digest.

### Cold B1, immediate handoff to B2

| Layout and reader | B1 | B2 load | Total | Total range | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| Replicated, sequential | 4.142 | 0.777 | 4.919 | 4.747–5.375 | 495.5 |
| ID-only, full mmap | 2.216 | 0.714 | **2.930** | 2.883–2.984 | 1,944.8 |
| ID-only, windowed mmap | 2.216 | 1.286 | 3.502 | 3.476–3.540 | 496.1 |
| ID-only, buffered | 2.216 | 1.648 | 3.864 | 3.809–3.940 | 496.6 |

B1 left all required pages resident. Every B2 pass recorded zero disk
reads. The full mapping saved **40.4%** overall. Windowed mmap saved
**28.8%** while keeping process memory close to replication.

### Cold B1, cold restart for B2

| Layout and reader | B1 | B2 load | Total | Total range | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|
| Replicated, sequential | 4.142 | **1.023** | 5.166 | 4.978–5.592 | 495.5 |
| ID-only, full mmap | 2.216 | 2.687 | 4.903 | 4.816–5.016 | 1,948.6 |
| ID-only, windowed mmap | 2.216 | 3.317 | 5.533 | 5.441–5.612 | 498.9 |
| ID-only, buffered | 2.216 | 2.443 | 4.659 | 4.499–4.806 | 496.0 |
| ID-only, SHA-256 then full mmap | 2.216 | 1.553 | **3.769** | 3.735–3.812 | 1,947.6 |

Replicas loaded fastest from cold files. They read 4,364.9 MiB in B2,
versus 1,462.5 MiB for each ID reader. Sequential access mattered. Full
mmap spent 1.652 s on the first shard alone. A sequential checksum pass
over the source took 0.808 s and left the first shard taking 0.097 s.
The verified loader saved **27.0%** overall and avoids trusting a stale
source after a restart. This benefit depends on keeping those pages in
cache. The verified path also requires the file to stay immutable during use.

For a memory-constrained process with a pinned source, the buffered reader
saved **9.8%** overall on average and won on all four seeds. Direct full
mmap won on three seeds, windowed mmap on one. The highest B2 worker RSS
observed across the main trials was 570 MiB for bounded readers and
2,019 MiB with a full mapping. Allow additional memory for graph building.

### Cold source for every shard

This separate stress test repeats cold B1 and blocks source cache reuse
between shards. The table averages seeds 42 and 43. These two runs
represent a more demanding I/O scenario than a single cold restart.

| Layout and reader | B1 | B2 load | Total | Peak RSS (MiB) | B2 OS reads (MiB) |
|---|---:|---:|---:|---:|---:|
| Replicated, sequential | 4.507 | **1.065** | **5.572** | 445.8 | 4,364.9 |
| ID-only, full mmap | 2.264 | 29.173 | 31.438 | 1,515.1 | 19,247.9 |
| ID-only, windowed mmap | 2.264 | 28.436 | 30.700 | 446.4 | 18,841.0 |
| ID-only, buffered | 2.264 | 13.358 | 15.622 | 446.8 | 21,017.0 |

**Replicas were 2.8× faster overall** than the best ID-only reader in
this case. Sorted IDs still span much of the input for each large shard.
Buffered reads traded additional bytes for fewer scattered accesses.
The full mapping is reopened per shard here, so it can release resident
pages sooner than in the shared-source experiment.

A B2 worker with enough cache to retain the input can take advantage of
ID-only shards. For much larger corpora, or when constructing one graph
evicts the source before the next shard, replication protects against
repeated reads. Measuring cache retention during actual graph builds is
the next check before changing the default.

## Disk requirements

All values are MiB, averaged over the eight B1 runs per layout. File
lengths include centroids, offsets, ordered labels, IDs and the manifest.
Allocated space uses `st_blocks` on the written partition before preparing
cold clones. OS writes include checkpoint activity. Temporary benchmark
clones, downstream graphs and the search index are excluded.

| Layout | Partition files | Allocated | OS writes | Required for B2 | If also retaining the original |
|---|---:|---:|---:|---:|---:|
| Replicated | 4,370.52 | 4,485.89 | 4,394.13 | 4,370.52 | 5,821.68 |
| ID-only | 17.05 | 17.09 | 26.53 | 1,468.21 | 1,468.21 |

The ID-only partition is **99.61% smaller**. Omitting three copies of each
768-dimensional row saves 4,353.47 MiB. ID-only loading still requires the
1,451.16 MiB source. Even if a replica worker can discard its original
after B1, the ID-only layout requires **66.4% less** logical storage for B2.
When both retain the source, the saving is **74.8%**.

## Method and checks

- The [driver](ooc_shard_layouts.py) uses the same normalized CCNews FP32 file as
  the [partitioning benchmark](ooc_partition_speed.md). The 495,328 rows have
  768 features. Squared L2, 100,000 samples, two e-means epochs, a 130,000-row
  cap with 10% headroom, eight B1 threads and a 64 MiB B1 workspace were fixed.
  The 16 shards contain 1,485,984 memberships. Each row belongs to three
  distinct shards. The largest shard contained 118,129 rows.
- Each B1 run started from an empty directory. Both writers used the same
  validation, routing, labels, stable ID ordering, prefix checksums and sync
  schedule. The experimental writer omits the reread and replication of FP32
  rows during publication. It has a separate manifest version behind
  `bench-shards`. Production `partition()` continues to write vectors.
- A fresh native [Rust worker](../crates/rinnd-ooc/examples/shard_layouts.rs)
  timed each phase. B2 loading parses the manifest, reads and checks the
  ascending global IDs, and produces an owned contiguous row-major FP32
  buffer for `NNDescentBuilder::from_vec`. One thread takes the 16 shards
  largest first, releasing each builder and its IDs before starting the next.
  Total time adds B1 and one complete B2 loading pass for the same seed.
  Process startup, cache setup, comparison checks and cleanup are excluded.
  Graph construction, merging and search are outside the measurement.
- Replicas use sequential reads. The buffered ID reader coalesces sorted IDs
  over up to 256 KiB and skips gaps between reads. Windowed mmap maps up to
  16 MiB of row data at a time. Full mmap keeps one source mapping for the
  pass. These readers assume an immutable FP32 snapshot, already validated
  in B1. The verified variant charges B2 for a fresh sequential SHA-256 check
  against the manifest before using full mmap. Raw row gathering here is
  specific to the pre-normalized squared L2 fixture.
- After timing, the driver compares centroids, offsets, ordered labels, every
  sorted ID list and every replica row with the source. For each seed the
  resulting SHA-256 matched the [original B1 output](ooc_partition_speed_results.jsonl).
  The CRC32 of every loaded FP32 buffer matched its replica. The worker
  computes this last check outside the load timer for every reader.
- The host ran macOS 26.5 on Apple Silicon with 64 GiB RAM and 16 KiB pages.
  The release build used Rust 1.100.1. Runs were serial with alternating
  layout and cache order and rotating ID readers. The reported times are
  arithmetic means across paired seeds, with no outlier removal. The host
  was shared. Timings close to one another may change order on repeat runs.

### Cache controls

The driver pre-reads warm files, uses fresh APFS clone inodes for cold files
and checks residency with `mincore` before each timed process. Clones share
storage extents and need no system-wide cache flush. All warm inputs had
100% resident pages, all cold inputs 0%. Cold describes the OS file cache.
Device caches and filesystem metadata may still be warm. The worker records
macOS per-process disk I/O counters, which do not measure NAND traffic.

The immediate pass starts from the cache left by cold B1. The ID loaders
share those files in rotating order. The separate cold-restart pass uses
fresh files before each complete 16-shard pass, allowing reuse across
shards. The stress test gives each shard an independent cold source inode
to prevent such reuse. The replicated layout already has a separate vector
file per shard. This models complete eviction between shards. It does not
predict cache behavior during an actual graph build.

## Reproduction

Use the [CCNews fixture](ooc_rerank.md#reproduction), Python with NumPy and
an APFS workspace. Only `train.f32` is needed from the fixture. From the
repository root run

```sh
cargo build --release --locked -p rinnd-ooc --features bench-shards --example shard_layouts
python benchmarks/ooc_shard_layouts.py .data/ooc-ccnews \
    --seeds 42 43 44 45 > benchmarks/ooc_shard_layouts_results.jsonl
python benchmarks/ooc_shard_layouts.py .data/ooc-ccnews \
    --seeds 42 43 --cold-per-shard > benchmarks/ooc_shard_layouts_stress.jsonl
```

The [main measurements](ooc_shard_layouts_results.jsonl) and
[per-shard cold measurements](ooc_shard_layouts_stress.jsonl) store one
record per B1 run. Each includes phase times, per-shard load times, page
counts, process memory, disk counters, output sizes and checksums.
