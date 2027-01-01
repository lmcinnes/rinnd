# rinnd-ooc

`rinnd-ooc` builds a standalone search index from local FP32 vectors
or [scheduled Dask and Ray inputs](#build-from-dask-or-ray).
The four native stages partition rows into overlapping shards, build
per-shard graphs, merge them and prepare the global graph for serving.
All four can resume. A completed local PyNNDescent graph can also be imported.
For [partition-routed search](#search-retained-shards), stop after building
the shard graphs and prepare them directly. The shards share one FP32 file.

By default, search maps a hub tree, CSR graph and scalar SQ4 or SQ8 codes.
Native global indexes can [page 64-bit neighbor lists](#paged-global-csr).
Global indexes also support [product quantization](#product-quantization).
A greedy walk gathers unvisited neighbors, prefetches code rows on x86-64
and Arm64, and scores groups of four with a scalar tail. The closest candidates are rescored using FP32 rows from
positioned reads or a read-only mapping.

This is a separate Rust crate. The in-memory `rinnd-core` crate has no
dependency on it. Its Python API ships in the `rinnd` package as `rinnd.ooc`.

## Python

Install `rinnd`, or build it from the repository root with Rust and
Python 3.11 or newer installed:

```sh
python -m pip install rinnd
# or, from a checkout
python -m pip install ./crates/rinnd
```

### Build and search a local index

```python
import numpy as np
import rinnd.ooc as ooc

info = ooc.build(
    "train.npy", "work", "search-sq4",
    cap_rows=130_000, spill=3, sample_size=100_000,
    ids_only=True, n_neighbors=30, metric="sqeuclidean",
    quantization="sq4", threads=8, memory_budget_bytes=512 << 20,
)
queries = np.load("queries.npy", mmap_mode="r")
with ooc.GlobalIndex.open("search-sq4") as index:
    ids, distances = index.query(queries, k=10, candidate_width=16, rerank_width=12)
```

Supply `cap_rows`, `n_clusters` or both. Choose a cap that fits one shard
and its NN-Descent scratch in RAM. The call runs the four stages below.
It keeps restartable artifacts in `work/partition`, `work/graphs` and
`work/global`. Use a separate, private output directory. Repeat with the
same settings to resume. Once published, only the output's `index/`
subdirectory is needed to serve queries. The original FP32 data and work
files can be offline.

Ordinary clients open lazily. For a long-lived service, give the opener a
[page-cache allowance](#prewarm-search-files) and reuse the resulting handle.
Use `verify=True` for a separate full integrity check before deployment.

The build uses four threads by default. The byte budget applies separately
to partitioning, merging (up to 64 MiB in this convenience API) and search
preparation. Shard construction uses the row cap. Mapped pages, OS caches,
thread stacks and Python arrays are outside these budgets. Process RSS can
exceed the specified workspace substantially. Use the individual functions
below for independent per-stage controls.

In Rust, `build(source, work, output, BuildOptions)` returns `IndexInfo`.
Set `partition.cap_rows` or `partition.n_clusters` in `BuildOptions`.
The other fields are `ids_only`, `shards`, `merge` and `prepare`.
Keep the input immutable until the build returns.

### Product quantization

For a smaller traversal table, use `pq32`, `pq64` or `pq96` in a global
build, B4 preparation or PyNNDescent import. In Rust use `Quantization::Pq32`,
`Pq64` or `Pq96`. SQ4 remains the default. Partition-routed indexes currently
support scalar codes only.

For example, reuse the merged graph from the local build above and write
a separate generation. The following widths come from the
[CCNews comparison](../../benchmarks/ooc_pq.md). Tune on your own queries.

```python
ooc.prepare_index(
    "train.npy", "work/global", "search-pq96",
    quantization="pq96", row_order="neighbor_chain", threads=8,
)
with ooc.GlobalIndex.open("search-pq96") as index:
    ids, distances = index.query(
        queries, k=10, candidate_width=128, rerank_width=44, epsilon=0.0,
    )
```

PQ uses one byte per contiguous subspace. A vector needs at least as
many dimensions as code bytes. Uneven subspaces differ by one dimension.
The encoder fits 256 centroids per subspace with 16 Lloyd iterations
on up to 32,768 evenly spaced input rows. It trains subspaces in parallel,
then emits codes in blocks of 4,096 rows. The workspace estimate includes
per-worker training samples. Reduce the thread count to lower that cost.

The mapped `codes.u8` has exactly 32, 64 or 96 bytes per row.
`centroids.f32` adds `256 * dim * 4` bytes per index. Each searcher needs
32, 64 or 96 KiB for a table of squared distances from the FP32 query to
those centroids. Traversal sums one entry per subspace. For cosine, it
uses normalized vectors. Final distances always use the original metric
and exact FP32 rows. Smaller codes can require a much wider shortlist to
reach the same recall, increasing disk traffic during reranking.

### Paged global CSR

When the traversal codes fit in memory but the full graph and codes together
do not, try paging the neighbor lists. Open an existing native global index
in either row order. This works with SQ and PQ, without a rebuild.

```python
with ooc.GlobalIndex.open(
    "search-pq96", graph_cache_bytes=8 << 20, graph_read_depth=2, read_depth=4,
) as index:
    ids, distances = index.query(
        queries, k=10, candidate_width=128, rerank_width=44, epsilon=0.0,
    )
    print(index.graph_cache_stats)
```

In Rust use
`GlobalIndex::open_paged_with_depth(path, OpenOptions::default(), 8 << 20, 2)?`
and `index.graph_cache_stats()`. Ordinary `GlobalIndex::open` and Python's
`graph_cache_bytes=None` keep the mapped reader. PyNNDescent imports and
routed shards retain their existing readers.

- Serial reads remain the default (`graph_read_depth=1` or Rust
  `GlobalIndex::open_paged`). With depth 2 a miss can fetch one extra
  uncached page alongside the requested one. A shared two-thread pool
  reads both pages before traversal resumes. The reader considers up to
  32 frontier entries without changing the order of vertex expansions.
  Both pages count against the same cache. Choose depth 2 when the cache
  and neighbor file each span at least two pages. Zero or one page of
  cache requires serial reads.
- Both CSR offsets and IDs stay 64-bit. The reader maps `indptr.u64` and
  uses positioned reads on `neighbors.u64`. It walks each list in order
  across page boundaries. The routing tree, ID map and codes stay mapped.
- The index shares one LRU across queries. Its payload limit rounds down
  to whole system pages and is capped at the rounded file size. Zero reads
  on demand without retaining pages. Allow additional space for metadata
  proportional to cached pages. Each searcher charges one aligned scratch
  page per read slot to `memory_budget_bytes`. The cache limit applies only to
  adjacency. See the [CCNews sweep](../../benchmarks/ooc_paged.md) for how
  to divide a total index budget among components.
- Buffered reads can also populate the OS cache. On supported filesystems,
  `direct_io=True` requests cache bypass for both neighbors and FP32 reads.
  Use `mmap_rows=True` only with buffered I/O. The separate `read_depth`
  parameter controls FP32 reranking and defaults to 4.
- Graph and combined prewarming fill the cache with evenly spaced pages.
  Service prewarming counts the configured cache capacity in place of the
  full neighbor file. Verification scans the file and skips explicit
  prewarming. The default remains lazy.
- `graph_cache_stats` reports page size in bytes, capacity and occupancy in
  pages, cumulative requests, misses and bytes successfully read, including
  prewarming. `misses` counts demand reads. `prefetched` counts extra reads
  and `prefetch_hits` counts their first uses before eviction. `bytes` covers
  both kinds. `peak_reads` is the highest observed overlap within a batch.
  Concurrent queries can read the same page. Device traffic can differ.
  Mapped readers return `None`.

See the [depth sweep](../../benchmarks/ooc_graph_depth.md) and the
[continuous refill experiment](../../benchmarks/ooc_graph_refill.md).
Continuous refill and deeper batches remain benchmark-only.

### Build from Dask or Ray

Install the same wheel on the coordinator and every worker. Add the extra
for your scheduler. Importing `rinnd.ooc` and querying an exported index
only require the base wheel.

```sh
python -m pip install 'rinnd[dask]'
python -m pip install 'rinnd[ray]'
```

Start with an existing two-dimensional float32 Dask Array and a synchronous
`distributed.Client`. The call can also use the current Dask client.
`work` and `output` are private directories on the coordinator's local disk.

```python
import rinnd.ooc as ooc

options = dict(cap_rows=130_000, spill=3, n_neighbors=30, threads=8,
               shard_threads=4, max_in_flight=2, quantization="sq4")
report = ooc.build_distributed(
    dask_array, "dask-work", "dask-index", client=client, **options,
)
print(report["seconds"], report["resumed_shards"])
```

With an initialized Ray runtime, supply a Ray Dataset with a dense vector
column, or a list or tuple of Ray ObjectRefs in row order. Each reference
must resolve to a two-dimensional float32 NumPy array. Use `column="data"`
(the default) for datasets made with `ray.data.from_numpy`.

```python
report = ooc.build_distributed(
    dataset, "ray-work", "ray-index", column="embedding", **options,
)
# For existing block refs, use a separate work directory.
report = ooc.build_distributed(refs, "ref-work", "ref-index", **options)
```

The caller owns the client or Ray runtime. The returned dictionary includes
`index`, `seconds` by stage, `resumed_shards` and one entry in `tasks` per new
shard with its worker, row count, kernel time and logical payload sizes.
Open the published directory with `GlobalIndex.open` after shutting down
the scheduler. Both quantizers use the existing global search code.

The default strategy is described below. For worker-side routing and
merging, see [the shuffle strategy](#worker-side-routing-and-merging-d2).

**Where the work runs with the default strategy (D1)**

1. The coordinator streams ordered blocks into a reusable checked FP32
   snapshot at `work/source`. Row IDs are zero-based positions in that
   stream. Dask can have unknown row counts but needs a known width.
   Column chunks are combined within each row chunk. Ray Data runs an
   ordered scan on a copy of the execution plan. Keep the input deterministic
   and immutable, especially across retries. Explicitly sort upstream if
   the data source has no stable order.
2. The coordinator builds the normal ID-only overlapping partition. It
   gathers one dense matrix per pending shard, largest first, and transfers
   it through the scheduler. Workers need access to their upstream input
   data and the wheel. They never open the coordinator's work directory.
3. Workers run the same native graph builder as the local path. Only the
   coordinator validates and remaps local neighbors to global IDs and
   commits graph checkpoints. It merges the results and prepares the
   standalone index locally. The partition and graph directories can also
   be passed to `prepare_partitions` with the staged source.

**Resource limits and recovery**

- Choose `cap_rows` to fit one complete shard, NN-Descent scratch and
  outputs on a worker. Allow room for serialization and staging copies.
  `memory_budget_bytes` controls the same local workspaces as in `build`.
  It does not cap worker heaps, upstream tasks or the scheduler object store.
- `threads` controls local partitioning, merge and preparation. Each shard
  uses `shard_threads` Rust threads (default one). Dask assigns at most
  one of these jobs per eligible worker process. Use dedicated workers
  with at least that many thread slots. Ray reserves that many CPUs per task.
- `max_in_flight` defaults to two. It caps outstanding shard jobs and the
  Dask input window. A complete Dask row chunk or Ray block ref must fit
  in coordinator memory. Ray Dataset batches default to 8,192 rows with
  one prefetched batch. `block_rows` also limits snapshot write batches.
  Ray Data and upstream Dask graphs can schedule additional dependencies.
- A fresh build stages one local FP32 copy. With overlap `spill`, shard
  input traffic is `spill * rows * dim * 4` bytes plus
  `spill * rows * n_neighbors * 12` bytes returned, before framing,
  compression or retries. Size the coordinator disk for the snapshot,
  partition, graphs, merge, preparation scratch and published index.
- `retries` (default one) applies to scheduler shard tasks and Dask input
  tasks. A lost scattered input or a scheduler failure may require a rerun.
  Pass a `progress(done, total)` callback to monitor durable shard commits or raise
  from it to stop. Repeat the call with the same input and settings to
  verify the prefix and resume. Keep `shard_threads` fixed. The scheduling
  window may change. Approximate graphs can differ when you change the
  thread count inside a shard, even with the same seed.

To avoid replaying a committed input, pass
`ooc.StagedRows.open("dask-work/source")` as the first argument and supply
`client=client` for Dask. Omit `client` for Ray. To stage separately, use
`ooc.stage_dask(array, path, client=client)` or
`ooc.stage_ray(dataset, path, column="embedding")`. Existing snapshots
from the [local source adapters](#stage-a-local-row-source) also work.

See the [CCNews frontend comparison](../../benchmarks/ooc_distributed.md)
for the cost of staging, worker transfers and the local final steps.

#### Worker-side routing and merging (D2)

Choose `strategy="shuffle"` to keep overlapping vectors and graph
candidates on workers. The input can be the same Dask Array, Ray
Dataset, ordered Ray refs or staged source used above. Keep D1's
`strategy="coordinator"` default when you need durable per-shard
checkpoints or want to serve the retained shards with `prepare_partitions`.

```python
report = ooc.build_distributed(
    dask_array, "shuffle-work", "shuffle-index", client=client,
    strategy="shuffle", merge_rows=32_768, **options,
)
print(report["traffic_bytes"], report["merge_tasks"])

# With Ray already initialized, supply the Dataset and its vector column.
report = ooc.build_distributed(
    dataset, "ray-shuffle-work", "ray-shuffle-index", column="embedding",
    strategy="shuffle", **options,
)
print(report["shuffle_layout"], report["split_after_shards"])
```

1. The coordinator stages an ordered FP32 snapshot for router fitting and
   final index preparation. It retains references to the same scheduled
   blocks and sends one fitted model through the scheduler. A worker checks
   its input against the staged block digest and runs native B1 routing.
   Only the labels come back for the coordinator's cap checks and
   ID-only B1 checkpoint.
2. Each B2 job assembles its input in source order, builds
   the graph and remaps neighbors to global IDs. It emits candidate
   pieces by source range. Dask projects each piece on its producer.
   Ray uses task returns in the object store. Shard results remain in
   the scheduler until consumed. No shared filesystem is required.
3. Workers run the native B3 merge over disjoint ranges. The coordinator
   validates the results, combines per-shard CRCs in source order and
   publishes the same `work/global` files as local construction.
   B4 still runs on the coordinator. The standalone index and the
   merged graph remain usable after cluster shutdown.

**Choosing a shuffle layout.** Leave `shuffle_layout="auto"` for normal use.
With overlap, the workers can keep a single vector block and compact
row offsets for each destination. They materialize only active shards.
The report identifies the selected layout.

| Layout | How workers assemble a shard |
|---|---|
| `local` | On single-node Ray, the graph worker reads nested references one block at a time into a preallocated shard. It reuses FP32 input blocks directly for Euclidean metrics. |
| `project` | Dask projects each active destination on the routing worker. Multi-node Ray schedules projections as ordinary block-dependent tasks. Each graph task receives just its shard pieces. |
| `eager` | The original D2 path creates a vector copy per membership up front. Auto uses this for `spill=1` or when the FP32 source exceeds 75% of aggregate Ray object-store capacity, to avoid repeatedly restoring an oversized source. |

For single-node Ray, if vectors fit within that threshold but vectors plus
candidate arrays exceed it, auto can separate rows used only by the first
group of largest shards. The group covers under 40% of memberships and
must include at least `spill` shards. This extra pass replaces blocks in
a bounded window. It skips caller-owned vector refs that would stay live.
`split_after_shards` reports how many submissions precede the release of
these references, or zero when disabled. Running tasks keep their inputs.
The estimate uses configured capacity, so other workloads can still cause spill.

Use `shuffle_layout="gather"` to force on-demand assembly with overlap,
skipping repacking and the capacity heuristic. Use `shuffle_layout="eager"`
for the original layout. Both on-demand layouts transfer signed 32-bit
candidate and row IDs when the dataset has at most 2³¹ rows. Larger inputs
use 64-bit IDs. Checksums are computed on 64-bit IDs, which also remain
the format for merge outputs and persisted graphs.

**Sizing.** Supply row chunks small enough to fit on the coordinator
and the routing worker. For a Ray Dataset the unit is a projected Ray
Data block. `block_rows` bounds native staging writes. Set the source block
size separately. Allow for routing scratch and a temporary block copy,
plus all overlap copies in eager mode. Each graph worker needs room for
a full shard, native scratch and any incoming pieces. The scheduler can
spill intermediate objects to disk. Live Rust and NumPy workspaces still need RAM.
`max_in_flight` bounds concurrent jobs of each phase. Routing and
merging also use `shard_threads`. The number of piece references grows
with the shard count times the number of input blocks plus the shard
count times the number of merge ranges. Avoid very small blocks or ranges.
`merge_rows` defaults to 32,768 and the workspace budget can reduce it.
The report gives the effective `merge_rows`, `route_tasks`, `merge_tasks`
and logical coordinator payloads in `traffic_bytes`.

**Recovery.** `progress(done, total)` reports ephemeral shard completions.
Use `merge_progress(written, total)` to observe durable merge checkpoints.
Rerun with the same input, partition and graph settings and the same
effective merge range size. An interrupted merge rebuilds ephemeral
shards, checks their identity and continues after `resumed_merge_rows`.
A completed merge can be verified and reused without new routing or
graph tasks. Pass `StagedRows.open("shuffle-work/source")` to avoid
replaying the original input. For an incomplete build with a staged
source, the coordinator uploads one copy of the vectors to workers.
A fresh scheduled build uses the original worker references.

See the [D2 CCNews measurements](../../benchmarks/ooc_shuffle.md) and the
[shuffle memory comparison](../../benchmarks/ooc_shuffle_memory.md) for
coordinator traffic, peak RSS, spill I/O and build times.

### Stage a local row source

Install only the adapters you need. The base wheel needs NumPy and
loads no optional storage libraries when you import it.

```sh
python -m pip install 'rinnd[storage]'
# Individual extras are zarr, hdf5, arrow (including Parquet), and lance.
```

Choose a source and give it a private staging directory separate from
your work and index directories. The call returns a `StagedRows` handle.

```python
import rinnd.ooc as ooc

rows = ooc.stage_parquet("train.parquet", "snapshot", column="embedding",
                         block_rows=2048)
print(rows.shape, rows.origin, rows.data_sha256)
ooc.build(rows, "work", "search", cap_rows=130_000, ids_only=True,
          spill=3, n_neighbors=30, quantization="sq8")

# Reopen after a restart, without the Parquet file or PyArrow.
rows = ooc.StagedRows.open("snapshot")
ooc.prepare_partitions("work/partition", "work/graphs", "routed",
                       source=rows, quantization="sq8", code_store="shared")
```

| Input | Staging call | Row order |
|---|---|---|
| Zarr | `ooc.stage_zarr("train.zarr", "snapshot", array="embeddings")` | Array axis 0. Omit `array` for a root array. |
| HDF5 | `ooc.stage_hdf5("train.h5", "snapshot", dataset="/vectors")` | Dataset axis 0. The default dataset is `vectors`. |
| Arrow | `ooc.stage_arrow("train.arrow", "snapshot", column="vector")` | IPC file or stream batch order. Also accepts a PyArrow Table, RecordBatch or RecordBatchReader. |
| Parquet | `ooc.stage_parquet("train.parquet", "snapshot", column="vector")` | File row-group order. |
| Lance | `ooc.stage_lance("train.lance", "snapshot", column="vector", version=7)` | Ordered live rows of one version. Omitting `version` selects the current version when opened. |

Zarr and HDF5 expect two-dimensional float32 arrays. Full-width row
chunks minimize decoding work. Zarr uses the Rust zarrs codec pipeline
by default. Use `use_zarrs=False` to use the configured Zarr Python
pipeline when a codec is unsupported. Arrow, Parquet and Lance require a
fixed-size list of float32 in one top-level column, default `vector`.
Null vectors, null elements, nonfinite values and empty inputs are rejected.
The file adapters accept one local file, array store or Lance dataset.
Keep these inputs immutable during staging. In Lance, RINND IDs are
zero-based positions within the pinned scan. They can differ from Lance
row IDs and any user-supplied ID column.

All adapters write one unnormalized little-endian FP32 file of
`4 * rows * dim` bytes plus small checksummed metadata. They preserve
source order. The staging block size defaults to 8,192 rows and is
limited to 32 MiB of vector data. A codec may separately buffer source
chunks, pages or whole IPC batches. Use appropriately sized chunks and
record batches for large inputs. See the [CCNews check](../../benchmarks/ooc_sources.md).

The writer locks the output, records the source identity, checks each
block and publishes a manifest only after syncing the rows. If interrupted,
call the same adapter again from the beginning. It compares the stored
prefix byte for byte and appends only the missing tail. A stream needs a
fresh reader. Preserve the selected Lance version on retry. A changed
source, selector or committed payload requires a separate staging directory.
To reuse a completed snapshot, `StagedRows.open` checks the local payload
digest without contacting the original source. Keep `rows.path` immutable.

Pass the handle without `dim` to `build`, `partition`, `prepare_index` or
as `source=` to `build_shard_graphs` and `prepare_partitions` for ID-only
shards. These calls use native positional reads. Their existing validation
pass checks the ordered row digest before reusing build artifacts. A
published search index has no dependency on the snapshot or its adapter.

Rust callers can ingest ordered blocks from their own readers using
`RowStager::new(output, dim, expected_rows, origin)`. The origin is a
nonempty `BTreeMap<String, String>` of stable source identifiers. Pass
whole row-major FP32 blocks to `append`, then call `finish`. Use
`snapshot.source()` as the `PartitionSource` or reopen a generation with
`StagedRows::open(output)`.

### Partition a local dataset

```python
import rinnd.ooc as ooc

report = ooc.partition(
    "train.npy", "partitions", metric="sqeuclidean",
    cap_rows=130_000, spill=3, sample_size=100_000,
    seed=42, threads=8, memory_budget_bytes=64 << 20,
)
print(report["cluster_sizes"], report["resumed_rows"])
```

Pass a staged snapshot, a 2-D C-order FP32 `.npy` file or a raw little-endian FP32 file
with `dim=768` (use the actual column count). File paths use ordinary bounded
reads and release the GIL. A C-contiguous float32 NumPy array or memmap also
works. The Python call holds the GIL while borrowing array storage. Keep all
input data immutable during the call. Euclidean and squared Euclidean use the
original vectors. Cosine stores unit vectors and rejects zero rows.

The equivalent Rust call uses the same options and returns `PartitionInfo`.

```rust
use rinnd_ooc::{partition, PartitionOptions, PartitionSource};
use std::path::Path;

fn example() -> std::io::Result<()> {
    let info = partition(
        PartitionSource::Npy(Path::new("train.npy")),
        "partitions",
        PartitionOptions {
            cap_rows: Some(130_000), sample_size: 100_000,
            memory_budget_bytes: 64 << 20, threads: 8,
            ..Default::default()
        },
    )?;
    println!("{:?}", info.cluster_sizes);
    Ok(())
}
```

- Supply `cap_rows`, `n_clusters`, or both. With a cap alone, the planner
  targets a mean of at most 85% of capacity using PyNNDescent's cluster-count
  rule. With a count alone, the cap is 125% of the mean, rounded up. The
  effective training sample must contain at least one row per cluster. Set
  `1 <= spill < n_clusters`. Defaults are three memberships, two epochs,
  seed 42, up to one million training rows, and four workers.
- E-means uses a uniform reservoir of row IDs, shuffled mini-batches,
  exponentially weighted counts and sums, cosine step decay, mass revival
  and last-epoch centroids. The router fits nonnegative offsets on up to
  200,000 sample rows, targeting 10% spare capacity (`cap_headroom=0.1`).
  Each row selects the lowest `spill` squared L2 scores plus offset. Ties
  use ascending cluster ID. The cap limits the largest shard. Small or empty
  shards are possible. A full label pass checks actual counts before writing
  shard payloads. An oversized shard raises an error without dropping any
  memberships. Replan in a different directory with a larger cap, more
  clusters or more headroom if feasible.
- The default 512 MiB `memory_budget_bytes` limits the estimated owned arrays
  independently of the shard row cap. The planner charges training IDs, one
  batch, centroid statistics, per-worker scratch, a bounded balance score
  table and streaming buffers. It shrinks the block size and then the
  balance sample, or rejects insufficient budgets. Inspect `workspace_bytes`,
  `block_rows` and `balance_size`. Caller-owned arrays, mapped pages, allocator
  overhead, thread stacks and the OS cache can increase RSS.

### Partitioning performance

On a fresh build with at least two workers, the ordered SHA-256 input scan
runs concurrently with training and balancing. Sampled reads use independent
file offsets. Once balancing finishes, the worker can use up to 8 MiB of
the released score table budget to compute the first labels. The remaining
labels stream directly to disk in blocks. Input verification still completes
before publishing any files. Restarts check the manifest and reuse completed
stages. Set `threads=1` to run the stages sequentially.

For up to four memberships and 65,536 clusters, each balancing worker caches
the selected cluster IDs and a conservative bound on how far their scores
can move. It rescores a row whenever an offset change could affect membership,
including ties. Wider configurations rescore the full sample each round.
The final assignment always evaluates every row against every center.

The timing fields measure elapsed time per stage. On fresh multi-worker
builds, `validation_seconds` overlaps `training_seconds`, `balancing_seconds`
and potentially part of `assignment_seconds`. Measure the whole call for
wall time. See the [paired CCNews timings](../../benchmarks/ooc_partition_speed.md).

### Resume and read the output

Use a new or empty private directory. To resume, repeat the call with the
same input and settings. The writer takes an exclusive lock, hashes the raw
FP32 rows in order with SHA-256, checks the format and effective parameters,
and verifies CRC32s and lengths of committed files. It rejects stale or
damaged artifacts. A different thread count or block size is fine if the
effective balance sample is unchanged.

The router and label scan each commit as a stage. Shard writing checkpoints
all sorted prefixes together after roughly 256 MiB of replicated data, rounded
up to a block. Each checkpoint syncs the data files before atomically
replacing `manifest.json`. A retry discards any uncommitted tails. A completed
retry still reads the full input and committed files for verification.

For the little-endian `rinnd-partition-v1-le` format, read `state` in the
manifest only after `rows_written == config.rows`. For N rows, D features,
C clusters and S memberships, the files are

| File | Contents |
|---|---|
| `centroids.f32`, `offsets.f32` | FP32 arrays of shapes (C, D) and (C,) |
| `labels.u32` | Row-major (N, S) ordered cluster IDs, primary first |
| `shards/c00000.ids.bin` | Ascending signed 64-bit original row IDs, one file per cluster |
| `shards/c00000.vecs.bin` | Matching C-order FP32 vectors, one file per cluster |

Allow about `N*S*(4*D + 12) + 4*C*(D+1)` bytes plus metadata and filesystem
overhead. No second set of full shards is required for checkpointing. See the
[CCNews partition benchmark](../../benchmarks/ooc_partition.md) for measured
memory, balance, coverage and recovery.

### Build per-shard graphs

For a replicated partition like the example above the builder only needs
the partition directory. Choose a new private output directory.

```python
graphs = ooc.build_shard_graphs(
    "partitions", "graphs", n_neighbors=30, build_width=60, threads=8,
    max_shard_rows=130_000,
)
print(graphs["resumed_shards"], graphs["shards"][0])
```

To save disk writes, use the opt-in ID-only partition format. Keep the
source immutable and supply it again at graph construction. The default
partitioner still writes replicas. Both formats support the same input types.

```python
ooc.partition("train.npy", "memberships", ids_only=True, cap_rows=130_000,
              spill=3, sample_size=100_000, threads=8)
graphs = ooc.build_shard_graphs(
    "memberships", "graphs-from-ids", source="train.npy",
    n_neighbors=30, threads=8, max_shard_rows=130_000,
)
```

For raw FP32 paths provide the same `dim` to both calls. The
`rinnd-partition-ids-v1-le` format omits the vector files. Regenerate
experimental `rinnd-partition-bench-ids-v1-le` directories before use.
The graph builder checks source shape and SHA-256 once per call, then
gathers ascending row IDs with bounded 256 KiB reads. It applies the same
normalization as the replica writer for cosine data.

In Rust, use `partition_ids_only` for that layout and pass
`Some(PartitionSource::Npy(...))` or an equivalent raw or slice source
to `build_shard_graphs`. For replicated shards use

```rust
use rinnd_ooc::{build_shard_graphs, ShardBuildOptions};

fn build() -> std::io::Result<()> {
    let report = build_shard_graphs("partitions", "graphs", None, ShardBuildOptions {
        n_neighbors: 30, build_width: Some(60), threads: 8,
        max_shard_rows: Some(130_000), ..Default::default()
    })?;
    println!("{} graphs", report.shards.len());
    Ok(())
}
```

**Scheduling and memory.** One worker processes shards largest first.
Its Rayon pool uses `threads` within each build. The default is four.
The worker holds one contiguous FP32 shard, its ID list, graph outputs
and RINND construction scratch. B1's workspace budget only covers
partitioning. Set `max_shard_rows` to reject an oversized partition
before allocating a shard. Select the B1 cap with room for the graph
builder, thread stacks and the OS file cache.

**Graph contract.** Shards with at most
`max(brute_force_threshold, build_width + 1)` rows use exact search.
The threshold defaults to 4,096. Larger shards use graph-only NN-Descent
with seed equal to the partition seed plus the cluster number. The internal
width defaults to twice `n_neighbors` and must be at least `n_neighbors`.
Incomplete approximate rows are repaired by exact search. Rows exclude self and use ascending
distance with global ID as the tiebreaker.

For shard `j`, read the matching B1 `shards/cNNNNN.ids.bin` for the
global row order. Both output files have shape `(shard_rows, n_neighbors)`
in little-endian row-major order.

| Graph file | Values |
|---|---|
| `c00000.idx.i64` | Signed 64-bit global neighbor IDs, padded with −1 |
| `c00000.dist.f32` | FP32 squared L2 distance, padded with positive infinity |

Distances are squared even for public Euclidean. For cosine they are
squared L2 on unit vectors. Empty clusters produce two empty files.
Retain the B1 ID files for merging. B2 outputs are intermediate local
graphs and cannot be opened with `GlobalIndex`.

**Recovery.** Repeat the same call after interruption. An exclusive
output lock protects a checksummed `manifest.json`. Each shard's files
are synced before an atomic manifest update. Only non-null entries of
`state.shards` are committed. Retries verify the B1 manifest fingerprint,
graph settings including thread count, ID lists, and committed graph
lengths and CRCs. Uncommitted shard files are rewritten. A stale source,
damaged committed graph or changed settings cause an error. Rust callers
can use `build_shard_graphs_with_progress` to report or interrupt at
checkpoints. See the [CCNews build results](../../benchmarks/ooc_shard_graphs.md)
and [loader comparison](../../benchmarks/ooc_shard_layouts.md).

### Search retained shards

Use a `PartitionedIndex` to query a subset of the shards from B1 and B2.
This skips the global merge and global preparation. The same B1 and B2
directories can feed either search mode. Keep the global index for
latency-sensitive workloads when its graph and codes fit in cache.

```python
import numpy as np
import rinnd.ooc as ooc

# ID-only B1 input. For replicated shards, omit source.
info = ooc.prepare_partitions(
    "memberships", "graphs-from-ids", "routed-sq4",
    source="train.npy", quantization="sq4", row_order="neighbor_chain",
    shared_row_order="neighbor_chain", threads=8,
)
queries = np.load("queries.npy", mmap_mode="r")
with ooc.PartitionedIndex.open("routed-sq4", cache_shards=1) as index:
    routes = index.route(queries, probes=2)
    ids, distances, counts = index.query(
        queries, k=10, probes=2, candidate_width=16, rerank_width=12,
        epsilon=0.1, return_stats=True,
    )
    print(counts["shortlisted"], counts["reranked"])
```

For an existing `ooc.build` work directory use `work/partition` and
`work/graphs`. The input source follows the rules of `build_shard_graphs`.
Use the same FP32 array, NPY or raw path with `dim` for an ID-only build.
The preparation options for quantization, row order, cosine and routing
sample size work as in `prepare_index`. The routing sample here controls
the hub tree **inside each shard**. The B1 centroids and balancing offsets
control shard selection.

**Preparation.** The writer checks both snapshots and converts B2 global
neighbors to local positions using the sorted B1 ID list. It reuses the
existing graph and builds one pruned CSR and hub tree per nontrivial shard.
New v4 indexes write 32-bit local neighbors in `neighbors.u32`. CSR offsets
and original IDs remain 64-bit. Inspect `info["compact_graph"]` on open.
A singleton with shared FP32 rows needs just its ID.
Empty shards contribute no results. Preparation holds one shard's FP32
vectors, IDs and B2 graph in memory, plus a preparation workspace bounded by
`memory_budget_bytes` (default 512 MiB). Size the B1 row cap accordingly.

New indexes default to `row_store="shared"`. The `row_order` option controls
the local graph and per-shard codes. Choose `shared_row_order` independently for the
FP32 file. Both shared layouts put one row per original ID in
`shared/rows.f32`, regardless of shard overlap. The file occupies
`4 * rows * dim` bytes rounded up to 64 KiB. Each separately prepared
index has its own file.

- `"original"` (default) stores FP32 rows in ascending ID order.
  ID-only input streams from the original source. Replicated input restores
  B1's primary copies using `4 * rows * dim` bytes of file-backed scratch.
- `"neighbor_chain"` puts neighbors together to reduce FP32
  page reads. The writer visits B2 shards from largest to smallest, breaking
  size ties by cluster ID. Within each shard it starts at the lowest unused
  ID and follows the closest unplaced B2 neighbor until it needs to restart.
  IDs already placed by any shard are skipped. This extra pass uses one
  shard at a time and a file-backed table of `8 * rows` bytes. It works
  with either B1 input layout and requires no global merge.

The chain layout adds a read-only, memory-mapped `shared/physical.u64`
file of `8 * rows` bytes that maps original IDs to physical slots. The
writer commits the FP32 file and its optional map together before the
first prepared shard. A retry verifies both checksums. The reader detects
the layout automatically. Inspect `info["shared_row_order"]` for the
selected order. `info["search_bytes"]` counts the router, ID maps and
local search payloads, plus any common scalar table once.
`info["row_bytes"]` counts the shared FP32 payload once.

**Scalar codes.** The default `code_store="per_shard"` fits separate
quantizers for each shard. Choose `code_store="shared"` with shared FP32
rows to fit one SQ4 or SQ8 table. The encoder maps the committed FP32
file, samples SQ4 in original ID order and writes codes in physical row
order. It writes one `codes/codes.u8`, `codes/affine.f32` and, for L2,
`codes/norms.f32`. Each shard maps its graph positions into that table
using `slots.u32`, or `slots.u64` above 4,294,967,295 rows. The table
stays open across shard evictions. Inspect `info["code_store"]`.

Sharing reduces the disk and cache cost of overlapping shards. It can
change approximate scores, candidates and recall. Recalibrate epsilon
before deploying it. On CCNews, local codes were faster for warm SQ4
and shared codes were faster for warm SQ8.

Existing routed v1–v3 indexes open and resume with their original 64-bit
neighbor files. For per-shard FP32 reranking (v1 behavior), pass
`row_store="per_shard"` and use the defaults for codes and shared order.
To change formats, prepare a new output directory from the same B1
and B2 inputs. No graph rebuild is required.

Use a new private output directory. Each completed shard is atomically
renamed into place. The optional `progress(done, total)` callback may
raise to pause after a commit. Repeat with identical input and settings
to validate and reuse completed shards, shared rows and shared codes. An abrupt
exit can leave unreferenced `.rows-*`, `.codes-*` or `.shard-*` temporary directories.
The final `manifest.json`
publishes the generation. Keep the entire output directory immutable.
The original vectors, partitions and B2 graphs can then be taken offline.

**Search.** The default is two probes. Choose from one through the B1
cluster count independently of the training spill. The router uses B1's
offset-adjusted squared L2 and cluster-ID tie order. `route` returns
ordered uint32 cluster IDs without loading any shard. Measure coverage
against exact neighbors first. No local search can recover a neighbor
whose memberships all fall outside the probed set.

The reader groups up to 256 queries at a time by shard.
Candidate and rerank widths apply per shard and shrink
for small shards. The shared reader translates each local shortlist back
to original IDs, sorts by physical position, deduplicates each query's
union and scores each remaining ID once in FP32. It ranks by exact distance, breaks
ties by ascending ID and pads missing results with `(-1, +inf)`. This
preserves each shard's full shortlist without comparing scores from
different quantizers.

By default `query` returns IDs and distances. Pass `return_stats=True`
for a third result with the total number of local candidates
(`shortlisted`) and exact distance evaluations (`reranked`) in the batch.
The difference counts avoided evaluations. Each query has its own union.

`cache_shards` bounds the number of open shard handles in a least-recently-used
cache. The default of one favors grouped batches. Zero releases a handle
after each group. Increase this limit for repeated individual queries with
available RAM and file descriptors. Inspect `index.cached_shards`. In-flight
queries can retain evicted handles until their group finishes. Opening
loads the router and manifest and opens the shared FP32 file once.
Positioned reads use a single pool (default depth four), coalescing
adjacent pages and splitting wide unions to fit the scratch budget.
With `mmap_rows=True`, the shared mapping stays open across shard evictions.
Its resident pages can raise RSS even with a single cached shard.
Shards open lazily, and `verify=True` separately checks every payload at
startup. Query budgets cover routing, up to
`probes * rerank_width` IDs per query in the block, and one local search
or reranking workspace per caller. The router, cached mappings, OS cache, input copies,
returned arrays and thread stacks are separate.

**Routed prewarming.** Keep the default lazy open for short-lived clients.
For a service, set a file-cache allowance for the graph and codes after
reserving space for other mappings, routing trees, FP32 reads and queries.

```python
with ooc.PartitionedIndex.open(
    "routed-sq4", cache_shards=16, service_cache_bytes=512 << 20,
) as index:
    print(index.prewarm_report)
    ids, distances = index.query(queries, probes=2)
```

The service reads both groups only if they fit, skipping resident ranges
where the OS supports probing. Use `prewarm=True` or `"all"` to force both,
or `"graph"` or `"codes"` to select one group. Supply only one of
`service_cache_bytes` and `prewarm`. Verification supersedes prewarming.
The graph group covers CSR offsets and neighbors. Codes include affine
parameters, optional norms and slot maps. Shared files count once. The
routed policy leaves trees, ID maps and FP32 rows to normal demand paging.
It uses one buffer of at most 1 MiB and does not fill the shard handle cache.
`prewarm_report` reports status, the page-rounded bytes needed for both
groups and bytes explicitly read. On a lazy handle the report reads shard
manifests on demand. Pages remain reclaimable.

```rust
use rinnd_ooc::{prepare_partitions, OpenOptions, PartitionedIndex, PrepareOptions,
                SearchOptions};

fn query_replicas(q: &[f32]) -> std::io::Result<Vec<(i64, f32)>> {
    prepare_partitions("partitions", "graphs", "routed", None, PrepareOptions::default())?;
    let index = PartitionedIndex::open("routed", OpenOptions::default(), 1)?;
    index.query(q, 2, SearchOptions::default())
}
```

For repeated requests, open once. Rust also exposes `query_batch` on a
flat row-major slice and `query_batch_with_stats` with a mutable
`PartitionedStats` accumulator. Use `prepare_partitions_with_progress`
for checkpoint callbacks. With `prepare_partitions_with_store`, choose
`PartitionRowStore::Shared` for original order, `PartitionRowStore::SharedNeighborChain`
for ordered FP32 rows or `PartitionRowStore::PerShard` for C1.
Use `prepare_partitions_with_layout` with
`PartitionLayout { row_store: PartitionRowStore::SharedNeighborChain, code_store: PartitionCodeStore::Shared }`
for shared codes. Set `OpenOptions.prewarm` and call `index.prewarm_report()?`
for the cache policy and its outcome.
See the CCNews comparisons of [shared FP32 row orders](../../benchmarks/ooc_shared_order.md)
and [shared, per-shard and global search](../../benchmarks/ooc_shared.md).
The [routed storage comparison](../../benchmarks/ooc_routed_storage.md)
uses the public API. The earlier [isolated read experiments](../../benchmarks/ooc_cold_search.md)
use private fixtures behind the `bench-cold` feature.

### Merge the shard graphs

Pass a completed B1 partition, its B2 graph directory and a new private
output directory. B3 only needs the B1 ID lists, B2 graph payloads,
manifests and lock files. Both ID-only and replicated layouts work
without reopening the original FP32 vectors.

```python
import numpy as np
import rinnd.ooc as ooc

info = ooc.merge_shard_graphs(
    "partitions", "graphs", "global", threads=8, memory_budget_bytes=64 << 20,
    progress=lambda done, total: print(f"{done}/{total} rows committed"),
)
shape = (info["rows"], info["n_neighbors"])
ids = np.memmap("global/indices.i64", dtype="<i8", mode="r", shape=shape)
dist = np.memmap("global/distances.f32", dtype="<f4", mode="r", shape=shape)
```

```rust
use rinnd_ooc::{merge_shard_graphs, MergeOptions};

fn merge() -> std::io::Result<()> {
    let info = merge_shard_graphs("partitions", "graphs", "global",
        MergeOptions { threads: 8, memory_budget_bytes: 64 << 20, ..Default::default() })?;
    println!("{} rows, {} missing neighbors", info.rows_written, info.missing_neighbors);
    Ok(())
}
```

**Result.** Row `i` contains the best distinct neighbors of original row
`i` across all its memberships. B3 takes the minimum squared distance
for each repeated ID, orders by distance then global ID, and excludes
self. Short rows retain B2's `-1` and positive-infinity padding.
`missing_neighbors` counts padded slots. For Euclidean take the square
root of the stored distance. For cosine divide by two. The two files
are little-endian, row-major, and have no header. Read the completed
graph only after a successful return or when `state.rows_written` equals
`state.identity.rows` in the checksummed `rinnd-merged-v1-le` manifest.
Call `prepare_index` on this graph before opening it with `GlobalIndex.open`.

**Memory.** Defaults are 64 MiB and four threads. The planner reserves
manifest and per-shard state, one ID read buffer and per-worker duplicate
sets, then sizes the global row range to fit. For spill S and graph width K
the main arrays use `12*K*(S+1) + 8*S` bytes per range row. A worker reads
the sorted shard streams in sequence, then merges independent rows in
parallel with a fixed-size Rayon pool. File descriptor use stays bounded
as the number of shards grows. The budget excludes thread stacks, runtime
overhead, the Python process and OS file cache. Inspect `range_rows` and
`workspace_bytes` in the returned report.

**Resume.** The default syncs both output prefixes and atomically replaces
the manifest after about 64 MiB of output, rounded up to a whole range,
and at completion. Set `range_rows` to cap the batch size and checkpoint
every batch. Python's optional progress callback can raise to stop after
a commit. Rust's `merge_shard_graphs_with_progress` accepts a callback
returning an I/O result. Repeat the call in the same directory to resume.
Changing threads, workspace or range size is allowed. The retry checks
the B1/B2 fingerprints, lengths and CRCs of committed input and output
prefixes, discards uncommitted output tails and continues from saved
per-shard cursors. A completed retry verifies the files and writes no
new ranges. Keep inputs immutable. If a committed checksum fails, restore
the intact snapshot or use a clean directory with verified inputs.

See the [CCNews global merge benchmark](../../benchmarks/ooc_merge.md)
for recall, cache conditions, disk traffic and a restart check.

### Prepare a merged graph for search

Reuse B3 directly to change precision, row order or routing sample size, even in
a new process. This skips graph construction and verification of upstream
shards when using the original vectors.

Before building, estimate the additional space for a fresh preparation.
This calculation uses the same shape checks, routing budget, row alignment,
code layout and graph degree limit as the builder. It opens no files.

```python
plan = ooc.estimate_preparation(
    rows=495_328, dim=768, n_neighbors=30, metric="sqeuclidean",
    quantization="sq8", routing_sample_size=65_536, row_order="neighbor_chain",
    memory_budget_bytes=512 << 20, threads=8,
)
print(plan["max_disk_bytes"], plan["max_cache_bytes"])
```

Use the merged graph's shape and metric, plus the same options as
`prepare_index`. Pass `replicas=True` if restoring rows from B1.
Rust exposes `PrepareOptions::estimate(rows, dim, neighbors, metric, replicas)`.
`routing_rows` and `row_bytes` give the planned seed count and padded FP32
size. `max_mapped_bytes` bounds the search files excluding FP32.
`max_cache_bytes` rounds each search file up to a local page boundary.
`max_disk_bytes` takes the largest of reconstruction, graph construction
and encoding, including temporary files. Allow extra space for metadata,
filesystem allocation and existing inputs. Actual trees and pruned graphs
can be substantially smaller. Use the open report for an existing generation.

```python
info = ooc.prepare_index(
    "train.npy", "work/global", "search-sq8",
    quantization="sq8", routing_sample_size=65_536, row_order="neighbor_chain",
    memory_budget_bytes=512 << 20, threads=8,
    progress=lambda stage, done, total: print(stage, done, total),
)
with ooc.GlobalIndex.open("search-sq8", mmap_rows=True) as index:
    ids, distances = index.query(queries)
```

The first argument accepts the same arrays and paths as `partition`,
including raw FP32 with `dim`. A replicated B1 directory can replace
the source. In that case the builder verifies all replicas and restores
each primary row once in global order. Both ID-only and replicated builds
support using the original data. Rust callers pass
`PrepareSource::Original(source)` or `PrepareSource::Replicas(path)`
to `prepare_index` or `prepare_index_with_progress` with `PrepareOptions`.

**Row placement.** Both `build` and `prepare_index` default to
`row_order="original"`. Set `row_order="neighbor_chain"` to keep close
neighbors together. In Rust set `PrepareOptions.row_order` to
`RowOrder::NeighborChain`, including via `BuildOptions.prepare`. Inspect
`info["row_order"]` or `IndexInfo::row_order()` after opening. No query
option is required. Search returns original row IDs with either FP32 reader.

Chain order starts at the lowest unplaced ID and follows the nearest
unplaced B3 neighbor until stuck, then repeats. B4 selects routing hubs,
diversifies, prunes and fits the quantizer in original order. It translates
the routing seeds and CSR endpoints and writes codes, norms and FP32 rows
in the new order. Physical IDs can break equal approximate-score ties
differently during traversal. Exact distances still break ties by original ID.
See the [CCNews comparison](../../benchmarks/ooc_chain.md) for throughput
and the effect of cold search files on p95 latency.

**Preparation and memory.** The builder verifies the completed merge,
its checksums and the original data digest or matching B1 provenance.
It streams the normalized or raw FP32 rows to disk. The routing tree uses up to 65,536 seed rows
by default. It picks the highest in-degree point from each equal-sized
interval of row IDs, using up to 256 votes per point for hub selection
inside the tree. The workspace planner reduces the sample if necessary.
Inspect `routing_rows` to see the actual count. A smaller sample can require
more exploration at query time. Tune `epsilon` on independent queries.

Diversification stores input edge positions in bounded blocks. The
transposed edges and offsets live in private mapped files. Both directions
are combined in original ID order and pruned to at most `ceil(1.5*K)`
edges per vertex, even for large hubs. Quantization reuses the importer's
streaming scalar or product encoder. In addition to the finished index, reserve
up to `16*N*K + 8*(N+1)` bytes of graph scratch. A replicated source
needs `4*N*D` bytes of scratch during row reconstruction, before the graph
stage. N, D and K denote the row count, dimension and graph width.

Chain order adds a permanent `8*N` byte map. During preparation, allow
another FP32 file of `4*N*D` bytes rounded up to 64 KiB and up to
`8*N` extra scratch bytes. A file-backed bitset takes `ceil(N/8)` bytes
during chain selection. The file-backed inverse permutation replaces it
for routing and graph construction. The builder streams the final rows
and codes together and discards the temporary logical rows before
publication. The owned workspace budget excludes mapped pages and the OS
cache. As with other B4 stages, random access can be costly on slower disks.

**Recovery.** The callback runs after each verified stage has been synced.
It receives `rows`, `order` (chain only), `routing`, `diversify`, `graph` or `codes` and two
row counts. Diversification checkpoints up to 16 MiB of edge positions
at a time. Other stages restart at their beginning if interrupted. Raise
from the callback to pause. On retry the builder checks the source, merge
fingerprint, checkpoint and committed files, trims uncommitted forward
edges and resumes. Keep the row order, quantization, effective routing sample and
metric settings unchanged. Different thread counts are allowed. A completed
retry verifies the published generation without changing it. Publication
renames the private staging directory to `index/` only after completion.

See the [native CCNews benchmark](../../benchmarks/ooc_native.md) for
query settings, cache behavior, construction cost and the restart check.
The [B+ experiment](../../benchmarks/ooc_bplus.md) compares alternative
routing samples and physical row orders using private benchmark fixtures.

### Import and search a completed PyNNDescent build

Point the importer at the `work_dir` used by
`pynndescent.out_of_core.build_knn_graph`. The output directory must be new.
Use a different output directory per quantization and generation.

```python
import numpy as np
import rinnd.ooc as ooc

report = ooc.import_pynndescent(
    "build", "search-sq4", quantization="sq4", threads=4,
    memory_budget_bytes=8 * 1024**3,
)
print(report)

# This part can run in another process without the source build or PyNNDescent.
queries = np.load("queries.npy", mmap_mode="r")
with ooc.GlobalIndex.open("search-sq4") as index:
    ids, distances = index.query(
        queries, k=10, candidate_width=16, rerank_width=12, epsilon=0.10,
    )
```

Use a two-dimensional float32 matrix, one query per row. The two outputs have
shape `(len(queries), k)` with original int64 IDs and float32 distances, nearest
first. Ties in the exact scores use the original ID. A disconnected component
may produce fewer than `k` reachable candidates. Remaining positions are
`(-1, +inf)`. Positioned read errors and budget exhaustion raise exceptions.

- The default **read depth is 4**. Overlapping or adjacent pages are coalesced
  into runs. A private pool issues positioned reads, then the caller scores the
  rows in physical order. `read_depth=1` reads serially on the calling thread.
  Depth controls software concurrency. Actual device queue depth can differ.
- File reads use the normal OS cache by default. `direct_io=True` requests
  `F_NOCACHE` on macOS or `O_DIRECT` on Linux. Unsupported systems or filesystems
  can return errors. Previously cached pages may still be served from memory.
- For frequently reused rows, open the same index with
  `ooc.GlobalIndex.open("search-sq4", mmap_rows=True)`. This needs no reimport.
  The caller scores FP32 slices directly, without a read pool or page buffers.
  `read_depth` still accepts 1 through 64 and has no effect in this mode.
  Combining `mmap_rows=True` with `direct_io=True` raises an error.
  Pages load on demand and count toward RSS. A cold page fault can block the
  caller. Use positioned reads for concurrent disk access and recoverable I/O
  errors. See the [CCNews comparison](../../benchmarks/ooc_mmap.md).
- `candidate_width` controls the heap size during graph traversal.
  `rerank_width` controls how many of its best candidates get exact scores.
  Require `1 <= k <= rerank_width <= candidate_width <= rows`. At `k=10` the
  default widths are 16 and 12, limited by the corpus size. They grow to
  accommodate larger requests. Increasing `epsilon` from its default 0.1
  generally explores more vertices. Exact scoring can only reorder the shortlist.
- The source metric is preserved by default. Euclidean and squared Euclidean
  use squared L2 internally. Euclidean distances are square-rooted on output.
  A cosine build already stores normalized rows. Nonzero queries are normalized
  during search. For a **pre-normalized** squared L2 build like the benchmark,
  `unit_cosine=True` explicitly selects direct cosine distances and checks that
  training and query vectors have unit length. No normalization is applied in
  this mode.

### Prewarm search files

This section describes global indexes. [Routed indexes](#search-retained-shards)
use the same options with a smaller set of files.

**Long-lived service.** Set `service_cache_bytes` to the OS file-cache
capacity available to this index after allowing for other workloads, search
workspaces and reranking. Open once at startup and reuse the handle.
On Linux and macOS the service warms graph and codes together, including
routing data and any ID map, when they fit. Both native row orders, imported
indexes and both FP32 readers are supported.

```python
with ooc.GlobalIndex.open("search-sq8", service_cache_bytes=512 << 20) as index:
    print(index.prewarm_report)
    ids, distances = index.query(queries, k=10)
```

```rust
use rinnd_ooc::{GlobalIndex, OpenOptions, Prewarm};

fn open_service() -> std::io::Result<GlobalIndex> {
    GlobalIndex::open("search-sq8", OpenOptions {
        prewarm: Prewarm::Service { cache_bytes: 512 << 20 },
        ..Default::default()
    })
}
```

The budget is explicit per generation. The opener does not reserve RAM
or infer spare cache from host memory. It checks the complete footprint,
rounding each search file up to a page. If it fits, `mincore` checks up to
1,024 pages at a time. Fully resident windows need no read. Other windows
are streamed synchronously before open returns. Residency is advisory and
can change under pressure. If the probe is unavailable, including on
platforms other than Linux and macOS (such as Windows), the status is
`probe_unavailable` and the remaining files stay lazy; use an explicit
`prewarm` mode below to warm them regardless.

**Short-lived clients and known warm indexes.** Use
`ooc.GlobalIndex.open(path)` or Rust's `OpenOptions::default()` to skip
both probing and prewarming. A service reopening an already cached generation
also skips prewarm reads automatically.

Inspect `index.prewarm_report` in Python or `index.prewarm_report()` in Rust.
`required_cache_bytes` covers all mapped search payloads, excluding FP32 even
with `mmap_rows=True`. `read_bytes` counts explicit warm-up requests, excluding
metadata checks, OS readahead and checksum verification. The Python `status`
is `lazy`, `over_budget`, `already_warm`, `prewarmed`, `probe_unavailable` or
`verified`. Rust returns the corresponding `PrewarmStatus`.

**Manual control.** Use one of these explicit modes instead of the service
budget to force a particular scan, regardless of residency.

| Python `prewarm` | Rust `OpenOptions.prewarm` | Files warmed |
|---|---|---|
| `None`, `False`, `"none"` | `Prewarm::None` | Ordinary open and metadata validation only |
| `"graph"` | `Prewarm::Graph` | Routing, ID map if present, CSR offsets and neighbors |
| `"codes"` | `Prewarm::Codes` | Routing, ID map if present, SQ codes and any norms |
| `True`, `"all"` | `Prewarm::All` | Both groups |

Opening waits for the selected reads and propagates I/O errors. The reader
reuses a temporary buffer of at most 1 MiB, capped by `memory_budget_bytes`.
File-backed pages are outside that workspace limit. They remain reclaimable
and can be evicted before queries start. For full prewarming, allow roughly
`mapped_bytes` of file cache. The process may show much less RSS at open
because the mappings are first accessed during search.

Prewarming leaves the FP32 file alone, including with `mmap_rows=True`.
The separate `verify=True` option still checks every payload, including
FP32 rows. In that case the verification pass replaces the prewarm reads.
For an already warm cache or a short-lived client, lazy opening avoids a
redundant scan. See the [startup, p95 and memory results on CCNews](../../benchmarks/ooc_prewarm.md).

## Rust

Add `rinnd-ooc = { path = "crates/rinnd-ooc" }` to a local project's
dependencies, adjusting the relative path as needed. The default build is
Rust-only.

```rust
use rinnd_ooc::{import_pynndescent, GlobalIndex, ImportOptions, OpenOptions,
                Quantization, SearchOptions};

fn example(query: &[f32]) -> std::io::Result<Vec<(i64, f32)>> {
    import_pynndescent("build", "search-sq8", ImportOptions {
        quantization: Quantization::Sq8,
        ..Default::default()
    })?;
    let index = GlobalIndex::open("search-sq8", OpenOptions::default())?;
    let mut search = index.searcher(SearchOptions::default())?;
    search.query(query)
}
```

Share a `GlobalIndex` across threads and reuse one `Searcher` per query stream.
`GlobalIndex::query` creates a fresh workspace for a single query. Python
reuses a workspace within a batch, releases the GIL for native work, and
processes queries sequentially.

In Rust, use `OpenOptions { mmap_rows: true, ..Default::default() }` to enable
the mapping. For diagnostics, `search.query_profiled(query)?` returns the same
`neighbors` plus `traversal` and `rerank` wall times as `Duration` values.
Traversal includes input preparation. Reranking includes shortlist selection,
row access, exact scoring and output ordering. Ordinary queries skip timing.

## Storage and resource limits

The importer reads `config.json`, phase markers, `final.json`,
`{merged,refined}_{idx,dist}.npy`, `labels.npy`, `cluster_sizes.npy` and
`shards/cNNNNN.{ids,vecs}.bin`. It uses the selected self-free graph in
squared L2 units, regardless of the public `include_self` setting. Primary
labels select exactly one row from replicated shards. This layout was tested
with PyNNDescent revision `e8db8ee`. A pair of public neighbor arrays or a
Dask or Ray graph without the local artifacts is insufficient.

Use trusted immutable local files on a 64-bit little-endian host. Keep the
source unchanged during import. **Never modify or truncate mapped files while
an index is open.** The importer reserves a new output directory, writes a
private staging directory, syncs the files, and renames it to `index/` on
success. A process killed before publication may leave a staging directory.
Start a fresh PyNNDescent import at a new path. Native builds support resume.

The manifest under `index/` records the shape, source graph,
metric, source data digest when available, code layout, lengths and CRC32s.
Opening validates the manifest, component sizes, tree links and quantization
parameters. Pass `verify=True` to also checksum all data, including the entire
FP32 file. Normal opens avoid that scan. For imports the source digest
comes from PyNNDescent. The importer does not reread the original dataset to
recompute it.

- `mapped_bytes` is the total search file size for the default mapped reader.
  For paged CSR subtract `8 * edges` from this figure.
  It is independent of how many pages are resident. All formats use uint64
  offsets. Native `rinnd-ooc-v2-le` (original) and `rinnd-ooc-v3-le` (chain)
  use uint64 edges and explicit uint64 routing seeds. V3 adds the uint64
  physical-to-original map `original.u64`. Older readers reject this format.
  Only the bounded tree sample and individual B2 shards use
  local int32 labels. Imported `rinnd-ooc-v1-le` retains uint32 edges and
  an int32 physical-to-original map, with fewer than 2,147,483,647 rows.
  Scalar indexes accept 1 through 65,536 dimensions and pad code rows to
  64-byte boundaries. PQ accepts the code width through 65,536 dimensions
  and stores rows without padding.
- `row_bytes` covers one physical-order copy of the FP32 rows, padded at the
  end of the file to a 64 KiB boundary. With mapped CSR and `mmap_rows=True`, the total
  mapped file size is `mapped_bytes + row_bytes`. SQ4 and SQ8 in separate
  directories each have their own copy.
- Import uses file-backed scratch for the original-order vectors and both
  edge directions. Allow up to `4*N*dim + 16*N*n_neighbors + 8*(N+1)` bytes of scratch
  in addition to the finished index and the source build. The default 8 GiB
  import budget checks a conservative estimate of owned allocations before
  starting. The full import tree and permutations still
  require RAM proportional to row count. Large builds can exceed this budget.
- The default 64 MiB opening budget applies to each search workspace. It
  covers the code query, heaps, visited set, shortlist and page
  buffers. An insufficient budget fails explicitly. These budgets exclude
  mapped pages, OS caches, thread stacks and Python input/output arrays.
  They do not cap RSS. Expect slower random access if the graph and codes
  do not fit in the page cache.

### Adaptive visited tracking

Each Rust searcher and Python query batch selects its visited representation
once. The workspace reserves fixed storage first, including the 64-ID
gather buffer, candidate and rerank widths, and positioned-read buffers
when applicable. With at least four remaining bytes per indexed row, it
allocates two bytes per row for epoch stamps. Advancing the epoch clears
the set between queries, with a full reset when the 16-bit epoch wraps.
Smaller budgets select sparse hashing, which grows with the number of
distinct IDs visited.

The dense table takes at most half of the remaining budget. The workspace
allows 64 bytes per visited ID for the frontier and its growth, plus 64
bytes for hashing in sparse mode. At or above 2,147,483,647 rows the searcher
uses sparse tracking. Both paths enforce their visit limit and
return an error on exhaustion. Inspect the choice in Rust with
`search.uses_dense_visited()`. The default selects dense tracking on CCNews.
An 896 KiB budget selects sparse tracking on the same index.
See the [warm and cold CCNews results](../../benchmarks/ooc_adaptive.md).

## Verification

From the repository root, run

```sh
cargo test --release --locked -p rinnd-ooc
python -m pytest -q crates/rinnd-ooc/tests
# Optional with both scheduler extras and local worker sockets available
RINND_OOC_SPILL_TEST=1 python -m pytest -q crates/rinnd-ooc/tests/test_distributed.py
# Optional on a sparse filesystem with 370 GiB of virtual address space
RINND_OOC_SPARSE_TEST=1 python -m pytest -q crates/rinnd-ooc/tests/test_native.py -k wide_id
# Optional on macOS/APFS with the neighbor-chain CCNews fixture
python benchmarks/ooc_prewarm.py --check-service .data/ooc-ccnews
```

The Python partition and shard graph tests need the separate wheel and NumPy. The import
tests also need a PyNNDescent checkout with the local out-of-core builder.
To compare against the original
[CCNews benchmark](../../benchmarks/ooc_rerank.md), first generate its
`.data/ooc-ccnews` fixture. Then run

```sh
cargo test --release --locked -p rinnd-ooc ccnews_replay -- --ignored --nocapture
```

This optional test prepares a resident reference and temporary indexes. It
compares the permuted CSR, all 16 candidate IDs and scores and reranked top
ten against RINND on 700 held-out queries. On the 495,328-row, 768-dimensional
fixture, SQ4 with width 12 and epsilon 0.10 recovered 6,661 of 7,000 neighbors
(95.16%). SQ8 with width 10 and epsilon 0.075 recovered 6,670 (95.29%).
Tune widths and epsilon separately on other datasets.

The [traversal benchmark](../../benchmarks/ooc_traversal.md) uses the
`bench-traversal` feature to isolate individual changes and replay the old
scalar search. Production builds include prefetch, four-way scoring and
adaptive tracking without a feature flag.
