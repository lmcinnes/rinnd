# Distributed graph construction on CCNews

`build_distributed` accepts a scheduled input, writes a standalone global
index and returns a build report. See the [Python examples](../crates/rinnd-ooc/README.md#build-from-dask-or-ray)
and the [benchmark driver](ooc_distributed.py). The
[raw measurements](ooc_distributed_results.jsonl) include timings, graph
checksums, query ID hashes, sampled RSS and payload sizes.

## Workload

One Apple M2 Max host with 64 GiB of memory and local APFS storage.
Each run starts a fresh Python 3.12 process. Dask Distributed 2026.11.0
uses two separate worker processes with four threads each. Ray 2.61.0
uses an eight-CPU local runtime, a 2 GiB object store and two concurrent
four-CPU graph tasks. The normal local baseline builds one shard at a
time with eight threads. A four-thread local control checks whether changing
the thread count inside NN-Descent changes the graph. All coordinator
partition, merge and preparation stages use eight threads.

The input is the [CCNews fixture](ooc_rerank.md), 495,328 normalized FP32
vectors of dimension 768. The file is read once before timing to warm
the cache. All outputs are fresh. Local reads the raw file directly.
Dask gets a lazy Array of 61 delayed row chunks. Ray gets a Dataset that
maps ranges of chunk IDs to vector batches. These fixture readers use
the same local file to generate 8,192-row blocks with a short tail.
Real cluster input tasks need access to their own source. Shard tasks
consume arrays and never read the coordinator's files.

The native settings match the [B4 build](ooc_native.md). All paths use
16 ID-only partitions, 130,000 rows per shard at most, overlap three,
100,000 training samples, seed 42, 30 non-self neighbors and width 60.
The global index uses original row order and unit-cosine output. The driver
verifies both quantizers after scheduler shutdown using the final 700 queries
and the existing search settings. Candidate width is 16 for both.
SQ4 uses epsilon 0.115 and reranks 12. SQ8 uses 0.080 and reranks 10.

## Build cost

All times are seconds. The main comparison averages two fresh runs per
engine. The control ran once. We reversed scheduler order for the second
pair of runs and added explicit result shape and duplicate-neighbor
checks before committing each shard. Startup covers scheduler imports, cluster creation
and lazy input construction. Build wall time starts with the supplied
object or local path and ends when SQ4 is published. It includes staging,
worker transfers, checkpointing and local processing. The separate SQ8
preparation reuses the same merged graph after scheduler shutdown.

| Engine | Startup | Stage | Partition | Shard graphs | Merge | SQ4 prep | Build to SQ4 | SQ8 prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Local 1 × 8 | 0.00 | 0.00 | 1.22 | 50.74 | 0.27 | 4.56 | 56.80 | 4.18 |
| Dask 2 × 4 | 0.58 | 2.73 | 1.20 | 52.12 | 0.33 | 4.63 | 61.00 | 4.17 |
| Ray 2 × 4 | 4.08 | 3.04 | 1.20 | 51.30 | 0.36 | 4.63 | 60.51 | 4.21 |
| Local control 1 × 4 | 0.00 | 0.00 | 1.23 | 87.94 | 0.27 | 4.57 | 94.01 | 4.18 |

The distributed shard phase includes worker scheduling, transporting
input and results, validation and durable publication. The single-host
timings give no evidence of a speedup over an eight-thread native build.
The four-thread control uses half the compute budget and exists to check
graph parity. Timing differences between schedulers are too small to
choose a winner from two runs.

## Memory, storage and traffic

| Engine | Peak driver RSS (GiB) | Peak summed process RSS (GiB) | Work directory (GiB) |
|---|---:|---:|---:|
| Local 1 × 8 | 2.18 | 2.18 | 0.68 |
| Dask 2 × 4 | 2.51 | 5.87 | 2.10 |
| Ray 2 × 4 | 4.17 | 10.07 | 2.10 |
| Local control 1 × 4 | 3.32 | 3.32 | 0.68 |

RSS is sampled every 200 ms during the build. Values are the highest
observed across runs. The initial local run lacked process enumeration
permission, so only its repeat contributes memory data. The tree sum
can count shared memory and mapped pages multiple times, especially
with Ray. It is an indicator of per-process pressure. It cannot measure
unique physical memory. Workspace size excludes both published indexes
and scheduler temporary files.

The coordinator ingests 1.42 GiB of vectors, then sends 4.25 GiB
to workers because each row belongs to three shards. Workers return
0.50 GiB of graph arrays. These are logical sizes before compression
or framing. They are independent of the actual network path or object
store copies. Reusing a verified snapshot skips the initial stream.

**Recommendation.** Use the scheduler frontend when vectors are already
scheduled, when the upstream transformation runs on a cluster or when
worker CPU capacity exceeds the coordinator's. Use local construction
for raw data on this host. Before extending to larger clusters, measure
link saturation and compare worker-side routing and scatter against
passing each overlapping shard through the coordinator.

## Correctness and recovery

All runs reproduced the ordered source SHA-256 and B1 label CRC32
`3595357338`. At four threads per shard, both schedulers and local
construction produced the same 16 shard checksums. Direct comparisons
of the complete merged graph and both published index directories
against the four-thread control were byte-identical. The merged
neighbor ID and distance CRC32s were `2921457210` and `1793644476`.

| Threads per shard | Engines | SQ4 hits / 7,000 | SQ4 recall@10 | SQ8 hits / 7,000 | SQ8 recall@10 |
|---:|---|---:|---:|---:|---:|
| 8 | Local | 6,700 | 95.71% | 6,681 | 95.44% |
| 4 | Local, Dask, Ray | 6,696 | 95.66% | 6,679 | 95.41% |

The eight-thread local graph differs slightly. Keep the number of
threads per shard fixed to reproduce the same approximate graph on
this host. No search parameter was changed to compensate.

The [scheduler tests](../crates/rinnd-ooc/tests/test_distributed.py)
use real workers. They exercise rechunking, unknown row counts, delayed
Ray batches, ordered block refs, Arrow embeddings, an upstream retry,
a stop after the first committed graph and rejection of malformed
worker results. The Dask test explicitly evicts cached blocks. With
320 MiB of retained pressure objects in a 256 MiB Ray store, Ray logged
208 MiB spilled across 27 objects and the test still matched local output.
These small recovery checks leave sustained memory pressure, node loss
and cross-host network throughput to be measured.

## Reproduce

Build the wheel with both optional extras, install `psutil`, and prepare
the CCNews fixture. Run each command in a fresh directory. Allow about
5.6 GiB per distributed run for the workspace and both indexes.

```sh
python -m pip install './crates/rinnd-ooc[dask,ray]' psutil
export RAY_USAGE_STATS_ENABLED=0 RAY_DATA_DISABLE_PROGRESS_BARS=1
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python benchmarks/ooc_distributed.py local .data/d-local
python benchmarks/ooc_distributed.py local .data/d-control --local-shard-threads 4
python benchmarks/ooc_distributed.py dask .data/d-dask --check-against .data/d-control
python benchmarks/ooc_distributed.py ray .data/d-ray --check-against .data/d-control
RINND_OOC_SPILL_TEST=1 python -m pytest -q crates/rinnd-ooc/tests/test_distributed.py
```

The benchmark starts local worker processes and needs loopback sockets
and process-tree memory access. Native partition, graph, merge and
preparation stages create their own thread pools.
