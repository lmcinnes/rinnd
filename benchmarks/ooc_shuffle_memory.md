# D2 shuffle memory on CCNews

**On-demand shard assembly lowered peak summed RSS on both schedulers.**
On a single Ray node with a 2 GiB object store, releasing rows with no
remaining consumers also eliminated observed spill I/O. Both changes
preserved the [original D2](ooc_shuffle.md) coordinator payload, graph
files, standalone indexes and recall.

## Results

Two runs per main configuration on a warm source, averaged below.
All memory and spill figures are GiB. Time is wall clock through
SQ4 publication.

| Scheduler | Layout | Peak summed RSS | Peak driver | Spill writes | Restores | Build (s) |
|---|---|---:|---:|---:|---:|---:|
| Ray | Eager | 17.38 | 3.59 | 5.15 | 3.38 | 63.97 |
| Ray | Auto | 11.42 | 3.56 | 0 | 0 | 60.72 |
| Dask | Eager | 8.30 | 2.02 | 0 | 0 | 61.41 |
| Dask | Auto | 5.05 | 2.04 | 0 | 0 | 62.89 |

Peak summed RSS fell **34.3% on Ray** and **39.1% on Dask**.
Ray averaged 3.24 s faster (5.1%). Dask averaged 1.48 s slower
(2.4%). The memory effects were much more consistent than the timing
differences. Two trials per layout give a limited estimate of runtime.

The primary control is a fresh run of the previous D2 wheel. The eager
repeat uses the compatibility option in the new wheel. The optimized
pairs include the initial implementation of each path and a repeat with
automatic layout selection. The [nine run records](ooc_shuffle_memory_results.jsonl)
are in execution order. The `run` label distinguishes the initial runs,
which predate some layout diagnostics. The `gather-ray` run isolates the
effect of skipping early release.

| Run | Peak summed RSS | Driver | Largest child | Spill writes | Restores | Build (s) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline-ray` | 17.21 | 3.60 | 3.46 | 5.24 | 3.36 | 63.29 |
| `control-ray` | 17.55 | 3.58 | 3.60 | 5.06 | 3.40 | 64.65 |
| `gather-ray` | 13.09 | 3.75 | 3.49 | 1.60 | 0 | 59.63 |
| `split-ray` | 11.40 | 3.56 | 3.53 | 0 | 0 | 60.79 |
| `repeat-ray` | 11.44 | 3.56 | 3.62 | 0 | 0 | 60.65 |
| `baseline-dask` | 8.29 | 2.02 | 4.05 | 0 | 0 | 62.52 |
| `control-dask` | 8.31 | 2.01 | 4.06 | 0 | 0 | 60.30 |
| `gather-dask` | 5.05 | 2.02 | 2.47 | 0 | 0 | 62.06 |
| `repeat-dask` | 5.05 | 2.05 | 2.47 | 0 | 0 | 63.71 |

Ray's average largest-child RSS stayed near 3.5 GiB, moving from 3.53
to 3.58 GiB. The reduction in total RSS does not imply smaller individual
graph workers. Dask's largest child fell from 4.06 to 2.47 GiB. Ray
routing fell from 2.83 to 1.78 s and shard construction from 51.63 to
49.78 s. Dask routing fell from 3.06 to 2.53 s while the shard phase
rose from 49.07 to 50.93 s.

## What changed

Each of the 495,328 normalized 768-dimensional vectors belongs to three
shards. The original shuffle materialized 4.25 GiB of FP32 pieces before
graph construction. The new paths retain a single 1.42 GiB vector set
and 2.83 MiB of block-relative row offsets for this fixture. Additional
memory is needed for active shards, temporary blocks, graph workspaces,
scheduler metadata and candidate arrays. The candidate exchange, including
row IDs, falls from 521.51 to 345.78 MiB by carrying signed 32-bit IDs.
The merge widens IDs before validation, checksum calculation and publication.

- **Ray on one node** reads one referenced block at a time directly into
  a preallocated shard. Gathering alone brought peak summed RSS to
  13.09 GiB with 1.60 GiB written and no restores in 59.63 s.
  The five largest shards account for all three memberships of 60,690
  vectors. Separating those rows in a bounded pass makes 177.80 MiB
  releasable once these tasks finish. The extra copy cost about one
  second in this comparison. Both runs with early release had zero
  reported spill.
- **Dask** selects only the rows for active shards on each routing worker.
  At most two shards were active. A graph worker still receives pieces
  and assembles a contiguous shard. Multi-node Ray uses the projection
  path with Ray task placement. Only single-host runs were measured.

The [layout guide](../crates/rinnd-ooc/README.md#worker-side-routing-and-merging-d2)
explains the automatic choice and explicit overrides. The 75% capacity
threshold and 40% membership cutoff are heuristics. Concurrent workloads,
different overlap and larger sources can still cause spills. In particular,
auto retains the eager layout when the FP32 source exceeds the Ray threshold.
This test does not establish the crossover for out-of-RAM inputs.

## Measurement scope

- One M2 Max, 64 GiB RAM, APFS, Python 3.12. Each run started a fresh
  scheduler and used fresh work and output directories. The raw file
  was warmed first. Dask Distributed 2026.11.0 ran two processes with
  8 GiB each. Ray 2.61.0 used eight CPUs and a 2 GiB object store.
- 61 lazy input blocks of up to 8,192 rows, 16 shards capped at 130,000
  rows, 100,000 training rows, seed 42, squared Euclidean routing and
  unit cosine export. Two concurrent four-thread builds used 30 neighbors
  at width 60. Sixteen distributed merge tasks covered up to 32,768 rows
  each. Build time includes staging through SQ4 publication. Scheduler
  startup, subsequent SQ8 preparation from the same graph and checks
  are timed separately or excluded.
- RSS was sampled every 200 ms through SQ4 publication. Tree RSS sums
  the driver and all descendants at each sample, including runtime
  processes. It can count shared pages multiple times, especially on Ray.
  Driver and largest-child peaks are independent maxima. Short spikes
  can fall between samples.
- Spill I/O is the difference in cumulative scheduler counters around
  the build. Dask reports serialized disk writes and reads from its
  spill buffers. Ray reports bytes spilled and restored via its object
  store statistics. These counters exclude intentional staging and
  index writes. OS caching can change physical device traffic. A separate
  forced Dask eviction and reload registered 524,516 bytes in each direction.
- The coordinator handled **1,705,966,240 bytes (1.59 GiB)** in every
  run, including the 1,521,647,616-byte staging pass. These are logical
  payload sizes. They exclude scheduler framing, retries and worker
  transfers. Raw `input_bytes` and `result_bytes` measure graph kernel
  arrays before transport optimizations.

## Graph and recall checks

The benchmark compared all merged graph and SQ4/SQ8 index files against
the original Ray build byte for byte. All runs had B1 label CRC32
`3595357338`, merged ID CRC32 `2921457210` and distance CRC32 `1793644476`.
After worker shutdown both verified indexes returned identical ordered
neighbor IDs per quantizer on the last 700 held-out queries.

| Quantizer | Candidate width | Epsilon | Rerank width | Hits | Recall@10, all runs |
|---|---:|---:|---:|---:|---:|
| SQ4 | 16 | 0.115 | 12 | 6,696 / 7,000 | 95.66% |
| SQ8 | 16 | 0.080 | 10 | 6,679 / 7,000 | 95.41% |

## Reproduce

Use the [CCNews fixture and thread settings](ooc_distributed.md#reproduce).
The [driver](ooc_distributed.py) needs loopback sockets, process-tree
access, and `grpcio` for Ray spill statistics. The optional Ray counter
reader uses the private API from the measured Ray version. Run these
commands sequentially with fresh directories. Allow about 5.1 GiB
per run plus scheduler spill space.

```sh
python -m pip install './crates/rinnd-ooc[dask,ray]' psutil grpcio
python benchmarks/ooc_distributed.py ray .data/eager-ray --shuffle --shuffle-layout eager --spill-stats
python benchmarks/ooc_distributed.py ray .data/gather-ray --shuffle --shuffle-layout gather --spill-stats --check-against .data/eager-ray
python benchmarks/ooc_distributed.py ray .data/auto-ray --shuffle --spill-stats --check-against .data/eager-ray
python benchmarks/ooc_distributed.py dask .data/eager-dask --shuffle --shuffle-layout eager --spill-stats --check-against .data/eager-ray
python benchmarks/ooc_distributed.py dask .data/auto-dask --shuffle --spill-stats --check-against .data/eager-ray
```
