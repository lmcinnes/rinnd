# Worker-side routing and merging on CCNews

This comparison uses the original eager D2 shuffle. See the
[follow-up memory and spill measurements](ooc_shuffle_memory.md)
for the current automatic layout.

**D2 reduced logical coordinator traffic by 74.2%.** It kept graph
candidates on the workers and produced byte-identical D1 and D2
indexes for both quantizers. Local construction remained fastest on
this host. The extra scheduler storage and worker memory matter when
choosing between the [two strategies](../crates/rinnd-ooc/README.md#worker-side-routing-and-merging-d2).

## Comparison

The table uses fresh work directories and the same warm raw source on
one M2 Max with 64 GiB of RAM and APFS. Each strategy has eight compute
threads. Local builds one shard at a time. Dask uses two worker processes
with four threads each. Ray uses two concurrent four-CPU tasks and a
2 GiB object store. Inputs are lazy Dask Arrays or Ray Datasets. The
[benchmark driver](ooc_distributed.py) generates 61 source blocks of
up to 8,192 rows from the same file. The caller owns the scheduler.
Worker tasks do not open coordinator files.

These are individual runs, with scheduler startup separate from build
time through SQ4 publication. We ran local, D1 Dask and D1 Ray first,
then D2 Dask and D2 Ray. We repeated D2 in reverse order after releasing
consumed source and candidate references earlier. Tables show the final
implementation. All seven runs are in the [raw results](ooc_shuffle_results.jsonl).
Small differences in wall time should be treated as inconclusive.

| Build | Startup (s) | Build to SQ4 (s) | Coordinator (GiB) | Driver peak (GiB) | Peak summed RSS (GiB) | Work (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| Local | 0.00 | 57.14 | 0.00 | 2.18 | 2.18 | 0.68 |
| Dask D1 | 0.61 | 62.76 | 6.17 | 2.10 | 5.00 | 2.10 |
| Dask D2 | 0.61 | 62.35 | 1.59 | 2.03 | 8.29 | 1.60 |
| Ray D1 | 4.06 | 60.12 | 6.17 | 3.92 | 9.51 | 2.10 |
| Ray D2 | 3.90 | 61.51 | 1.59 | 3.60 | 17.80 | 1.60 |

| Build | Stage (s) | Partition and route (s) | Shards (s) | Merge (s) | SQ4 prep (s) | Extra SQ8 prep (s) |
|---|---:|---:|---:|---:|---:|---:|
| Local | 0.00 | 1.25 | 50.94 | 0.27 | 4.68 | 4.20 |
| Dask D1 | 2.68 | 1.23 | 54.05 | 0.26 | 4.54 | 4.19 |
| Dask D2 | 3.91 | 3.11 | 49.96 | 0.86 | 4.51 | 4.10 |
| Ray D1 | 2.96 | 1.22 | 51.17 | 0.26 | 4.51 | 4.10 |
| Ray D2 | 3.76 | 2.90 | 49.59 | 0.72 | 4.53 | 4.10 |

In the first D2 runs, Dask took 62.56 s and Ray took 62.39 s. Peak
summed RSS was 8.66 and 17.46 GiB, respectively. Releasing references
earlier helped Dask's measured peak slightly. The two runs do not
establish a consistent memory reduction.

## Traffic and memory

The coordinator count measures uncompressed application payloads
crossing the driver boundary. We count input vectors once when staged,
a model once when placed in the scheduler, and subsequent labels, block
digests, checksums and merged results by array or field size. This excludes
scheduler messages, serialization framing, retries and worker-to-worker
traffic. Actual cross-host network bytes remain unmeasured.

| Payload | D1 bytes | D2 bytes |
|---|---:|---:|
| Ordered FP32 input to driver | 1,521,647,616 | 1,521,647,616 |
| Shard vectors from driver | 4,564,942,848 | 0 |
| Unmerged graph arrays to driver | 534,954,240 | 0 |
| Router and input digests from driver | 0 | 51,168 |
| Labels to driver | 0 | 5,943,936 |
| Membership and candidate checksums with counts | 0 | 5,440 |
| Merged graph arrays to driver | 0 | 178,318,080 |
| **Total** | **6,621,544,704** | **1,705,966,240** |

After staging, D2 reduces coordinator payload from 4.75 GiB to
176 MiB. The overlap still generates 4.25 GiB of vector payloads and
0.50 GiB of graph candidates before counting row IDs. D2 moves them
through the scheduler. The raw result fields `input_bytes` and
`result_bytes` describe shard kernel input and output sizes in both
strategies. Use `coordinator_bytes` for driver traffic. Local uses
no scheduler.

RSS samples were taken every 200 ms until SQ4 publication. Summing the
driver, children and runtime processes can double-count shared pages,
particularly with Ray. These numbers can overstate unique resident memory.
Ray logged 5,544 MiB spilled during the final D2 run and restored
objects while the graph jobs ran. Work directory size excludes scheduler
spill and both published indexes. D2 saves the 0.50 GiB B2 graph copy
on the coordinator. Its intermediate graph pieces live in the scheduler
and are rebuilt if a run stops before the merge has finished.

## Graph identity and recall

The [CCNews fixture](ooc_rerank.md) has 495,328 normalized 768-dimensional
vectors. We used 16 overlapping partitions with a 130,000-row cap,
spill three, a 100,000-row training sample and seed 42. Each shard
kept 30 neighbors at build width 60. D2 used 61 worker routing tasks
and 16 worker merge tasks of at most 32,768 rows. Training, checkpoint
publication and B4 preparation ran on the coordinator.

All builds shared the ordered input digest and B1 label CRC32
`3595357338`. D2 matched the D1 merged graph, SQ4 index and SQ8 index
byte for byte. Merged ID and distance CRC32s were `2921457210` and
`1793644476`. The eight-thread local graph differs slightly from graphs
built with four threads per shard. The [earlier four-thread local control](ooc_distributed.md)
reproduced those same checksums.

| Build | SQ4 recall@10 | SQ8 recall@10 |
|---|---:|---:|
| Local, eight threads per shard | 95.71% | 95.44% |
| D1 and D2, both schedulers | 95.66% | 95.41% |

Both indexes were verified after scheduler shutdown. SQ8 preparation
reused each merged graph. We used the final 700 held-out queries, unit
cosine output and candidate width 16. SQ4 used epsilon 0.115 with 12
rerank candidates, SQ8 used 0.080 with 10. Each distributed run returned
identical ordered neighbor IDs for each quantizer.

## Reproduce

Use the [same environment and fixture](ooc_distributed.md#reproduce)
with Python 3.12, Dask Distributed 2026.11.0 and Ray 2.61.0. Each command
requires a fresh destination. Run the commands sequentially with loopback
sockets and process-tree memory sampling enabled.

```sh
python benchmarks/ooc_distributed.py local .data/d2-local
python benchmarks/ooc_distributed.py dask .data/d1-dask
python benchmarks/ooc_distributed.py ray .data/d1-ray --check-against .data/d1-dask
python benchmarks/ooc_distributed.py ray .data/d2-ray --shuffle --shuffle-layout eager --check-against .data/d1-dask
python benchmarks/ooc_distributed.py dask .data/d2-dask --shuffle --shuffle-layout eager --check-against .data/d1-dask
```
