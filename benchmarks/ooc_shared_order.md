# Shared FP32 row order on CCNews

**Neighbor chains reduce the FP32 page footprint by 33–36%.** Use
`shared_row_order="neighbor_chain"` when the graph and codes are likely to
stay warm but the shared vectors may require disk reads. Original ID order
remains the default. It avoids an extra ordering pass and the persistent
ID-to-position map.

With two probes and only the FP32 rows cold, mean latency fell 24.4%
for SQ4 and 18.7% for SQ8. With every file cold, the same depth-4
reader improved by 4.8% and 3.2%. The smaller gain reflects the cost
of loading the unchanged graphs and codes. Cold mmap improved by
12.5% and 8.4%, although positioned reads were faster for both layouts.

Warm depth-4 means improved by 4–8% across the four comparisons.
Warm mmap results were mixed. The two-probe SQ8 mean rose from 136.4
to 137.9 µs. Small timing differences should be interpreted cautiously
given three repetitions and variable tail latency.

## What changed

Both indexes store one copy of each of the same 495,328 unit-normalized
768-dimensional FP32 rows. Both use 16 overlapping B1 shards with three
memberships per row. The local graphs and scalar codes use neighbor-chain
order in **both** versions. Only the shared FP32 layout changes.

The new writer processes the largest B2 shards first and breaks ties by
cluster ID. It starts at the smallest unplaced ID, follows the nearest
unplaced neighbor and restarts when necessary. Once a row has been placed,
every subsequent membership refers to the same slot. Placement needs
one shard at a time and a temporary file-backed table of eight bytes per
global ID. The committed map costs 3.78 MiB on CCNews. The padded FP32
payload remains 1,451.2 MiB. The map is included in fully cold reads.

On each query the reader sorts the local shortlists by physical position,
removes duplicates, coalesces page reads and scores each unique row once.
The output uses original IDs, including for distance ties. The driver
verified the entire permutation and every row bit-for-bit. It also checked
the identity of the routing inputs, the complete local shard manifests and
checksums, the shortlist and exact score counts, and identical top-10 IDs
and distances across all 1,000 queries. SQ4 and SQ8 used the same permutation.

## FP32 page footprint

| SQ | Probes | Recall@10 | Original pages | Chain pages | Saved | Original pages/query | Chain pages/query |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 95.40% | 11,143 | 7,116 | 36.1% | 17.12 | 10.72 |
| 4 | 3 | 95.57% | 14,528 | 9,570 | 34.1% | 22.89 | 14.69 |
| 8 | 2 | 95.64% | 9,044 | 5,868 | 35.1% | 13.69 | 8.76 |
| 8 | 3 | 95.40% | 11,979 | 7,980 | 33.4% | 18.53 | 12.13 |

The page totals count each distinct 16 KiB page once across the 700
evaluation queries. Pages per query count the same page again when a
later query needs it. The independent [candidate replay](ooc_shared_pages.py)
recovers each local shortlist before top-10 truncation. It takes the
union per query and counts both pages of any row that spans a boundary.

### Only FP32 rows cold, depth-4 positioned reads

| SQ | Probes | Original MiB | Chain MiB | Original mean µs | Chain mean µs | Mean saved | Original p95 µs | Chain p95 µs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 174.1 | 111.2 | 679.2 | 513.8 | 24.4% | 986.2 | 879.6 |
| 4 | 3 | 227.0 | 149.5 | 833.5 | 623.2 | 25.2% | 1,259.1 | 1,078.4 |
| 8 | 2 | 141.3 | 91.7 | 671.8 | 546.3 | 18.7% | 1,063.1 | 984.2 |
| 8 | 3 | 187.2 | 124.7 | 858.7 | 656.6 | 23.5% | 1,416.6 | 1,189.0 |

With only the FP32 file cold, the graph, code, routing and ID files
were fully cached. In every one of the 24 runs the measured read bytes
equaled the distinct FP32 page count multiplied by 16 KiB. The number
of resident FP32 pages after each run also matched the replay.

## End-to-end latency

Warm runs recorded zero query disk reads. Peak RSS includes Python
and resident mappings up through the single-query measurements. Cold tables count all bytes
read during individual requests, including lazy shard opens. The final
column counts resident pages of the FP32 file after the last request.
Memory mapping can bring in additional pages through OS read-ahead.
At two probes the SQ4 chain saved 62.9 MiB of FP32 page reads.
With all files cold, including the 3.78 MiB map, the net reduction was
59.1 MiB. The corresponding SQ8 savings were 49.6 MiB and 45.9 MiB.

### Warm files, depth-4 positioned reads

| SQ | Probes | Order | Mean µs | p95 µs | QPS | Peak RSS MiB |
|---:|---:|---|---:|---:|---:|---:|
| 4 | 2 | Original | 163.3 | 234.7 | 6,123 | 782.5 |
| 4 | 2 | Chain | 153.4 | 236.5 | 6,519 | 786.3 |
| 4 | 3 | Original | 193.6 | 259.4 | 5,166 | 806.1 |
| 4 | 3 | Chain | 177.4 | 249.1 | 5,639 | 809.8 |
| 8 | 2 | Original | 193.6 | 304.5 | 5,164 | 1,282.6 |
| 8 | 2 | Chain | 185.5 | 308.5 | 5,392 | 1,286.3 |
| 8 | 3 | Original | 224.3 | 322.0 | 4,458 | 1,328.8 |
| 8 | 3 | Chain | 212.2 | 311.4 | 4,713 | 1,332.6 |

### All files cold, depth-4 positioned reads

| SQ | Probes | Order | Mean ms | p95 ms | QPS | Total reads MiB | FP32 pages resident |
|---:|---:|---|---:|---:|---:|---:|---:|
| 4 | 2 | Original | 5.25 | 22.39 | 191 | 938.5 | 11,143 |
| 4 | 2 | Chain | 5.00 | 21.59 | 200 | 879.4 | 7,116 |
| 4 | 3 | Original | 5.48 | 28.79 | 183 | 1,010.8 | 14,528 |
| 4 | 3 | Chain | 5.20 | 26.53 | 192 | 937.1 | 9,570 |
| 8 | 2 | Original | 8.26 | 37.18 | 121 | 1,429.8 | 9,044 |
| 8 | 2 | Chain | 8.00 | 35.67 | 125 | 1,383.9 | 5,868 |
| 8 | 3 | Original | 8.67 | 43.36 | 115 | 1,506.2 | 11,979 |
| 8 | 3 | Chain | 8.31 | 41.59 | 120 | 1,447.5 | 7,980 |

### Warm files, FP32 mmap

| SQ | Probes | Order | Mean µs | p95 µs | QPS | Peak RSS MiB |
|---:|---:|---|---:|---:|---:|---:|
| 4 | 2 | Original | 107.5 | 174.5 | 9,302 | 1,023.1 |
| 4 | 2 | Chain | 102.3 | 174.0 | 9,778 | 941.2 |
| 4 | 3 | Original | 127.7 | 181.8 | 7,829 | 1,114.8 |
| 4 | 3 | Chain | 124.1 | 184.1 | 8,061 | 1,014.8 |
| 8 | 2 | Original | 136.4 | 240.5 | 7,330 | 1,477.8 |
| 8 | 2 | Chain | 137.9 | 249.1 | 7,252 | 1,414.0 |
| 8 | 3 | Original | 159.2 | 243.6 | 6,281 | 1,584.5 |
| 8 | 3 | Chain | 152.9 | 239.5 | 6,540 | 1,504.1 |

### All files cold, FP32 mmap

| SQ | Probes | Order | Mean ms | p95 ms | QPS | Total reads MiB | FP32 pages resident |
|---:|---:|---|---:|---:|---:|---:|---:|
| 4 | 2 | Original | 6.73 | 24.22 | 149 | 1,112.7 | 22,287 |
| 4 | 2 | Chain | 5.89 | 22.42 | 170 | 988.9 | 14,118 |
| 4 | 3 | Original | 7.53 | 28.80 | 133 | 1,237.8 | 29,056 |
| 4 | 3 | Chain | 6.49 | 27.88 | 154 | 1,084.5 | 19,004 |
| 8 | 2 | Original | 9.54 | 38.50 | 105 | 1,571.1 | 18,088 |
| 8 | 2 | Chain | 8.73 | 37.17 | 115 | 1,474.9 | 11,693 |
| 8 | 3 | Original | 10.31 | 44.96 | 97 | 1,693.3 | 23,955 |
| 8 | 3 | Chain | 9.42 | 42.16 | 106 | 1,570.5 | 15,848 |

## Protocol and reproduction

We kept the [C1 settings](ooc_routed.md#routing-coverage-and-recall)
and [shared reranking widths](ooc_shared.md#accuracy-and-exact-work).
Each visited graph retained 16 traversal candidates, with 12 shortlisted
for SQ4 and 10 for SQ8. Two probes used epsilon 0.065 and 0.060 for
SQ4 and SQ8 respectively. Three probes used 0.035 and 0.030. The
two-probe settings came from C1’s exploratory follow-up after its
first calibration missed 95% on evaluation. The three-probe settings
cleared the original target. This comparison did no new tuning.

An Apple M2 Max with 64 GiB of RAM and local APFS ran the public Python
API from one release build. One client issued 700 individual requests.
The 16-slot cache can retain every open shard. Each condition used three
fresh processes, alternating the layout measured first. Tables give
medians of the three worker means, p95s and throughputs. Each worker
used a new APFS clone. We checked page residency with `mincore` before
opening and sampled FP32 residency after the timed requests. Warm
workers also ran the first 300 queries before timing. Cold runs had
no warm-up. Pages can warm over the 700 requests. Device cache state
was uncontrolled. We used macOS process counters for read volume.
Open time is separate. All timing includes routing, workspace setup,
local graph walks, ID translation and exact reranking. The driver
checks each worker's ID and distance checksums against the original
benchmark. Warm batches are checked separately outside the timing loop.

Use the [shared FP32 fixture](ooc_shared.md#method-and-reproduction),
the original per-shard C1 indexes for replay and their B1 and B2 inputs.
The [driver](ooc_shared_order.py) writes `c1-shared-chain/sq4` and
`c1-shared-chain/sq8` next to the existing indexes. Skip preparation
to reuse these outputs.

```sh
python -m pip install ./crates/rinnd-ooc
python benchmarks/ooc_shared_order.py --prepare > /tmp/order-build.jsonl
python benchmarks/ooc_shared_order.py --verify > /tmp/order-checks.jsonl
python benchmarks/ooc_shared_order.py --run /tmp/order-checks.jsonl > /tmp/order-passes.jsonl
cat /tmp/order-{build,checks,passes}.jsonl > /tmp/order.jsonl
python benchmarks/ooc_shared_order.py --summarize /tmp/order.jsonl
```

Running `python benchmarks/ooc_shared_order.py` without arguments checks
the [archived results](ooc_shared_order_results.jsonl) and reproduces
the [summary CSV](ooc_shared_order_summary.csv).
