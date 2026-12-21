# Production routed storage on CCNews

**Use compact graphs for both precisions.** With local codes they
preserved the previous IDs and distances and cut cold mean latency by
about 6%. For warm SQ4, local codes gave the lowest mean. For warm SQ8,
shared codes reduced mean latency by 9.4% against the new local-code
default. Sharing also roughly halved cold latency and peak process RSS
at both precisions compared with the previous format.

For a service starting on cold files, give `PartitionedIndex.open` a
`service_cache_bytes` allowance if the files fit. Prewarming the compact
graph and shared codes reduced the time for open plus 700 queries to
0.85 s for SQ4 and 0.88 s for SQ8. On an already resident index the
service correctly skipped all prewarm reads, but checking residency
still took time. Use lazy opening for short sessions and known warm files.

## Layouts and recall

The [public API](../crates/rinnd-ooc/README.md#search-retained-shards)
prepares and opens the new indexes without the private experimental
feature. All three layouts use the same retained B2 graphs and
neighbor-chain FP32 placement.

- **Legacy** is a previously published routed v3 index with 64-bit
  neighbor IDs and separate codes per shard.
- **Compact** is the new v4 default. Local neighbor IDs occupy 32 bits
  and CSR offsets retain 64 bits. The quantizer remains local.
- **Shared** is v4 with `code_store="shared"`. The writer fits one
  quantizer from the shared FP32 store and writes one code per global
  row. Each shard has a 32-bit local-to-global slot map on CCNews.

| Precision | Layout | Epsilon | Recall@10 | Graph MiB | Codes MiB | Cache allowance MiB |
|---|---|---:|---:|---:|---:|---:|
| SQ4 | Legacy | 0.065 | 95.40% | 117.5 | 544.3 | 662.23 |
| SQ4 | Compact | 0.065 | 95.40% | 64.4 | 544.3 | 609.19 |
| SQ4 | Shared | 0.080 | 95.09% | 64.4 | 187.1 | 251.86 |
| SQ8 | Legacy | 0.060 | 95.64% | 117.5 | 1,088.5 | 1,206.44 |
| SQ8 | Compact | 0.060 | 95.64% | 64.4 | 1,088.5 | 1,153.39 |
| SQ8 | Shared | 0.065 | 95.59% | 64.4 | 368.5 | 433.25 |

Graph includes offsets and neighbor IDs. Codes include affine parameters
and any slot maps. The allowance is the combined size rounded up per file
to 16 KiB pages. Use `index.prewarm_report["required_cache_bytes"]` for
the exact threshold. Leave separate room for routing data, IDs, FP32
pages and query workspaces. The 1,451.19 MiB FP32 file is identical in
size and order across layouts.

The driver uses the [previously calibrated two-probe settings](ooc_cold_search.md#recall-and-comparability).
On 700 evaluation queries, SQ4 scored 6,678/7,000 hits with local codes
and 6,656/7,000 with shared codes. SQ8 scored 6,695 and 6,691 hits.
Shared SQ4 cleared the threshold by six hits. Check recall on the
deployment workload before switching quantizers. All six configurations
reproduced their reference IDs, distance checksums, shortlist counts and
exact score counts. The CCNews preparation pass used the B1 ID shards
and original normalized FP32 source. No merged graph was needed.

## Warm cache

The first five measurement columns use a lazy open. The last two use the
service policy with the same resident files. Both issued zero disk
reads over the timed queries. The service reported `already_warm` on
every warm run. All latency columns are per request except open time.

| Precision | Layout | Mean µs | p95 µs | QPS | RSS MiB | Open ms | Service open ms | Service mean µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SQ4 | Legacy | 151.8 | 232.6 | 6,588 | 787 | 0.24 | 14.80 | 156.2 |
| SQ4 | Compact | 150.5 | 226.9 | 6,644 | 736 | 0.24 | 13.44 | 150.6 |
| SQ4 | Shared | 162.5 | 261.8 | 6,155 | 387 | 0.27 | 6.97 | 161.3 |
| SQ8 | Legacy | 188.8 | 307.2 | 5,295 | 1,287 | 0.24 | 24.95 | 188.2 |
| SQ8 | Compact | 188.0 | 302.8 | 5,318 | 1,236 | 0.22 | 23.88 | 184.9 |
| SQ8 | Shared | 170.3 | 287.0 | 5,872 | 567 | 0.27 | 10.40 | 170.4 |

The difference between legacy and compact warm means is under 1% at
both precisions. With shared codes, SQ4 was 8.0% slower than compact
local codes. The five SQ4 run means were 159.1–166.6 µs versus
148.8–153.0 µs. SQ8 was faster with shared codes in all five runs,
with means of 167.6–173.8 µs versus 178.3–189.2 µs.

## Cold cache, lazy opening

The first result includes index open and the first request. Total time
and read volume cover open and all 700 calls. Query means, p95 and QPS
exclude open time.

| Precision | Layout | Mean µs | p95 µs | QPS | Read MiB | RSS MiB | First result ms | Total ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SQ4 | Legacy | 4,960.6 | 22,053 | 202 | 879.5 | 762 | 56.1 | 3,474 |
| SQ4 | Compact | 4,654.1 | 20,529 | 215 | 827.4 | 715 | 58.8 | 3,259 |
| SQ4 | Shared | 2,575.6 | 7,336 | 388 | 470.2 | 373 | 66.5 | 1,807 |
| SQ8 | Legacy | 8,150.2 | 36,901 | 123 | 1,383.9 | 1,230 | 60.5 | 5,707 |
| SQ8 | Compact | 7,661.4 | 34,457 | 131 | 1,331.9 | 1,184 | 59.2 | 5,364 |
| SQ8 | Shared | 3,714.7 | 15,288 | 269 | 634.5 | 551 | 72.5 | 2,605 |

Against legacy, compact graphs with shared codes reduced mean latency by
48.1% for SQ4 and 54.4% for SQ8. The corresponding p95 reductions were
66.7% and 58.6%. The first result took longer by 10–12 ms. These numbers
describe a cold start followed by repeated queries. The cache can warm
throughout the run.

## Cold cache, combined service prewarming

Each reader received exactly its measured allowance. The open call
includes checking residency and reading cold graph and scalar code
ranges. Other files start cold. All runs reported `prewarmed` and zero
cached shard handles at open. The service policy applies once per
generation open, independently of subsequent shard evictions.

| Precision | Layout | Open ms | First result ms | Mean µs | p95 µs | QPS | Query MiB | Total MiB | Total ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SQ4 | Legacy | 159.1 | 169.7 | 1,127.8 | 2,914 | 887 | 221.8 | 883.9 | 949 |
| SQ4 | Compact | 147.1 | 157.3 | 1,127.6 | 2,805 | 887 | 221.8 | 830.8 | 936 |
| SQ4 | Shared | 69.6 | 79.3 | 1,117.4 | 2,992 | 895 | 218.6 | 470.3 | 852 |
| SQ8 | Legacy | 265.9 | 276.8 | 1,178.2 | 3,094 | 849 | 202.3 | 1,408.5 | 1,091 |
| SQ8 | Compact | 255.0 | 264.9 | 1,165.0 | 2,996 | 858 | 202.3 | 1,355.5 | 1,070 |
| SQ8 | Shared | 103.9 | 113.2 | 1,114.7 | 2,986 | 897 | 201.9 | 635.0 | 883 |

With shared codes, service opening increased time to the first result
from 66.5 to 79.3 ms for SQ4 and from 72.5 to 113.2 ms for SQ8.
It paid off across 700 calls. Prewarming moves I/O into sequential
reads at open. Sharing cuts the number of bytes that need to be read.

## Method and reproduction

Apple M2 Max, 64 GiB RAM, local APFS, release Python extension.
One client issues individual top-10 queries with two probes, candidate
width 16, per-shard rerank width 12 for SQ4 or 10 for SQ8, depth-four
positioned FP32 reads and 16 cached handles. The data has 495,328
unit-length vectors of dimension 768, 16 partitions and spill three.
The 300 calibration queries are disjoint from the 700 timed queries.

Each run uses fresh APFS clones and a separate process. The driver
checks initial residency with `mincore`, warms all files and runs the
300 calibration queries untimed for warm cases, and starts with zero
resident file pages and no warm-up for cold cases. Device caches are
uncontrolled. The order rotates across sweeps. The 96 runs comprise
five repetitions per warm case and three per cold case. Tables show
independent medians of worker metrics. Timings include Python calls,
routing, lazy shard opens, traversal, merging and exact scoring.
Throughput is 700 divided by summed call time. RSS is peak process RSS.
Read MiB use macOS process counters. The CSV also reports explicit
prewarm bytes, which exclude OS read-ahead, validation and other reads.

Use the [B1 and B2 inputs and retained v3 shared-chain indexes](ooc_shared_order.md)
under `.data/ooc-ccnews`. The baseline needs the previous v3 files.
The driver prepares the new v4 layouts under `routed-storage`.
Skip preparation when reusing them. Run from the repository root on
macOS with APFS.

```sh
python -m pip install ./crates/rinnd-ooc
python benchmarks/ooc_routed_storage.py --prepare > /tmp/storage-build.jsonl
python benchmarks/ooc_routed_storage.py --verify > /tmp/storage-verify.jsonl
python benchmarks/ooc_routed_storage.py --run /tmp/storage-verify.jsonl > /tmp/storage-passes.jsonl
cat /tmp/storage-{build,verify,passes}.jsonl > /tmp/storage.jsonl
python benchmarks/ooc_routed_storage.py --summarize /tmp/storage.jsonl
```

Run [the driver](ooc_routed_storage.py) with no arguments to validate
the [archived measurements](ooc_routed_storage_results.jsonl) against
the frozen reference and regenerate the [summary CSV](ooc_routed_storage_summary.csv).
