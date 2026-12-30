# Native out-of-core construction and search on CCNews

The Rust pipeline built a standalone SQ4 index from 495,328 normalized
768-dimensional FP32 rows in **63.0 seconds**. Reusing the native B3
graph for SQ8 took **4.2 seconds**. Both native indexes cleared 95%
recall@10 on 700 held-out queries. No PyNNDescent files were needed to
build or open either native index.

Compared with the imported index, native warm mmap throughput was
**16.5% lower for SQ4** and **9.45% lower for SQ8**. With a warm search
graph and cold FP32 rows, native depth-4 throughput was 1.6% higher for
SQ4 and 5.6% higher for SQ8 in these trials. The differences on a fully
cold start with depth 4 were within 1.2%. Cache state and reranker choice
had a much larger effect than graph origin. These are single-host
measurements. The graph builder, routing sample, layout and tuned epsilon
all differ, so the timing gaps cannot be attributed to any single change.

## Search quality and index size

Both paths use the same `GlobalIndex` traversal and FP32 rerankers.
The control is a local PyNNDescent graph imported into rinnd-ooc. The
baseline uses a full hub tree and tree-order rows. Native preparation
keeps original row order and selects one high-degree seed per band of
original IDs. The native tree used 49,635 seeds and 3,237 nodes, versus
495,328 seeds and 32,341 nodes in the control. Native and imported CSR
graphs contained 4,718,469 and 4,717,930 edges respectively.

| Index | Epsilon | Rerank width | Held-out hits | Recall@10 | Mapped except FP32 | Total index |
|---|---:|---:|---:|---:|---:|---:|
| Imported SQ4 | 0.100 | 12 | 6,661 | 95.16% | 300.2 MiB | 1.71 GiB |
| Native SQ4 | 0.115 | 12 | 6,700 | 95.71% | 231.1 MiB | 1.64 GiB |
| Imported SQ8 | 0.075 | 10 | 6,670 | 95.29% | 481.6 MiB | 1.89 GiB |
| Native SQ8 | 0.080 | 10 | 6,681 | 95.44% | 412.5 MiB | 1.82 GiB |

All searches retained 16 candidates and used direct cosine on pre-normalized
vectors. Starting at the [previous CCNews settings](ooc_adaptive.md), the
driver increased epsilon by 0.005 until each configuration recovered at
least 2,850 of the first 3,000 calibration neighbors. It then scored
queries 300–999 against 7,000 held-out neighbors. The target is a common
recall floor. Small differences in measured recall and search effort
remain. The [B3 graph recall](ooc_merge.md) measures a different task.

## Query performance

The tables show median per-pass means, 95th percentiles and throughput
for one client. Each warm cell has 16 passes. Each cold cell has four.
Process peak RSS and OS read traffic are in MiB. The first row of each
pair uses the imported graph. The raw output names that engine `merged`.

### All files warm

| SQ | Reader | Graph | Mean µs | p95 µs | QPS | Peak RSS | Reads |
|---|---|---|---:|---:|---:|---:|---:|
| 4 | mmap | Imported | 56.7 | 112.5 | 17,640 | 385.9 | 0.0 |
| 4 | mmap | Native | 67.9 | 149.0 | 14,735 | 387.8 | 0.0 |
| 4 | depth 4 | Imported | 103.5 | 169.3 | 9,655 | 243.5 | 0.0 |
| 4 | depth 4 | Native | 119.1 | 218.0 | 8,391 | 237.2 | 0.0 |
| 8 | mmap | Imported | 55.9 | 106.2 | 17,889 | 543.5 | 0.0 |
| 8 | mmap | Native | 61.7 | 122.4 | 16,199 | 545.3 | 0.0 |
| 8 | depth 4 | Imported | 101.3 | 162.0 | 9,863 | 423.4 | 0.0 |
| 8 | depth 4 | Native | 110.1 | 179.5 | 9,071 | 418.5 | 0.0 |

### Only FP32 rows cold

| SQ | Reader | Graph | Mean µs | p95 µs | QPS | Peak RSS | Reads |
|---|---|---|---:|---:|---:|---:|---:|
| 4 | mmap | Imported | 1,599.1 | 2,118.6 | 625 | 372.7 | 263.9 |
| 4 | mmap | Native | 1,821.4 | 2,261.4 | 549 | 375.5 | 279.0 |
| 4 | depth 4 | Imported | 519.9 | 702.6 | 1,923 | 241.3 | 132.0 |
| 4 | depth 4 | Native | 511.6 | 655.6 | 1,955 | 236.7 | 139.5 |
| 8 | mmap | Imported | 1,438.4 | 1,950.8 | 695 | 531.8 | 222.7 |
| 8 | mmap | Native | 1,540.2 | 1,947.1 | 649 | 535.1 | 235.3 |
| 8 | depth 4 | Imported | 508.7 | 735.6 | 1,966 | 421.0 | 111.3 |
| 8 | depth 4 | Native | 481.6 | 676.5 | 2,076 | 418.0 | 117.6 |

### All files cold at open

| SQ | Reader | Graph | Mean µs | p95 µs | QPS | Peak RSS | Reads |
|---|---|---|---:|---:|---:|---:|---:|
| 4 | mmap | Imported | 3,007.2 | 6,442.4 | 333 | 372.8 | 516.5 |
| 4 | mmap | Native | 3,207.0 | 3,697.6 | 312 | 375.6 | 509.4 |
| 4 | depth 4 | Imported | 1,900.9 | 5,170.0 | 526 | 241.3 | 384.5 |
| 4 | depth 4 | Native | 1,898.8 | 2,058.1 | 527 | 236.7 | 369.9 |
| 8 | mmap | Imported | 3,955.7 | 13,572.3 | 253 | 531.8 | 656.3 |
| 8 | mmap | Native | 4,111.2 | 12,710.6 | 243 | 535.1 | 647.1 |
| 8 | depth 4 | Imported | 3,013.9 | 12,694.7 | 332 | 421.0 | 544.9 |
| 8 | depth 4 | Native | 3,045.1 | 11,552.9 | 328 | 418.0 | 529.4 |

The driver ran fresh workers and reversed the engine order between sweeps.
Every worker used a fresh APFS clone of each component. The driver checked
page residency with `mincore` before opening. Warm runs had all files
resident and did no physical reads during search. Cold rows had resident
search files and zero resident FP32 pages. Cold start had zero resident
pages for all files before open. Files could warm over the 700 queries.
The device cache was uncontrolled. Query timers exclude open, workspace
creation, staging and recall scoring. Cold timings include per-stage clocks.
Checksums of ordered IDs and exact scores matched across runs and readers
within each engine and precision.

## Construction, memory and recovery

The build used eight threads, 16 overlapping ID-only shards, spill three,
a 130,000-row cap, 100,000 training samples, seed 42, 30 neighbors and
build width 60. The byte budget was 512 MiB for partitioning and B4,
64 MiB for merge. B2 held one shard and its construction scratch in RAM.
The work directory used 697.3 MiB. The table shows single observations,
with separate processes for the B4-only runs. Initial build cache state
was uncontrolled. SQ4 preparation incurred substantially more physical
reads. Durations include checkpointing and publication. Post-build
verification is excluded.

| Scope | Seconds | Peak RSS MiB | OS reads MiB | OS writes MiB |
|---|---:|---:|---:|---:|
| FP32 to SQ4, B1–B4 | 62.99 | 2,235 | 30 | 2,535 |
| B4 alone, SQ4 | 4.65 | 1,994 | 1,652 | 1,828 |
| B4 alone, SQ8 | 4.22 | 2,241 | 28 | 2,010 |

The driver exited a separate process without unwinding after the first
69,905 diversified rows. No index had been published. The next reported
checkpoint was 139,810 rows. The completed manifest matched the uninterrupted
SQ4 build byte for byte and verification checked every payload CRC.

## Larger-than-RAM smoke test

The [scale driver](ooc_native_scale.py) ran B1–B4 on this 64 GiB Apple
Silicon host using 266,240 rows and 65,536 FP32 columns. The first 32
columns contained random data. Zero padding let APFS store the 65 GiB
logical source in 4.2 GiB of allocated blocks. The pipeline processed every
column and wrote a full 65 GiB FP32 file plus 16.3 GiB of mapped search
components. This used 32 ID-only shards, one membership per row, a
two-neighbor graph, SQ8 and a 128 MiB B4 owned-workspace budget.

The run took **531.9 s** from partitioning through publication. B1 took
67.0 s, B2 took 105.5 s, B3 took 0.11 s and B4 took 359.3 s. SQ8 range
fitting and encoding consumed 263.4 s. Peak process RSS reached **42.9 GiB**
including file-backed pages. The workspace budget excludes those pages,
thread stacks and the OS cache. After reopening, both rerankers returned
the correct ID and zero distance for 12 exact seed queries. This is a
capacity and integrity check. The synthetic dimensions, small graph width
and seed queries do not establish representative recall or throughput.

An independent sparse-file test traversed a CSR edge at an offset above
2^31 between two row IDs above 2^32. Both row readers returned the exact
scores and original IDs in both layouts. A 1 GiB service budget left these
large mappings lazy. This exercises offset and ID width without building
billions of real vectors.

## Reproduction

Use the [CCNews fixture](ooc_rerank.md#reproduction) and the existing
[imported SQ4 and SQ8 indexes](ooc_mmap.md). Install the local wheel and
run from the repository root on macOS/APFS with a new work directory.

```sh
python -m pip install ./crates/rinnd-ooc
cargo build --release --locked -p rinnd-ooc --example ccnews
python benchmarks/ooc_native.py .data/ooc-ccnews .data/native-run > native.jsonl
# Optional larger-than-RAM run with at least 195 GiB free
python benchmarks/ooc_native_scale.py .data --gib 65 > scale.jsonl
```

See [raw CCNews runs](ooc_native_results.jsonl), [scale run](ooc_native_scale.jsonl)
and the [build and recovery API](../crates/rinnd-ooc/README.md#build-and-search-a-local-index).
