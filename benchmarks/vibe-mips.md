# Extra MIPS entry points on VIBE

**Keep the default at zero.** With no query sample, try
`mips_entry_points=256` first. Use 1,024 when difficult starts
justify the latency, especially for Yi at k = 100. With a query
sample, start with the existing tree alone.

At each k, both entry counts improved mean query recall in **all 64
comparisons** without query adaptation. That is 32 fresh builds, each
searched with both SQ4 and SQ8. The two search precisions share each
graph. The 64 comparisons are therefore dependent. At k = 10, 1,024
entries increased mean latency in **57 of 64** comparisons, versus
**8 of 64** for 256 entries. At k = 100 the counts were 38 and 16.
These counts include even small timing differences.

The [earlier Yi result](yi-mips.md) used faster construction and
SQ4 traversal. Here the construction schedule stays at the current
searchable default for each precision. The only change within each
comparison is how the beam is seeded. The inputs span 128 to 5,120
features. The measurements use epsilon 0.01, as in the Yi study.
The Python API defaults to 0.1. Different search radii, small indexes
and other hardware may shift the tradeoff.

## Build time and sampled graph quality

The first column of times is the median **full index constructor**
with tree-only seeding. The next two are incremental selection costs
in milliseconds on the very same builds. The three entry counts
share one graph recall value per row. The raw construction graph,
pruned graph and tree were all bit-identical before and after changing
entry count and search precision. The selection pass added less than
0.2% of the corresponding median build time in every row.

| Data | Build and search | Build s | 256 entries (ms) | 1,024 entries (ms) | Graph R@30 % |
| --- | --- | ---: | ---: | ---: | ---: |
| Yi | SQ4 | 3.01 | 1.1 | 1.1 | 99.120 |
| Yi | SQ8 | 2.67 | 1.1 | 1.1 | 92.407 |
| Llama | SQ4 | 4.80 | 1.4 | 1.6 | 97.557 |
| Llama | SQ8 | 3.91 | 1.5 | 1.5 | 89.857 |
| LeMUR | SQ4 | 22.60 | 32.2 | 31.9 | 62.152 |
| LeMUR | SQ8 | 23.59 | 32.3 | 31.7 | 57.581 |
| MUVERA | SQ4 | 51.84 | 80.0 | 77.1 | 92.039 |
| MUVERA | SQ8 | 52.85 | 79.0 | 78.6 | 89.239 |

## Single-query search

Each sequence reads **0 → 256 → 1,024** extra candidates. Build and
search precision match. Recall is a percentage. Latencies include
returning the IDs to Python. The last column gives paired latency
changes for 256 and 1,024 relative to zero. Negative means faster.

### Top 100, candidate and rerank widths 200

| Data | Precision | Recall@100 % | Mean µs per call | Paired change |
| --- | --- | ---: | ---: | ---: |
| Yi | SQ4 | 64.79 → 71.33 → 75.79 | 251.3 → 233.6 → 247.1 | -2.0% / +1.1% |
| Yi | SQ8 | 70.30 → 77.31 → 81.44 | 271.4 → 250.0 → 271.9 | -7.9% / -1.9% |
| Llama | SQ4 | 84.22 → 84.44 → 84.61 | 599.9 → 549.4 → 575.1 | -5.1% / -0.1% |
| Llama | SQ8 | 94.79 → 95.11 → 95.30 | 626.8 → 622.7 → 649.8 | -2.5% / -1.1% |
| LeMUR | SQ4 | 47.38 → 47.47 → 47.69 | 2675.8 → 2674.4 → 2654.9 | +0.6% / +1.0% |
| LeMUR | SQ8 | 47.94 → 48.05 → 48.26 | 5330.1 → 5292.0 → 5454.2 | -1.1% / +2.0% |
| MUVERA | SQ4 | 73.86 → 74.03 → 74.47 | 1832.0 → 1796.1 → 1828.6 | -2.0% / -0.2% |
| MUVERA | SQ8 | 73.60 → 73.77 → 74.18 | 3199.4 → 3190.5 → 3442.1 | -2.6% / +5.0% |

### Top 10, candidate and rerank widths 20

| Data | Precision | Recall@10 % | Mean µs per call | Paired change |
| --- | --- | ---: | ---: | ---: |
| Yi | SQ4 | 29.27 → 41.92 → 49.18 | 36.9 → 33.6 → 41.8 | -8.2% / +13.2% |
| Yi | SQ8 | 35.22 → 49.65 → 57.29 | 39.7 → 36.3 → 45.4 | -10.3% / +15.4% |
| Llama | SQ4 | 60.70 → 61.49 → 63.24 | 90.8 → 84.0 → 95.4 | -6.8% / +3.8% |
| Llama | SQ8 | 74.20 → 76.51 → 78.85 | 100.4 → 100.3 → 112.1 | -0.6% / +9.9% |
| LeMUR | SQ4 | 32.91 → 34.08 → 34.63 | 594.7 → 557.4 → 586.4 | -6.4% / +2.8% |
| LeMUR | SQ8 | 34.34 → 35.31 → 35.94 | 1372.3 → 1330.5 → 1386.0 | -3.0% / +1.6% |
| MUVERA | SQ4 | 54.67 → 55.65 → 57.52 | 327.1 → 329.4 → 372.4 | +0.7% / +14.6% |
| MUVERA | SQ8 | 54.42 → 55.53 → 57.01 | 596.3 → 548.2 → 651.4 | -8.1% / +15.4% |

Every group of four scored candidates can add one start. At 1,024
entries that is up to 256 additional starts, even at width 20.
The extra evaluations can pay for themselves if they shorten the
graph walk. The timings show why the operating point matters. On
MUVERA, moving to 1,024 entries raised top-10 recall by about
2.6–2.9 points but increased paired latency by about 15% in
both precisions. On Yi, 256 entries raised top-10 recall by
12.6–14.4 points while reducing latency by 8–10%.

## Holding the build fixed and switching search precision

These are the other two precision combinations at k = 100, with
**0 → 1,024** candidates. The range is the minimum and maximum
paired recall change across seeds in percentage points.

| Data | Build → search | Recall@100 % | Gain range | Mean µs per call |
| --- | --- | ---: | ---: | ---: |
| Yi | SQ4 → SQ8 | 69.44 → 82.21 | +12.51 to +13.22 | 265.1 → 256.8 |
| Yi | SQ8 → SQ4 | 65.14 → 75.90 | +9.59 to +11.86 | 257.8 → 265.6 |
| Llama | SQ4 → SQ8 | 94.90 → 95.37 | +0.39 to +0.60 | 656.4 → 650.3 |
| Llama | SQ8 → SQ4 | 84.51 → 84.93 | +0.34 to +0.52 | 573.6 → 584.7 |
| LeMUR | SQ4 → SQ8 | 48.77 → 49.08 | +0.27 to +0.34 | 5474.2 → 5558.1 |
| LeMUR | SQ8 → SQ4 | 46.61 → 46.91 | +0.29 to +0.30 | 2616.3 → 2654.7 |
| MUVERA | SQ4 → SQ8 | 73.77 → 74.38 | +0.53 to +0.68 | 3191.8 → 3344.2 |
| MUVERA | SQ8 → SQ4 | 73.69 → 74.32 | +0.56 to +0.68 | 1800.0 → 1887.8 |

On Llama with SQ4 construction, switching search from SQ4 to SQ8
at zero entries raised recall from 84.22% to 94.90%. That is
a much larger difference than adding starts. On MUVERA with SQ4
construction and 1,024 extra entries, SQ4 search was both faster
and slightly more accurate on average. Wider search codes cost
more to read and can improve the shortlist sent to the FP32
reranker. The benefit varies substantially between datasets.

## What happens with a query sample

A separate 12 builds used the complete VIBE learn split and its
neighbor labels on Yi (186,843 rows) and Llama (255,921 rows), with
the first three seeds per precision. The sample adds search-graph
edges and replaces the hub tree with a tree over sample queries.
The raw construction graph hashes matched the corresponding
unadapted builds. The graph recall figures reflect the three-seed
subset. Median builds were 4.01 and 3.44 seconds on Yi (99.122%
and 92.403% graph recall) and 5.74 and 4.84 seconds on Llama
(97.598% and 89.865%), in SQ4 and SQ8 order.

As above, sequences read **0 → 256 → 1,024** candidates. At k = 100
the mean recall gains across all precision combinations were at
most 0.016 points with 256 entries and 0.046 with 1,024. With 256
entries, 20 of 24 comparisons at k = 100 and 23 of 24 at k = 10
were slower. With 1,024 entries those counts were 22 and 24.
The extra scoring remains even when a good starting leaf already
puts the beam on a useful path.

| Data | Precision | k | Recall % | Mean µs per call | Paired change |
| --- | --- | ---: | ---: | ---: | ---: |
| Yi | SQ4 | 100 | 90.698 → 90.712 → 90.739 | 299.4 → 317.0 → 342.5 | +7.0% / +14.4% |
| Yi | SQ4 | 10 | 78.917 → 79.193 → 79.500 | 43.0 → 47.0 → 56.1 | +9.4% / +30.1% |
| Yi | SQ8 | 100 | 99.363 → 99.374 → 99.395 | 318.7 → 324.8 → 349.8 | +2.3% / +9.8% |
| Yi | SQ8 | 10 | 94.937 → 95.317 → 95.827 | 48.6 → 52.4 → 63.4 | +7.6% / +30.5% |
| Llama | SQ4 | 100 | 87.579 → 87.579 → 87.579 | 662.4 → 666.2 → 681.7 | +0.6% / +4.4% |
| Llama | SQ4 | 10 | 76.513 → 76.513 → 76.513 | 146.5 → 149.4 → 157.6 | +2.7% / +10.4% |
| Llama | SQ8 | 100 | 99.989 → 99.989 → 99.989 | 751.5 → 765.8 → 782.0 | +1.9% / +3.4% |
| Llama | SQ8 | 10 | 99.887 → 99.890 → 99.903 | 179.2 → 188.4 → 200.3 | +5.1% / +10.3% |

## Default decision

The latency cost rules out using 1,024 everywhere. Even the smaller
list added time for very little recall gain with query adaptation.
The more promising policy is **256 for quantized MIPS without a
query sample**. A confirmation run for that narrower policy should
use fresh seeds, include the API's default epsilon and check
short beams and small indexes. The current runs cover large
indexes at one epsilon. They do not clear the project's
[ten-seed, five-repetition promotion criteria](README.md#remaining-promotion-work).
No production setting changed in this experiment.

## Measurement

The [VIBE repository](https://huggingface.co/datasets/vector-index-bench/vibe/tree/main)
has four files marked `-ip`. The two CQADupStack encodings represent
the same collection. Count them as two vector representations of
one workload. All four runs used the complete training split and
all 1,000 official test queries. The main comparison used no
learn rows. A separate check enabled query adaptation on Yi and Llama.
Entry selection itself never reads queries or labels.

| Data | Training rows | Features | Build seeds per precision |
| --- | ---: | ---: | ---: |
| Yi | 187,843 | 128 | 5 |
| Llama | 256,921 | 128 | 5 |
| CQADupStack LeMUR | 457,149 | 2,048 | 3 |
| CQADupStack MUVERA | 457,149 | 5,120 | 3 |

- **Build** measurements used an Apple M2 Max, eight build threads,
  the release extension with `bench-internals`, 30 neighbors, ordinary
  searchable construction schedules, default tree ordering and FP32
  reranking. For each seed
  we timed one full Python constructor per build precision, with
  matching search precision and zero extra entries. Build order
  alternated across seeds. We timed the additional selection pass
  separately on these same prepared rows. It scans the original
  features once, even when selecting only 256 IDs. The list occupies
  1 KiB at 256 or 4 KiB at 1,024.
- **Graph recall@30** is the fraction of exact neighbors
  present in the raw construction graph. For each dataset, we used
  a fixed uniform sample of 4,096 training vertices without replacement,
  excluded self and scanned the entire training matrix. Training uses
  augmented Euclidean distance. The [reference](progressive_vibe.py)
  reproduces the sequential FP32 norm calculation, then ranks in FP64.
  The wide cases use blocks to bound memory. They retain the best 30
  IDs across all blocks.
- **Query recall** comes from the [runner](vibe_mips.py), which scored unique original IDs
  using negative inner products in FP64 against the VIBE kth distance
  plus 0.001. These scores measure a separate task from the graph
  check. Both widths were twice k and epsilon was 0.01. Search
  precision and entry count were crossed on each index. The second
  precision refit the search codes with the normal default clipping.
  Its refit time is separate from the measured constructor and entry
  selection times.
- **Latency** measurements used 64 warm-up calls followed by 1,000
  timed serial Python `query_one_indices_quantized` calls, including
  ID allocation and the Python boundary. The second pass reversed
  entry count order. We compared returned IDs across passes and
  computed recall outside the timers. Each reported latency is the
  median across seeds of the per-seed mean across both passes.
  Reported p95s take the median of the per-seed 95th percentiles.
  Percentage changes use the median of paired within-seed ratios
  and can differ from ratios of displayed medians. Small differences
  can reflect load on this shared machine.
- **Consistency checks** compared SHA-256 hashes of every construction
  ID and distance, the pruned graph and the hub tree before and after
  the sweep. The [replay tests](../tests/test_rinnd.py) compare fresh
  constructors with toggled search settings and verify the returned
  IDs and distances. The [summary](summarize_mips.py) checks paired
  seeds and shared reference hashes. Seed ranges describe observed
  variation. These runs reuse the same queries and have fewer than
  the ten seeds used for the [formal adoption test](precision-policy.md).
  Treat them as descriptive.

## Reproduction

Build the extension [with benchmark internals](adaptive-handoff.md#reproduce-the-experiment)
and put it on `PYTHONPATH`. Set `VIBE` to the directory of public
HDF5 files. The main run reads `train`, `test` and `distances`. The adapted
check also requires `learn` and `learn_neighbors`.

```sh
export VECLIB_MAXIMUM_THREADS=8 OPENBLAS_NUM_THREADS=8 RAYON_NUM_THREADS=8
mkdir -p target/mips-vibe
run_entries() {
    python benchmarks/vibe_mips.py "$VIBE/$1.hdf5" --jobs 8 \
        --truth-cache target/precision-policy/truth --seeds 3001 3137 3259 "${@:2}" \
        > "target/mips-vibe/$1.jsonl"
}
run_entries yi-128-ip 3389 3511
run_entries llama-128-ip 3389 3511
run_entries cqadupstack-lemur-2048-ip
run_entries cqadupstack-muvera-5120-ip
for name in yi llama; do
    python benchmarks/vibe_mips.py "$VIBE/$name-128-ip.hdf5" --jobs 8 --learn \
        --truth-cache target/precision-policy/truth --seeds 3001 3137 3259 \
        > "target/mips-vibe/$name-adapted.jsonl"
done
python benchmarks/summarize_mips.py target/mips-vibe/*-ip.jsonl target/mips-vibe/*-adapted.jsonl > target/mips-vibe/summary.csv
```

Each JSONL line has one fresh constructor, graph and tree hashes,
sampled graph hits, construction phase timings and the twelve
search configurations. In the CSV, `build_s` always describes the
measured same-precision constructor. `entry_ms` measures the extra
work for the indicated search precision and count.
