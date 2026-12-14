# Public MIPS options at 95% recall

Use the [VIBE patch and rerun instructions](vibe/README.md) for the benchmark
machine. The patch pins the [release extension source](https://github.com/lmcinnes/rinnd/commit/a182a22beddd1b70e37b9e8bd918425d69efcbae).
Neither option requires `bench-internals`. Existing library defaults are unchanged.

**Try SQ8 with 120 finalists first on the short embeddings.** At the same
expansion limit SQ4 needs a wider list to recover good neighbors that
quantization pushes down the ranking. On Llama with 20 neighbors and 288
expansions, reducing width from 200 to 120 saved SQ8 11.2 µs and cost
0.122 percentage points of recall. The same change cost query-aware SQ4
3.385 points and took it below target. This explains the change in ranking
since the [earlier study](mips95.md), which used 200 finalists for both
budgeted searches. Both encodings remain worth testing on the target CPU.

## VIBE CPU loop on all 1,000 short queries

Each timing covers one query on one thread, including the adapter. These
are means of all three passes through VIBE's
[`run_individual_query`](https://github.com/vector-index-bench/vibe/blob/56586327f385f60c582504ad6427309eec3ca9f3/vibe/runner.py)
on an Apple M2 Max, with seed 42 and one worker even during construction.
This check uses the patched YAML and the wheel built from Git on Python
3.11. It includes the tuning queries. QPS is the reciprocal of mean time.
The intervals below come from the separate confirmation runs.

| Data | Neighbors | Codes | Expansions or ε | Width | R@100 % | Mean µs | p95 µs | QPS |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama | 20 | SQ8 | ε .002 | 150 | 95.294 | 127.3 | 154.1 | 7,854 |
| Llama | 20 | SQ8 | 288 | 120 | 95.487 | 109.9 | 134.5 | 9,100 |
| Llama | 20 | Aware SQ4 | 288 | 200 | 95.474 | 121.6 | 152.6 | 8,226 |
| Llama | 30 | SQ8 | ε .002 | 150 | 96.033 | 134.2 | 163.9 | 7,453 |
| Llama | 30 | SQ8 | 264 | 120 | **95.482** | **107.5** | 124.7 | **9,304** |
| Llama | 30 | Aware SQ4 | 264 | 200 | 95.472 | 116.9 | 144.6 | 8,555 |
| Llama | 30 | SQ8 | 288 | 120 | 96.125 | 117.1 | 144.4 | 8,539 |
| Yi | 20 | SQ8 | ε .005 | 150 | 95.595 | 146.2 | 211.1 | 6,838 |
| Yi | 20 | SQ8 | 352 | 120 | 95.341 | 120.3 | 157.1 | 8,313 |
| Yi | 20 | SQ8 | 384 | 200 | 95.946 | 138.5 | 179.6 | 7,218 |
| Yi | 30 | SQ8 | 320 | 120 | 95.118 | 112.7 | 141.5 | 8,870 |
| Yi | 30 | Aware SQ4 | 384 | 200 | 95.401 | 146.7 | 197.7 | 6,814 |
| Yi | 50 | SQ8 | 320 | 120 | **95.332** | **112.7** | 135.7 | **8,874** |
| Yi | 50 | Aware SQ4 | 384 | 200 | 95.572 | 137.1 | 164.4 | 7,291 |

At 20 neighbors, SQ8 took **13.7% less time on Llama** than the tested
ε .002 control, gaining 0.193 percentage points. At 30 neighbors,
288 expansions retained the 96% result and saved 12.7% over ε .002.
At 20 neighbors on Yi, 352 expansions saved 17.7% and gave up 0.254
points relative to ε .005. At 384/200 the same graph beat that control
on both metrics. These are comparisons to the indicated settings in
the [original grid](https://github.com/vector-index-bench/vibe/blob/56586327f385f60c582504ad6427309eec3ca9f3/vibe/algorithms/rinnd/config.yml)
using the same new binary. They do not establish a speedup over every old
configuration or a ranking on the Linux benchmark machine.

## Independent confirmation on 800 short queries

The [sweep](mips_public.py) tested the product of 13 expansion budgets
and 12 widths plus five radius controls per build on 200 shuffled
queries with seed 42. Confirmation used a smaller set of choices with
three fresh graph seeds (21013, 21034, 21057). Each process used eight
workers to construct the index. Every timed call searched one vector on
the caller. These timings use the release binding directly, skipping
VIBE's adapter. They should be compared within this table.

| Data | Neighbors | Codes | Expansions or ε | Width | R@100 % [95% CI] | Worst seed % | Mean µs | p95 µs |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama | 20 | SQ8 | ε .002 | 150 | 95.330 [95.12, 95.53] | 95.311 | 123.2 | 156.8 |
| Llama | 20 | SQ8 | 288 | 120 | 95.535 [95.31, 95.75] | 95.516 | 101.4 | 124.2 |
| Llama | 20 | Aware SQ4 | 288 | 200 | 95.498 [95.28, 95.72] | 95.484 | 111.7 | 145.2 |
| Llama | 30 | SQ8 | 264 | 120 | 95.511 [95.29, 95.72] | 95.499 | 110.9 | 141.5 |
| Llama | 30 | Aware SQ4 | 264 | 200 | 95.472 [95.26, 95.68] | 95.453 | 116.9 | 148.7 |
| Yi | 20 | SQ8 | ε .005 | 150 | 95.617 [95.35, 95.86] | 95.590 | 136.8 | 200.7 |
| Yi | 20 | SQ8 | 352 | 120 | 95.314 [95.01, 95.61] | 95.300 | 108.7 | 142.5 |
| Yi | 20 | Aware SQ4 | 384 | 200 | 95.009 [94.71, 95.30] | 95.004 | 126.4 | 162.3 |
| Yi | 30 | SQ8 | 320 | 120 | 95.103 [94.78, 95.40] | 95.091 | 107.7 | 141.3 |
| Yi | 30 | SQ8 | 352 | 120 | 95.748 [95.45, 96.02] | 95.739 | 116.1 | 154.7 |
| Yi | 30 | Aware SQ4 | 384 | 200 | 95.390 [95.10, 95.67] | 95.376 | 128.7 | 161.2 |
| Yi | 50 | SQ8 | 320 | 120 | 95.323 [95.02, 95.61] | 95.320 | 111.9 | 152.5 |
| Yi | 50 | Aware SQ4 | 384 | 200 | 95.575 [95.30, 95.83] | 95.567 | 137.8 | 183.2 |

The ordering of 20 and 30 neighbors on Llama changes between timing
methods. The 20-neighbor build took 20.2 s for SQ8 in the one-worker
check, versus 29.9 s at 30. Keep both. For Yi, use 352/120 with 30
neighbors if allowing more margin above the 95% cutoff. The lower
confidence limit at 320/120 with 30 neighbors falls below the target.
The same applies to 384/200 for SQ4 at 20 neighbors. Raising the
neighbor count to 30 added 2.3 µs and brought that lower limit above 95%.

## Wide embeddings

These are independent searches on 800 confirmation queries, with one
graph seed (42), 30 neighbors, eight build workers and a single timed
pass. The [wide driver](mips_public_wide.py) uses the full learn splits
and their neighbor labels. The [earlier wide study](wide-mips.md) used
the samples for encoding alone. Its recall numbers describe different
graphs and entry trees.

| Data | Codes | Expansions or ε | Width | R@100 % [95% CI] | Mean ms | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LeMUR | Aware SQ4 | 3,072 | 300 | 96.475 [96.15, 96.79] | 4.61 | 5.74 |
| LeMUR | SQ8 | 3,072 | 120 | 96.703 [96.38, 97.01] | 11.68 | 15.16 |
| LeMUR | Aware SQ4 | ε .01 | 1,200 | 99.750 [99.70, 99.80] | 27.66 | 61.43 |
| LeMUR | SQ8 | ε .01 | 1,200 | 99.751 [99.70, 99.80] | 61.86 | 127.92 |
| MUVERA | Aware SQ4 | 1,280 | 150 | 95.899 [95.51, 96.27] | 6.31 | 7.42 |
| MUVERA | SQ8 | 1,280 | 120 | 95.978 [95.61, 96.34] | 12.89 | 15.51 |
| MUVERA | Aware SQ4 | 1,536 | 150 | 96.586 [96.24, 96.91] | 7.33 | 8.77 |
| MUVERA | SQ8 | 1,536 | 120 | 96.689 [96.35, 97.01] | 14.64 | 17.65 |
| MUVERA | Aware SQ4 | ε .01 | 1,200 | 99.166 [99.06, 99.26] | 21.72 | 30.51 |
| MUVERA | SQ8 | ε .01 | 1,200 | 99.174 [99.07, 99.27] | 40.46 | 61.02 |

On LeMUR the measured SQ4 point took 60.5% less time than SQ8 at
the same budget, with 0.228 percentage points lower recall. These are
the fastest qualifying **confirmed** points among a small set of
shortlisted pairs. The high-recall radius controls illustrate the cost
of approaching 100%. They are too far from 95% for a speedup claim
against epsilon search at matched recall.

On MUVERA, SQ4 took 51.0% less time at 1,280 expansions with 0.079
points less recall. Treat the exact ratio cautiously. Both builds
swapped on this 64 GiB machine. With the full learn tree, SQ4 and SQ8
builds took 1,071 and 1,244 seconds. At 1,280 expansions the four
consecutive groups of 200 calls averaged 6.27–6.36 ms for SQ4. SQ8
declined from 13.43 to 12.51 ms. Even comparing just the final 200
calls for each gives a large advantage to SQ4 (6.36 vs 12.51 ms).
The first radius point, ε .002 with 300 finalists, showed larger
warm-up effects and reached only 88.0% for either encoding.

To screen large vectors, take 80 queries from the tuning set. Double
the budget starting at 256, up to 32,768 or until a long shortlist
contains at least 95.8% acceptable results on average. Refine the
bracket. For each budget, score prefixes of one unreranked list at 12
widths from 100 to 2,400. The budget controls the frontier independently
of the number of finalists. Prefix counts estimate available hits,
subject to score ties and FP16 rounding. Time and validate the
shortlisted settings with normal, separate FP16 searches. The final
measurements use only returned IDs. On MUVERA we also check one cheaper
step and a smaller epsilon control, because both LeMUR encodings cleared
the target with room to spare.

## Protocol and reproduction

Use the [VIBE datasets](https://huggingface.co/datasets/vector-index-bench/vibe)
with the original training, learn and test splits. The four file hashes
matched the published SHA-256 values. For both CQAdupStack files the
hash checks combined the cached base and test arrays with the remaining
file ranges in their original byte order. The learn split contains
1,331,947 queries with 100 labels each. The two 128-dimensional files
have 255,921 (Llama) and 186,843 (Yi) learn queries. Only the learn
queries inform the SQ4 fit. Supplying labels also enables the same graph
and query-tree adaptation for both encodings.

Every search returns 100 distinct IDs. Count hits with
[VIBE's distance tolerance](https://github.com/vector-index-bench/vibe/blob/56586327f385f60c582504ad6427309eec3ca9f3/export_results.py)
of 0.001 above the true 100th distance. The VIBE check uses its own
reported scores. The direct drivers recompute negative inner products
in float64 after timing. Intervals resample query IDs 5,000 times,
keeping all seeds for each query together. They are conditional on the
measured graphs and do not account for selection among multiple settings.
The partition uses a fixed permutation with seed 20260930 for each
dataset. Confirmation queries are disjoint from this sweep, though
some appeared in earlier studies.

The [offline summarizer](summarize_mips_public.py) rejects mismatched
exported graph or search-tree hashes between encodings. All 32 pairs
matched. For the confirmation and VIBE checks, total process CPU time
divided by caller CPU time ranged from 0.99995 to 1.00001. Search budgets
and rerank widths reuse the same index. There is no fresh sampled
construction-graph recall measurement in this search-only comparison.
The public MIPS API exposes the pruned search graph. Raw construction
graphs require a benchmark build. Timings and the process/thread CPU
ratios are recorded per point. Build wall time and peak RSS are included
as context in the CSVs. Memory mapping, OS paging and concurrent data
downloads make those unsuitable for conclusions about build speed.

For a benchmark submission follow [the VIBE instructions](vibe/README.md).
To reproduce this local tuning study from the repository root, install
the pinned release wheel and VIBE's Python dependencies, then use an
empty output directory. The script skips completed JSON files on resume.
The original standalone runs used the native release binding with
Python 3.10. Use the supported Python 3.11 wheel for new runs.

~~~sh
bash benchmarks/run_mips_public.sh /path/to/data /path/to/patched-vibe results
python benchmarks/summarize_mips_public.py results
python benchmarks/check_vibe_mips.py /path/to/patched-vibe --results results
~~~

The last command checks that the parsed YAML still contains all tested
runner settings and at least one measured point reaching 95% on every
seed for each dataset and precision. The unfiltered CSVs also include
exploratory settings outside the proposed matrix.
