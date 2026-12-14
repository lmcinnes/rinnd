# SQ4 → SQ8 → FP32 construction on VIBE

**Keep the three-stage builder experimental.** On the three cosine
datasets it beat ordinary SQ4 on all twelve paired timings, with
higher mean graph and query recall on each dataset. Starting directly
with SQ8 at the same width and sampling schedule was faster on 19 of
20 pairs across all five datasets. The extra stage did not earn its
memory cost.

**The stronger candidate is wide SQ8 with two single-pass rounds.**
Against ordinary SQ8 it reduced the geometric mean of dataset build
times by 4.0%, won 15 of 20 timings and changed peak RSS by +0.1%.
Mean sampled graph recall and mean query recall rose on all five
datasets. The Yahoo query gain was just 0.004 percentage point.
Four seeds cannot establish recall equivalence. Leave defaults alone
and validate this simpler schedule independently.

## Four fresh build seeds

Time and process peak RSS are medians. Graph recall@30 and query
recall@100 are means in percent. Raw graph time is the construction
timer within each searchable build, before pruning and search setup.
The two ordinary builders retain their existing schedules. Wide SQ8
and three-stage both use 40 slots and two initial single-pass rounds.
Of these two, only three-stage starts on SQ4.

| Dataset | Build | Index (s) | Raw graph (s) | Peak MiB | Graph % | Query % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GloVe | SQ4 | 28.67 | 24.47 | 4,886 | 71.706 | 73.772 |
| GloVe | SQ8 | 27.34 | 23.07 | 5,072 | 74.187 | 74.184 |
| GloVe | Wide SQ8 | 27.51 | 23.16 | 5,107 | 74.951 | 74.297 |
| GloVe | Three-stage | 27.63 | 23.24 | 5,281 | 74.847 | 74.275 |
| Yahoo | SQ4 | 15.55 | 12.20 | 4,312 | 97.359 | 96.958 |
| Yahoo | SQ8 | 14.53 | 11.17 | 4,424 | 97.978 | 97.091 |
| Yahoo | Wide SQ8 | 13.92 | 10.58 | 4,506 | 98.246 | 97.095 |
| Yahoo | Three-stage | 14.57 | 11.22 | 4,621 | 98.262 | 97.126 |
| Yi | SQ4 | 2.66 | 2.26 | 852 | 99.121 | 64.487 |
| Yi | SQ8 | 2.59 | 2.20 | 846 | 92.402 | 64.347 |
| Yi | Wide SQ8 | 2.34 | 1.94 | 829 | 93.409 | 64.715 |
| Yi | Three-stage | 3.11 | 2.72 | 908 | 93.468 | 65.119 |
| Llama | SQ4 | 3.87 | 3.17 | 1,037 | 97.562 | 84.386 |
| Llama | SQ8 | 3.83 | 3.14 | 1,045 | 89.919 | 84.513 |
| Llama | Wide SQ8 | 3.79 | 3.09 | 1,051 | 91.161 | 84.527 |
| Llama | Three-stage | 4.38 | 3.65 | 1,125 | 91.611 | 84.438 |
| CCNews | SQ4 | 14.09 | 10.39 | 5,882 | 97.990 | 98.007 |
| CCNews | SQ8 | 13.29 | 9.76 | 6,049 | 97.888 | 98.023 |
| CCNews | Wide SQ8 | 12.56 | 8.96 | 6,021 | 98.115 | 98.059 |
| CCNews | Three-stage | 13.21 | 9.71 | 6,133 | 98.136 | 98.072 |

The three-stage schedule took **6.7% longer** than ordinary SQ8 and
used **5.0% more peak RSS**, using geometric means of the five ratios
of medians. Against ordinary SQ4 it took 2.3% longer with 6.9% more
memory. The aggregate masks large differences between cosine and MIPS.

### What the SQ4 stage buys

Compare with the wide SQ8 control to hold heap width and sampling
constant. Times are medians in seconds. The early work includes
initial encoding, forest, leaf initialization and the first two
candidate and update passes. The extra handoff includes fitting SQ8
and rescoring the SQ4 heap. The last column compares end-to-end
constructor medians. Individual phase medians need not add up.

| Dataset | Early work, wide SQ8 → three-stage | Extra handoff | Later joins, wide SQ8 → three-stage | Total time change |
| --- | ---: | ---: | ---: | ---: |
| GloVe | 8.841 → 8.467 | 0.391 | 12.848 → 12.857 | +0.4% |
| Yahoo | 5.894 → 5.828 | 0.322 | 3.362 → 3.752 | +4.7% |
| Yi | 1.371 → 1.408 | 0.044 | 0.419 → 1.139 | +32.9% |
| Llama | 1.839 → 1.796 | 0.064 | 1.016 → 1.596 | +15.5% |
| CCNews | 5.321 → 5.277 | 0.425 | 2.394 → 2.756 | +5.2% |

On GloVe, SQ4 saved about the cost of the extra handoff. On Yahoo
the initial savings were small and the later iterations also took
longer. Both builds ended up doing one FP32 round. Yi and Llama
each needed eight coded rounds in the three-stage run, compared
with median counts of five and six respectively for wide SQ8. The extra handoff
alone accounts for only a small fraction of the MIPS slowdown.

### A shorter handoff for MIPS

An additional eight builds on the same seeds used one SQ4 round
with single-pass sampling, one ordinary SQ8 round, then FP32 with
three nearest edges marked new per row. These ran in a separate
block, so small timing differences deserve less weight.

| Dataset | Index (s) | Raw graph (s) | Peak MiB | Graph % | Query % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Yi | 2.65 | 2.26 | 883 | 99.134 | 64.231 |
| Llama | 3.94 | 3.25 | 1,083 | 97.429 | 84.450 |

Compared with ordinary SQ4, this recovered graph recall to within
+0.013 point on Yi and −0.132 on Llama. It offered no consistent
timing benefit. Yi query recall fell 0.255 point on average even
though graph recall slightly improved. With the longer handoff,
Yi lost 5.653 graph points but gained 0.633 query point. These
metrics measure different neighborhoods. A high-recall augmented
graph can still be a poor starting point for inner-product traversal.

### Short results on CCNews

One query returned 92 distinct IDs in five of the 16 CCNews builds.
This happened once with three-stage construction (seed 5101) and
twice each with ordinary and wide SQ8 (5233 and 5521). Each missing
ID counted as a miss. No other primary or MIPS follow-up query was
short, no query returned duplicate IDs and no sampled graph row had
missing, duplicate or self IDs.

All five replays reproduced the exact graph and query fingerprints.
They identified the same zero-based test row 578. Its ground-truth
cosine distance jumps from 0.03193 at rank 92 to 0.19740 at rank 93.
On seed 5101, none of those 92 points had an outgoing edge to another
point outside that group, in either the training graph or the pruned
graph for three-stage and ordinary SQ4. Increasing both search widths
from 100 through 200 and 400 to 800 still returned only 92 IDs on
the three-stage build. Ordinary SQ4 filled the list, but also got
only 92 VIBE hits at width 200. A fallback search from another entry
point when fewer than k results are available is worth testing
separately. This study leaves search behavior unchanged.

## Choosing the schedule

I tuned on seed 4801, then kept that seed out of the comparison. The
first sweep used ordinary sampling, 40 SQ4 slots, two SQ4 rounds and
a separately allocated SQ8 heap. Each column shows build seconds,
sampled graph recall@30 and query recall@100. Recall is in percent.

| SQ8 rounds | SQ8 width | GloVe seconds / graph / query | Yahoo seconds / graph / query |
| --- | ---: | ---: | ---: |
| None, ordinary SQ4 | — | 28.15 / 71.635 / 73.798 | 15.49 / 97.279 / 97.004 |
| 2 | 38 | 28.19 / 72.508 / 73.936 | 14.95 / 97.860 / 97.119 |
| 4 | 38 | 29.32 / 73.551 / 74.046 | 14.61 / 97.948 / 97.120 |
| Convergence | 38 | 28.08 / 74.061 / 73.974 | 14.73 / 97.956 / 97.124 |
| 4 | 40 | 28.21 / 73.970 / 74.311 | 15.45 / 98.022 / 97.128 |
| 4 | 32 | 25.71 / 72.216 / 73.810 | 13.59 / 97.463 / 97.039 |
| Ordinary SQ8 throughout the coded phase | 38 | 27.91 / 74.228 / 73.871 | 14.45 / 97.992 / 96.992 |

The 32-slot run was fast but lost 2.01 graph points on GloVe and
0.53 on Yahoo relative to SQ8. Keeping 38 slots until SQ8 converged
closed most of that gap. It needed eleven SQ8 iterations on GloVe
and five on Yahoo after the two SQ4 rounds.

### Reducing peak memory

The second implementation drops the SQ4 code array before fitting
SQ8 to the original floats. It recycles the weight and row-record
buffers, candidate workspace and heap. Each row is rescored into
thread-local scratch and written back in descending distance order,
preserving new/old flags. If the heap shrinks, rows are compacted
in ascending row order after all parallel workers finish. The final
FP32 pass uses the normal leaf-order rescore, keeps 30 entries and
runs at least one FP32 iteration whenever the intermediate stage ran.
No extra iterations are added to the overall budget.

I repeated the convergence schedule with 38 SQ8 slots. Peak RSS
fell from 5,584 to 5,176 MiB on GloVe and from 4,712 to 4,601 MiB
on Yahoo. Ordered graph IDs and distance bits, update histories,
pruned graph, tree, ordered query IDs and all hits matched on each
dataset. All confirmation runs used buffer reuse.

| SQ4 sampling | SQ8 width | GloVe seconds / graph / query | Yahoo seconds / graph / query |
| --- | ---: | ---: | ---: |
| Ordinary | 38 | 27.42 / 74.061 / 73.974 | 14.71 / 97.956 / 97.124 |
| Single pass | 38 | 27.21 / 74.233 / 74.041 | 14.15 / 98.102 / 97.018 |
| Single pass | 40 | 27.38 / 74.721 / 74.389 | 14.41 / 98.227 / 97.092 |

I selected 40 slots and single-pass sampling for the two SQ4 rounds,
then ordinary sampling until SQ8 convergence, followed by FP32.
The comparison includes an SQ8-only coded phase with the same heap
width and initial sampling. The join candidate cap stays at 30 in all
arms. Single pass retires edges missed by the sample instead of
retrying them in the next iteration.

The MIPS pilot also tried one or two SQ4 iterations and a single SQ8
iteration. The best graph recall on both datasets came from one of
each with a three-edge refresh at the final handoff. I selected this
as a separate MIPS follow-up before starting the four new seeds.

## Measurement

- Apple M2 Max, eight build threads, release Python extension with
  `bench-internals`. All four primary arms shared one binary. Each
  constructor ran in a fresh process. The order rotated by one arm
  per seed so every arm occupied every position once on each dataset.
- Full training sets from [VIBE](https://huggingface.co/datasets/vector-index-bench/vibe).
  GloVe has 1,192,514 × 200 values, Yahoo 677,305 × 384 and CCNews
  495,328 × 768. Yi has 187,843 × 128 and Llama 256,921 × 128.
- Time covers searchable index construction from an in-memory FP32
  matrix, including graph pruning and search preparation. Peak RSS
  is the process high-water mark through constructor return, including
  the input. Truth lookup, graph export and queries are outside both
  measurements. These are searchable builds. Graph-only defaults
  use different sampling and handoff rules.
- Graph recall is strict ID overlap at 30 on the same 4,096 training
  rows per dataset, excluding self. The reference uses an exhaustive
  float64 scan with sample seed 100499. Yi and Llama use augmented
  Euclidean space for graph truth and inner product for query truth.
  The benchmark reads the actual construction graph from the index
  used for queries, including on MIPS.
- Query recall covers every one of the 1,000 test queries per dataset.
  Each search uses one thread, SQ4 traversal, candidate and FP32
  rerank widths 200, epsilon 0.01 and k = 100. Hits use the official
  100th distance plus 0.001 with scores recomputed on original vectors.
  No query adaptation or extra MIPS entry points were used.
- Seeds 5101, 5233, 5381 and 5521 are new build seeds. They reuse
  the training sample and queries, so they measure build variability
  on those rows. These runs are exploratory. The repository's
  promotion protocol calls for at least ten paired seeds, repeated
  timings and simultaneous bounds within 0.1 recall point.

## Reproduction

Build the release Python extension with the `bench-internals` feature.
On macOS, with the active Python environment providing NumPy and h5py,
the commands below reproduce the primary run. Set the five dataset
variables to the full HDF5 files. The truth cache can start empty.

```sh
export PYO3_PYTHON="$(command -v python3)"
mkdir -p target/stages/extension
cargo rustc --locked --release -p rinnd --features bench-internals -- \
    -C link-arg=-undefined -C link-arg=dynamic_lookup
cp target/release/librinnd.dylib target/stages/extension/rinnd.so
python3 benchmarks/three_stage.py "$YAHOO" "$GLOVE" "$YI" "$LLAMA" "$CCNEWS" \
    --extension target/stages/extension --truth-cache target/stages/truth \
    --seeds 5101 5233 5381 5521 --arms sq4 2-99-40-sp sq8 sq8-40-sp \
    >target/stages/main.jsonl
python3 benchmarks/three_stage.py "$YI" "$LLAMA" \
    --extension target/stages/extension --truth-cache target/stages/truth \
    --seeds 5101 5233 5381 5521 --arms 1-1-40-3-sp >target/stages/mips.jsonl
python3 benchmarks/summarize_builds.py target/stages/main.jsonl \
    --pairs sq4=sq4 sq8=sq8 2-99-40-sp=sq8 sq8-40-sp=sq8 \
    >target/stages/summary.csv
```

The experimental arm name gives the SQ4 iteration limit, SQ8 iteration
limit, SQ8 width and optional number of edges to refresh at the FP32
handoff. A final `-sp` applies single-pass sampling during SQ4. A cap
of 99 lets ordinary convergence or the existing iteration budget end
the SQ8 phase. The special control `sq8-40-sp` starts with SQ8,
uses 40 slots and switches to ordinary sampling after two rounds.
The driver clears inherited `RINND_*` options and checks the actual
stage counts. All stages use the same RNG stream and original RP forest.

For manual tests in a benchmark build, `RINND_CODE_ITERS=2`,
`RINND_SQ8_ROUNDS=99`, `RINND_SQ8_WIDTH=40`, `RINND_EARLY_ROUNDS=2`
and `RINND_EARLY_SINGLE_PASS=1` with `progressive_build="sq4"` select
the main experimental schedule. The middle stage defaults to zero
iterations. The standard Python extension has no new public options.
The total coded iteration count and encoding and rescoring timers
include the intermediate stage. The four `intermediate_*` fields
break out that stage. Code bytes report the larger of the two
encodings, while process peak RSS is measured independently.
