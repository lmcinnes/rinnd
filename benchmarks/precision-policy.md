# Should the short-vector progressive defaults change?

**Update.** Both schedules are now defaults for short graph-only
progressive builds with at least three iterations. See the [follow-up
study](yi-mips.md) for validation and a separate MIPS search option.

**Keep both options explicit for searchable indexes.** Across 200
full builds, the proposed schedules saved time in 90 of 100 matched
pairs. Every dataset and precision gained sampled graph recall on
average and passed the graph recall criterion. The case for using
these schedules is strongest when the raw kNN graph is the product.

Query recall rules out adopting either schedule universally. On Yi it
fell on seven of ten SQ4 seeds and nine of ten SQ8 seeds. Mean losses
were 0.18 and 0.44 percentage points respectively. Even the point
estimates exceed the repository's 0.10-point margin. Only Yahoo SQ4
cleared both recall checks when accounting for variation over seeds
and sampled rows. The searchable defaults remain in place.

To opt in, use `progressive_build="sq4", initial_single_pass_rounds=2`
or `progressive_build="sq8", adaptive_handoff=True`. Choose one policy
per index. Search quantization is independent.

## Build time and recall

Each arrow is current → proposed. Times are in seconds. Recall values
are fractions averaged across the ten build seeds. **Saved** uses the
ratio of median build times, **paired** is the median of the ten
within-seed percentage savings, and **wins** counts faster builds out
of ten. The [methods](#measurement) describe the corpus sizes and
reference calculations.

| Build | Index wall | Saved | Paired | Wins | Graph phases | Graph R@30 | Query R@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe SQ4 | 41.28 → 40.36 | +2.2% | +1.65% | 7 | 36.94 → 35.98 | 0.71672 → 0.71948 | 0.73739 → 0.73670 |
| GloVe SQ8 | 29.55 → 28.90 | +2.2% | +2.02% | 8 | 25.11 → 24.46 | 0.74209 → 0.74405 | 0.74140 → 0.74264 |
| Llama SQ4 | 4.74 → 4.46 | +5.8% | +5.64% | 10 | 4.06 → 3.77 | 0.97551 → 0.97635 | 0.84395 → 0.84508 |
| Llama SQ8 | 3.90 → 3.71 | +4.8% | +3.86% | 10 | 3.19 → 3.03 | 0.89891 → 0.94705 | 0.84268 → 0.84249 |
| Yahoo SQ4 | 23.06 → 21.63 | +6.2% | +6.47% | 10 | 19.63 → 18.14 | 0.97385 → 0.97636 | 0.96936 → 0.96988 |
| Yahoo SQ8 | 15.23 → 14.29 | +6.2% | +5.39% | 10 | 11.79 → 10.88 | 0.97982 → 0.98110 | 0.97089 → 0.97100 |
| Yandex SQ4 | 24.17 → 23.22 | +3.9% | +6.55% | 8 | 20.49 → 19.43 | 0.98830 → 0.98991 | 0.88698 → 0.88759 |
| Yandex SQ8 | 18.88 → 18.05 | +4.4% | +7.54% | 9 | 15.19 → 14.39 | 0.99178 → 0.99221 | 0.88637 → 0.88889 |
| Yi SQ4 | 3.07 → 2.76 | +10.0% | +10.90% | 9 | 2.66 → 2.36 | 0.99123 → 0.99138 | 0.64638 → 0.64462 |
| Yi SQ8 | 2.60 → 2.40 | +7.8% | +11.51% | 9 | 2.19 → 1.98 | 0.92414 → 0.96513 | 0.64946 → 0.64509 |

The machine was shared. Load rose during the second Yandex block
and part of GloVe. For example, one Yandex SQ4 control took 44.23 s
compared with approximately 21 s during the first block. We kept all
runs. Both timing summaries and both orderings favor the proposals
in every comparison. Small timing differences, particularly on GloVe,
should be interpreted cautiously.

## Recall bounds

All values are in percentage points. The Δ columns show the observed
mean changes. The next two columns for each metric are simultaneous
one-sided 95% lower bounds for the declared family of 20 endpoints.
**Seeds** conditions on the evaluated rows. **Both** also accounts for
row sampling. The threshold is −0.100. See [decision rule](#decision-rule).

| Build | Δ graph | Seeds | Both | Δ query | Seeds | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe SQ4 | +0.276 | +0.188 | +0.107 | -0.069 | -0.295 | -0.400 |
| GloVe SQ8 | +0.196 | +0.115 | +0.040 | +0.124 | -0.149 | -0.232 |
| Llama SQ4 | +0.083 | +0.050 | +0.015 | +0.114 | -0.203 | -0.221 |
| Llama SQ8 | +4.815 | +4.729 | +4.523 | -0.020 | -0.294 | -0.335 |
| Yahoo SQ4 | +0.252 | +0.209 | +0.175 | +0.051 | -0.045 | -0.089 |
| Yahoo SQ8 | +0.128 | +0.083 | +0.057 | +0.011 | -0.095 | -0.103 |
| Yandex SQ4 | +0.161 | +0.117 | +0.098 | +0.061 | -0.293 | -0.450 |
| Yandex SQ8 | +0.043 | +0.010 | -0.003 | +0.253 | -0.168 | -0.413 |
| Yi SQ4 | +0.015 | -0.029 | -0.044 | -0.176 | -0.868 | -1.027 |
| Yi SQ8 | +4.099 | +4.058 | +3.798 | -0.436 | -0.885 | -2.111 |

- **GloVe** avoided the severe degradation of the [fixed handoff](vibe-handoff.md).
  The SQ4 mean query change of −0.069 points is within the margin,
  but the bounds allow a larger loss. SQ8 gained on both metrics.
- **Yi and Llama** triggered an early SQ8 switch on all 20 builds.
  Query ranking uses the original inner product. Improving the augmented
  Euclidean training graph by four to five points offers no guarantee
  of better routes on the pruned search graph.
- **Yi SQ8** has particularly variable per-query outcomes. After
  averaging over seeds, 78 queries lost at least ten points and 79
  gained at least ten. This variation makes the row-aware bound wide.
- **Yahoo SQ8** narrowly passes the seed-only check. The row-aware
  lower bound misses the margin by about 0.003 points. The mean rose, while
  non-inferiority remains inconclusive.
- All of the other query means were within the margin or positive.
  Neither dataset averages nor a favorable graph result override a
  failed query check on another dataset.

## Where the savings come from

Counts are millions of proposed joins or emitted update records.
Proposed joins include self comparisons skipped during scoring.
Time columns are seconds for candidate sampling, generation of scored
updates and application to heaps. All are medians over ten seeds.

| Build | All joins | Saved | FP32 joins | Emitted | Sampling | Generation | Application |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe SQ4 | 4060.3 → 4030.5 | +0.7% | 2455.9 → 2402.2 | 473.8 → 453.4 | 4.78 → 4.64 | 24.10 → 23.39 | 2.87 → 2.79 |
| GloVe SQ8 | 5003.7 → 4896.9 | +2.1% | 1.1 → 0.9 | 608.3 → 562.0 | 5.61 → 5.59 | 10.85 → 10.51 | 3.67 → 3.51 |
| Llama SQ4 | 553.1 → 515.5 | +6.8% | 188.4 → 167.9 | 98.5 → 85.7 | 0.49 → 0.46 | 2.25 → 2.02 | 0.39 → 0.37 |
| Llama SQ8 | 663.6 → 452.0 | +31.9% | 0.3 → 113.4 | 106.1 → 70.2 | 0.59 → 0.31 | 1.23 → 1.48 | 0.48 → 0.35 |
| Yahoo SQ4 | 1523.6 → 1503.4 | +1.3% | 640.5 → 552.5 | 373.8 → 341.9 | 1.60 → 1.57 | 13.07 → 11.68 | 1.37 → 1.32 |
| Yahoo SQ8 | 1770.5 → 1613.3 | +8.9% | 0.3 → 0.6 | 447.7 → 351.4 | 1.93 → 1.70 | 4.72 → 4.25 | 1.66 → 1.48 |
| Yandex SQ4 | 2111.3 → 2014.9 | +4.6% | 751.3 → 590.0 | 570.3 → 498.2 | 2.53 → 2.46 | 11.00 → 9.85 | 2.29 → 2.29 |
| Yandex SQ8 | 2356.6 → 1989.7 | +15.6% | 0.3 → 0.7 | 646.4 → 457.7 | 2.74 → 2.55 | 5.89 → 5.15 | 2.49 → 2.19 |
| Yi SQ4 | 361.3 → 299.7 | +17.1% | 88.4 → 74.4 | 123.8 → 91.7 | 0.32 → 0.29 | 1.35 → 1.11 | 0.31 → 0.27 |
| Yi SQ8 | 400.6 → 266.4 | +33.5% | 0.2 → 42.5 | 122.0 → 72.4 | 0.36 → 0.22 | 0.82 → 0.84 | 0.36 → 0.25 |

The reduction in sampling and emitted updates is algorithmic. The
time saved depends on the CPU. On Llama SQ8, the early handoff
removed about 212 million proposed joins but added about 113 million
FP32 pairs. Scoring and emission took longer. Lower sampling and
application times more than compensated. On Yahoo SQ4 the total
pair count barely moved but the FP32 portion shrank by about 88
million. Measuring only total joins would obscure both effects.

The [portability analysis](x86-tiles.md) covers the 4×4, 2×4 and
2×2 kernels, their generated assembly and hardware dispatch.

### How much depends on the Arm tiles?

In a separate check on the M2 Max, I disabled construction tiling with
`RINND_SQ4_TILE=0 RINND_SQ8_TILE=0` on the final release extension.
Across seeds 509, 641 and 773 the proposed schedules still reduced
median wall time for both precisions on Yi and Llama.

| Build | Untiled seconds, current → proposed | Saved | Paired |
| --- | ---: | ---: | ---: |
| Yi SQ4 | 3.01 → 2.85 | 5.3% | 5.3% |
| Yi SQ8 | 2.77 → 2.41 | 13.1% | 14.7% |
| Llama SQ4 | 4.83 → 4.50 | 6.7% | 6.7% |
| Llama SQ8 | 4.16 → 3.85 | 7.5% | 6.8% |

These 24 builds, four Yi replays with default tiling and six Yi tile
comparisons matched the corresponding main runs on update counts,
join counts, graph and query hits and the hash of the returned IDs.
For Yi seed 509, `--tile-rows 0 2 auto` also gave identical hashes
across all three tile settings for the full construction graph with
distances, pruned graph, search tree, query IDs and reranked distances
at each precision. These checks isolate the effect of the local join
tiles on Arm. Native Intel and AMD timings remain open.

## What was compared

We used the [VIBE](https://huggingface.co/datasets/vector-index-bench/vibe)
dense single-vector datasets below 512 dimensions in the previous
[adaptive study](adaptive-handoff.md). Each precision is compared with its
own current setting, with a fresh searchable index for each arm.

| Precision | Current policy | Proposed policy |
| --- | --- | --- |
| SQ4, 40 slots | Retry new candidates, switch after at most two code rounds | Sample new candidates once for the first two rounds, refresh the three closest exact edges at the switch, then use ordinary FP32 convergence |
| SQ8, 38 slots | Retry new candidates, switch at code convergence | Sample once for two rounds, probe whether rescoring changes membership, allow an early switch and adaptive FP32 stopping |

In both proposals the candidate limit stays at 30 and retries resume
after the first two rounds. In SQ4 we left the adaptive stopping rule
off. In SQ8 the [existing policy](../crates/rinnd-core/src/nndescent/handoff.rs)
probes up to 256 heaps. It switches at round two if exact scores promote
at least a quarter of the available reserve, successful insertions fell
from round one, and round two had fewer than 30 insertions per point.
After such a switch, a full-width FP32 round with at most five insertions
per point can stop refinement. Otherwise ordinary convergence applies.

This tests the defaults *within* explicit progressive builds. With the
usual `progressive_build="auto"`, all five of these short-vector datasets
use FP32 construction. Changing that threshold is a separate decision.

### Measurement

- One Apple M2 Max, eight build threads, release Python extension with
  `bench-internals`, k = 30, ordinary convergence delta 0.001. Both arms
  of every pair use the same pinned binary and the existing Arm 4×4
  code scorer. The x86 dispatch experiment is separate.
- Two blocks of five new seeds, 509, 641, 773, 907, 1031 and 1153,
  1283, 1409, 1543, 1667. The precision order and the first arm alternate
  across seeds and reverse in block two. In total, 200 fresh builds,
  ten pairs per dataset and precision. Each seed has one timing per arm.
  Wall time includes the complete constructor. Graph time sums the
  recorded graph phases, including the probe, rescoring, sorting and
  correction. Timing excludes loading, reference calculation, export
  and evaluation. Savings use the ratio of medians over seeds.
- Each graph is evaluated on 4,096 uniformly sampled training vertices
  without replacement, sample seed 100499. Exact float64 scores against
  **all** training vertices exclude self. Each true neighbor can count
  only once. Yi (187,843 rows) and Llama (256,921) use the actual
  129-dimensional augmented Euclidean graph for 128-dimensional MIPS
  data. GloVe (1,192,514 × 200), Yahoo (677,305 × 384) and Yandex
  (1,000,000 × 200) use cosine. The cache key includes a hash of the
  complete training matrix.
- All 1,000 test queries per index use single-query SQ4 traversal,
  FP32 reranking, epsilon 0.01 and widths 200/200 without learn vectors.
  Recall uses unique returned IDs and the VIBE 100th distance plus
  0.001. Query scoring uses the original negative inner product for
  Yi and Llama and cosine for the other three. The query tolerance is
  independent of the recall margin. These queries also appeared in
  earlier studies. The build seeds and vertex sample are fresh.

### Decision rule

Following [the repository criteria](README.md#remaining-promotion-work),
we evaluate 20 endpoints together (five datasets × two precisions ×
graph and query recall). The maximum tolerated loss is 0.001 recall,
or 0.10 percentage points. `paired_gate` gives a one-sided paired
Student-t lower bound across the ten seeds using 0.05 / 20 per endpoint.
This bound is conditional on the evaluated rows.

We also include row sampling uncertainty. We first average paired
differences across seeds within each vertex or query, then compute
the variance of the mean across those rows. Graph variance includes
a finite-population correction. The query estimate treats the fixed
test set as a sample. The second lower bound uses the square root
of the sum of seed and row variances of the mean and the same t
critical value. This is a conservative approximation that counts
the seed-by-row interaction twice. Reused rows do not count as new
independent samples on every rebuild. Both bounds must be at least
−0.10 points to clear the recall check. A missed bound can indicate
insufficient precision even when the observed mean increased.

This is a single operating point with ten independent fresh timings
per arm. The study does not establish full recall curves, hardware
portability, timing variability for a fixed seed, or performance
on previously unseen test queries.

## Reproduce

Build with `bench-internals` and default features. Use the
[macOS release build instructions](adaptive-handoff.md#reproduce-the-experiment),
with the extension on `PYTHONPATH`. Set `VIBE` to the directory with
the full HDF5 files. The extra analysis step uses NumPy and SciPy.
Leave all `RINND_*` benchmark overrides unset.

```sh
mkdir -p target/precision-policy/{raw,truth}
export VECLIB_MAXIMUM_THREADS=8 OPENBLAS_NUM_THREADS=8
run_policy_pair() {
    output="$1"
    shift
    python benchmarks/progressive_vibe.py "$@" --jobs 8 --runs 1 \
        --sample 4096 --sample-seed 100499 --graph-hits \
        --truth-cache target/precision-policy/truth \
        > "target/precision-policy/raw/$output.jsonl"
}

run_policy_pair yi_1 "$VIBE/yi-128-ip.hdf5" \
    --seeds 509 641 773 907 1031 --modes sq8 sq4 --handoff default proposed
run_policy_pair llama_1 "$VIBE/llama-128-ip.hdf5" \
    --seeds 509 641 773 907 1031 --modes sq4 sq8 --handoff proposed default
run_policy_pair yahoo_1 "$VIBE/yahoo-minilm-384-normalized.hdf5" \
    --seeds 509 641 773 907 1031 --modes sq8 sq4 --handoff default proposed
run_policy_pair yandex_1 "$VIBE/yandex-200-cosine.hdf5" \
    --seeds 509 641 773 907 1031 --modes sq4 sq8 --handoff proposed default
run_policy_pair glove_1 "$VIBE/glove-200-cosine.hdf5" \
    --seeds 509 641 773 907 1031 --modes sq8 sq4 --handoff default proposed
run_policy_pair yi_2 "$VIBE/yi-128-ip.hdf5" \
    --seeds 1153 1283 1409 1543 1667 --modes sq4 sq8 --handoff proposed default
run_policy_pair llama_2 "$VIBE/llama-128-ip.hdf5" \
    --seeds 1153 1283 1409 1543 1667 --modes sq8 sq4 --handoff default proposed
run_policy_pair yahoo_2 "$VIBE/yahoo-minilm-384-normalized.hdf5" \
    --seeds 1153 1283 1409 1543 1667 --modes sq4 sq8 --handoff proposed default
run_policy_pair yandex_2 "$VIBE/yandex-200-cosine.hdf5" \
    --seeds 1153 1283 1409 1543 1667 --modes sq8 sq4 --handoff default proposed
run_policy_pair glove_2 "$VIBE/glove-200-cosine.hdf5" \
    --seeds 1153 1283 1409 1543 1667 --modes sq4 sq8 --handoff proposed default

python benchmarks/precision_policy.py target/precision-policy/raw/*.jsonl \
    > target/precision-policy/comparisons.csv
```
