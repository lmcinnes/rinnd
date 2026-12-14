# Centered SQ8 construction and SQ4 query recall on MIPS

**The Llama regression came from fitting SQ4 ranges on a changing sample.**
On the original graph pair, giving the centered graph the FP32 build's
clipping ranges changed the average query recall difference from −0.273
to +0.003 percentage points (pp). The second change, rounding codes to
reduce errors along the average query direction, produced much larger
gains on *both* graphs. Neither change modifies search traversal.

The release baseline is 1961fef. Its auto setting uses FP32 for these two
128-dimensional MIPS datasets. Centering and the new search encoder are
experiments behind the bench-internals feature. There is no change to
the public MIPS defaults.

## How the regression happened

The [previous experiment](progressive-mips-bounds.md) measured higher
raw graph recall with centered SQ8 but lower SQ4 query recall on Llama.
The extra MIPS coordinate dominated the uncentered builder's signed
weight step. The experimental builder centers rows on the decoded
mean and uses the same half-strength row error correction as SQ4.
It retains the original float data for rescoring and the usual SQ8
heap width.

The graph changes in-degrees, which influence hub selection. Even with
query adaptation, the hub tree sets the default physical layout. SQ4
samples every third physical row on Llama and every second row on Yi
when estimating per-feature clipping quantiles (0.003 and 0.997).
Different layouts select different vectors. The resulting scales
change which candidates reach the reranker.

We held each prepared index fixed and changed only its SQ4 encoder.
The “FP32 ranges” row transfers the baseline's 128 pairs of lower
and upper limits to the centered index. The “fixed sample” rows
select the same original input IDs before looking up their physical
positions. Gathering still happens in physical order. Rounding alone
uses the original layout-dependent limits. “Both” combines the fixed
sample and query-aware rounding.

| Data | Build and search variant | R@100 (%) | Δ pp | Mean µs | p95 µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama | FP32, standard | 82.765 | +0.000 | 315 | 814 |
| Llama | Centered, standard | 82.492 | −0.273 | 313 | 809 |
| Llama | Centered, FP32 ranges | 82.768 | +0.003 | 319 | 856 |
| Llama | FP32, fixed sample | 82.364 | −0.402 | 304 | 779 |
| Llama | Centered, fixed sample | 82.359 | −0.407 | 316 | 803 |
| Llama | Centered, rounding only | 94.489 | +11.724 | 323 | 842 |
| Llama | FP32, both | 94.444 | +11.678 | 314 | 818 |
| Llama | Centered, both | 94.441 | +11.676 | 338 | 872 |
| Llama | Centered, SQ8 traversal | 97.522 | +14.757 | 354 | 946 |
| Yi | FP32, standard | 85.045 | +0.000 | 176 | 381 |
| Yi | Centered, standard | 85.072 | +0.027 | 173 | 380 |
| Yi | Centered, FP32 ranges | 85.041 | −0.005 | 168 | 363 |
| Yi | FP32, fixed sample | 84.955 | −0.090 | 183 | 387 |
| Yi | Centered, fixed sample | 84.954 | −0.091 | 170 | 367 |
| Yi | Centered, rounding only | 91.833 | +6.788 | 174 | 386 |
| Yi | FP32, both | 91.798 | +6.753 | 183 | 404 |
| Yi | Centered, both | 91.796 | +6.750 | 175 | 371 |
| Yi | Centered, SQ8 traversal | 95.320 | +10.275 | 190 | 416 |

These means cover the eight configured (epsilon, width) pairs at
widths 150 and 200. Columns include mean and pooled p95 single-query
latency. SQ8 traversal is included for context. The other rows use
SQ4 traversal. Every row uses FP16 reranking. The deltas are relative
to FP32 construction with ordinary SQ4 search.

The fixed sample isolates the effect of the graph. On Llama with
ordinary rounding the two graphs differ by just −0.005 pp. The fixed
sample itself scores below the original FP32 layout, so stable sampling
alone would not recover the original query recall. On the same fitted
ranges, query-aware rounding gives almost the same recall with either
construction precision.

## Query-aware SQ4 rounding

For a true vector x and its decoded code x̂, write e = x̂ − x. Search
rank errors depend on q·e. Rounding each coordinate independently
minimizes squared reconstruction error but ignores correlations among
query coordinates. The learn queries have mean cosine similarity 0.959
to their own mean on Llama and 0.849 on Yi. Those values use the same
4,063 and 4,062 learn rows as fitting. Similarities to a dispersed
sample's database mean are −0.007 and −0.091.

We estimate the mean μ and marginal variances v from up to 4,096
evenly spaced learn queries, without using neighbor labels for the
fit. We model the second moment by a mean outer product plus a
regularized diagonal covariance. Starting at ordinary nearest rounding,
minimize the following surrogate over the integer codes.

~~~text
L(e) = (μ·e)² + λ Σⱼ vⱼ eⱼ²
~~~

We selected λ = 4 and one forward pass using the 200-query pilot.
The pilot compared four other clipping levels and six combinations of
pass count and covariance weight. A larger diagonal term limits how
far an individual coordinate moves to compensate for errors elsewhere.

Maintain the scalar t = μ·e. For feature j with scale sⱼ and nibble cⱼ,
the real-valued minimizer is

~~~text
cⱼ − (μⱼ t + λ vⱼ eⱼ) / [sⱼ (μⱼ² + λ vⱼ)].
~~~

Round this to the nearest integer in [0, 15], update t by the change in
decoded value times μⱼ, then continue. Constant features and zero-weight
coordinates are left alone. Each step minimizes a convex quadratic
over one nibble. The [implementation](../crates/rinnd-core/src/distance/affine/mips_fit.rs)
updates the codes before the ordinary integer sums for mean-code
correction. The search kernel, reranker and on-index storage are
unchanged. The correction costs an extra residual computation and
one serial pass over the coordinates per vector during encoding.
Different vectors are processed in parallel.

## Matched build comparisons

These are searchable constructors, including query adaptation and
encoding. FP32 with ordinary SQ4 → centered SQ8 with fixed-sample,
query-aware SQ4. RSS is peak process memory through construction and
includes training data, learn queries and labels. The graph sample
contains 4,096 training rows, with exhaustive FP64 ground truth in
augmented L2, excluding self. Build percentages use the geometric
mean of paired time ratios. Other quantities are arithmetic means.

| Data | Workers | Seeds | Build s | Time Δ | Peak MiB | Graph R@30 (%) | Δ pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama | 1 | 1 | 29.689 → 27.306 | −8.03% | 1405 → 1442 | 97.313 → 98.135 | +0.822 |
| Llama | 8 | 4 | 5.214 → 4.602 | −11.74% | 1483 → 1533 | 97.359 → 98.180 | +0.821 |
| Yi | 1 | 1 | 20.836 → 19.528 | −6.28% | 1085 → 1113 | 99.178 → 99.451 | +0.273 |
| Yi | 8 | 4 | 3.754 → 3.320 | −11.58% | 1168 → 1211 | 99.197 → 99.489 | +0.292 |

Eight-worker builds saved 11.74% on Llama and 11.58% on Yi. These
totals include the new search encoding. Separate refits on the centered
graphs cost an additional 79 ms on Llama and 60 ms on Yi on average
with eight workers, and 588 and 447 ms respectively with one worker.
Refits isolate SQ4 encoding and exclude the graph and FP16 copy.
Peak RSS increased by 50 MiB on Llama and 44 MiB on Yi on average
in the eight-worker comparisons.

## Confirmation on four new seeds

| Data | Variant | R@100 (%) | Δ pp | Worst Δ pp | Wins / 32 | Mean µs | p95 µs | Time Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama | FP32, standard | 82.691 | +0.000 | +0.000 | 0 | 316 | 811 | +0.0% |
| Llama | Centered, standard | 82.688 | −0.003 | −0.448 | 16 | 322 | 839 | +2.0% |
| Llama | FP32, both | 94.488 | +11.797 | +8.771 | 32 | 325 | 873 | +3.0% |
| Llama | Centered, both | 94.484 | +11.793 | +8.769 | 32 | 333 | 901 | +5.3% |
| Yi | FP32, standard | 85.089 | +0.000 | +0.000 | 0 | 175 | 386 | +0.0% |
| Yi | Centered, standard | 85.117 | +0.029 | −0.111 | 22 | 177 | 390 | +0.9% |
| Yi | FP32, both | 91.872 | +6.784 | +4.976 | 32 | 180 | 397 | +2.8% |
| Yi | Centered, both | 91.875 | +6.786 | +4.978 | 32 | 181 | 409 | +3.0% |

We used the same held-out 800 queries per dataset across four new
construction seeds and eight settings. A win is a positive change in
R@100 for a seed and setting versus FP32 with ordinary SQ4. Worst Δ
is the smallest such paired change. Comparisons share queries, so 32
settings are not 32 independent estimates. Mean latency and p95 pool
individual query calls. Each query is timed once per condition after
32 warmups, excluding work counters and scoring.

With standard SQ4, Llama's original deficit did not persist on average
(−0.003 pp), but one seed and setting lost 0.448 pp. At the same
input-ID clipping sample, centered versus FP32 differed by −0.003 pp
on average, with a worst change of −0.026 pp. When both builds also
used query-aware rounding, the difference was −0.004 pp on Llama
and +0.003 pp on Yi. The worst Llama loss was 0.024 pp.

Against the original baseline, combining the changes gained 11.79 pp on
Llama and 6.79 pp on Yi. The conditional standard errors over queries
were 0.17 and 0.14 pp after averaging the paired changes across seeds
and settings within each query. All 64 paired changes were positive.
At the same settings mean query time increased 5.3% and 3.0% respectively,
and pooled p95 increased 11.1% and 6.0%. A narrower beam is the route
to lower latency at the same target recall.

## Full VIBE grid on the original seed

We reproduced all 88 available controls for the corresponding settings
on the original FP32 and centered builds, including result ID hashes,
per-query hit counts, traversal counts, raw and pruned graphs and
search trees. Over 1,000 queries, the trial beat the baseline at all
28 settings on each dataset. Matched recall gains ranged from 0.089
to 16.007 pp on Llama, and 0.582 to 9.367 pp on Yi.

Below are the fastest observed single-query mean times at or above
each recall target. Baseline uses ordinary SQ4 traversal after FP32
construction. Trial uses the two changes to SQ4 after centered SQ8
construction. The SQ8 traversal uses the same centered graph. Actual
recalls differ because the grid is discrete. The full grid includes
the 200 tuning queries and has only one timing pass per setting, so
these minima describe this run.

| Data | Target | Baseline ε / width | R@100 | µs | Trial ε / width | R@100 | µs | SQ8 ε / width | R@100 | µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama | 95 | 0.002 / 400 | 97.116 | 291 | 0.002 / 200 | 96.183 | 167 | 0.002 / 150 | 96.035 | 143 |
| Llama | 99 | 0.002 / 800 | 99.278 | 533 | 0.002 / 400 | 99.163 | 313 | 0.005 / 150 | 99.283 | 252 |
| Yi | 95 | 0.002 / 400 | 95.586 | 259 | 0.005 / 200 | 95.303 | 180 | 0.005 / 150 | 96.098 | 148 |
| Yi | 99 | 0.005 / 1200 | 99.010 | 922 | 0.002 / 800 | 99.102 | 460 | 0.01 / 200 | 99.221 | 341 |

The gain comes from reaching the target with a narrower beam. The
new codes can change how much of the graph is visited at a fixed
width. SQ8 traversal remains faster at these targets on this hardware.
At 128 features, SQ4 uses 64 bytes per row for the code payload versus
128 for SQ8. Both still retain the same rerank data and graph.

## Method and scope

- Full Yi and Llama VIBE train, learn and test splits on an Apple M2 Max.
  Learn labels supply normal graph and tree adaptation. No test labels
  enter the fit. The query-dependent experiment requires a representative
  sample. Without one, the encoder falls back to ordinary SQ4.
- Use the [VIBE configuration](https://github.com/vector-index-bench/vibe/blob/main/vibe/algorithms/rinnd/config.yml)
  and [adapter](https://github.com/vector-index-bench/vibe/blob/main/vibe/algorithms/rinnd/module.py)
  with the 30-neighbor option, pruning multiplier 1.5, diversification
  probability 1, no extra entries, FP16 reranking and candidate width
  equal to rerank width. Score the original floats with the VIBE
  tolerance of 0.001 on the 100th distance. Check result uniqueness
  and valid IDs. All timing uses the instrumented extension.
- The [pilot and replay driver](centered_mips.py) uses the previous
  split permutation with seed 20260930. Fit choices were screened with
  eight workers on build seed 42 using the first 200 queries in the
  permutation. Reproduce the reference with one worker and seed 42.
  Confirmation uses eight workers and seeds 14011, 14033, 14051 and
  14081 with build and replay order reversed for alternate seeds.
  The constructor sets the trial fit when building the centered arm.
  The driver then refits in place, checks that the primary refit reproduces
  the constructor's first 32 queries, and checks graph and tree hashes
  after all variants. The [summary tool](summarize_centered_mips.py)
  checks matched inputs, ranges, sample scores and settings.
- These results support an opt-in for adapted MIPS with SQ4. They do
  not establish transfer to other dimensions, query distributions,
  unadapted indexes or hardware. A weak or drifting query mean can
  erase the benefit. Changing MIPS construction independently still
  calls for checks of unadapted queries.

## Reproduce one matched pair

Build the Python extension with bench-internals and put it on
PYTHONPATH. RINND_CENTER_SQ8=1 selects the experimental centered SQ8
L2 builder. RINND_MIPS_SQ4_FIT=1 selects the fixed-sample, query-aware
SQ4 encoder for MIPS with learn queries. The driver sets both in its
own worker process. Do not set the first flag globally as it affects
ordinary progressive SQ8 L2 builds too.

~~~sh
file=.data/vibe/llama-128-ip.hdf5
cache=target/precision-policy/truth
python benchmarks/centered_mips.py "$file" --truth-cache "$cache" \
  --seed 42 --jobs 1 --split all --full --ablate --arm fp32 > base.json
python benchmarks/centered_mips.py "$file" --truth-cache "$cache" \
  --seed 42 --jobs 1 --split all --full --ablate --arm center \
  --reverse --peer base.json --compare-sq8 > trial.json
python benchmarks/summarize_centered_mips.py base.json trial.json --summary
~~~
