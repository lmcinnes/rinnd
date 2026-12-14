# Progressive construction below 512 dimensions and MIPS stopping

This comparison predates commit 1961fef. That commit made SQ8 the
default at all dimensions for supported Euclidean and normalized cosine
builds. To reproduce the old auto baseline on those short inputs, use
the original release or explicitly select float32. The
[follow-up](centered-mips.md) investigates the Llama SQ4 regression.

**SQ8 is a strong candidate below 512 dimensions for normalized direct
cosine and ordinary Euclidean builds on this machine. Keep separate
policies for MIPS and for query stopping.** The full-sized cosine and
L2 graph builds saved 32% and 39% respectively, with higher sampled
recall on every dataset. They used roughly half a GiB more peak memory
on average. The centered SQ8 experiment largely fixed MIPS graph quality,
but its improvement did not consistently carry through to search.

The [VIBE comparison](#vibe-query-settings) uses all 28 quantized MIPS
query settings. VIBE's maximum quantized epsilon is 0.01. Its SQ8
traversal can run on an FP32-built index. Neither alternative stopping
rule consistently beats that grid. The [scale check](#scale-sensitivity)
shows a separate benefit for workloads with variable query norms.
This study leaves the public defaults unchanged.

## How to read the build measurements

All comparisons use the release code from 3fba6d6 on one Apple M2 Max,
eight workers, 30 neighbors. Graph delivery includes the first NumPy export.
Index timings cover the constructor. Peak process RSS includes the training
data and stops before reference calculations. Each worker uses a fresh process.
Each table shows averages over two seeds, 13109 and 13513 for graphs,
13217 and 13613 for indexes. Time changes are geometric means of paired
ratios. Recall differences are percentage points (pp).

We measured graph recall on the same 4,096 sampled training rows per dataset
against exhaustive FP64 neighbors, excluding self. This measures the raw
construction graph before pruning. Exact ties at rank 30 are resolved by
the reference ID selection. For MIPS the graph metric is squared L2 on
the lifted vectors. Graph-only measurements explicitly lift the rows. In
release index builds we reconstruct the unavailable MIPS graph outside
timing, matching the build schedule and per-iteration work. The instrumented
controls matched those graphs. Query recall uses the original metric and
FP64 scoring, with the VIBE tolerance of 0.001 on the 100th distance.

The construction comparisons keep SQ4 traversal, candidate and rerank
widths 200, FP32 reranking and ε = 0.01 fixed. The queries are the full
test sets, 1,000 per VIBE dataset and 10,000 for SIFT. There is no query
sample adaptation in these comparisons. A separate section below measures
the adapted VIBE settings. Every release comparison checked single-query
and batch IDs. The CCNews auto and explicit SQ8 control returned the same
short row (92 results) on seed 13217. Missing results count as misses.

## 1. Automatic build precision

Current auto uses FP32 below 512 dimensions, then SQ8 for supported distances.
The two controls on 768-dimensional CCNews have identical graph, pruned
graph, tree, result ID and distance hashes. The few percent wall time
difference between them illustrates timing noise. We reused the explicit
SQ4 and SQ8 measurements from the [join study](join-stages.md) for Yi,
Llama, GloVe, Yahoo and CCNews, paired by seed on the same release binary.
Their auto runs were later. Yandex and the L2 tests alternate the order
of auto and SQ8 between seeds. All 96 runs have the same extension hash.

### Graph delivery

| Dataset | Build | Auto s | New s | Time Δ | Peak MiB | Graph R@30 | Graph Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe | SQ4 | 26.849 | 23.173 | −13.69% | 3472 → 3901 | 71.967% | +0.422 |
| GloVe | SQ8 | 26.849 | 21.177 | −21.13% | 3472 → 4027 | 74.410% | +2.866 |
| Yandex | SQ4 | 15.647 | 11.707 | −25.17% | 2873 → 3289 | 98.959% | +0.282 |
| Yandex | SQ8 | 15.647 | 11.092 | −29.11% | 2873 → 3356 | 99.241% | +0.564 |
| Yahoo | SQ4 | 17.804 | 11.302 | −36.50% | 3030 → 3339 | 97.639% | +0.500 |
| Yahoo | SQ8 | 17.804 | 10.022 | −43.70% | 3030 → 3437 | 98.125% | +0.987 |
| Yi | SQ4 | 2.331 | 1.837 | −21.29% | 766 → 804 | 99.152% | −0.033 |
| Yi | SQ8 | 2.331 | 1.564 | −32.91% | 766 → 811 | 96.503% | −2.682 |
| Llama | SQ4 | 3.479 | 2.752 | −20.91% | 939 → 996 | 97.618% | +0.247 |
| Llama | SQ8 | 3.479 | 2.351 | −32.44% | 939 → 1021 | 94.731% | −2.640 |
| CCNews | SQ4 | 9.215 | 9.492 | +3.03% | 4373 → 4236 | 97.978% | +0.101 |
| CCNews | SQ8 | 9.215 | 9.312 | +1.08% | 4373 → 4364 | 97.878% | +0.000 |

### Searchable index

| Dataset | Build | Auto s | New s | Time Δ | Peak MiB | Graph R@30 | Graph Δ | Query R@100 | Query Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe | SQ4 | 30.703 | 27.029 | −11.97% | 4568 → 4876 | 71.619% | +0.238 | 73.654% | +0.016 |
| GloVe | SQ8 | 30.703 | 26.050 | −15.16% | 4568 → 5066 | 74.181% | +2.800 | 74.177% | +0.539 |
| Yandex | SQ4 | 18.286 | 15.920 | −12.94% | 3870 → 4174 | 98.844% | +0.147 | 88.721% | −0.069 |
| Yandex | SQ8 | 18.286 | 15.697 | −14.17% | 3870 → 4266 | 99.194% | +0.496 | 88.838% | +0.049 |
| Yahoo | SQ4 | 20.597 | 14.987 | −27.24% | 4178 → 4241 | 97.373% | +0.285 | 96.969% | +0.062 |
| Yahoo | SQ8 | 20.597 | 13.823 | −32.89% | 4178 → 4446 | 97.952% | +0.864 | 96.989% | +0.082 |
| Yi | SQ4 | 2.788 | 2.446 | −12.23% | 740 → 828 | 99.117% | −0.089 | 64.126% | −0.300 |
| Yi | SQ8 | 2.788 | 2.387 | −14.38% | 740 → 822 | 92.420% | −6.786 | 64.737% | +0.311 |
| Llama | SQ4 | 4.383 | 3.674 | −16.15% | 926 → 1009 | 97.573% | +0.135 | 84.419% | +0.318 |
| Llama | SQ8 | 4.383 | 3.655 | −16.59% | 926 → 1008 | 89.948% | −7.491 | 84.338% | +0.236 |
| CCNews | SQ4 | 13.014 | 13.183 | +1.36% | 5972 → 5789 | 98.016% | +0.124 | 98.046% | +0.092 |
| CCNews | SQ8 | 13.014 | 12.592 | −3.17% | 5972 → 5983 | 97.892% | +0.000 | 97.954% | +0.000 |

GloVe and Yandex use normalized direct cosine on 200 features, Yahoo on
384. Across these six pairs, SQ8 saved 32.0% of graph time and 21.2%
of index time. It improved graph recall by 1.47 and 1.39 pp respectively.
Query recall rose 0.22 pp on average. One Yandex seed lost 0.146 pp.
Extra peak memory averaged 482 MiB for graphs and 387 MiB for indexes.
SQ4 was slower than SQ8 on each of these datasets in both workloads.

### Euclidean checks

The [VIBE catalog](https://huggingface.co/datasets/vector-index-bench/vibe/tree/main)
had no native Euclidean split below 512 dimensions. We used the full million
rows of [SIFT](https://ann-benchmarks.com/sift-128-euclidean.hdf5) from
[ANN-Benchmarks](https://github.com/erikbern/ann-benchmarks), plus two
derived workloads using all rows. GloVe retains the raw magnitudes and
AG News uses its first 384 features. We recomputed both sets of query
labels by exhaustive FP64 L2 search. These are separate from official VIBE
scores. The table shows auto → SQ8.

| Data | Workload | Seconds | Time Δ | Peak MiB | Graph % | Δ pp | Query % | Δ pp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sift-128-euclidean | graph | 14.91 → 10.03 | −32.73% | 1624 → 2072 | 97.540 → 98.323 | +0.784 | — | — |
| sift-128-euclidean | index | 17.92 → 14.80 | −17.42% | 2882 → 3111 | 97.533 → 98.439 | +0.907 | 96.216 → 96.319 | +0.103 |
| glove-200-raw-l2 | graph | 24.00 → 16.15 | −32.72% | 2579 → 3167 | 45.340 → 46.921 | +1.581 | — | — |
| glove-200-raw-l2 | index | 26.21 → 19.49 | −25.65% | 4393 → 4987 | 45.472 → 47.415 | +1.943 | 84.888 → 84.859 | −0.029 |
| agnews-384-prefix-l2 | graph | 21.45 → 10.78 | −49.74% | 2313 → 2771 | 97.360 → 98.217 | +0.857 | — | — |
| agnews-384-prefix-l2 | index | 25.06 → 15.45 | −38.34% | 4714 → 5092 | 97.339 → 98.164 | +0.825 | 96.504 → 96.653 | +0.148 |

SQ8 saved 39.0% of graph time and 27.7% of constructor time on these
three workloads. Sampled graph recall rose by 1.07 pp for graph delivery
and 1.23 pp for searchable builds. Query recall changed by +0.074 pp on
average. Raw GloVe lost 0.026 and 0.032 pp. Peak RSS grew by 498 MiB
for graphs and 400 MiB for indexes on average. The large time savings
on these corpora do not eliminate the need for a memory-conscious option.

### Short vectors and smaller graphs

The following sensitivity check holds 50,000 training rows and 512 test
queries per source fixed while varying the feature prefix. It recomputes
exact targets per prefix and uses 1,024 training rows for sampled graph
recall. SIFT uses L2 and Yahoo uses cosine with normalization after slicing.
Each delta compares SQ8 with auto on two seeds.

| Source | Dim | Graph time Δ | Graph Δ pp | Index time Δ | Index graph Δ pp | Query Δ pp |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| sift | 32 | −34.4% | −0.021 | −17.4% | +0.098 | +0.008 |
| sift | 64 | −28.7% | +0.065 | −13.7% | +0.111 | +0.009 |
| sift | 96 | −26.5% | +0.137 | −11.0% | +0.280 | +0.012 |
| sift | 128 | −32.0% | +0.213 | −20.8% | +0.311 | +0.017 |
| yahoo | 32 | −26.7% | +1.310 | −18.6% | +1.244 | +0.241 |
| yahoo | 64 | −14.4% | +1.535 | −8.3% | +1.475 | +0.286 |
| yahoo | 96 | −18.4% | +1.112 | −12.0% | +0.981 | +0.180 |
| yahoo | 128 | −22.0% | +0.850 | −14.3% | +0.954 | +0.144 |
| yahoo | 192 | −32.2% | +0.739 | −21.3% | +0.643 | +0.105 |
| yahoo | 384 | −42.5% | +0.617 | −33.4% | +0.622 | +0.111 |

All ten pairs of dataset and dimension took less time on average for
both workloads, with slightly higher mean query recall. The SIFT 32
graph-only delta is −0.021 pp. These slices suggest the old threshold
is conservative on this hardware. They do not locate a crossover below
32 features or 50,000 points. The short timings are especially sensitive
to noise.

### Why a single threshold would change the wrong things

The 512 constant in [progressive.rs](../crates/rinnd-core/src/nndescent/progressive.rs)
controls both eligibility and the short-vector schedules. Lowering it alone
would change early handoff and sampling on existing explicit builds.
Resolve auto to an effective mode before setting up graph defaults in
[index.rs](../crates/rinnd-core/src/index.rs), preserving the short-vector
boundary and explicit modes. The Python MIPS wrapper passes Euclidean data
to the core. It must preserve that distinction before dispatch. A caller
who explicitly lifts a matrix and supplies L2 has already hidden its origin.

The release results cover one ARM machine. On x86, quantized multirow
scoring currently needs the x86-tiles feature and supported instructions.
Retest the crossover with and without tiles before applying a CPU-wide
policy. The evidence is limited to these sizes, k = 30 and the supported
dense normalized cosine and L2 paths.

## 2. What breaks on lifted MIPS graphs

Augmentation makes the norm constant by appending √(M² − ‖x‖²).
The stock SQ8 L2 builder uses one signed byte step per query row,
determined by the largest absolute weight (xⱼ − offsetⱼ) × scaleⱼ
after clipping. In a full-matrix simulation of feature ranges, the last
coordinate determined the step on over 99.99% of both datasets.
That sacrifices resolution across the other 128 coordinates even though
the candidate codes themselves have eight bits.

The benchmark-only RINND_CENTER_SQ8=1 experiment reuses SQ4's decoded
mean centering, exact centered row norms and half-strength correction for
candidate rounding error. It keeps full byte candidate codes, the ARM
signed dot-product correction, the tiled joins and exact FP32 rescoring.
This is a combined change. We have not isolated the contribution of the
correction. Estimated median weight steps shrink by factors of 14.0 on
Yi and 12.7 on Llama. The last coordinate still dominates 40% and 64%
of rows.

The graph-only handoff probe after two SQ8 rounds found roughly 46–49%
promotions with stock SQ8 on Yi and Llama. Centering reduced those to
8–10%, so the adaptive builder continued to five or six code rounds.
The table compares the centered trial against stock SQ8 in interleaved
runs of the same benchmark binary. Both stock graphs and searches
matched the release controls. Compare absolute times only within each
binary.

| Data | Workload | Trial s | Time Δ | Peak MiB | Graph % | Δ pp | Query % | Δ pp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Yi | graph | 1.574 | −0.82% | 818 | 99.401 | +2.898 | — | — |
| Llama | graph | 2.520 | +4.88% | 1034 | 98.089 | +3.359 | — | — |
| Yi | index | 2.370 | −3.69% | 823 | 99.482 | +7.062 | 64.796 | +0.060 |
| Llama | index | 3.486 | −4.00% | 1025 | 98.269 | +8.321 | 84.357 | +0.019 |

For graph delivery, centered SQ8 exceeds the FP32 auto recall by 0.22 pp
on Yi and 0.72 pp on Llama. The improved graph alone is weak evidence
for a better query index. Against stock SQ8 the two Yi query deltas are
+1.272 and −1.152 pp. On Llama they are +0.241 and −0.203 pp.
These opposite directions warrant more seeds, plus a test on other MIPS
data before changing auto. The stock SQ4 graph-only construction is
already close to the FP32 recall at roughly 21% lower time.

## 3. MIPS single-query stopping

The current code expands while the next candidate is closer than
r + ε(r − dmin), once the beam fills. Here r is the worst retained
score and dmin is a graph-wide minimum edge distance. In lifted MIPS
the query score approximates ‖q‖² + M² − 2⟨q,x⟩. Changing the query
norm can change the search budget even when every exact rank is unchanged.

The benchmark-only [monitor](../crates/rinnd-core/src/search/greedy/mips_bound.rs)
tests three alternatives on the same graph, tree and starting points.

- **Norm** substitutes (‖q‖ − M)² for the anchor. The exact inequality
  follows from Cauchy–Schwarz. Clamp negative slack because approximate
  scores can violate it.
- **Spread** uses r + λ(r − mean retained score). The anchor tracks
  a running FP64 sum updated on heap changes. Clamp each new radius to
  the preceding one so it cannot reopen discarded work. The multiplier
  has different units from the stock epsilon.
- **Progress** permits an additional stop after a full beam of expansions
  when the next score cannot improve the heap and a half-beam window
  produced too few changes.

Both radius rules affect candidate admission and stopping. They are search
heuristics. A bound on an individual score does not certify that unvisited
descendants cannot improve the result.

### VIBE query settings

The [configuration](https://github.com/vector-index-bench/vibe/blob/main/vibe/algorithms/rinnd/config.yml)
specifies a shared MIPS grid for SQ4 and SQ8 **search**. The float search
grid extends to ε = 0.02. The [adapter](https://github.com/vector-index-bench/vibe/blob/main/vibe/algorithms/rinnd/module.py)
sets rerank width equal to candidate width and supplies the learn queries
and their labels when available. It leaves construction on auto.

| Quantized ε | Widths |
| ---: | --- |
| 0 | 120, 150 |
| 0.002 | 100, 120, 150, 200, 300, 400, 600, 800, 1200 |
| 0.005 | 120, 150, 200, 300, 400, 600, 800, 1200 |
| 0.0075 | 120, 150 |
| 0.01 | 150, 200, 300, 400, 600, 800, 1200 |

We replayed all 28 pairs using the 30-neighbor option, seed 42, one
worker, pruning multiplier 1.5, diversification probability 1, FP16
reranking and all 1,000 test queries per dataset. The other VIBE graph
sizes are 20 and 50. These local timings use the benchmark binary and
a single pass per setting with 32 warmups. They include the Python
single-query ID call and exclude collecting counters. The two traversal
precisions share the same graph. We checked graph and tree hashes before
and after the replay.

At fixed width 200, each cell shows ε = 0.002 / 0.005 / 0.01.

| Data | Traversal | R@100 (%) | Mean µs | Mean expansions |
| --- | --- | ---: | ---: | ---: |
| Yi | SQ8 | 94.333 / 97.467 / 99.211 | 149 / 201 / 336 | 278 / 462 / 1081 |
| Yi | SQ4 | 87.383 / 89.600 / 90.728 | 157 / 200 / 359 | 276 / 455 / 1055 |
| Llama | SQ8 | 97.685 / 99.469 / 99.684 | 175 / 300 / 776 | 358 / 827 / 2787 |
| Llama | SQ4 | 87.306 / 87.980 / 87.943 | 157 / 279 / 723 | 350 / 791 / 2639 |

The table below gives the fastest observed SQ8 traversal in each group
that met the target. It compares all 28 configured settings to eight
additional norm and spread probes at widths 150 and 200. The trial
multipliers come from the separate study without adaptation. A dash
means no tested setting in that group reached the target. Selection on
these queries is descriptive and should be confirmed on fresh data.

| Data | Target % | Grid rule × width | R@100 | µs | Trial rule × width | R@100 | µs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Yi | 90 | graph:0.002 × 150 | 91.553 | 113 | norm:0.00575 × 150 | 96.036 | 153 |
| Yi | 95 | graph:0.005 × 150 | 96.091 | 171 | norm:0.00575 × 150 | 96.036 | 153 |
| Yi | 99 | graph:0.01 × 200 | 99.211 | 336 | norm:0.0115 × 200 | 99.197 | 375 |
| Llama | 90 | graph:0.002 × 100 | 90.509 | 93 | norm:0.005625 × 150 | 99.283 | 247 |
| Llama | 95 | graph:0.002 × 150 | 96.033 | 137 | norm:0.005625 × 150 | 99.283 | 247 |
| Llama | 99 | graph:0.005 × 150 | 99.279 | 251 | norm:0.005625 × 150 | 99.283 | 247 |

Next we changed **only construction** on the adapted indexes. We used
the eight configured settings at widths 150 and 200 and compared each
with the same setting on auto. Stock means explicit SQ8. Centered
means experimental SQ8. The last three columns summarize centered
query recall against auto over settings sharing the same test queries.

| Data | Traversal | Graph % auto / stock / centered | Stock Δ pp | Centered Δ pp | Centered range | Win / tie / loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Yi | SQ8 | 99.178 / 92.349 / 99.451 | +0.001 | +0.004 | −0.003 to +0.010 | 7 / 0 / 1 |
| Yi | SQ4 | 99.178 / 92.349 / 99.451 | +0.021 | +0.027 | −0.065 to +0.093 | 6 / 0 / 2 |
| Llama | SQ8 | 97.313 / 89.869 / 98.135 | −0.000 | +0.004 | −0.007 to +0.012 | 7 / 0 / 1 |
| Llama | SQ4 | 97.313 / 89.869 / 98.135 | −0.394 | −0.273 | −0.316 to −0.210 | 0 / 0 / 8 |

On Yi with SQ8 traversal, the best observed trial above 95% took
153 µs (norm) versus 171 µs configured, with 0.055 pp lower recall.
At 99% it took 375 µs versus 336 µs. On Llama the 99% timings were
247 and 251 µs. This is weak evidence for replacing the current rule.
The configured width and epsilon combinations are a much stronger
baseline than an uncalibrated call. At width 200 on Llama, SQ4 recall
even falls slightly when raising ε from 0.005 to 0.01, while mean
expansions more than triple. The shortlist and rerank budget also matter.

The centered build keeps SQ8 traversal within 0.012 pp of auto on all
16 paired settings. With SQ4 traversal on Llama it loses 0.21–0.32 pp
on all eight settings despite higher graph recall. These observations
come from one adapted graph per construction method, with common test
queries. They do not establish seed-independent equivalence.

### Scale sensitivity

The following diagnostic rescales the same 200 tuning queries by 0.5,
1 and 2 on seed 13217 with SQ8 build and traversal, without adaptation.
All entries are in that order. Recall is scored with the original queries
and original cutoffs to keep the absolute hit tolerance constant. The
unit-scale replays matched the original result and work fingerprints.

| Data | Rule | Mean expansions | R@100 (%) | Identical rows out of 200 |
| --- | --- | ---: | ---: | ---: |
| Yi | graph:0.01 | 2647 / 964 / 771 | 84.83 / 69.92 / 65.78 | 12 / 200 / 55 |
| Yi | norm:0.01 | 762 / 760 / 760 | 65.47 / 65.48 / 65.48 | 186 / 200 / 191 |
| Yi | spread:2 | 920 / 919 / 919 | 68.72 / 68.72 / 68.72 | 187 / 200 / 191 |
| Llama | graph:0.01 | 8718 / 2369 / 1963 | 99.55 / 94.55 / 92.70 | 7 / 200 / 48 |
| Llama | norm:0.01 | 1838 / 1838 / 1838 | 91.96 / 91.96 / 91.96 | 176 / 200 / 172 |
| Llama | spread:3 | 1637 / 1637 / 1637 | 90.03 / 90.03 / 90.03 | 176 / 200 / 174 |

The scale dependence is large. Halving the query increases stock
expansions 2.75× on Yi and 3.68× on Llama. For a positive rescaling
by c, the exact lifted scores become c times their previous values plus
a shared offset. The norm anchor undergoes that same transformation,
as does the spread rule's running mean. This preserves the ordering
relative to the ideal radius. Rounding and traversal can still change
individual results, as the last column shows. Compare each row across
scales. The coefficients in this diagnostic have different base recalls.
The best reason to explore a calibrated norm anchor further is stability
across query norms.

### Fixed-width experiments without query adaptation

Use a fixed random split of 200 tuning and 800 held-out queries from each
dataset. Test the same graph across all rules. Construct with SQ4 and
SQ8 for seeds 13217 and 13613, replay SQ4 and SQ8 traversal, use FP32
reranking, zero extra entry points and both widths equal to 2k. Pool
timings over the two seeds and two passes with reversed order. The stock
control here is ε = 0.01. The table uses λ = 2.1 on Yi and 3.75 on Llama.
All timing columns are for k = 100. The last column tests transfer to k = 10.

| Data | Build / traversal | R@100 (%) | Δ pp | Mean µs | Mean Δ | p95 Δ | p99 Δ | R@10 Δ pp |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Yi | SQ4 / SQ4 | 64.03 → 65.08 | +1.051 | 270 → 271 | +0.4% | −16.2% | −16.3% | −3.144 |
| Yi | SQ4 / SQ8 | 68.65 → 70.03 | +1.377 | 310 → 295 | −4.7% | −23.1% | −26.4% | −4.219 |
| Yi | SQ8 / SQ4 | 64.68 → 65.47 | +0.794 | 257 → 288 | +12.0% | −5.3% | −12.8% | −3.481 |
| Yi | SQ8 / SQ8 | 69.58 → 70.79 | +1.208 | 290 → 284 | −1.9% | −23.2% | −25.0% | −4.756 |
| Llama | SQ4 / SQ4 | 84.59 → 85.02 | +0.436 | 616 → 715 | +16.2% | +3.3% | +2.9% | −7.050 |
| Llama | SQ4 / SQ8 | 94.87 → 94.76 | −0.110 | 706 → 770 | +9.1% | −9.1% | −6.6% | −12.050 |
| Llama | SQ8 / SQ4 | 84.52 → 85.03 | +0.506 | 644 → 744 | +15.5% | −1.7% | −7.8% | −6.419 |
| Llama | SQ8 / SQ8 | 95.00 → 94.79 | −0.203 | 697 → 788 | +13.0% | −4.1% | −6.4% | −12.550 |

Yi's improvement is mainly in the tail with SQ8 traversal. On the SQ8
build, simply raising the stock ε to 0.0105 gives +1.38 pp, but costs
3.6% more mean time and 7.5% more p99 time. Spread instead gives +1.21 pp
with a 25% p99 reduction. Llama fails to transfer that result, as does
k = 10. At k = 100 the norm anchor with ε = 0.01125 gives +0.10 pp
on Llama SQ8 build and traversal, but the Yi coefficient 0.0115 loses
0.16 pp. Adding a 1% progress threshold to the stock 0.01 rule loses
4.27 pp on Llama SQ8 while saving 22% of mean latency.

### Separate check against the Python API default

The default ε = 0.1 is outside the VIBE MIPS grid. These numbers measure
the cost of leaving that keyword at its default for a top-100 call with
widths 200. This was a single 800-query pass on SQ8 build seed 13217
without query adaptation. Mean latency here is in **milliseconds**.

| Data | Traversal | Trial | R@100 (%) | Δ pp | Mean ms | Mean Δ | p99 Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Yi | SQ4 | graph:0.055 | 90.858 → 90.745 | −0.113 | 35.3 → 20.6 | −41.8% | −14.7% |
| Yi | SQ4 | spread:9.5 | 90.858 → 90.707 | −0.150 | 35.3 → 12.9 | −63.4% | −25.3% |
| Yi | SQ8 | graph:0.055 | 100.000 → 99.868 | −0.133 | 36.9 → 18.8 | −49.1% | −24.2% |
| Yi | SQ8 | spread:9.5 | 100.000 → 99.835 | −0.165 | 36.9 → 12.9 | −65.0% | −24.4% |
| Llama | SQ4 | graph:0.02 | 87.627 → 87.595 | −0.033 | 60.8 → 4.0 | −93.5% | −84.8% |
| Llama | SQ4 | spread:7.5 | 87.627 → 87.618 | −0.010 | 60.8 → 4.2 | −93.0% | −85.1% |
| Llama | SQ8 | graph:0.02 | 100.000 → 99.944 | −0.056 | 63.3 → 4.2 | −93.4% | −84.6% |
| Llama | SQ8 | spread:7.5 | 100.000 → 99.951 | −0.049 | 63.3 → 4.1 | −93.5% | −87.8% |

At ε = 0.1, these searches expand about 165,000 of 187,843 vertices
on Yi and 253,000 of 256,921 on Llama. The large apparent gains over
0.1 do not establish gains over configured VIBE searches.

## Reproduction

Use [build_comparison.py](build_comparison.py) with auto, sq4 and sq8 arms
from the same release, passing --check-distances on searchable runs. Run
[progressive_bounds.py](progressive_bounds.py) on the JSONL with and
without --aggregate. [euclidean_workloads.py](euclidean_workloads.py)
generates the derived L2 references. The centered builder uses
[join_stages.py](join_stages.py) with stock and CENTER_SQ8=1 arms and
--allow-changes.

With the bench-internals extension on PYTHONPATH, run the following
commands from the repository root. The grid driver accepts --build sq8
and --compact for the paired build check. Set RINND_CENTER_SQ8=1 only
on the corresponding experimental command.

~~~sh
python benchmarks/vibe_mips_grid.py .data/vibe/{yi,llama}-128-ip.hdf5 \
    --truth-cache target/precision-policy/truth > grid.jsonl
python benchmarks/vibe_mips_grid.py --summary grid.jsonl > grid.csv
python benchmarks/mips_bounds.py .data/vibe/yi-128-ip.hdf5 \
    --truth-cache target/precision-policy/truth --seed 13217 --build sq8 \
    --k 100 10 --split confirmation --runs 2 \
    --rules graph:0.01 graph:0.0105 norm:0.0115 spread:2.1 graph:0.01:0.01 > yi.jsonl
python benchmarks/summarize_mips_bounds.py yi.jsonl > yi.csv
~~~
