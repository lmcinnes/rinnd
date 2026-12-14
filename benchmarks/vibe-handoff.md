# Precision handoff on short VIBE vectors

**Keep the current defaults.** The graph gain from the earlier 60,000-row
Yi experiment reproduced on full Yi and Llama with SQ8. Each gained
about four percentage points of graph recall. The same schedule lost
graph recall on all three cosine datasets with SQ8 and all five
datasets with SQ4. GloVe lost 17.63 to 19.55 points. On Yahoo SQ8
even the time advantage reversed. The two positive cases share a
dimension, a metric and a data source type, so these runs cannot
attribute the difference to dimension or metric alone.

## What changed at the switch

The [Yi pilot](sq4-joins.md#limiting-exact-refinement) used 60,000
training rows with a prefix-specific maximum norm. The best SQ8
time/recall tradeoff came from two code rounds, exact rescoring and
one full-width float round. The pilot also sampled each new edge
once in the first two rounds, with complementary forward and reverse
priorities. It left the flags on surviving edges unchanged at rescore.
This last detail matters for reproducing the pilot on SQ4.

In both arms the forest uses the build codes. The leaf join seeds
a heap of 40 neighbors for SQ4 or 38 for SQ8. Rescoring evaluates all
survivors with the original float32 rows and keeps 30. An **exact round**
joins new and old candidates again with FP32 distances, so it can
discover neighbors missing from the retained heap. A rescore alone
cannot do this. Candidate lists are capped at 30 throughout.

| Policy | Early sampling | Code rounds | Extra edges marked new at rescore | Exact rounds |
| --- | --- | ---: | ---: | ---: |
| Current SQ4 | Retry | Up to 2 | 0 | Until convergence |
| Current SQ8 | Retry | Until convergence | 0 | Until convergence |
| Pilot, either precision | Single pass for rounds 1 and 2 | 2 | 0 | 1 |

All iteration counts are subject to the total budget. For short SQ4
the pilot changes sampling and the exact stopping point, while the
handoff already happens at round two. For SQ8 it also moves the
handoff earlier. Setting only `n_iters=3` on SQ8 could spend the
entire budget on codes. The benchmark explicitly caps code rounds
and checks the actual schedule. The public `single_pass_candidates`
option uses half-width float joins for short SQ8, so it would test
a different policy.

## Full-index comparisons

We ran the dense float datasets below 512 dimensions in the local
[VIBE catalog](https://huggingface.co/datasets/vector-index-bench/vibe).
All inputs use the complete training set. The ColBERT Chamfer task uses
multiple vectors per item and a different metric, outside this builder.

- Release Python extension with `bench-internals`, Apple M2 Max, eight
  build threads. Each measurement constructs a fresh searchable index.
  Wall time includes input handling, search preparation and encoding.
  Graph time sums the instrumented construction stages, including
  sorting and distance correction. Ground truth, export and evaluation
  are outside both timers.
- Graph recall@30 compares 2,048 fixed training vertices sampled
  without replacement (seed 37139) against all training rows in float64,
  excluding self. Each exact neighbor counts at most once. Normalized
  and cosine data use cosine truth. Yi and Llama use the actual stored
  graph in 129-dimensional augmented Euclidean space with the maximum
  taken over all training rows. A benchmark-only getter exposes that
  graph from the same index used for queries.
- Query recall@100 uses all 1,000 test vectors and the supplied
  100th distance plus 0.001. For Yi and Llama we score negative inner
  product on the original 128-dimensional rows. Other datasets use
  cosine. Search always uses SQ4 traversal, epsilon 0.01 and FP32
  reranking. The main comparison uses widths 200/200 without adaptation.
- We reversed policy order across datasets and rotated it across
  seeds. Yi and Llama use seeds 42, 43 and 44, with median time and
  mean recall. The larger cosine runs use seed 42 only. Percentage
  time saved is relative to the control for the same dataset and
  build precision. Small timing differences need further replication.

Each arrow runs from the current build in the given precision to the
pilot. The graph and test hits for the control on Yahoo and GloVe
matched the [earlier study](sq4-joins.md) on every sampled training
row and every query ID. The join and update counts also matched.

| Build | Index wall (s) | Time saved | Graph phases (s) | Graph R@30 | Query R@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GloVe SQ4 | 40.89 → 22.09 | +46.0% | 36.56 → 17.93 | 0.70483 → 0.52858 | 0.73492 → 0.71775 |
| GloVe SQ8 | 29.50 → 22.52 | +23.6% | 25.09 → 18.26 | 0.73265 → 0.53716 | 0.73943 → 0.71955 |
| Llama SQ4 | 4.72 → 3.68 | +22.2% | 4.02 → 2.99 | 0.97643 → 0.96261 | 0.84401 → 0.84376 |
| Llama SQ8 | 3.83 → 3.74 | +2.4% | 3.15 → 3.06 | 0.90368 → 0.94690 | 0.84218 → 0.84463 |
| Yahoo SQ4 | 22.91 → 17.49 | +23.7% | 19.49 → 14.11 | 0.97204 → 0.96182 | 0.96766 → 0.96915 |
| Yahoo SQ8 | 15.40 → 17.64 | -14.5% | 12.02 → 14.19 | 0.97721 → 0.96021 | 0.97055 → 0.97001 |
| Yandex SQ4 | 20.44 → 16.91 | +17.3% | 17.10 → 13.59 | 0.98823 → 0.98537 | 0.88669 → 0.88402 |
| Yandex SQ8 | 18.16 → 16.83 | +7.3% | 14.50 → 13.43 | 0.99209 → 0.98662 | 0.88834 → 0.88559 |
| Yi SQ4 | 3.04 → 2.25 | +26.1% | 2.65 → 1.86 | 0.99059 → 0.98011 | 0.64951 → 0.64915 |
| Yi SQ8 | 2.55 → 2.36 | +7.8% | 2.15 → 1.95 | 0.92433 → 0.96434 | 0.64934 → 0.64560 |

The training sizes are 187,843 for Yi, 256,921 for Llama, 677,305
for Yahoo, 1,000,000 for Yandex and 1,192,514 for GloVe. Yi and
Llama have 128 original features, Yandex and GloVe 200 and Yahoo 384.

### Interpreting recall changes

We paired hits on the same vertices and queries between policies,
averaged each row's difference across seeds, then computed a normal
95% interval using the standard error across rows. The graph interval
includes a finite-population correction. The query interval describes
variation across queries if the test set is treated as a sample. Both
are conditional on the builds. Repeated tests of a vertex or query
across seeds do not create additional independent observations.

Changes are in percentage points, with the paired interval in brackets.

| Build | Δ graph R@30 | Δ query R@100 |
| --- | ---: | ---: |
| GloVe SQ4 | -17.625 [-18.303, -16.948] | -1.717 [-2.181, -1.253] |
| GloVe SQ8 | -19.549 [-20.260, -18.838] | -1.988 [-2.410, -1.566] |
| Llama SQ4 | -1.382 [-1.513, -1.250] | -0.025 [-0.120, +0.071] |
| Llama SQ8 | +4.322 [+4.106, +4.538] | +0.245 [+0.123, +0.367] |
| Yahoo SQ4 | -1.022 [-1.203, -0.841] | +0.149 [-0.051, +0.349] |
| Yahoo SQ8 | -1.701 [-1.933, -1.469] | -0.054 [-0.260, +0.152] |
| Yandex SQ4 | -0.286 [-0.388, -0.185] | -0.267 [-1.171, +0.637] |
| Yandex SQ8 | -0.547 [-0.661, -0.433] | -0.275 [-0.898, +0.348] |
| Yi SQ4 | -1.049 [-1.148, -0.950] | -0.036 [-0.630, +0.558] |
| Yi SQ8 | +4.001 [+3.765, +4.237] | -0.375 [-1.365, +0.616] |

On Yi SQ8 the individual build seeds gained 3.99 to 4.03 graph
points. Llama SQ8 gained 4.28 to 4.39 points. The sign of the Yi
query change varied across seeds. A better training graph in the
augmented space does not guarantee better inner-product search.

### Where the time goes

Rounds list code and FP32 joins in the control. Each pilot ran
two code rounds and one FP32 round. Pairs count proposed joins
before skipping self comparisons. Generation measures scoring and
update generation. Last updates per point counts successful heap
insertions in the pilot's FP32 round, including later evictions.

| Build | Control rounds | Pairs (M) | Pairs saved | Generation (s) | Pilot FP32 generation (s) | Last updates/point |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe SQ4 | 2 + 11 | 4066 → 2451 | +39.7% | 23.73 → 8.98 | 6.03 | 16.38 |
| GloVe SQ8 | 13 + 1 | 5014 → 2399 | +52.2% | 10.85 → 9.16 | 6.01 | 15.90 |
| Llama SQ4 | 2 + 4 | 553 → 449 | +18.9% | 2.24 → 1.42 | 0.79 | 1.87 |
| Llama SQ8 | 6 + 1 | 663 → 452 | +31.9% | 1.22 → 1.47 | 0.88 | 3.78 |
| Yahoo SQ4 | 2 + 4 | 1526 → 1342 | +12.1% | 12.97 → 8.35 | 6.22 | 2.31 |
| Yahoo SQ8 | 7 + 1 | 1772 → 1300 | +26.6% | 4.81 → 8.40 | 6.08 | 2.17 |
| Yandex SQ4 | 2 + 3 | 2112 → 1812 | +14.2% | 9.05 → 6.16 | 3.17 | 0.91 |
| Yandex SQ8 | 6 + 1 | 2360 → 1724 | +27.0% | 5.48 → 5.98 | 3.11 | 0.74 |
| Yi SQ4 | 2 + 3 | 361 → 259 | +28.2% | 1.33 → 0.75 | 0.31 | 0.77 |
| Yi SQ8 | 5 + 1 | 400 → 266 | +33.5% | 0.78 → 0.81 | 0.36 | 2.38 |

The Yahoo SQ8 FP32 round alone spent 6.08 seconds generating updates
over 379 million proposed pairs. That exceeds 4.81 seconds across
the entire control. Waiting for the SQ8 graph to settle leaves a
much smaller float pass. In contrast, the control on Yi SQ8 left
little scope to correct the ranking when it switched to float.

GloVe was still making about 16 insertions per vertex when the pilot
stopped. The default convergence threshold at k = 30 is 0.03 updates
per vertex. That is a clear reason to keep refining on GloVe.
Insertion rate by itself does not predict the gain relative to the
current algorithm. Llama SQ8 was still making 3.78 updates per point
and already beat the control, whereas Yandex SQ8 made 0.74 and trailed
it.

## Query adaptation

For every dataset with a learn split we repeated the comparison
with the supplied learn vectors and learn-neighbor IDs. These were
186,843 vectors on Yi, 255,921 on Llama and 1,000,000 on Yandex.
The 1,000 held-out test queries were used only for evaluation. Search
widths were 400/400 on Yi and Llama, matching the previous adapted
Yi workload, and 200/200 on Yandex. Since widths also changed on the
two inner-product datasets, use comparisons **within** each row to
evaluate the handoff. The jump in recall between the two tables
cannot be attributed to adaptation alone.

| Build | Index wall (s) | Time saved | Graph phases (s) | Graph R@30 | Query R@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama SQ4 | 5.63 → 4.62 | +17.8% | 3.89 → 2.85 | 0.97643 → 0.96261 | 0.97204 → 0.97253 |
| Llama SQ8 | 4.92 → 4.71 | +4.2% | 3.20 → 2.99 | 0.90368 → 0.94690 | 0.97175 → 0.97283 |
| Yandex SQ4 | 32.63 → 28.55 | +12.5% | 17.20 → 13.18 | 0.98823 → 0.98537 | 0.97373 → 0.97362 |
| Yandex SQ8 | 29.63 → 28.08 | +5.2% | 14.29 → 12.86 | 0.99209 → 0.98662 | 0.97483 → 0.97369 |
| Yi SQ4 | 3.93 → 3.06 | +22.2% | 2.68 → 1.78 | 0.99059 → 0.98011 | 0.97140 → 0.97073 |
| Yi SQ8 | 3.58 → 3.24 | +9.5% | 2.32 → 1.96 | 0.92433 → 0.96434 | 0.97100 → 0.97082 |

The full per-round pair and update counts and all sampled graph hits
matched the unadapted builds for each seed, policy and precision.
Adaptation changes the downstream search graph and tree. Yi SQ8 query
recall changed by −0.018 points [−0.054, +0.018] and Llama SQ8 by
+0.108 [+0.055, +0.161]. Yandex SQ8 lost 0.114 points [−0.218, −0.010].
The intervals use the same paired query calculation as above.

## Separating sampling, refinement and edge refresh

The following one-seed checks use the adapted indexes, seed 42 and
widths 400/400. All experiments except the control cap the code phase
at two rounds and exactly rescore all retained neighbors. `codes` stops
there. `retry` keeps the regular retry sampler and runs one full-width
FP32 round. The other experiments sample once on the first two rounds.
`two-float` adds a second FP32 round to the pilot. `refresh` and
`refresh-two` mark up to the three nearest rescored edges new and run
one and two FP32 rounds respectively. Each cell gives **index seconds /
graph R@30 / query R@100**.

| Schedule | Yi SQ8 | Yi SQ4 | Llama SQ8 | Llama SQ4 |
| --- | ---: | ---: | ---: | ---: |
| default | 3.31 / 0.92433 / 0.97100 | 3.93 / 0.99022 / 0.97181 | 4.81 / 0.90418 / 0.97187 | 5.63 / 0.97666 / 0.97232 |
| codes | 2.68 / 0.91235 / 0.97111 | 2.74 / 0.96053 / 0.97055 | 3.62 / 0.86489 / 0.97204 | 3.68 / 0.91424 / 0.97106 |
| pilot | 3.24 / 0.96460 / 0.97081 | 3.11 / 0.98029 / 0.97070 | 4.73 / 0.94697 / 0.97200 | 4.74 / 0.96283 / 0.97120 |
| retry | 3.71 / 0.97923 / 0.97143 | 3.57 / 0.98706 / 0.97122 | 4.96 / 0.95345 / 0.97371 | 4.98 / 0.96665 / 0.97199 |
| two-float | 3.49 / 0.98066 / 0.97123 | 3.22 / 0.98477 / 0.97165 | 5.57 / 0.96245 / 0.97220 | 4.97 / 0.97111 / 0.97084 |
| refresh | 3.43 / 0.98320 / 0.97117 | 3.28 / 0.98883 / 0.97103 | 4.89 / 0.95666 / 0.97260 | 4.83 / 0.96816 / 0.97095 |
| refresh-two | 3.97 / 0.98923 / 0.97090 | 3.50 / 0.99080 / 0.97170 | 5.59 / 0.96899 / 0.97352 | 5.27 / 0.97529 / 0.97161 |

- On Yi SQ8 the first FP32 join gained 5.22 graph points over rescoring
  alone. On Llama SQ8 the corresponding gain was 8.21 points. Rescoring
  improved the ordering of the retained heap but could not fill in the
  missing neighbors.
- With ordinary retries and the same early switch, Yi SQ8 reached
  0.97923, higher than 0.96460 with the pilot sampler. On Llama it
  reached 0.95345 versus 0.94697. Both retry builds took longer. The
  early float work explains the graph benefit, while sampling once
  helps pay for it.
- At a fixed one-round FP32 budget, refreshing three edges gained
  1.86 points over the pilot on Yi SQ8 and 0.97 on Llama SQ8. On Yi
  that gave higher recall in less time than a second unrefreshed
  round. On Llama a second round recovered more neighbors.
- Llama SQ8 with no FP32 join gave only 0.86489 training recall, yet
  its adapted query recall reached 0.97204. This is an especially
  clear example of the two measures diverging.

### A bounded SQ4 alternative

For short SQ4, `refresh-two` can be tested through existing public
options. For example, for a Euclidean build use the following and
supply the appropriate metric and query adaptation options for other
workloads.

```python
index = rinnd.RINND(
    data, n_neighbors=30, n_jobs=8, random_state=42,
    progressive_build="sq4", initial_single_pass_rounds=2, n_iters=4,
    quantization="sq4",
)
```

We followed up the seed-42 screen on Yi and Llama with seeds 43 and
44, and ran it on each full cosine dataset with seed 42. Times below
compare separate runs with the matching controls, so interpret them
as exploratory. Yi and Llama use the adapted setup. The cosine cases
use unadapted search. Changes and paired intervals are in percentage
points.

| Dataset | Index wall (s) | Time saved | Graph R@30 | Δ graph [95%] | Query R@100 | Δ query [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe | 40.89 → 28.05 | +31.4% | 0.70483 → 0.62383 | -8.101 [-8.594, -7.608] | 0.73492 → 0.72629 | -0.863 [-1.305, -0.421] |
| Llama adapted | 5.63 → 5.27 | +6.4% | 0.97643 → 0.97534 | -0.109 [-0.185, -0.032] | 0.97204 → 0.97166 | -0.038 [-0.082, +0.006] |
| Yahoo | 22.91 → 20.39 | +11.0% | 0.97204 → 0.97153 | -0.050 [-0.182, +0.082] | 0.96766 → 0.96927 | +0.161 [-0.035, +0.357] |
| Yandex | 20.44 → 19.12 | +6.5% | 0.98823 → 0.98896 | +0.073 [-0.018, +0.165] | 0.88669 → 0.88583 | -0.086 [-0.798, +0.626] |
| Yi adapted | 3.93 → 3.50 | +11.0% | 0.99059 → 0.99076 | +0.016 [-0.031, +0.063] | 0.97140 → 0.97109 | -0.031 [-0.062, −0.00002] |

This is a better starting point for short SQ4 than the one-round
pilot. On Yi it kept graph recall within 0.02 points and lost 0.031
query points. Llama retained a small graph deficit. Yahoo and Yandex
were close to the controls, although the query interval on Yandex is
wide. GloVe still lost 8.10 graph points and 0.86 query points. Keep
the normal convergence check for workloads like GloVe.

For SQ8, use the benchmark driver to test the pilot. The public SQ4
example above does not force the same precision schedule on SQ8.
A useful next experiment is to compare one more round on codes
against switching to float at the same total budget, measuring the
cost of the pending float pairs and recall after each round. The
current data rule out a universal three-iteration budget.

## Reproducing the study

Use the current release extension with the Python crate's
`bench-internals` feature enabled. The feature forwards the core
experiment controls and provides `_construction_graph`. Normal
builds keep the existing MIPS `neighbor_graph` restriction. Unset
`RINND_` experiment overrides before running this driver. Set
`VIBE` to the directory containing the original HDF5 files.

On macOS, for example, build against the interpreter used for the
benchmark and make the compiled extension importable.

```sh
mkdir -p target/handoff
PYO3_PYTHON="$(command -v python)" cargo rustc --locked --release -p rinnd \
    --features bench-internals -- -C link-arg=-undefined -C link-arg=dynamic_lookup
cp target/release/librinnd.dylib target/handoff/rinnd.so
export PYTHONPATH="$PWD/target/handoff"
export VECLIB_MAXIMUM_THREADS=8 OPENBLAS_NUM_THREADS=8
```

Run the following examples from the repository root. The benchmark
writes one JSON row per index and epsilon to stdout and paired graph
intervals to stderr. The optional cache key includes the training
bytes, shape, metric, k, sample count and sample seed.

```sh
run_handoff() {
    python benchmarks/progressive_vibe.py "$@" --jobs 8 --runs 1 \
        --sample 2048 --sample-seed 37139 --graph-hits --truth-cache target/handoff/truth
}

run_handoff "$VIBE/yi-128-ip.hdf5" --seeds 42 43 44 \
    --modes sq8 sq4 --handoff default pilot
run_handoff "$VIBE/llama-128-ip.hdf5" --seeds 42 43 44 \
    --modes sq4 sq8 --handoff pilot default
run_handoff "$VIBE/glove-200-cosine.hdf5" --seeds 42 \
    --modes sq4 sq8 --handoff default pilot
for dataset in yahoo-minilm-384-normalized yandex-200-cosine
do
    run_handoff "$VIBE/$dataset.hdf5" --seeds 42 --modes sq8 sq4 --handoff pilot default
done

run_handoff "$VIBE/yi-128-ip.hdf5" --learn --cw 400 --rw 400 \
    --seeds 42 43 44 --modes sq4 sq8 --handoff pilot default
run_handoff "$VIBE/llama-128-ip.hdf5" --learn --cw 400 --rw 400 \
    --seeds 42 43 44 --modes sq8 sq4 --handoff default pilot
run_handoff "$VIBE/yandex-200-cosine.hdf5" --learn --seeds 42 \
    --modes sq4 sq8 --handoff default pilot

run_handoff "$VIBE/yi-128-ip.hdf5" --learn --cw 400 --rw 400 --seeds 42 \
    --modes sq8 sq4 --handoff codes retry two-float refresh refresh-two
run_handoff "$VIBE/llama-128-ip.hdf5" --learn --cw 400 --rw 400 --seeds 42 \
    --modes sq4 sq8 --handoff refresh-two refresh two-float retry codes
for dataset in yi-128-ip llama-128-ip
do
    run_handoff "$VIBE/$dataset.hdf5" --learn --cw 400 --rw 400 \
        --seeds 43 44 --modes sq4 --handoff refresh-two
done
for dataset in yahoo-minilm-384-normalized yandex-200-cosine glove-200-cosine
do
    run_handoff "$VIBE/$dataset.hdf5" --seeds 42 --modes sq4 --handoff refresh-two
done
```
