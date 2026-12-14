# Adaptive precision handoff on short VIBE vectors

**Keep the policy opt-in.** On SQ8 it recovered the earlier training
graph gains on Yi (+4.41 points) and Llama (+4.53) while preserving
GloVe's average recall in both precisions. In the main comparison
each of the ten dataset and precision combinations had a shorter
median build and higher mean graph recall. Some differences were
small. The faster graph did not consistently improve query recall.

## Full-index results

Arrows go from the existing progressive build to the same precision
with `adaptive_handoff=True`. Both arms used the same binary. Recall
columns are fractions. Each graph was scored on the same index used
for the queries.

| Build | Index wall (s) | Time saved | Graph phases (s) | Graph R@30 | Query R@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GloVe SQ4 | 40.58 → 39.67 | +2.2% | 36.28 → 35.37 | 0.71621 → 0.71912 | 0.73713 → 0.73794 |
| GloVe SQ8 | 28.91 → 28.65 | +0.9% | 24.55 → 24.31 | 0.74246 → 0.74332 | 0.74019 → 0.74029 |
| Llama SQ4 | 4.56 → 4.29 | +5.9% | 3.90 → 3.62 | 0.97602 → 0.97667 | 0.84415 → 0.84292 |
| Llama SQ8 | 3.72 → 3.58 | +3.7% | 3.06 → 2.91 | 0.90337 → 0.94866 | 0.84476 → 0.84388 |
| Yahoo SQ4 | 22.45 → 21.21 | +5.5% | 19.19 → 17.96 | 0.97394 → 0.97620 | 0.96883 → 0.96920 |
| Yahoo SQ8 | 14.57 → 14.00 | +3.9% | 11.26 → 10.70 | 0.97905 → 0.98102 | 0.97001 → 0.97010 |
| Yandex SQ4 | 20.03 → 18.78 | +6.2% | 16.74 → 15.47 | 0.98944 → 0.99066 | 0.88621 → 0.88684 |
| Yandex SQ8 | 16.84 → 16.06 | +4.6% | 13.47 → 12.73 | 0.99128 → 0.99240 | 0.88574 → 0.88798 |
| Yi SQ4 | 3.01 → 2.67 | +11.4% | 2.61 → 2.26 | 0.99068 → 0.99083 | 0.64302 → 0.64584 |
| Yi SQ8 | 2.62 → 2.32 | +11.4% | 2.18 → 1.93 | 0.92020 → 0.96431 | 0.65215 → 0.64676 |

The changes below are in percentage points with paired 95% intervals
across sampled vertices or test queries. See [measurement](#measurement)
for the scope of these intervals.

| Build | Δ graph R@30 (pp) | Δ query R@100 (pp) |
| --- | ---: | ---: |
| GloVe SQ4 | +0.291 [+0.129, +0.453] | +0.082 [-0.192, +0.355] |
| GloVe SQ8 | +0.086 [-0.067, +0.239] | +0.010 [-0.299, +0.319] |
| Llama SQ4 | +0.065 [-0.010, +0.139] | -0.123 [-0.242, -0.004] |
| Llama SQ8 | +4.529 [+4.312, +4.745] | -0.088 [-0.200, +0.024] |
| Yahoo SQ4 | +0.226 [+0.098, +0.354] | +0.037 [-0.176, +0.250] |
| Yahoo SQ8 | +0.197 [+0.069, +0.325] | +0.009 [-0.072, +0.090] |
| Yandex SQ4 | +0.122 [+0.039, +0.205] | +0.063 [-0.644, +0.770] |
| Yandex SQ8 | +0.112 [+0.029, +0.195] | +0.224 [-0.455, +0.903] |
| Yi SQ4 | +0.015 [-0.036, +0.067] | +0.283 [-0.165, +0.730] |
| Yi SQ8 | +4.410 [+4.164, +4.656] | -0.540 [-1.389, +0.310] |

The SQ8 graph gain held across all three seeds for each IP dataset.
Yi query recall fell by 1.393 points on seed 137 and by 0.033 and
0.193 on the other seeds. On Llama, the small SQ4 query loss was
consistent across these seeds and its conditional interval just
excludes zero. A better graph in augmented Euclidean space can still
give worse inner-product search after pruning and traversal.

## Which builds switched

Rounds are quantized + exact joins. Promotions are the mean share
of spare SQ8 slots entering the exact top 30 in the probe. Probe time
is the median. Pairs are potential joins, including skipped self pairs.
Generation includes scoring and emitting updates.

| Build | Default rounds | Adaptive rounds | Promotions | Probe (ms) | Pairs saved | Generation (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe SQ4 | 2 + 11 | 2 + 10 | — | — | +0.7% | 23.52 → 22.89 |
| GloVe SQ8 | 13 + 1 | 13 + 1 | 6.8% | 3.27 | +2.1% | 10.62 → 10.41 |
| Llama SQ4 | 2 + 4 | 2 + 3 | — | — | +6.9% | 2.19 → 1.96 |
| Llama SQ8 | 6 + 1 | 2 + 1 | 48.9% | 2.06 | +31.9% | 1.18 → 1.42 |
| Yahoo SQ4 | 2 + 4 | 2 + 3 | — | — | +1.4% | 12.75 → 11.64 |
| Yahoo SQ8 | 7 + 1 | 6 + 1 | 2.6% | 5.87 | +8.9% | 4.49 → 4.23 |
| Yandex SQ4 | 2 + 3 | 2 + 2 | — | — | +4.8% | 8.75 → 7.71 |
| Yandex SQ8 | 6 + 1 | 5 + 1 | 4.8% | 2.43 | +15.6% | 4.97 → 4.65 |
| Yi SQ4 | 2 + 3 | 2 + 2 | — | — | +17.3% | 1.35 → 1.09 |
| Yi SQ8 | 5 + 1 | 2 + 1 | 47.9% | 2.22 | +33.5% | 0.81 → 0.79 |

- On Yi and Llama, high disagreement triggered the early SQ8 switch
  on every seed. FP32 joins then ran while many edges were still new.
  In two separate seed-42 checks on the previous vertex sample,
  adaptive SQ8 reproduced the [fixed pilot](vibe-handoff.md) exactly
  on per-row hits, returned query IDs, join counts and update counts.
  These checks are excluded from the tables.
- Llama SQ8 scored fewer pairs but spent longer generating updates.
  FP32 work is expensive. Less sampling and application work kept
  the end-to-end median slightly lower. Seed 137 took 3.77 seconds
  instead of 3.67, so the timing gain did not hold on every build.
- Yahoo and Yandex stayed on SQ8 to normal convergence. Two rounds
  of single-pass sampling let them converge one iteration sooner.
  The rule saved one FP32 round on all four non-GloVe SQ4 datasets.
- For GloVe the second round grew to over 41 successful insertions per
  point in both modes, vetoing both shortcuts. Only 6.8% of SQ8 reserve
  slots were promoted. SQ4 still ran ten FP32 rounds. The only policy
  change on GloVe was how the first two rounds sampled candidates,
  including the three-edge refresh at the SQ4 switch.

### Where GloVe changed

We sorted the same 4,096 sampled rows by cosine distance to their exact
30th neighbor and split them into ten equal-sized groups (409 or 410 rows).
This is an exploratory slice. It checks whether an average gain concealed
a loss on the sparse rows that were already hard to connect.

| Group | SQ4 graph R@30 | Δ (pp) | SQ8 graph R@30 | Δ (pp) |
| --- | ---: | ---: | ---: | ---: |
| Closest 10% | 0.97996 → 0.97825 | −0.171 | 0.98687 → 0.98346 | −0.341 |
| Farthest 10% | 0.31728 → 0.32551 | +0.823 | 0.35318 → 0.35456 | +0.139 |

Both aggregate graph estimates rose on both seeds, but the gains were
uneven. The small loss in dense neighborhoods warrants keeping a
separate check for those rows. The test query differences on GloVe
were close to zero, with intervals allowing changes of about 0.3 points
in either direction.

## With query adaptation

The three datasets with a learn split also ran with the provided
learn vectors and their neighbor IDs. This is a separate paired
workload. We used widths 400/400 for Yi and Llama, as in the earlier
study, and 200/200 for Yandex. Both arms used the same settings within
each comparison. The IP results across workloads combine the effects
of changing search widths and using learn data.

| Build | Index wall (s) | Time saved | Graph phases (s) | Graph R@30 | Query R@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama SQ4 | 5.68 → 5.44 | +4.2% | 3.96 → 3.72 | 0.97602 → 0.97667 | 0.97159 → 0.97064 |
| Llama SQ8 | 4.72 → 4.71 | +0.1% | 3.00 → 2.99 | 0.90337 → 0.94866 | 0.97203 → 0.97212 |
| Yandex SQ4 | 32.12 → 30.60 | +4.7% | 16.82 → 15.25 | 0.98944 → 0.99066 | 0.97355 → 0.97280 |
| Yandex SQ8 | 29.44 → 28.45 | +3.4% | 13.96 → 12.94 | 0.99128 → 0.99240 | 0.97375 → 0.97368 |
| Yi SQ4 | 3.81 → 3.51 | +7.8% | 2.51 → 2.23 | 0.99068 → 0.99083 | 0.97115 → 0.97094 |
| Yi SQ8 | 3.35 → 3.27 | +2.4% | 2.07 → 1.97 | 0.92020 → 0.96431 | 0.97111 → 0.97096 |

| Build | Δ graph R@30 (pp) | Δ query R@100 (pp) |
| --- | ---: | ---: |
| Llama SQ4 | +0.065 [-0.010, +0.139] | -0.096 [-0.151, -0.040] |
| Llama SQ8 | +4.529 [+4.312, +4.745] | +0.009 [-0.039, +0.057] |
| Yandex SQ4 | +0.122 [+0.039, +0.205] | -0.075 [-0.174, +0.024] |
| Yandex SQ8 | +0.112 [+0.029, +0.195] | -0.007 [-0.087, +0.073] |
| Yi SQ4 | +0.015 [-0.036, +0.067] | -0.021 [-0.054, +0.012] |
| Yi SQ8 | +4.410 [+4.164, +4.656] | -0.015 [-0.049, +0.019] |

The augmented graph gains persisted. For the two IP datasets with SQ8,
the query differences were within 0.02 points, while the timing advantage
fell to 2.4% on Yi and 0.1% on Llama. SQ4's Llama query shortfall
persisted with learn data.

## Holding early sampling fixed

To separate two changes in the main comparison we ran 24 more builds
on Yi and Llama. Both arms used single-pass sampling for the first two
rounds, then normal retries. The control used
`initial_single_pass_rounds=2` with the standard precision schedule.
Search settings match the main workload. In these tables the arrow
starts at **early sampling alone**. All twelve adaptive replays matched
the corresponding main builds on sampled graph hits, query IDs, join
counts, emitted records and successful insertions.

| Build | Index wall (s) | Time saved | Graph phases (s) | Graph R@30 | Query R@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama SQ4 | 4.37 → 4.32 | +1.1% | 3.68 → 3.67 | 0.97688 → 0.97667 | 0.84328 → 0.84292 |
| Llama SQ8 | 3.56 → 3.66 | -2.9% | 2.88 → 2.99 | 0.90155 → 0.94866 | 0.84359 → 0.84388 |
| Yi SQ4 | 2.76 → 2.69 | +2.7% | 2.36 → 2.30 | 0.99099 → 0.99083 | 0.64515 → 0.64584 |
| Yi SQ8 | 2.22 → 2.36 | -6.1% | 1.84 → 1.98 | 0.91875 → 0.96431 | 0.65291 → 0.64676 |

| Build | Δ graph R@30 (pp) | Δ query R@100 (pp) |
| --- | ---: | ---: |
| Llama SQ4 | -0.022 [-0.029, -0.014] | -0.036 [-0.112, +0.039] |
| Llama SQ8 | +4.711 [+4.497, +4.926] | +0.029 [-0.073, +0.131] |
| Yi SQ4 | -0.016 [-0.022, -0.010] | +0.070 [-0.204, +0.343] |
| Yi SQ8 | +4.556 [+4.310, +4.801] | -0.616 [-1.554, +0.323] |

On SQ8, switching early accounted for the large graph gains, but it
**cost time** against this faster control. On Yi it added 0.14 seconds
and on Llama 0.10 seconds. The combined policy beat the original
default because early sampling cut enough work elsewhere. If graph
quality is the priority, SQ8 with adaptive handoff is worth testing.
For build speed alone, early sampling with regular precision switching
won this comparison.

On SQ4, the two arms had identical join and update counts through
the adaptive stopping point. Omitting the last FP32 round saved only
0.2% of proposed pairs on Yi and 0.1% on Llama. It gave up 0.016 and
0.022 graph points, respectively. On Llama the isolated query change
was −0.036 points with an interval spanning zero. Early stopping alone
does not explain the full −0.123 point change against the default.
For SQ4, two rounds of single-pass sampling with regular convergence
are a useful alternative when the last fraction of graph recall matters.

## How the policy works

The [fixed pilot](vibe-handoff.md) used two rounds of comparisons on
quantized codes, rescored the retained neighbors and ran one full
FP32 join. It gave SQ8 a better graph on Yi and Llama, but lost
17.63 and 19.55 percentage points of GloVe graph recall with SQ4 and
SQ8 respectively. Two signals let the builder treat these cases
differently. Rescoring a sample estimates how much the quantizer is
changing neighbor membership. Successful insertions measure how much
work is still propagating through the graph.

The opt-in [Rust implementation](../crates/rinnd-core/src/nndescent/handoff.rs)
uses no dataset label, reference neighbors, queries or timing. Its rules
were chosen using the earlier study, before the new seed comparisons.
They are heuristics tested here at k = 30.

1. For progressive builds below 512 internal dimensions with at least
   three iterations available, give new edges a single sampling
   opportunity in each of the first two rounds. Resume normal retries
   afterwards. The candidate limit stays at full width in FP32.
2. **SQ8** normally stays on codes until approximate convergence. If
   still active after round two, rescore up to 256 evenly spaced heaps
   in original input order without modifying them or consuming random
   numbers. Skip incomplete rows. Compare the sets of k best IDs before
   and after FP32 scoring, breaking distance ties by ID. Divide the
   number of entrants by the maximum possible across sampled full rows,
   eight per row for a 38-slot heap and k = 30. This estimates disagreement
   among survivors only. It cannot find a neighbor absent from the heap.
   Switch now if this fraction is at least 25%, insertions fell from
   round one to two, and round two had fewer than N × k insertions.
   Without sufficient evidence, keep ordinary convergence.
3. **SQ4** already switches by round two. At rescoring, mark up to three
   of the closest exact neighbors new to seed further joins. Both
   precisions rescore the full retained heaps and keep k entries. These
   scores are exact for the retained edges. Only subsequent joins can
   discover additional neighbors.
4. **Exact refinement** always obeys the iteration budget and ordinary
   convergence criterion. An early SQ8 switch allows stopping after
   any full FP32 round with at most N × k / 6 insertions. SQ4 can stop
   after at least two FP32 rounds when insertions are at most N × k / 200
   and at most a quarter of the preceding round. Neither shortcut applies
   unless the code phase lasted two rounds and the second round improved
   on the first in insertion count. Insertions include entries evicted
   later in the same round.

In Python, use `rinnd.RINND(data, progressive_build="sq8", adaptive_handoff=True)`
or specify `"sq4"`. In Rust, set `.adaptive_handoff(true)` on the
`NNDescentBuilder` with the desired progressive precision. This option
does not turn on progressive construction by itself. In Python it is
mutually exclusive with `single_pass_candidates=True` and positive
`initial_single_pass_rounds`. In the Rust builder the last enabled
setting wins. Both graph-only and searchable builds expose the active
flag, probe duration, promoted fraction, early SQ8 switch and adaptive
stop through build statistics.

## Measurement

All five [VIBE](https://huggingface.co/datasets/vector-index-bench/vibe)
training splits were used in full. The two IP datasets have 128 input
coordinates and 129 internal coordinates after augmentation.

| Dataset | Rows | Input dimensions | Graph vertices sampled | Build seeds |
| --- | ---: | ---: | ---: | --- |
| Yi | 187,843 | 128 | 2,048 | 137, 251, 383 |
| Llama | 256,921 | 128 | 2,048 | 137, 251, 383 |
| GloVe | 1,192,514 | 200 | 4,096 | 137, 251 |
| Yahoo | 677,305 | 384 | 2,048 | 137 |
| Yandex | 1,000,000 | 200 | 2,048 | 137 |

- Apple M2 Max, release extension, eight build threads, k = 30. Each arm
  constructed a new searchable index. We varied which policy ran first
  and reversed the order across successive seeds. **Index wall** measures
  the complete Python constructor. **Graph phases** sums the instrumented
  graph stages including probe, rescoring, sorting and distance correction.
  Both exclude reference calculation, graph export and query evaluation.
- **Graph recall@30** counts distinct correct IDs on the raw construction
  graph, before search pruning. We sampled training rows without
  replacement using seed 80231 and compared them to every training row
  in float64, excluding self. For Yi and Llama the reference uses the
  same full-training-set MIPS augmentation as the index and Euclidean
  distances. GloVe, Yahoo and Yandex use cosine distance.
- **Query recall@100** uses all 1,000 test queries per index, unique IDs,
  and the supplied 100th distance plus 0.001. Query scoring uses original
  inner products for Yi and Llama and cosine elsewhere. Search uses serial
  single-query calls, SQ4 traversal, FP32 reranking and epsilon 0.01.
  The main workload uses widths 200/200 and no query adaptation.
- Time columns are medians over build seeds. Savings use the ratio of
  those medians and recall is the mean across seeds. With only one
  seed for Yahoo and Yandex and two for GloVe, small timing differences
  are indicative. There is no timing significance test.
- For each paired interval, average the difference for a given vertex
  or query across seeds first. Use the standard error across these
  rows times 1.96, with a finite population correction for graph samples.
  Intervals describe row sampling given the built indexes. They exclude
  uncertainty from other build seeds. Query intervals treat the fixed
  test split as a sample. These exploratory comparisons use no adjustment
  for multiple testing.

## Reproduce the experiment

Use a release build with `bench-internals` to expose the actual
augmented MIPS graph. The public adaptive option also works in an
ordinary build. Here is the macOS setup from the repository root with
Python, NumPy and h5py in the active environment. Set `VIBE` to the
directory containing the five HDF5 files.

```sh
mkdir -p target/adaptive
PYO3_PYTHON="$(command -v python)" cargo rustc --locked --release -p rinnd \
    --features bench-internals -- -C link-arg=-undefined -C link-arg=dynamic_lookup
cp target/release/librinnd.dylib target/adaptive/rinnd.so
export PYTHONPATH="$PWD/target/adaptive"
export VECLIB_MAXIMUM_THREADS=8 OPENBLAS_NUM_THREADS=8

run_adaptive_vibe() {
    output="$1"
    shift
    python benchmarks/progressive_vibe.py "$@" --jobs 8 --runs 1 \
        --graph-hits --sample-seed 80231 --truth-cache target/adaptive/truth \
        > "target/adaptive/$output.jsonl"
}

run_adaptive_vibe yi_main "$VIBE/yi-128-ip.hdf5" --sample 2048 \
    --seeds 137 251 383 --modes sq8 sq4 --handoff default adaptive
run_adaptive_vibe glove_main "$VIBE/glove-200-cosine.hdf5" --sample 4096 \
    --seeds 137 251 --modes sq8 sq4 --handoff adaptive default
run_adaptive_vibe llama_main "$VIBE/llama-128-ip.hdf5" --sample 2048 \
    --seeds 137 251 383 --modes sq4 sq8 --handoff adaptive default
run_adaptive_vibe yahoo_main "$VIBE/yahoo-minilm-384-normalized.hdf5" --sample 2048 \
    --seeds 137 --modes sq8 sq4 --handoff default adaptive
run_adaptive_vibe yandex_main "$VIBE/yandex-200-cosine.hdf5" --sample 2048 \
    --seeds 137 --modes sq4 sq8 --handoff adaptive default
run_adaptive_vibe yi_learn "$VIBE/yi-128-ip.hdf5" --sample 2048 \
    --seeds 137 251 383 --learn --cw 400 --rw 400 --modes sq4 sq8 --handoff adaptive default
run_adaptive_vibe llama_learn "$VIBE/llama-128-ip.hdf5" --sample 2048 \
    --seeds 137 251 383 --learn --cw 400 --rw 400 --modes sq8 sq4 --handoff default adaptive
run_adaptive_vibe yandex_learn "$VIBE/yandex-200-cosine.hdf5" --sample 2048 \
    --seeds 137 --learn --modes sq8 sq4 --handoff default adaptive
run_adaptive_vibe yi_isolate "$VIBE/yi-128-ip.hdf5" --sample 2048 \
    --seeds 137 251 383 --modes sq4 sq8 --handoff adaptive early
run_adaptive_vibe llama_isolate "$VIBE/llama-128-ip.hdf5" --sample 2048 \
    --seeds 137 251 383 --modes sq8 sq4 --handoff early adaptive
```

Each record includes per-vertex and per-query hit counts. Within each
precision, pair the same dataset, workload, seed and sample hash.
Keep the `isolate` runs separate because their control already uses
two rounds of single-pass sampling. The fixed pilot remains available
with `--handoff pilot` to reproduce the earlier experiment.
