# SQ8 heap width and early single-pass sampling on VIBE

**Keep the current searchable SQ8 default.** At k = 30, the strongest
speed and graph recall combination was **40 slots and three initial
single-pass rounds**. It cut build time by 5.92%, won 48 of 50 paired
timings and reduced peak RSS by 0.35% across datasets. Sampled graph
recall improved on all 50 pairs. Query recall improved on 32 of 50,
and only Yahoo and CCNews cleared the preselected query recall bound.

**40 slots and two rounds** remains a useful alternative. It reduced
time by 5.11%, improved graph recall on every pair and had higher
**mean** query recall on every dataset. Query recall improved on 35
of 50 pairs. The timing advantage of adding the third round is small
and the Llama mean query change goes from +0.096 to −0.016 point.

The [implementation](sq8_schedule.py) uses a benchmark-only width
override. The public `initial_single_pass_rounds` option by itself
keeps the 38-slot heap. That configuration was fast but reduced graph
recall on both inner-product datasets. No automatic selection, search
parameters or graph-only defaults changed.

## Which settings worked

The baseline is 38 slots with ordinary retries. Each alternative has
ten paired build seeds on each of five datasets. Negative time and
memory changes are improvements. The last two columns count datasets
where both simultaneous lower bounds for recall are at least −0.10
percentage point.

| Slots / rounds | Time Δ | Faster | Peak RSS Δ | Graph tests passed | Query tests passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 40 / 0 | +1.53% | 10/50 | +1.31% | 5/5 | 1/5 |
| 38 / 2 | -6.39% | 49/50 | -1.54% | 3/5 | 0/5 |
| 40 / 2 | -5.11% | 44/50 | -0.13% | 5/5 | 2/5 |
| 42 / 2 | -1.49% | 33/50 | +0.16% | 5/5 | 3/5 |
| 40 / 3 | -5.92% | 48/50 | -0.35% | 5/5 | 2/5 |

### Two versus three rounds at 40 slots

Changes are relative to the baseline. Recall changes and one-sided
lower bounds are in **percentage points**. Speed and memory compare
medians. The time column includes pruning, search preparation and
quantization for search.

| Dataset | Rounds | Time Δ | Faster | MiB Δ | Graph Δ | Graph lower | Query Δ | Query lower |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe | 2 | +0.66% | 4/10 | +103.8 | +0.704 | +0.499 | +0.189 | -0.291 |
| GloVe | 3 | -1.06% | 8/10 | +79.9 | +0.767 | +0.539 | +0.193 | -0.215 |
| Yahoo | 2 | -3.98% | 10/10 | +47.3 | +0.264 | +0.184 | +0.075 | -0.026 |
| Yahoo | 3 | -4.26% | 10/10 | -1.8 | +0.264 | +0.183 | +0.085 | -0.066 |
| Yi | 2 | -11.43% | 10/10 | -34.8 | +0.972 | +0.851 | +0.186 | -1.510 |
| Yi | 3 | -11.46% | 10/10 | -31.4 | +0.966 | +0.840 | +0.240 | -1.700 |
| Llama | 2 | -4.55% | 10/10 | +0.2 | +1.227 | +1.091 | +0.096 | -0.248 |
| Llama | 3 | -5.67% | 10/10 | +1.6 | +1.193 | +1.047 | -0.016 | -0.308 |
| CCNews | 2 | -5.87% | 10/10 | +27.7 | +0.200 | +0.099 | +0.045 | -0.067 |
| CCNews | 3 | -6.82% | 10/10 | +20.4 | +0.201 | +0.105 | +0.026 | -0.092 |

The query result on Yi is especially sensitive to the seed.
With three single-pass rounds the paired changes ranged from
−0.617 to +2.503 points. Seed 7039 improved from 63.509% to 66.012%.
The median change was +0.055 point. Omitting that best seed as a
sensitivity check gives −0.011 point instead of the full +0.240.
All ten seeds are in the comparison. The uncertainty for Yi is
substantial even before accounting for the test-query sample.

GloVe's small time gain is uncertain. The paired geometric mean time
change for three rounds was −1.01% with a pointwise 95% interval from
−2.48% to +0.49%. For Yahoo, Yi, Llama and CCNews the timing intervals
were entirely below zero. Faster construction alone does not establish
a safe default.

## Separating the effects

These contrasts use all 50 matched dataset and seed pairs. Time,
RSS and work columns are geometric means of within-pair ratios.
Graph and query columns are arithmetic mean changes in percentage
points. Interaction measures how much the width effect changes when
sampling is enabled, using a ratio of ratios for time, memory and
work, and a difference of differences for recall.

| Change | Time | Peak RSS | Pairs | Emitted | Graph Δ | Query Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 38 → 40 slots, 0 rounds | +1.48% | +1.34% | +6.58% | +7.78% | +0.662 | +0.090 |
| 38 → 40 slots, 2 rounds | +1.31% | +1.29% | +5.97% | +6.66% | +0.666 | +0.139 |
| 0 → 2 rounds, 38 slots | -6.50% | -1.45% | -12.52% | -24.93% | +0.007 | -0.021 |
| 0 → 2 rounds, 40 slots | -6.66% | -1.50% | -13.02% | -25.71% | +0.011 | +0.029 |
| Interaction | -0.17% | -0.06% | -0.57% | -1.04% | +0.004 | +0.049 |
| 40 → 42 slots, 2 rounds | +3.82% | +0.28% | +5.57% | +6.22% | +0.566 | -0.051 |
| 2 → 3 rounds, 40 slots | -0.67% | -0.12% | -1.93% | -4.36% | +0.005 | -0.013 |

- **Width provides recall.** Going from 38 to 40 slots added about
  0.66 graph point both with and without early single pass. Two more
  slots added a further 0.57 point at two rounds, but cost nearly 4%
  more time and did not improve average query recall.
- **Sampling provides speed.** Two rounds reduced emitted updates
  by about a quarter at either width. On the 38-slot heap, very small
  average graph changes concealed losses of 0.194 point on Yi and
  0.178 on Llama. The wider heap offset both losses.
- **The third round has diminishing returns.** At 40 slots it removed
  4.36% more emitted updates relative to two rounds. The effect on
  graph recall was small. In the separate screen, the fourth round
  removed few additional pairs on Yahoo, Yi and Llama.

### Where the work went

Potential pairs count new–new and new–old combinations before
skipped self pairs. Emitted updates count records sent to destination
buckets. Neither quantity counts distinct point pairs. Phase changes
are differences of median phase totals and need not add up to the
end-to-end change.

| Dataset | Rounds | Pairs Δ | Emitted Δ | Candidates Δ, ms | Generation Δ, ms | Application Δ, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe | 2 | +3.83% | -1.36% | +102 | +220 | -331 |
| GloVe | 3 | +0.05% | -13.07% | -14 | -42 | -402 |
| Yahoo | 2 | -3.39% | -16.03% | -86 | -322 | -304 |
| Yahoo | 3 | -5.59% | -19.73% | -99 | -268 | -293 |
| Yi | 2 | -18.74% | -32.08% | -17 | -157 | -107 |
| Yi | 3 | -19.15% | -32.63% | -20 | -160 | -110 |
| Llama | 2 | -6.46% | -16.51% | -10 | -89 | -87 |
| Llama | 3 | -8.17% | -18.44% | -19 | -124 | -91 |
| CCNews | 2 | -10.20% | -29.87% | -65 | -452 | -291 |
| CCNews | 3 | -11.45% | -31.28% | -73 | -495 | -312 |

On GloVe, the third round brought the pair count back to baseline
while eliminating about 80 million emitted records. Update application
saved 402 ms. On CCNews, both scoring and update application got
cheaper. This distinction matters when estimating how the schedule
will behave on a different processor.

## Intel and AMD

The control flow for width, offer priority, marking edges old and
retrying is shared across architectures. A shorter update stream
can save work with any distance kernel. Exact percentages depend on
the graphs produced on each host and the relative cost of scoring,
heap maintenance, routing and memory traffic.

The current [kernel selection](../crates/rinnd-core/src/distance/int_dot.rs)
makes four rows available for AVX-512 VNNI and Arm dot product and
two rows for the AVX2 path, including its AVX-VNNI specialization.
[Multi-row join dispatch](../crates/rinnd-core/src/nndescent/progressive.rs)
on x86-64 is still opt-in via `x86-tiles`. Ordinary x86-64 builds
use the untiled join. See the [x86 analysis](x86-tiles.md).

**The scheduling benefit is likely portable. Its size on Intel and
AMD remains unmeasured.** No native x86 runner was available. I
changed only the SQ8 join kernel on the M2 Max, using one matched
seed per schedule. All 40 alternate-kernel builds exactly reproduced
the default-kernel graph IDs and distance bits, update counts,
potential pairs, emitted records, pruned graph, tree and query IDs
for the same seed and schedule.

Each entry below is the build time change from 38 slots and no
single-pass sampling to 40 slots with the indicated number of rounds,
within a kernel. The 4 × 4 observations are from the ten-seed run.
The other two shapes are separate replays. Compare the sign and size
of the schedule effect. These are single observations per cell and
cannot rank the kernels.

| Rounds | Seed | SQ8 scoring | GloVe | Yahoo | Yi | Llama | CCNews | Geometric mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 6113 | Untiled | -1.0% | -3.2% | -11.5% | -6.8% | -8.2% | -6.2% |
| 2 | 6113 | 2 × 4 | +1.5% | -3.9% | -10.4% | -4.6% | -1.2% | -3.8% |
| 2 | 6113 | 4 × 4 | +3.1% | -5.0% | -11.1% | -7.8% | -6.4% | -5.6% |
| 3 | 6247 | Untiled | -1.6% | -3.0% | -9.2% | -9.2% | -8.9% | -6.5% |
| 3 | 6247 | 2 × 4 | -2.3% | -3.2% | -7.3% | -6.6% | -7.2% | -5.4% |
| 3 | 6247 | 4 × 4 | -1.3% | -1.7% | -9.7% | -2.9% | -6.2% | -4.4% |

The three-round schedule was faster on every dataset in these checks
even with multi-row tiling disabled. GloVe with two rounds changed
sign across kernels. That is where the extra pair work and fewer
updates compete most directly. The kernel checks cannot replicate
x86 memory hierarchy, vector instructions or thread scheduling.

## Full measurements

Slots / rounds gives the coded heap width and length of the initial
single-pass window. Time and RSS are medians over ten seeds. Graph
and query percentages are means. Short queries are counts over all
10,000 test searches in that row.

| Dataset | Slots / rounds | Build s | Peak MiB | Graph % | Query % | Short queries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe | 38 / 0 | 26.75 | 5,044 | 74.195 | 74.092 | 0 |
| GloVe | 40 / 0 | 27.34 | 5,108 | 74.660 | 74.256 | 0 |
| GloVe | 38 / 2 | 26.39 | 5,079 | 74.409 | 74.132 | 0 |
| GloVe | 40 / 2 | 26.93 | 5,148 | 74.899 | 74.281 | 0 |
| GloVe | 42 / 2 | 28.17 | 5,165 | 75.354 | 74.423 | 0 |
| GloVe | 40 / 3 | 26.47 | 5,124 | 74.962 | 74.285 | 0 |
| Yahoo | 38 / 0 | 14.94 | 4,498 | 97.974 | 97.059 | 0 |
| Yahoo | 40 / 0 | 15.25 | 4,509 | 98.109 | 97.108 | 0 |
| Yahoo | 38 / 2 | 14.22 | 4,464 | 98.098 | 97.103 | 0 |
| Yahoo | 40 / 2 | 14.35 | 4,545 | 98.238 | 97.134 | 0 |
| Yahoo | 42 / 2 | 14.93 | 4,515 | 98.355 | 97.128 | 0 |
| Yahoo | 40 / 3 | 14.30 | 4,496 | 98.238 | 97.143 | 0 |
| Yi | 38 / 0 | 2.62 | 846 | 92.399 | 64.944 | 0 |
| Yi | 40 / 0 | 2.65 | 865 | 93.553 | 65.154 | 0 |
| Yi | 38 / 2 | 2.30 | 798 | 92.205 | 64.698 | 0 |
| Yi | 40 / 2 | 2.32 | 812 | 93.371 | 65.130 | 0 |
| Yi | 42 / 2 | 2.42 | 825 | 94.351 | 64.683 | 0 |
| Yi | 40 / 3 | 2.32 | 815 | 93.365 | 65.184 | 0 |
| Llama | 38 / 0 | 3.84 | 1,050 | 89.894 | 84.382 | 0 |
| Llama | 40 / 0 | 3.87 | 1,066 | 91.293 | 84.393 | 0 |
| Llama | 38 / 2 | 3.60 | 1,029 | 89.716 | 84.430 | 0 |
| Llama | 40 / 2 | 3.67 | 1,050 | 91.120 | 84.478 | 0 |
| Llama | 42 / 2 | 3.80 | 1,048 | 92.266 | 84.522 | 0 |
| Llama | 40 / 3 | 3.62 | 1,051 | 91.087 | 84.366 | 0 |
| CCNews | 38 / 0 | 12.95 | 6,012 | 97.902 | 98.001 | 2 |
| CCNews | 40 / 0 | 13.10 | 6,088 | 98.059 | 98.016 | 4 |
| CCNews | 38 / 2 | 11.99 | 6,022 | 97.970 | 98.013 | 4 |
| CCNews | 40 / 2 | 12.19 | 6,039 | 98.102 | 98.047 | 4 |
| CCNews | 42 / 2 | 12.45 | 6,059 | 98.234 | 98.056 | 3 |
| CCNews | 40 / 3 | 12.07 | 6,032 | 98.103 | 98.027 | 4 |

There were **21 short results**, all for zero-based CCNews test query
578. Each returned 92 distinct IDs and was charged eight misses.
The baseline had two such results in ten builds. Both 40-slot sampling
variants had four. The [earlier connectivity check](three-stage.md)
found a 92-point group with no outgoing edges on that query. No
query returned duplicate IDs. The sampled construction rows had no
missing, repeated or self IDs.

## What changed

The [SQ8 heap](../crates/rinnd-core/src/nndescent/progressive.rs)
normally has round(1.25 × k) slots, or 38 at k = 30. The wider rows
retain extra candidates through construction and the final exact
rescore. Two additional slots cost 18 bytes per point for IDs, scores
and flags in the coded heap. Peak process memory also includes the
input, forest, codes, scratch and search data. The [join candidate
cap](../crates/rinnd-core/src/nndescent/mod.rs) stays at 30.

Ordinary [sampling](../crates/rinnd-core/src/nndescent/candidates.rs)
keeps an edge new if it misses the forward sample. This gives it
another chance next round, potentially against a large set of old
neighbors. Single pass retires all those edges and favors reverse
offers using a complementary priority. Fresh updates can still
introduce new edges. After the requested number of initial rounds,
ordinary retries resume. All configurations keep the usual SQ8
precision handoff, FP32 rescoring and convergence test.

## Experiment

The screen used seed 5879 on the full corpora. At two sampling rounds
I varied heap width over 36, 38, 40, 42 and 44. At width 40 I varied
sampling over zero through four rounds. I also measured the ordinary
38-slot control. That gave ten unique settings and 50 builds.

The separate confirmation used all six settings on each dataset and
each of ten fresh seeds. The four combinations of 38 or 40 slots with
zero or two rounds isolate each effect at both levels of the other
factor. Two more settings tested 42 slots at two rounds and a third
round at 40 slots. Order rotated across datasets and pairs of seeds,
reversing within each pair. Each arm ran before each other arm on
five seeds and after it on five.

- Apple M2 Max, macOS arm64, Rust 1.100.1, release Python extension
  with `bench-internals`, eight build threads, one fresh process
  per observation. All comparisons used the same binary.
- All five full [VIBE datasets](https://huggingface.co/datasets/vector-index-bench/vibe)
  from the earlier [three-stage study](three-stage.md). Every build
  explicitly selected SQ8, even below the automatic 512-feature
  threshold. These are searchable indexes. Short-vector graph-only
  construction has its own adaptive handoff and was left alone.
- Time covers construction from an in-memory float32 input through
  return of the searchable index. Peak RSS is the process high-water
  mark at that point, including input. Graph export, reference lookup
  and test queries happen afterward.
- Graph recall@30 is strict ID overlap on 4,096 fixed training rows
  per dataset, sampled without replacement with seed 100499. Exact
  references use exhaustive float64 comparisons, excluding self.
  Yi and Llama use the index's actual augmented Euclidean construction
  graph. Their queries use the original inner products.
- Query recall@100 uses all 1,000 test queries per dataset. Single-query
  SQ4 traversal with candidate and FP32 rerank widths 200 and epsilon
  0.01 was fixed across arms. Distances are recomputed on the original
  data and compared to the official 100th distance plus 0.001. Missing
  results count as misses. There was no query adaptation or extra entry
  point policy.
- Times and peak RSS are medians. Percentage changes in the main
  tables compare medians, and cross-dataset changes use the geometric
  mean of their ratios. Recall changes are paired means in percentage
  points. The CSV also reports within-seed timing ratios and pointwise
  95% Student-t intervals for their geometric mean. Those intervals
  measure variability across builds and seeds on this machine.

### Recall decision

The [paired test](precision_policy.py) uses the same sampled vertices
and test queries for all seeds. For each alternative minus baseline
it estimates variability across paired seed means and variability
across paired row means. It adds those variance contributions, with a
finite-population correction for the training sample. This conservative
estimate counts the interaction twice. The lower bound uses nine
degrees of freedom and a one-sided Bonferroni correction over 50
comparisons (five alternatives × five datasets × two recall measures).
Both the seed-only and combined lower bounds must be at least −0.10
percentage point. A missed bound can be inconclusive. A negative
point estimate alone does not establish a regression.

The ten seeds provide one timing per build. They are not five repeated
timings per seed. The same benchmark queries have been used in earlier
studies. The results are specific to k = 30 and one search operating
point. They do not establish a default for all degrees or query widths.

## Reproducing these experiments

The [driver](sq8_schedule.py) uses the public
`initial_single_pass_rounds` for sampling and the existing
`RINND_BUILD_WIDTH` benchmark override for the heap. An arm named
`w40r3` means 40 slots and three single-pass rounds. The baseline
leaves both options unset. The driver clears inherited `RINND_*`
variables and validates the actual schedule in the returned stats.

Set the five path variables to the full VIBE HDF5 files and use a
Python environment with NumPy, SciPy and h5py. An empty ground-truth
cache is fine. Use the same dataset order to reproduce the timing
rotation.

```sh
export PYO3_PYTHON="$(command -v python3)"
mkdir -p target/sq8/extension
case "$(uname -s)" in
  Darwin)
    cargo rustc --locked --release -p rinnd --features bench-internals -- \
      -C link-arg=-undefined -C link-arg=dynamic_lookup
    cp target/release/librinnd.dylib target/sq8/extension/rinnd.so
    ;;
  Linux)
    cargo build --locked --release -p rinnd --features bench-internals
    cp target/release/librinnd.so target/sq8/extension/rinnd.so
    ;;
esac

python3 benchmarks/sq8_schedule.py "$YI" "$LLAMA" "$YAHOO" "$CCNEWS" "$GLOVE" \
  --extension target/sq8/extension --truth-cache target/sq8/truth \
  --seeds 5879 --arms w40r2 w36r2 w40r1 w42r2 w40r3 w38r2 w40r4 w44r2 w40r0 w38r0 \
  >target/sq8/screen.jsonl

set -- "$YI" "$YAHOO" "$GLOVE" "$LLAMA" "$CCNEWS" \
  --extension target/sq8/extension --truth-cache target/sq8/truth
python3 benchmarks/sq8_schedule.py "$@" \
  --seeds 6113 6247 6373 6503 6637 6761 6899 7039 7177 7309 \
  >target/sq8/main.jsonl
python3 benchmarks/summarize_sq8.py target/sq8/main.jsonl \
  --screen target/sq8/screen.jsonl --output target/sq8
```

For the kernel check, rerun a shared seed at supported tile sizes.
Use only shapes supported by the CPU. A tile value of zero disables
the multi-row SQ8 join. It does not turn off all SIMD. The summary
command checks each run against the ordinary dispatch on the same
machine, including ordered graph IDs and distance bits, the pruned
graph, search tree, ordered query IDs and iteration histories.

```sh
for tile in 0 2; do
  python3 benchmarks/sq8_schedule.py "$@" --tile "$tile" \
    --seeds 6113 --arms w38r0 w40r2 >"target/sq8/tile$tile.jsonl"
  python3 benchmarks/sq8_schedule.py "$@" --tile "$tile" \
    --seeds 6247 --arms w40r3 w38r0 >"target/sq8/three-tile$tile.jsonl"
done
python3 benchmarks/summarize_sq8.py target/sq8/main.jsonl \
  --screen target/sq8/screen.jsonl --output target/sq8 \
  --kernel target/sq8/tile0.jsonl target/sq8/tile2.jsonl \
    target/sq8/three-tile0.jsonl target/sq8/three-tile2.jsonl
```

For a native Intel or AMD check, run the full comparison once with the
shipping x86 dispatch and again with the supported tile setting forced
on **every** arm. Keep compiler flags and thread count identical
within a comparison. Save separate files for each CPU and configuration.
Check `join_tile_kernel` and `join_tile_rows` in the raw stats. Compare
each schedule to the baseline on that same host.
