# Packed SQ4 joins and single-query search

## Bit-for-bit SQ4 construction checks

The local join keeps four new points in a strip and scores four targets
at a time. For each 16-byte block on Arm, unpack four code rows once,
then multiply both nibble planes by the corresponding signed weights
for each query. Both contributions go into the same accumulator for
that pair. The release assembly on M2 Max used 32 SDOT instructions
in the 4×4 inner loop with no stack spills. Conversion to float,
offsets and row norms follow the original order. Each strip emits
results in the original row and slot order, including holes and
self skips. Lists with fewer than eight new entries, strip tails and
leaf joins keep the previous path.

The 4×4 kernel runs automatically on Arm with dot-product support.
The VNNI implementation is opt-in for measurements on an x86 host.
With `bench-internals`, use `RINND_SQ4_TILE=0` for the original scorer,
or 2 or 4 for the strip height. The SQ8 switch is independent.

On 60,000-row prefixes, eight threads and three seeds (42, 43, 44)
we rotated the three scorers. All final graph ID hashes, per-round
join counts, emitted updates and successful insertions matched within
each seed. Median CCNews generation took 0.509, 0.438 and 0.412 s
for the original, 2×4 and 4×4 paths. On augmented Yi the corresponding
times were 0.419, 0.385 and 0.388 s. These used squared Euclidean
distance and the graph-only builder. The [earlier SQ8 tests](vibe-joins.md)
describe the same prefixes.

### Full VIBE indexes

On each full training set, build the original SQ4 extension, the tiled
SQ4 extension and optimized SQ8. All used the default retry sampler,
eight build threads on an Apple M2 Max, k = 30, seed 42, no learn set.
We alternated which SQ4 extension ran first across datasets. Times
in the table are single observations. Small differences can reflect timing noise.
Wall time includes the search graph, layout, tree and encoding.
Generation includes exact rounds, which are unaffected by the tile.

For graph recall@30, compare 2,048 uniformly sampled vertices (seed
37139) with exact float64 neighbors across **all** training rows
excluding self. Use cosine except on AG News, which uses Euclidean.
Query recall@100 uses all 1,000 test queries, the VIBE threshold plus
0.001, SQ4 search, FP32 reranking, both widths 200 and epsilon 0.01.
SQ4 before and after had identical bytes for the entire exported
neighbor graph including distances, search graph, hub tree, single-query
IDs and batch distances. The runner also compared every sampled row's
hits and all per-round counts. The two SQ4 columns for recall therefore
apply to both implementations.

| Dataset and dimension | Old SQ4 wall (s) | Tiled SQ4 wall (s) | SQ8 wall (s) | SQ4 wall saved | SQ4 generation (s) | Generation saved | SQ4 graph | SQ4 query | SQ8 graph | SQ8 query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CCNews 768 | 14.31 | 13.44 | 13.52 | 6.1% | 5.08 → 4.31 | 15.2% | 0.98291 | 0.98094 | 0.98180 | 0.98095 |
| Yahoo 384 | 23.23 | 22.75 | 14.90 | 2.0% | 13.37 → 12.86 | 3.8% | 0.97204 | 0.96766 | 0.97721 | 0.97055 |
| AG News 1024 | 25.85 | 24.60 | 24.57 | 4.8% | 8.69 → 7.39 | 15.0% | 0.98602 | 0.97117 | 0.98449 | 0.97105 |
| iNaturalist 2048 | 25.16 | 22.76 | 24.17 | 9.5% | 9.06 → 6.71 | 25.9% | 0.85446 | 0.80791 | 0.97570 | 0.80749 |
| GloVe 200 | 41.20 | 39.93 | 27.60 | 3.1% | 24.36 → 23.36 | 4.1% | 0.70483 | 0.73492 | 0.73265 | 0.73943 |

On shorter rows the SQ4 builder switches to float after up to two rounds,
so tiling affects less of the run. Optimized SQ8 was faster on Yahoo and
GloVe. On iNaturalist the SQ4 graph missed 12.12 percentage points of
recall relative to SQ8 even though the query results had similar recall.
The tiling change preserves this existing difference.

For Yahoo, the smallest observed improvement, we repeated SQ4 at the
same seed with the order reversed. Wall time went from 22.81 to 22.32 s
(2.1% saved), generation from 13.18 to 12.79 s (3.0% saved). The bit
checks passed again.

To reproduce, use two release extensions. Set BEFORE to the previous
extension with optimized SQ8 and the untiled SQ4 scorer. Use the tiled
version on PYTHONPATH. Set VIBE to the directory containing the
[full HDF5 datasets](https://huggingface.co/datasets/vector-index-bench/vibe).

```sh
python benchmarks/progressive_vibe.py "$VIBE/ccnews-nomic-768-normalized.hdf5" \
    --modes sq4 sq8 --baseline-extension "$BEFORE" --baseline-modes sq4 \
    --seeds 42 --sample 2048 --sample-seed 37139 --graph-hits --runs 1
```

Repeat for `agnews-mxbai-1024-euclidean` and `glove-200-cosine`.
Use `--current-first --modes sq8 sq4` for `yahoo-minilm-384-normalized`
and `inaturalist-resnet-2048-cosine`. Full checks ran before the search
optimizations described below.

## Reducing join counts

A width-30 hub can generate 435 new-new and 900 new-old pairs. A new
edge that misses the forward sample can be tried again when the old list
is much larger. A cheap way to limit those retries is to sample each edge
once during the initial dense iterations, favoring reverse offers with
the existing complementary priority. Later rounds return to ordinary
sampling. Only insertions made after the lists are built get a new flag
for the next round. This needs no frequency table or per-pair lookup.

`initial_single_pass_rounds=2` is opt-in. It keeps the original SQ8
precision schedule and full candidate width. SQ4 below 512 dimensions
switches after at most two rounds as usual, with a refresh of the three
nearest exact neighbors in the new mode. This differs from the earlier
[all-round single-pass option](vibe-joins.md), which changes the short
SQ8 handoff and halves float candidate width. Both options can change
the graph.

### Screening results

On the 60,000-row CCNews prefix, the first screen varied the candidate
limit, approximate heap width, cap duration, precision handoff and
single-pass duration independently. It used build seed 42, k = 30 and
2,048 fixed training vertices (seed 7021, exact squared L2 within the
prefix). Counts are proposed pairs before skipping self matches.

- Limiting candidates to 15 cut SQ4 pairs by 41.3% and SQ8 pairs by
  40.2%, but lost 1.72 and 1.86 percentage points of graph recall.
- Reducing the approximate heap to 30 entries lost 3.46 points on
  SQ4 and 1.44 points on SQ8. Width 45 gained 0.31 points on SQ4
  but increased time by 13.2%.
- Switching SQ4 to exact distances after three iterations increased
  graph time by 19.4% even though it used 5% fewer pairs.
- Applying the frequency cap only in rounds 1 and 2 saved fewer
  pairs than sampling once during those rounds. Keeping the cap on
  through round 4 saved almost the same number of pairs as capping
  every round. A control consumed the cap's extra random seed without
  counting occurrences.

We repeated the shortlist with seeds 43 and 44. Below are medians for
times and counts, and mean graph recall across seeds. The Yi prefix
uses augmented Euclidean distance. The last two Yi rows for each build
compare the sampling rule alone and refreshing three edges at rescore.
The refresh helped SQ4 in exchange for some of the time savings. On
SQ8 it added exact rounds after code convergence and cost more time
than the retries it removed.

| Pilot | Policy | Pairs (M) | Wall (s) | Graph R@30 |
| --- | --- | ---: | ---: | ---: |
| CCNews SQ4 | Default | 148.9 | 0.973 | 0.98627 |
| CCNews SQ4 | Cap 1.5 for two rounds | 131.9 | 0.919 | 0.98762 |
| CCNews SQ4 | Sample once for two rounds | 125.8 | 0.860 | 0.98723 |
| CCNews SQ8 | Default | 135.9 | 0.942 | 0.98638 |
| CCNews SQ8 | Cap 1.5 for two rounds | 120.1 | 0.901 | 0.98774 |
| CCNews SQ8 | Sample once for two rounds | 114.6 | 0.847 | 0.98637 |
| Yi SQ4 | Default | 114.1 | 0.740 | 0.99321 |
| Yi SQ4 | Two rounds alone | 85.5 | 0.560 | 0.99011 |
| Yi SQ4 | Two rounds + refresh | 95.4 | 0.643 | 0.99361 |
| Yi SQ8 | Default | 125.8 | 0.607 | 0.96317 |
| Yi SQ8 | Two rounds alone | 96.1 | 0.512 | 0.96121 |
| Yi SQ8 | Two rounds + refresh | 108.9 | 0.689 | 0.98890 |

### Two rounds on full datasets

The following runs used the same training vertices, test set and settings
as the full construction check. We compare the two-round option against
the tiled SQ4 and optimized SQ8 controls above. Times come from separate
runs of two release versions, one observation per arm. The later version
includes the search optimizations below. Treat these wall times as
exploratory. Pairs are counted before skipping self matches.

Recall changes are in percentage points. Intervals use the paired
standard error across the 2,048 row differences, with finite population
correction and a normal 95% interval. They measure training-row sampling
uncertainty conditional on seed 42. They exclude build-seed variation.
Query recall uses the entire test set.

| Build | Pairs (M) | Pairs saved | Wall (s) | Wall saved | Graph R@30 | Δ graph [95% interval] | Query R@100 | Δ query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CCNews SQ4 | 1294 → 1096 | 15.3% | 13.44 → 12.27 | +8.7% | 0.98356 | +0.065 [-0.060, +0.191] | 0.98056 | -0.038 |
| CCNews SQ8 | 1187 → 1006 | 15.3% | 13.52 → 12.11 | +10.4% | 0.98244 | +0.063 [-0.051, +0.178] | 0.98046 | -0.049 |
| Yahoo SQ4 | 1526 → 1506 | 1.3% | 22.75 → 20.69 | +9.0% | 0.97453 | +0.249 [+0.124, +0.374] | 0.96968 | +0.202 |
| Yahoo SQ8 | 1772 → 1614 | 8.9% | 14.90 → 14.03 | +5.9% | 0.97938 | +0.216 [+0.070, +0.363] | 0.97114 | +0.059 |
| GloVe SQ4 | 4066 → 4036 | 0.7% | 39.93 → 38.63 | +3.3% | 0.70820 | +0.337 [-0.001, +0.675] | 0.73866 | +0.374 |
| GloVe SQ8 | 5014 → 4910 | 2.1% | 27.60 → 28.31 | -2.6% | 0.73498 | +0.233 [-0.082, +0.547] | 0.74196 | +0.253 |

Keep retries as the default. Both CCNews runs saved about 15% of the
proposed joins but lost a little query recall. On GloVe, restoring
retries avoided the large loss seen with all-round single-pass SQ8.
The small pair reductions there did little for speed. On short SQ4
rows the three reactivated edges at the handoff can generate extra
float work. The difference between pair counts and elapsed time also
depends on which precision and iteration produced those pairs.

To repeat with interleaved controls from a single release, run the
following for each dataset, adding more seeds to estimate build
variability.

```sh
python benchmarks/progressive_vibe.py "$VIBE/ccnews-nomic-768-normalized.hdf5" \
    --modes sq4 sq8 --sampling default early --early-rounds 2 \
    --seeds 42 --sample 2048 --sample-seed 37139 --graph-hits --runs 1
```

### Where recall changed

We ranked the same sampled training vertices by their exact cosine
distance to the 30th neighbor and split them into ten equal-sized
groups (204 or 205 vertices). Positive recall changes on average can
mask losses within a group. The table shows the sparsest tenth only,
with changes and paired standard errors in percentage points. This
is an exploratory breakdown across 60 groups, with small samples in
each. The largest observed loss was 1.02 points for GloVe SQ4 in the
fourth decile. Sparse GloVe points remained difficult under both
policies.

| Sparse tenth | Default R@30 | Two rounds R@30 | Δ graph | Paired SE |
| --- | ---: | ---: | ---: | ---: |
| CCNews SQ4 | 0.92271 | 0.92990 | +0.719 | 0.333 |
| CCNews SQ8 | 0.91732 | 0.92386 | +0.654 | 0.402 |
| Yahoo SQ4 | 0.87206 | 0.88301 | +1.095 | 0.406 |
| Yahoo SQ8 | 0.88905 | 0.89804 | +0.899 | 0.420 |
| GloVe SQ4 | 0.28889 | 0.29657 | +0.768 | 0.642 |
| GloVe SQ8 | 0.33219 | 0.32647 | −0.572 | 0.581 |

### Limiting exact refinement

Returning to the 60,000-row prefixes, we set separate limits on code
rounds and total rounds. All builds rescored the heap with exact
distances, including those with zero exact joins. Each cell gives
median graph time in seconds and mean sampled recall@30 over seeds
42, 43 and 44. The control is the regular retry policy. The three
limited schedules sample once in rounds 1 and 2, then use ordinary
retries. On CCNews they switch to float after round 3 with inherited
flags. On Yi they switch after round 2 and refresh three neighbors.

| Pilot | Control | No exact rounds | One exact round | Two exact rounds |
| --- | ---: | ---: | ---: | ---: |
| CCNews SQ4 | 0.959 / 0.98627 | 0.777 / 0.98300 | 0.916 / 0.98581 | 0.942 / 0.98630 |
| CCNews SQ8 | 0.936 / 0.98638 | 0.763 / 0.98198 | 0.892 / 0.98488 | 0.925 / 0.98532 |
| Yi SQ4 | 0.801 / 0.99321 | 0.433 / 0.97491 | 0.622 / 0.99252 | 0.705 / 0.99354 |
| Yi SQ8 | 0.610 / 0.96317 | 0.389 / 0.95335 | 0.591 / 0.99016 | 0.662 / 0.99250 |

On CCNews the usual precision schedule with two-round sampling took
0.876 s for SQ4 and 0.855 s for SQ8 in the same sweep, giving better
recall than any of the early switches. On Yi SQ8, two code rounds and
one float round **without** the three-edge refresh also looked useful
at 0.506 s and 0.98053. That result is specific to augmented L2 graph
construction on the prefix. It does not establish MIPS query recall
on a full index. No new iteration limits are enabled by default.

### Controls for further experiments

With `--features bench-internals`, `graph_bench` accepts additional
environment variables. `RINND_EARLY_ROUNDS` limits how long
`RINND_EARLY_CANDIDATES`, `RINND_EARLY_SINGLE_PASS=1` and the existing
`RINND_CANDIDATE_CAP` apply. `RINND_ADVANCE_CAP_SEED=1` consumes a
matching seed on uncapped rounds in that interval. `RINND_BUILD_WIDTH`
sets the approximate heap size, `RINND_CODE_ITERS` limits approximate
iterations, `RINND_N_ITERS` limits total iterations, and `RINND_REFRESH` overrides the number of exact neighbors
marked new at the handoff. The benchmark-only early sampling switch
isolates the sampler, so set `RINND_REFRESH=3` as well to emulate the
public option on short SQ4 builds. These switches are read once per
build.

## Single-threaded single-query search

### Implementation and API

- Issue AArch64 read hints for compact code rows and their stored norms
  while gathering unvisited neighbors and tree seeds. The limit is 16
  blocks of 64 bytes, clipped to the row. A 384-dimensional SQ4 row
  needs three blocks and a 768-dimensional one needs six.
- Skip the full approximate sort when reranking. If the rerank width
  is smaller, partition by approximate distance and internal ID at that
  boundary. Keep the same points in the scalar tail as the sorted
  implementation, since four-way and scalar rounding can differ.
  Retain the full ordering for direct output with reranking disabled.
- Drain the FP32 heap into reusable scratch space, preserving tie order.
  Use one lock for quantized traversal and preparation. Release the
  Python GIL before acquiring normalization scratch space and drop the
  guard before returning to Python.
- The IDs-only path skips the distance output buffer and conversion for
  affine SQ4/SQ8. In Rust use `NNDescentIndex::query_one_code_indices`
  with a reusable `SearchWorkspace`. In Python both of the calls below
  take one contiguous float32 vector and run on the calling thread.
  The new second call exposes the distances as well.

```python
options = dict(k=100, epsilon=0.01, candidate_width=200, rerank_width=150)
ids = index.query_one_indices_quantized(q, **options)
ids, distances = index.query_one_quantized(q, **options)
```

### Isolating prefetch in Rust

We rotated four prefetch limits on each prepared index for five passes
of 1,000 queries at k = 100. Each pass called the Rust IDs-only method
one vector at a time. Build precision was automatic (SQ8 on CCNews,
exact on Yahoo), with SQ4 search, FP32 reranking, widths 200/200 and
epsilon 0.01. The first pass checked identical IDs across all prefetch
limits at each setting. Throughput uses median pass time.

| Dataset | No prefetch (QPS) | 1 block | 4 blocks | 16 blocks | R@100 |
| --- | ---: | ---: | ---: | ---: | ---: |
| CCNews | 3896 | 3986 | 3986 | 4525 | 0.97995 |
| Yahoo | 4558 | 4848 | 5366 | 5349 | 0.96972 |

The largest gain came from requesting the whole packed row. This
accounts for most of the gain seen through Python on these two datasets.
We also screened 45 width and epsilon combinations per dataset using
three passes. The fastest observed combination above 98% recall on
CCNews was 125/125 at 0.05 (5,293 QPS). On Yahoo it was 150/150 at
0.05 (5,346 QPS). Use these as starting points for a local sweep.
The Rust driver normalizes queries before timing and derives thresholds
from the supplied ground-truth neighbor IDs. The Python comparison below
includes normalization and uses the supplied distances.

```sh
cargo build --release -p rinnd-core --features bench-internals \
    --example graph_bench --example search_bench
target/release/examples/search_bench "$DUMP" threads=8 label=ccnews \
    quant=sq4 half=0 cw=150,200 rw=150,200 eps=0.01 prefetch=0,1,4,16 runs=5
target/release/examples/search_bench "$DUMP" threads=8 label=ccnews \
    quant=sq4 half=0 cw=100,125,150,200,300 rw=100,125,150,200,300 \
    eps=0,0.01,0.05 runs=3
```

### End-to-end Python latency

We compared the release extension after SQ4 tiling with the release
after the search changes. Each used the same SQ4 build, default retry
sampler, seed 42 and eight construction threads. Searches used SQ4
traversal and FP32 reranking, one thread without CPU pinning. Each
timed pass issued 1,000 separate Python calls to
`query_one_indices_quantized` with k = 100. The driver alternated the
order of the two extensions for four passes per setting. QPS uses
median pass time including loop overhead. Percentiles pool the 4,000
individual call times, in microseconds, including NumPy result creation.

Both extensions matched on the search graph and tree fingerprints,
batch IDs and distance bits, and IDs from every timed call. We also
checked the new single-vector method against the batch output, including
the distance bits. Separate cases with duplicates, dimensions 65, 129
and 513, Euclidean, cosine and inner product, SQ4/FP32, SQ8/FP16,
float search, odd widths and disabled reranking matched the pre-tiling
extension across 27 indexes and 126 quantized settings.

| Data | Candidate/rerank | ε | R@100 | QPS before → after | Gain | p50 (µs) | p95 (µs) | p99 (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CCNews | 200/200 | 0.01 | 0.98094 | 3825 → 4461 | +16.6% | 258 → 223 | 350 → 284 | 390 → 312 |
| CCNews | 200/150 | 0.01 | 0.98068 | 4189 → 4956 | +18.3% | 234 → 200 | 325 → 260 | 362 → 284 |
| CCNews | 125/125 | 0.05 | 0.98548 | 4337 → 5238 | +20.8% | 221 → 186 | 379 → 291 | 451 → 331 |
| CCNews | 150/150 | 0.05 | 0.99103 | 3676 → 4425 | +20.4% | 261 → 220 | 441 → 340 | 525 → 395 |
| Yahoo | 200/200 | 0.01 | 0.96766 | 4395 → 5268 | +19.9% | 231 → 189 | 293 → 221 | 376 → 240 |
| Yahoo | 200/150 | 0.01 | 0.96741 | 4762 → 5780 | +21.4% | 210 → 172 | 258 → 203 | 287 → 222 |
| Yahoo | 125/125 | 0.05 | 0.97194 | 5062 → 6241 | +23.3% | 197 → 158 | 272 → 206 | 312 → 233 |
| Yahoo | 150/150 | 0.05 | 0.98092 | 4319 → 5302 | +22.8% | 227 → 186 | 310 → 243 | 350 → 277 |
| Yi | 200/200 | 0.01 | 0.64202 | 4005 → 4166 | +4.0% | 236 → 228 | 435 → 416 | 524 → 498 |
| Yi adapted | 400/400 | 0.01 | 0.97181 | 1959 → 1980 | +1.1% | 494 → 497 | 846 → 877 | 993 → 1052 |
| Yi adapted | 400/200 | 0.01 | 0.90914 | 2056 → 2086 | +1.4% | 468 → 465 | 810 → 800 | 956 → 943 |
| Yi adapted | 300/300 | 0.01 | 0.95395 | 2482 → 2490 | +0.3% | 386 → 387 | 669 → 676 | 790 → 804 |

For CCNews and Yahoo, 125/125 at 0.05 improved recall and throughput
relative to 200/200 at 0.01 on the same new extension. CCNews p99
increased by 19 µs. At 200/150 and 0.01 both datasets gave up less
than 0.03 percentage points of recall for about 10% more throughput
than 200/200. These settings were chosen on the test sets and should
be validated on held-out workload data.

For Yi, adaptation used the supplied 186,843 learn rows and their
neighbor labels. At 400/400 the measured change in throughput was
small and p95 and p99 got worse. Cutting the rerank width to 200 cost
6.27 points of query recall on this adapted graph. The width and
epsilon defaults are unchanged.

A separate check on unadapted Yi illustrates the cost of a larger
epsilon on the augmented inner-product graph. We stopped the broad
0.05 sweep after the first policy ran very slowly, screened 32 random
queries, then repeated 200/200 across **all 1,000** queries with
`--runs 1 --eps .05`. That run matched IDs and distances and gave
0.90763 recall at 74.5 → 78.2 QPS, with p50 of 14.32 → 13.62 **ms**.
Even the faster implementation handled about 53 times fewer queries
per second than at 0.01 on that index. Prefer a separate inner-product
sweep with the available learn sample.

```sh
python benchmarks/single_query_vibe.py "$VIBE/ccnews-nomic-768-normalized.hdf5" \
    --baseline-extension "$BEFORE_SEARCH" --build sq4 --runs 4 \
    --widths 200/200 200/150 125/125 150/150 --eps .01 .05
python benchmarks/single_query_vibe.py "$VIBE/yi-128-ip.hdf5" \
    --baseline-extension "$BEFORE_SEARCH" --build sq4 --learn --runs 4 \
    --widths 400/400 400/200 300/300 --eps .01
```

Use the first command for Yahoo as well. For unadapted Yi use the same
widths with `--eps .01` only. Omit `--baseline-extension` to measure a
single extension.
