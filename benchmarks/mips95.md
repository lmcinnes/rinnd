# Single-threaded MIPS search at 95% recall

The [follow-up with the public API](mips-public.md) tunes reranking
width independently for SQ8 as well as SQ4. It also measures the
patched VIBE adapter. Use those settings for new runs.

**Llama reached 95.45% recall@100 in 108.1 µs per query.** On the same
30-neighbor graphs, tuned release SQ8 reached 95.43% in 125.3 µs. The
combination of query-aware SQ4 and a limit of 264 graph expansions cut
mean latency by 13.7% and p95 by 20.1%. The paired recall difference was
+0.015 percentage points, with a 95% interval of [−0.112, +0.148].
This is a local comparison on an Apple M2 Max. A head-to-head run on
the [VIBE machine](https://github.com/vector-index-bench/vibe#results)
is still needed to establish a ranking.

Every timed search takes **one query on one thread**. The search
loop can fetch four vertices from the same frontier together. The
encoder processes eight training rows together at build time.
Neither technique needs a second query. These experiments require
`bench-internals`. The existing release API and defaults are unchanged.

## Performance at the target

The main comparison uses the 800 confirmation queries and three fresh
graph seeds. The "grid" control uses a point from the
[VIBE configuration](https://github.com/vector-index-bench/vibe/blob/main/vibe/algorithms/rinnd/config.yml).
The finer release control uses the same API with intermediate settings.
Both use the ordinary extension without counters. The expansion limits
are new settings outside that grid. Width is the length of the candidate
and FP16 reranking lists. QPS is the reciprocal of mean call latency.

| Data, neighbors | Search | ε or expansions | Width | R@100 % | Mean µs | p95 µs | QPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 30 | Release SQ8, grid | .002 | 150 | 96.029 | 140.4 | 184.7 | 7,123 |
| Llama 30 | Release SQ8, fine | .0025 | 120 | 95.432 | 125.3 | 167.0 | 7,979 |
| Llama 30 | Rank-eight SQ4 | .002 | 150 | 95.124 | 129.1 | 164.3 | 7,749 |
| Llama 30 | SQ8 | 264 | 200 | 95.589 | 117.7 | 149.9 | 8,497 |
| Llama 30 | Rank-eight SQ4 | 264 | 200 | **95.448** | **108.1** | **133.5** | **9,249** |
| Llama 30 | Rank-eight SQ4 | 288 | 200 | 96.108 | 114.9 | 141.4 | 8,700 |
| Llama 20 | Release SQ8, grid | .002 | 150 | 95.292 | 125.3 | 156.3 | 7,984 |
| Llama 20 | Release SQ8, fine | .0025 | 135 | 95.765 | 123.6 | 155.8 | 8,094 |
| Llama 20 | Rank-eight SQ4 | 288 | 200 | **95.475** | **106.8** | **131.6** | **9,359** |
| Llama 20 | Rank-eight SQ4 | 304 | 200 | 95.885 | 109.0 | 129.9 | 9,177 |
| Llama 50 | Release SQ8, fine | .0025 | 120 | 95.637 | 137.0 | 193.3 | 7,299 |
| Llama 50 | Rank-eight SQ4 | 264 | 200 | 95.580 | 122.7 | 157.5 | 8,149 |
| Yi 30 | Release SQ8, grid | .005 | 150 | 96.106 | 153.2 | 229.1 | 6,529 |
| Yi 30 | Release SQ8, fine | .0025 | 200 | 95.016 | 153.7 | 219.2 | 6,508 |
| Yi 30 | Rank-eight SQ4 | 352 | 300 | **95.501** | **140.0** | **186.2** | **7,142** |
| Yi 30 | Rank-eight SQ4 | 384 | 300 | 95.993 | 143.7 | 188.8 | 6,958 |

For the 30-neighbor Llama comparison, the per-seed reductions relative
to tuned SQ8 were 14.1%, 9.2% and 17.6%. The worst seed reached 95.43%.
The query bootstrap interval for this setting is [95.23%, 95.66%].
At 256 expansions, mean recall was 95.19%, but the interval touched
94.97%. At 264 expansions and width 150, recall fell to 94.74%.
Keep width 200. For a target closer to the 96.03% grid point, use 288
expansions on the same graph. That saved 18.1% of mean latency.

Llama with 20 neighbors cleared the target on every seed too, with
a 95% interval of [95.25%, 95.69%] at 288 expansions. It is the lower
build-cost choice. Its 1.3 µs advantage over the 30-neighbor result
is small relative to timing variation. Yi required more work. At 320
expansions its SQ4 recall was 94.84%, rising to 95.50% [95.20%, 95.79%]
at 352. A single global budget would be a poor default.

## One-worker check on all 1,000 Llama queries

The [serial driver](mips95_confirmation.py) calls
`query_one_indices_quantized` once per vector. The binding pads the
vector once and searches and reranks on the caller. For this check
the process had `n_jobs=1` with Rayon, BLAS, Accelerate and OpenMP
thread counts set to one. Use seed 42 and five passes per setting.
This includes the tuning queries, so use the three-seed confirmation
above for independent evaluation of the tuning choices.

| Degree | Search | ε or expansions | Width | R@100 % | Mean µs | p50 µs | p95 µs | QPS |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | Release SQ8 | .002 | 150 | 96.033 | 145.9 | 142.5 | 195.8 | 6,856 |
| 30 | Release SQ8 | .0025 | 120 | 95.432 | 130.9 | 128.5 | 177.8 | 7,640 |
| 30 | SQ8 | 256 | 200 | 95.326 | 117.8 | 114.3 | 158.7 | 8,489 |
| 30 | Rank-eight SQ4 | 264 | 200 | **95.472** | **107.4** | **106.6** | **131.5** | **9,314** |
| 30 | Rank-eight SQ4 | 288 | 200 | 96.100 | 116.9 | 114.2 | 150.6 | 8,554 |
| 20 | Release SQ8 | .002 | 150 | 95.294 | 126.1 | 125.3 | 160.8 | 7,929 |
| 20 | Release SQ8 | .0025 | 135 | 95.765 | 123.2 | 122.8 | 155.0 | 8,117 |
| 20 | Rank-eight SQ4 | 288 | 200 | 95.474 | 114.2 | 109.3 | 147.7 | 8,754 |
| 20 | Rank-eight SQ4 | 304 | 200 | 95.869 | 117.1 | 111.3 | 157.7 | 8,540 |

On the 30-neighbor graph, rank-eight SQ4 at 264 expansions used 18.0%
less time per query than tuned release SQ8 and 26.0% less at p95.
It also beat the fastest qualifying release control across the two
degrees by 12.8%, with a 0.293 pp recall difference favoring the
20-neighbor control. One-worker build times were 30.69 s and 30.10 s
for release SQ8 and rank-eight SQ4 respectively. Encoding took 104
and 387 ms. One build per arm is insufficient to infer a construction
speedup. Across all six processes, total CPU time for the query passes
was 1.000020 to 1.000025 times the CPU time of the calling thread.
The per-call wall timers exclude this accounting.

## Construction and graph quality

These are eight-worker wall times including adaptation, encoding and
FP16 storage. The two columns in each pair give release SQ8 followed by
rank-eight SQ4. Encoding includes estimating the model in Rust.
Memory is the mean per-process high-water mark after preparation,
including input arrays. The graph quality column measures k-NN recall
at the indicated degree in augmented squared L2 space. Changing degree
also changes the reference neighborhood.

| Data | Degree | Build s | Encode ms | Peak GiB | Graph recall % |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama | 20 | 3.837 / 3.918 | 84.6 / 132.9 | 1.312 / 1.297 | 93.631 |
| Llama | 30 | 5.330 / 5.436 | 82.4 / 134.8 | 1.478 / 1.469 | 97.341 |
| Llama | 50 | 8.618 / 8.846 | 89.4 / 143.2 | 1.723 / 1.729 | 99.313 |
| Yi | 30 | 3.710 / 3.837 | 60.4 / 101.9 | 1.165 / 1.165 | 99.192 |

Changing the encoder preserves the graph. The raw graph IDs and distance
bits match between the two instrumented builds. The ordinary extension
does not expose that graph for MIPS. Its exported search graph and hub
tree hashes match both instrumented builds, and its SQ8 result IDs
match instrumented SQ8 on every ordinary setting. The Llama 30 build
cost rose about 2%. Peak RSS changes were small and inconsistent.

## P1 and P2. Improve SQ4 ordering and reduce the cost of encoding

For an indexed row with reconstruction error e, the expected squared
dot-product error is eᵀ E[qqᵀ] e. The earlier model retained the mean
direction and a diagonal covariance estimate. The new model adds the
leading seven covariance directions scaled by the square roots of their
eigenvalues. Subtract their diagonal contribution before regularizing
the remaining feature variance. The chosen loss is

    (0.5 μᵀe)² + Σᵣ (uᵣᵀe)² + 4 Σⱼ max(Cⱼⱼ − Σᵣ uᵣⱼ², 0) eⱼ².

The mean multiplier and diagonal penalty are empirical. They control
how far coordinate descent can move from nearest rounding to compensate
for error in other dimensions. The fit uses 4,063 Llama or 4,062 Yi
learn queries, evenly spaced. The fit uses no labels. The full learn
split and its labels separately drive normal graph and tree adaptation.
Clipping uses the same sample by original point ID across layouts, at
0.003 per tail. No extra per-vector metadata is needed at query time.

The [pilot](mips95.py) varied rank, diagonal penalty, mean multiplier,
clipping, and one or two rounding passes. Substituting the indexed rows
for the query sample gave 78.65% on Llama and 75.90% on Yi, versus
79.07% and 80.85% for ordinary SQ4 on those same tuning queries.
Use a representative query sample. The fixed-graph confirmation below
uses ε = .002 and width 150, three other seeds and 800 queries.

| Fit | Llama R@100 % | Yi R@100 % | Llama refit ms, scalar / grouped | Yi refit ms, scalar / grouped |
| --- | ---: | ---: | ---: | ---: |
| Ordinary SQ4 | 79.826 | 81.328 | — | — |
| Mean plus diagonal | 92.304 | 88.088 | 104.4 / 26.0 | 76.1 / 20.7 |
| Rank four | 94.943 | 89.394 | 111.7 / 31.2 | 84.4 / 25.5 |
| Rank eight | 95.135 | 89.623 | 128.2 / 43.2 | 95.5 / 33.8 |
| SQ8 | 96.052 | 91.586 | — | — |

The [encoder](../crates/rinnd-core/src/distance/affine/mips_fit.rs)
maintains the projected residual for each row through a single forward
coordinate pass. Eight independent rows share a loop over features,
with reusable scratch and one final packing step. Refit times are medians
of 12 measurements each, alternating order. They exclude learning the
moments and copying FP16 rows. Rust tests check packed bytes, padding
and means. The benchmark compares IDs and traversal counts from both
implementations and verifies the native fit against a NumPy replay.

## P3. Separate expansion work from reranking

The usual lifted distance contains a query-dependent offset. A
multiplicative radius changes the amount of search under positive
rescaling, even though exact inner-product rankings are unchanged.
The [experimental traversal](../crates/rinnd-core/src/search/greedy/visits.rs)
expands the best seed first, then takes up to four best vertices at a
time, prefetching their neighbors. It orders packed score and ID keys,
periodically selecting the best max(limit, width) candidates. A key
already behind that many other keys cannot enter either the final
shortlist or the remaining expansion budget. A separate Rust test checks
the result against an unpruned frontier. The cap controls expansions,
not the variable number of distinct neighbors scored.

At 264 expansions, 30-neighbor Llama scored 4,414 neighbors on average
with SQ4, compared with 4,355 for tuned SQ8 using the ordinary radius.
The speedup did not require scoring fewer neighbors. With SQ4 and the
same budget, groups of one, four and eight took 109.8, 108.1 and
106.5 µs. The choice of group size mattered less than the change in
traversal. SQ8 also benefited, reaching 95.59% in 117.7 µs with four.

On the 200 tuning queries, multiplying Llama queries by 0.5, 1 and 2
changed ordinary SQ4 rank-eight search at ε = .002 and width 150 from
391 to 274 to 261 mean expansions. Recall ranged from 94.54% to 96.83%.
At 264 expansions, width 200, it ranged from 94.96% to 95.35%. We
rescored against the original unscaled queries. Quantization, floating
point and tree routing can still change IDs. A cap does not guarantee
constant latency or recall.

## Transfer to high dimensions

The [transfer check](mips95_wide.py) reused the full 457,149 training
rows, 1,000 test queries, seed 14011 and 4,096 learn vectors from the
[previous wide study](wide-mips.md). Use one ordinary SQ8 progressive
build per dataset, without graph or tree adaptation, then refit search
codes on the fixed graph. Both widths are 200, with FP16 reranking.
The wide fit uses a randomized subspace of dimension 24 and three
power iterations to avoid a dense covariance matrix. The integrated
Rust fitter currently targets 8 to 512 dimensions. The raw graph,
search graph, tree and ordinary-setting result IDs for SQ4, mean-only
and SQ8 matched the earlier study. Sampled graph recall@30 was 57.909%
on LeMUR and 89.186% on MUVERA.

| Data | Rule | SQ4 % | Mean % | Rank eight % | SQ8 % | Rank eight mean ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LeMUR | ε = .01 | 46.543 | 47.851 | 47.889 | 47.927 | 3.004 |
| LeMUR | 5,120 expansions | 49.925 | 50.885 | 50.951 | 51.049 | 2.492 |
| MUVERA | ε = .01 | 73.778 | 73.830 | 73.820 | 73.722 | 2.421 |
| MUVERA | 576 expansions | 73.248 | 73.161 | 73.291 | 73.349 | 2.223 |

The ordinary-setting rank-eight gains over mean-only were +0.038 pp
[−0.109, +0.167] and −0.010 pp [−0.069, +0.051]. Rank eight raised
the time to refit codes from 0.622 to 1.131 s and 2.048 to 3.045 s,
respectively, before estimating moments. These measurements favor
the cheaper mean on LeMUR and ordinary SQ4 on MUVERA. The fixed
limits are near the earlier mean expansion counts. This single-seed,
one-pass comparison evaluates transfer at those operating points.
It does not establish a configuration reaching 95% on either dataset.

## Protocol

* Full [VIBE inputs](https://huggingface.co/datasets/vector-index-bench/vibe),
  256,921 and 187,843 indexed rows respectively, 128 dimensions.
  The [RINND adapter](https://github.com/vector-index-bench/vibe/blob/main/vibe/algorithms/rinnd/module.py)
  supplies the model for query adaptation, FP16 reranking and serial
  IDs-only queries. Use automatic construction (FP32 here), pruning
  multiplier 1.5, diversification probability 1, no extra entries.
* Use the existing permutation seed 20260930. The first 200 queries
  and graph seed 42 screen encoders, epsilon, norm and spread bounds,
  widths and expansion limits. The remaining 800 are the confirmation
  sample reused across stages. Encoder seeds were 17011, 17032, 17053.
  The [end-to-end study](mips95_confirmation.py) used 18013, 18034 and
  18057, rotating the order of three fresh processes per seed.
* Measure three shuffled passes per setting after 32 warmups per pass,
  timing the Python call through ID return. Verify repeated ID hashes.
  Collect counters in an untimed replay. Recompute negative inner
  products in FP64 and count unique IDs within 0.001 of the 100th
  distance. Reject missing, duplicate and out-of-range IDs.
* Sample the same 4,096 training rows per dataset with seed 100499
  and compute exhaustive FP64 squared L2 neighbors after lifting,
  excluding self. The [summary](summarize_mips95.py) validates matched
  inputs, graphs and queries. Mean latency pools equal-size runs.
  Bootstrap intervals resample query IDs 5,000 times after averaging
  across seeds for each query. They condition on the graphs and fitted
  model and do not cover parameter selection or machine timing noise.

## Reproduction

Start from 029db93 for the plain control. In each case point
`PYO3_PYTHON` at a Python environment with NumPy and h5py. The macOS
commands below put each extension in its own directory. Build the
ordinary control first, then build the experimental extension with
this study's changes. The original plain binary was built before the
benchmark-only changes were committed.

~~~sh
export PYO3_PYTHON="$(command -v python3)"
export RELEASE="$PWD/target/mips95/release" TRIAL="$PWD/target/mips95/trial"
mkdir -p "$RELEASE" "$TRIAL"
cargo rustc --release --locked -p rinnd -- -C link-arg=-undefined -C link-arg=dynamic_lookup
cp target/release/librinnd.dylib "$RELEASE/rinnd.so"
cargo rustc --release --locked -p rinnd --features bench-internals -- -C link-arg=-undefined -C link-arg=dynamic_lookup
cp target/release/librinnd.dylib "$TRIAL/rinnd.so"
VIBE=.data/vibe OUT=target/mips95/replay bash benchmarks/run_mips95.sh
~~~

The runner expects `llama-128-ip.hdf5` and `yi-128-ip.hdf5`, including
both learn arrays. For a single setting in the experimental build,
the API below uses one worker and one query. The limit persists on
that index until it is changed or restored. Set it once outside the
timed loop. The experiment ignores epsilon while the limit is active.

~~~python
index = rinnd.RINND(train, metric="mips", n_neighbors=30, n_jobs=1,
                    quantization="sq4", rerank_precision="float16", random_state=42,
                    query_sample=learn, query_neighbors=learn_neighbors,
                    query_sample_options={"sq4_rank": 8})
index.prepare()
index._mips_visits(264, 4)
ids = index.query_one_indices_quantized(q, k=100, epsilon=0.,
                                        candidate_width=200, rerank_width=200)
index._mips_bound("graph")
~~~

The wide transfer check is separate. Use the full files, or supply a
4,096-row sample using `--learn` as described in the
[wide MIPS study](wide-mips.md).

~~~sh
export PYTHONPATH="$TRIAL:$PWD/benchmarks" RAYON_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for name in lemur-2048 muvera-5120; do
    "$PYO3_PYTHON" benchmarks/mips95_wide.py ".data/vibe/cqadupstack-$name-ip.hdf5" \
        >"target/mips95/replay/wide-$name.json"
done
"$PYO3_PYTHON" benchmarks/summarize_mips95.py target/mips95/replay
~~~
