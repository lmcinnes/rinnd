# Recall-gated performance work

## Out-of-core search on CCNews

See the [rinnd-ooc guide](../crates/rinnd-ooc/README.md) for the Rust and
Python APIs. Start with the [native build](ooc_native.md) for end-to-end
results and the [DiskANN comparison](ooc_diskann.md) for warm and cold
search at 95% recall@10.

| Topic | Experiments |
|---|---|
| Disk-backed reranking | [PyNNDescent graph](ooc_rerank.md) · [Read depth](ooc_depths.md) · [Prototype and in-memory baselines](ooc_ccnews.md) · [FP32 mmap](ooc_mmap.md) |
| Traversal | [Prefetch, scoring and visited sets](ooc_traversal.md) · [Adaptive tracking](ooc_adaptive.md) |
| Native graph construction | [Partitioning](ooc_partition.md) · [Partitioning speed](ooc_partition_speed.md) · [Shard layouts](ooc_shard_layouts.md) · [Shard graphs](ooc_shard_graphs.md) · [Global merge](ooc_merge.md) |
| Locality and startup | [Routing samples and row order](ooc_bplus.md) · [Neighbor chains](ooc_chain.md) · [Prewarming](ooc_prewarm.md) |
| Partition-routed search | [Global comparison](ooc_routed.md) · [Shared FP32 rows](ooc_shared.md) · [Row order](ooc_shared_order.md) · [Cold graph and code reads](ooc_cold_search.md) · [Routed storage](ooc_routed_storage.md) |
| Input and distributed builds | [Storage adapters](ooc_sources.md) · [Dask and Ray](ooc_distributed.md) · [Worker routing and merge](ooc_shuffle.md) · [Shuffle memory](ooc_shuffle_memory.md) |
| Limited cache | [Cache budgets](ooc_cache_budget.md) · [Product quantization](ooc_pq.md) · [Paged 64-bit CSR](ooc_paged.md) · [Graph read depth](ooc_graph_depth.md) · [Batches and continuous refill](ooc_graph_refill.md) |

## In-memory RINND

This implementation establishes references and measurement tools for graph
construction and query optimizations.
Graph delivery and single-query throughput are separate workloads. The current
priority is full-corpus graph delivery, especially for large datasets; query timing
is not an adoption gate for lossless construction changes with identical graphs.

## Default decision (2026-12-15, candidate cap, striped ownership, Python defaults)

- **Build defaults.** `candidate_cap_multiplier` now defaults to 1.5 (Rust
  `NNDescentParams`/builder and Python), and striped vertex ownership is the
  default (`RINND_STRIPED_OWNERS=0` restores contiguous blocks). Interleaved
  `graph_bench` A/B on this branch's base (8 threads pinned to 8 cores, k=30,
  seeds 42/43/44, recall@30 against exact references for 2,000 rows), mean wall
  seconds:

  | dataset | before | cap 1.5 | striped | cap 1.5 + striped | recall@30 delta |
  |---|---|---|---|---|---|
  | yi-128-ip | 2.89 | 2.91 | 2.80 | 2.80 (-3.3%) | +0.0001 |
  | yandex-200-cosine | 21.09 | 21.21 | 21.02 | 21.14 (+0.3%) | +0.0001 |
  | imagenet-clip-512 | 42.50 | 38.23 | 33.12 | 30.55 (-28.1%) | +0.0006 |
  | arxiv-nomic-768 | 43.16 | 40.43 | 43.03 | 40.33 (-6.6%) | +0.0004 |
  | agnews-mxbai-1024 | 27.78 | 25.86 | 27.73 | 25.83 (-7.0%) | -0.0000 |

  Wall-time CIs were +-0.1-0.8%. Striped ownership leaves graphs identical;
  imagenet-clip (stored sorted by class) gains most because contiguous owner
  blocks left one thread applying most updates (imbalance 4.9 -> 1.1).
- **Cosine normalizing stays opt-in.** `normalize=True` gives the same
  distances (to float precision) and much faster builds on the dot-product
  paths (100K x 768 landmark-dino: 38.2 s -> 2.7 s), except that two all-zero
  vectors are at distance 1 rather than 0. `normalize` therefore still
  defaults to `False`, matching PyNNDescent and sparse input.
- **Quantized batches run in parallel.** `query()` and `query_quantized()` on
  SQ8/SQ4 (and MIPS) indexes search batches with rayon, one scratch per worker,
  instead of serially behind the index's mutex; results are identical (sq4,
  yahoo-minilm, 8 threads: 23K -> 112K queries/s).
- **Quantized width defaults rerank.** `candidate_width` and `rerank_width`
  default to `None`: no widths uses the index's `query()` widths, and a
  `candidate_width` alone reranks every candidate. Explicit zeros keep their
  previous meaning (`rerank_width=0` skips reranking).

## Benchmark tools

| Task | Tools |
| --- | --- |
| Generate exact training neighbors | [Ground truth](ground_truth.py) and [Euclidean workloads](euclidean_workloads.py) |
| Compare builds across seeds | [Build runner](build_comparison.py) and [paired summaries](summarize_builds.py) |
| Check recall and build features | [Recall benchmark](benchmark_recall.py) and [feature matrix](feature_matrix.py) |
| Compare progressive builds and single queries on VIBE | [Construction](progressive_vibe.py) and [serial search](single_query_vibe.py) |
| Run VIBE MIPS benchmarks | [Adapter instructions](vibe/README.md), [runner](run_mips_public.sh) and [summarizer](summarize_mips_public.py) |

The [earlier experiments](https://github.com/lmcinnes/rinnd/tree/b2e835f2a36dea3b309f8b83d689a82c3b20008a/benchmarks)
include the original sweep scripts and reports.

## Candidate sampling and update routing

**Keep the default sampler.** The [five additional VIBE datasets](https://github.com/lmcinnes/rinnd/blob/b2e835f2a36dea3b309f8b83d689a82c3b20008a/benchmarks/vibe-joins.md)
showed that the original CCNews and Yi result did not generalize. On GloVe
with SQ8, single pass lost 11.45 points of graph recall and 1.24 points
of query recall. The follow-up also compares register-tiled SQ8 joins,
skipping empty first-round work, hierarchical e-means and binary search.

On the two tuning datasets below, single-pass sampling reduced graph
construction time by 9.7–12.5% and searchable build time by 7.5–8.6%
across four comparisons. It improved sampled graph recall@30 on every
seed. Query recall@100 increased by 0.006–0.013 percentage points on
CCNews and fell by 0.010–0.078 points on Yi. These measurements
predate the SQ8 join changes.

The frequency cap was fastest on Yi SQ4 but lost 0.269 percentage
points of graph recall. Single-pass sampling was faster than the cap
on the other three comparisons.

### What the sampler changes

Each vertex gets two bounded lists. A row with `n` new candidates and
`o` old candidates proposes up to `n(n-1)/2 + n*o` pairs. With k = 30,
each list holds 30 points even when the progressive heap has 38 or 40
slots. By default, a new edge i → j that misses i's forward sample
remains new next round, even if i appeared in j's reverse sample. This
is particularly expensive when a large old list has filled up by then.

`single_pass_candidates=True` gives each new edge one sampling round.
Once both lists are built it clears the new flags in bulk. All heap
entries survive and can still be old partners. Successful insertions
start the next round. This also removes the row scans used to decide
which flags to keep. For a uniform forward priority `u`, use
`(1 - u) / 2` for the reverse offer, on both old and new lists. Smaller
keys win. A point can have many chances to enter other lists as a
forward candidate but has only its own heap's worth of reverse offers.
The complementary draw gives a weak forward offer a strong reverse
offer without computing global frequencies.

Single-pass sampling changes when short SQ8 builds switch to float32.
Below 512 features both SQ8 and SQ4 now switch after at most two rounds
with this option. For SQ8, the float rounds use half the usual candidate
limit, rounded up. This reduces the cost of scoring many new edges
with float32 distances. SQ4 keeps the full candidate width and marks
up to three closest rescored edges per row new for the first float join.
This restores opportunities for exact refinement that the missed edges
would otherwise have supplied. Neither change extends the iteration budget.
At 512 features and above the precision schedule is unchanged. The sampler is experimental and
off by default.

`candidate_cap_multiplier=1.5` is the existing frequency cap. It counts
potential new-list occurrences and samples frequent points with a
deterministic hash. Counting and hashing cost time even on rows where
little work is removed. The measurements below use the two methods
separately. The opt-in Rust `blocked-candidates` builder supports
single-pass sampling and ignores the frequency cap.

### Candidate comparison

Release extension, Apple M2 Max, eight workers, k = 30, seeds 42, 73 and
101. We rotated strategy order across seeds within each precision on
both full [VIBE datasets](https://huggingface.co/datasets/vector-index-bench/vibe).
All arms used the lossless routing below. Times and counts are medians,
recalls are means. Graph time sums the instrumented build stages.
Wall time includes search preparation and encoding. Each run searched
all 1,000 test queries with SQ4, float32 reranking, epsilon 0.01 and
candidate and rerank widths both set to 200 on CCNews or 400 on Yi.
Yi used the supplied learn set. A hit is within 0.001 of the supplied
100th distance or better. `join_pairs` is an upper bound before skipping
self matches. Records count writes to update buckets, excluding leaf
initialization. See [the construction method](#method) for further details.

Graph recall is the primary quality check. For each dataset we sampled
8,192 training rows uniformly without replacement (seed 37139). We
computed exact top-30 neighbors against **all** training rows in float64,
excluding self, and averaged the fraction of IDs recovered. CCNews uses
normalized cosine. For Yi we rebuilt the internal 129-dimensional graph
using the same float32 augmentation and compared against exact neighbors
in that Euclidean space. Its query recall measures the separate MIPS
task on the original 128 features. The graph-only builds for recall ran
separately from the timers. We checked that per-iteration pair counts,
queued records and successful insertions matched the timed builds.
The graph column below is from the 8,192-row comparisons. Smaller pilot
samples and the searchable runner's optional graph sample are excluded.

| Dataset | Sampling | Graph R@30 | Pairs (M) | Records (M) | Graph (s) | Wall (s) | Query R@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CCNews SQ4 | Default | 0.98015 | 1296.6 | 449.6 | 11.246 | 14.850 | 0.98058 |
| CCNews SQ4 | Single pass | 0.98092 | 1085.0 | 291.3 | 10.104 | 13.570 | 0.98064 |
| CCNews SQ4 | Cap 1.5 | 0.98100 | 1110.4 | 305.4 | 10.450 | 13.961 | 0.98027 |
| CCNews SQ8 | Default | 0.97921 | 1187.2 | 414.9 | 13.432 | 16.944 | 0.98035 |
| CCNews SQ8 | Single pass | 0.98009 | 995.0 | 269.5 | 12.123 | 15.631 | 0.98048 |
| CCNews SQ8 | Cap 1.5 | 0.98000 | 1020.3 | 284.0 | 12.360 | 15.889 | 0.98056 |
| Yi SQ4 | Default | 0.99095 | 361.4 | 123.7 | 2.784 | 4.171 | 0.97145 |
| Yi SQ4 | Single pass | 0.99134 | 300.0 | 91.0 | 2.476 | 3.848 | 0.97135 |
| Yi SQ4 | Cap 1.5 | 0.98826 | 275.9 | 76.3 | 2.383 | 3.675 | 0.97102 |
| Yi SQ8 | Default | 0.92352 | 400.4 | 121.9 | 2.536 | 3.950 | 0.97144 |
| Yi SQ8 | Single pass | 0.96945 | 259.3 | 71.6 | 2.219 | 3.654 | 0.97066 |
| Yi SQ8 | Cap 1.5 | 0.92230 | 320.7 | 79.9 | 2.441 | 3.762 | 0.97032 |

The following differences are relative to default sampling in percentage
points. We averaged each sampled row's paired recall differences across
build seeds before estimating the standard error over rows, with a
finite population correction. The normal 95% intervals describe sampling
uncertainty conditional on these three builds. They do not measure
variation across new seeds, CPUs or datasets. We used these two datasets
for tuning. The last column gives the range of the three seed means.

| Dataset | Sampling | Mean delta (pp) | 95% interval (pp) | Per-seed range (pp) |
| --- | --- | ---: | ---: | ---: |
| CCNews SQ4 | Single pass | +0.076 | [+0.040, +0.113] | +0.060 to +0.109 |
| CCNews SQ4 | Cap 1.5 | +0.085 | [+0.047, +0.122] | +0.076 to +0.096 |
| CCNews SQ8 | Single pass | +0.088 | [+0.051, +0.125] | +0.056 to +0.139 |
| CCNews SQ8 | Cap 1.5 | +0.078 | [+0.040, +0.116] | +0.040 to +0.108 |
| Yi SQ4 | Single pass | +0.039 | [+0.015, +0.062] | +0.027 to +0.055 |
| Yi SQ4 | Cap 1.5 | -0.269 | [-0.295, -0.243] | -0.327 to -0.228 |
| Yi SQ8 | Single pass | +4.594 | [+4.434, +4.753] | +4.565 to +4.642 |
| Yi SQ8 | Cap 1.5 | -0.121 | [-0.151, -0.092] | -0.151 to -0.102 |

### Effect of the precision switch

In a separate Yi comparison, just clearing flags and favoring reverse
offers reduced sampled SQ8 graph recall by 0.212 percentage points with
the original convergence schedule. Switching to float after two rounds
with the full candidate budget raised recall from 92.35% to 98.36%,
but the searchable build took 3.5% longer despite 26% fewer candidate
pairs. Halving the float candidate limit retained a 4.594-point
improvement over default sampling. The SQ8 result in the table
includes **both** the sampler and this change in refinement. For SQ4, restarting two neighbors gave a 0.045-point loss.
Restarting three gave a 0.039-point gain. All differences use the
same sampled rows.

### Where candidate work disappears

On CCNews SQ4 the first iteration still had 215.5M candidate pairs.
The second had 460.6M versus 458.9M by default. The largest reductions
came in rounds three (433.4M → 318.6M) and four (156.5M → 73.5M).
All three builds finished in seven rounds versus eight. Median successful
heap insertions fell only from 26.01M to 25.91M.

A separate squared-L2 diagnostic on the first 20,000 normalized CCNews
rows (seed 42) sorted the unordered pairs within each iteration.
On SQ4 the total candidate slots fell from 45.51M to 36.75M, while the
sum of per-round distinct non-self pairs fell from 24.29M to 22.30M.
About 77% of the net reduction was repeated pairs or self matches.
SQ8 showed the same proportion. These counts compare totals, since
the two algorithms can choose different pairs. To reproduce, build
`graph_bench` with `--features bench-internals` and set
`RINND_DISTINCT_PAIRS=1`. Sorting is expensive and was disabled for
all timing runs.

Several cheaper-looking sampling rules fared worse in a 60k-row CCNews
SQ4 pilot. Removing overlap between old and new lists saved about 4% of
pairs, while retiring an edge if either direction was sampled saved 9%.
Shrinking the old partner budget by half the number of new candidates
saved 20% but lost 0.51 percentage points of sampled graph recall.
Ranking by closeness in both lists while retiring missed edges lost
0.68 points. These one-seed pilot comparisons used 2,048 sampled rows
and exact neighbors within the prefix.

### Lossless routing

The default now checks each endpoint against the root distance already
loaded for the block. A distance greater than or equal to the current
root cannot become eligible as the root only decreases during replay.
A record names the target first and stores the complemented other ID
for a single push. Two eligible endpoints
with one owner share a record. Application keeps producer order and
rechecks the current root and membership. Wide heaps use a vectorizable
equality reduction for membership. The optional packed local-join format
keeps its two-sided replay. The Rust builder's `.one_sided_updates(false)`
and `RINND_ONE_SIDED=0` in `graph_bench` disable directed routing.

In a separate paired experiment we compared the previous default with
the new routing and membership check, alternating order across the same
three seeds. Search graph fingerprints, query IDs and per-iteration
insertion counts matched in all 12 pairs. CCNews also matched every
neighbor ID and distance bit. The MIPS API exposes no neighbor graph.

| Dataset and build | Records (millions) | Application (s) | Searchable wall (s) |
| --- | ---: | ---: | ---: |
| CCNews SQ4 | 607.8 → 449.6 | 1.680 → 1.116 | 15.341 → 14.820 |
| CCNews SQ8 | 561.4 → 414.9 | 1.724 → 1.207 | 17.508 → 16.974 |
| Yi SQ4 | 170.2 → 123.7 | 0.560 → 0.320 | 4.591 → 4.312 |
| Yi SQ8 | 169.2 → 121.9 | 0.601 → 0.363 | 4.277 → 3.988 |

Checking for already resident neighbors during generation proved costly.
In a one-seed 60k-row CCNews squared-L2 screen, checking both endpoints
cut SQ4 records from 49.6M to 15.5M yet raised generation plus application
from 0.642 to 0.722 s. SQ8 rose from 0.828 to 0.946 s. These timings
used separate records for eligible endpoints. The resident check was
discarded.

### Reproducing the comparisons

Use the same release extension and dependencies as in the [SQ4 benchmark](#reproduce).

```sh
python benchmarks/progressive_vibe.py .data/vibe/ccnews-nomic-768-normalized.hdf5 --sampling default single-pass capped --runs 1
python benchmarks/progressive_vibe.py .data/vibe/yi-128-ip.hdf5 --learn --cw 400 --rw 400 --sampling default single-pass capped --runs 1
python benchmarks/progressive_vibe.py .data/vibe/ccnews-nomic-768-normalized.hdf5 --graph-only --sampling default single-pass capped --sample 8192 --sample-seed 37139 --graph-hits
python benchmarks/progressive_vibe.py .data/vibe/yi-128-ip.hdf5 --graph-only --sampling default single-pass capped --sample 8192 --sample-seed 37139 --graph-hits
```

`--graph-hits` includes sampled per-row hits in the JSON lines and prints
paired recall differences and row-sampling intervals to stderr. On IP
files use `--graph-only` for the internal augmented graph and a separate
searchable run for inner-product query recall.

For a lossless comparison, omit `--sampling` and supply
`--baseline-extension /path/to/previous/rinnd.so`. The runner loads
both extensions, alternating their order, and fails on a different
insertion history, graph fingerprint, query fingerprint or recall.
The earlier extension needs SQ4 build support. Rust `graph_bench`
accepts `RINND_SINGLE_PASS=1` and `RINND_CANDIDATE_CAP=1.5`.

## Packed SQ4 progressive construction

On the [VIBE datasets](https://huggingface.co/datasets/vector-index-bench/vibe)
tested here, SQ4 helped the wide CCNews build. Forced SQ8 was the fastest
on the shorter Yi vectors. SQ4 is opt-in. The automatic policy is unchanged.

### Method

Release build on Apple M2 Max, 64 GiB, eight Rayon workers, k = 30.
Each mode built a fresh index with seeds 42, 73 and 101, reversing the order
on the middle seed. Wall time covers the Python constructor, including search
preparation and encoding for searchable indexes. File loading, truth generation,
graph export and scoring are outside the timers. Times are medians across
seeds. Recall is the mean across seeds.

The CCNews run used all 495,328 training rows, 768 features and direct
normalized cosine. Graph recall measures the overlap with exact top-30
training IDs for a fixed sample of 1,024 training rows against the full
corpus, excluding self. Yi used all 187,843 rows and the supplied learn
queries and IDs for MIPS adaptation. Its 128 features become 129 after
augmentation. The internal augmented graph has a different metric, so
only query recall is reported for Yi.

| Dataset and build | Graph-only wall | Searchable wall | Graph recall@30 | Query recall@100 | Single-query QPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| CCNews SQ8 (auto) | 14.16 s | 17.16 s | 0.97688 | 0.98035 | 3,776 |
| CCNews SQ4 | 12.43 s | 15.54 s | 0.97762 | 0.98058 | 3,754 |
| Yi auto (float distances) | — | 5.41 s | — | 0.97113 | 1,627 |
| Yi SQ8 | — | 4.36 s | — | 0.97144 | 1,659 |
| Yi SQ4 | — | 4.70 s | — | 0.97145 | 1,649 |

For all rows the search index used SQ4 and float32 reranking. At epsilon
0.01 both widths were 200 on CCNews and 400 on Yi. Each trial warmed up
on 64 queries, then timed three passes of all 1,000 test queries, one at
a time through Python. QPS is the median of the per-seed medians. A hit
has distance on the original data within 0.001 of the supplied 100th
distance or better. At epsilon 0.05 CCNews recall was 0.99521 for SQ8
builds and 0.99540 for SQ4 builds. These are local comparisons at fixed
settings. The results give no clear evidence of a search speedup.

### Where the time goes

SQ4 reduced graph-only wall time by 12.2% and searchable-index wall time
by 9.4% on CCNews. All three paired builds were faster in both workloads.
For Yi, SQ4 beat the automatic policy by 13.0% and took 7.8% longer than
forced SQ8. These percentages compare the medians of the unrounded timings.

On CCNews the SQ4 search-ready builds spent a median 5.10 s generating
updates versus 6.97 s for SQ8. Application rose to 2.14 s from 1.93 s.
The SQ4 heap keeps 40 entries versus 38 for SQ8 at k = 30. Both cap local
join candidates at 30. On a preliminary single-seed squared-L2 graph run
on the same normalized data, widening SQ4 from 38 to 40 to 45 increased
sampled graph recall from 0.9772 to 0.9797 to 0.9829 while time rose from
11.83 to 12.45 to 13.90 s. This screen used a separate 768-row sample.

The SQ4 scorer uses two signed weight planes per point. It centers the
query on the mean decoded row and compensates for candidate quantization
error along the direction from the center to that candidate. Estimating the
query at their midpoint for this correction leaves a first-order dot error
of `(p - (mean + q)/2) · (decoded_q - q)` before rounding the weights.
The correction is precomputed once per row. On shorter rows the switch to
float32 after at most two iterations preserves more new edges for refinement.

The CCNews construction buffers for codes, signed weights and row records
fell from 768.7 to 578.5 MB. For Yi, 64-byte padding makes both modes use
75.9 MB. These figures exclude the wider heaps and are not peak RSS.
The Arm SQ4 kernel uses SDOT when available. SQ8 used the existing portable
loop here. The relative costs of nibble unpacking, dot products and memory
traffic can change on AVX2 or AVX-512 VNNI machines. Repeat the comparison
on the target CPU before choosing a policy. These two datasets were also
used for tuning, so the three seeds measure run variation on those datasets.

### Reproduce

Build and install the release extension from this checkout. Install
`numpy` and `h5py` in the same environment and place the two HDF5 files
under `.data/vibe/`. Each JSON line includes timings and the measured
construction precision. The runner also accepts independent `--cw` and
`--rw` search widths.

```sh
python benchmarks/progressive_vibe.py .data/vibe/ccnews-nomic-768-normalized.hdf5 --graph-only
python benchmarks/progressive_vibe.py .data/vibe/ccnews-nomic-768-normalized.hdf5 --eps 0.01 0.05
python benchmarks/progressive_vibe.py .data/vibe/yi-128-ip.hdf5 --learn --modes auto sq8 sq4 --cw 400 --rw 400
```

For squared-L2 raw dumps, the Rust `graph_bench` example accepts
`RINND_PROGRESSIVE=sq4` or `sq8` in addition to `auto`, `1` and `0`.

## Sparse input vs pynndescent (2026-12-15)

**These results are invalid and await a rerun.** rinnd was built with
`n_neighbors=14` against pynndescent's 15. pynndescent keeps 15 neighbours
internally, so it had a wider NN-descent heap, a larger forest leaf size and
a search graph built from 15 neighbours. The script now builds rinnd with 15
and keeps the first 14. In a newsgroups probe at that setting, rinnd's graph
recall@14 was 0.8859 (pynndescent 0.8816) and its recall@90 was 0.8578
(pynndescent 0.8578). The timings and recalls below are from the old
setting.

`sparse_vs_pynndescent.py` times scipy sparse input at openTSNE's settings for 90
neighbours (perplexity 30).
- Build settings: a 15-NN graph (14 for rinnd, which excludes the point itself),
  `n_trees = 5 + round(sqrt(n)/20)`, `n_iters = max(5, round(log2 n))`,
  `max_candidates = 60`.
- Query: every point for 91 neighbours, at epsilon 0.1 unless stated.
- Recall@90 counts a returned neighbour when its exact distance is at most the
  exact 90th-neighbour distance. Graph recall@14 does the same for the build's
  graph against the exact 14th neighbour, excluding the point itself. Both are
  measured on 2000 sampled points.
- Machine: M1 Pro, 8 threads, rinnd 0.5.2 at 4411fe4, pynndescent 0.8.0.
- Repeats: two interleaved repeats, shown as ranges. Both libraries are
  deterministic for a fixed seed and thread count, and the recalls were
  identical across repeats.
- pynndescent's numba warm-up (a first call on 2000 rows) took 9.7–10.1 s. It is
  excluded from the timings.
- Load: the 1-minute load average before and after each run was 2.9–12.3. It
  counts the benchmark's own threads. The 5-minute average reached 18.4 during
  the second power-law cosine repeat at epsilon 0.15. That run's time is within
  1% of the first repeat's.
- pynndescent was not rerun on the power-law matrix, where one query takes about
  an hour. Its rows come from an earlier run on this machine the same day, with
  the same data, settings and pynndescent install. Its recalls are deterministic.
  Its timings are from that run, at load 2.5–22.

| data | method | build s | query s | recall@90 | graph recall@14 |
|---|---|---|---|---|---|
| 20 Newsgroups TF-IDF, 18,846 × 130,107, 2.9M nnz, cosine | rinnd sparse | 4.54–4.80 | 6.25–6.92 | 0.8457 | 0.8693 |
| | rinnd sparse, eps 0.05 / 0.15 / 0.2 | 4.54–4.80 | 4.19–4.37 / 8.67–9.00 / 11.15–11.32 | 0.7954 / 0.8776 / 0.8983 | |
| | pynndescent | 7.32–7.37 | 62.47–62.83 | 0.8578 | 0.8816 |
| MNIST 70,000 × 784 as CSR, 10.5M nnz, euclidean | rinnd sparse | 4.77–4.83 | 4.02–4.03 | 0.9940 | 0.9928 |
| | rinnd sparse, eps 0.15 | 4.77–4.83 | 5.25–5.26 | 0.9983 | |
| | rinnd dense | 1.15–1.17 | 3.52–3.68 | 0.9944 | 0.9972 |
| | rinnd dense, eps 0.15 | 1.15–1.17 | 4.52–4.54 | 0.9983 | |
| | pynndescent | 7.33 | 38.23–39.26 | 0.9948 | 0.9953 |
| power-law counts, 200,000 × 20,000, 24.4M nnz, cosine | rinnd sparse | 49.0–50.3 | 424–433 | 0.9416 | 0.6748 |
| | rinnd sparse, eps 0.05 / 0.15 | 49.0–50.3 | 112–117 / 1078–1085 | 0.8342 / 0.9768 | |
| | pynndescent (earlier run) | 67–83 | 3379–3841 | 0.950 | not measured |
| same, euclidean | rinnd sparse | 43.8–43.9 | 132 | 0.4520 | 0.4669 |
| | rinnd sparse, eps 0.15 | 43.8–43.9 | 245 | 0.4809 | |
| | pynndescent (earlier run) | 76–77 | 1209–1231 | 0.466 | not measured |

At epsilon 0.1, rinnd's sparse queries take 7.8–10.1× less time than
pynndescent's, and its builds 1.3–1.8× less.

Recall@90 at epsilon 0.1 is 0.1–1.4 points below pynndescent's:

| data | rinnd | pynndescent |
|---|---|---|
| newsgroups | 0.846 | 0.858 |
| power-law cosine | 0.942 | 0.950 |
| power-law euclidean | 0.452 | 0.466 |
| MNIST | 0.994 | 0.995 |

Epsilon 0.15 passes pynndescent's recall:
- on newsgroups (0.878), in 13.2–13.8 s in total against 69.8–70.2 s;
- on power-law cosine (0.977), in 1127–1136 s against 3450–3920 s.

The sparse path follows pynndescent 0.8 in:
- NN-descent candidates (`max_candidates` as given);
- the search bound `(1 + epsilon) · top`;
- seeding (tree-leaf points, topped up with random points to
  `min(k, n_neighbors + 1)`);
- the hub search tree.

The same epsilon therefore searches as far as in pynndescent. On power-law
cosine, epsilon 0.1 now takes 424–433 s for 0.942 recall. Before these changes
it took 115–132 s for 0.827.

The remaining recall gap follows the graphs. On newsgroups, rinnd's graph recall
is 0.869 against pynndescent's 0.882; the cause has not been isolated. The sparse
MNIST graph (0.993) is also below the dense one (0.997). This was not
investigated.

The power-law matrix is synthetic (`powerlaw_counts`: 60 cell types, power-law
gene popularity, log-normal library sizes, log1p counts). Euclidean distance on
it is near-uniform, so both libraries have low recall there.

### Dense regression

The dense changes on this branch follow pynndescent 0.8 in:
- seeding;
- hub-tree planes;
- which metrics get angular trees;
- default `n_iters`;
- `max_candidates` as given;
- a search-tree leaf size of 30.

They were checked against the base commit 49d948e on two datasets:
- MNIST: 60,000 × 784 with 10,000 held-out queries;
- mouse250k: 240,000 × 50 with 10,000 queries.

The runs built a 14-NN graph and queried for 91 neighbours at epsilon 0.1. Each
cell gives the median of 4 ABBA rounds (8 threads, load 3.3–9.1). Recalls and
output hashes were identical across rounds.

| settings | data | graph s, base → branch | query s | graph recall@14 | query recall@90 |
|---|---|---|---|---|---|
| defaults | MNIST | 0.724 → 0.641 | 0.524 → 0.528 | 0.9922 → 0.9922 | 0.9886 → 0.9885 |
| defaults | mouse250k | 1.674 → 1.583 | 0.263 → 0.267 | 0.9432 → 0.9432 | 0.9761 → 0.9760 |
| openTSNE's (`max_candidates=60`) | MNIST | 0.671 → 0.762 | 0.517 → 0.513 | 0.9942 → 0.9971 | 0.9889 → 0.9890 |
| openTSNE's (`max_candidates=60`) | mouse250k | 2.444 → 2.684 | 0.280 → 0.279 | 0.9705 → 0.9858 | 0.9782 → 0.9786 |

Query time and recall are unchanged within noise. With an explicit
`max_candidates=60`, builds take 10–14% longer and graph recall@14 rises by
0.3–1.5 points. Before this branch, candidates were capped at `n_neighbors`
(14).

## Leaf-join update routing (2026-12-01)

The last part of lmcinnes/pynndescent#309, for the RP-forest leaf join, which
initializes the graph (12-20% of a build):

- **Owner buckets (always on).** Each producer thread writes its leaf updates
  into per-owner buckets (reused across leaf blocks), so an owner reads only the
  updates for its vertices; before, every owner scanned every thread's updates.
- **One-sided leaf updates** (with `one_sided_updates`). A leaf update only goes
  to the endpoints whose threshold it beats, written `(target, !other, d)`.

Both keep each vertex's updates in producer order, so graphs are identical
(tested against the ordered reference at 1-8 threads, and one-sided on/off for
exact and progressive builds; byte-identical output on yi and imagenet; recall
deltas exactly 0).

Interleaved A/B of the binaries before and after (8 threads, 3 seeds x 2
replicates). The host was heavily loaded (load average 15-18), with occasional
3-5 s spikes, so paired medians are reported rather than mean ± CI:

| dataset | default flags: leaf init | default flags: wall | cap 1.5 + one-sided + striped: leaf init | cap 1.5 + one-sided + striped: wall |
|---|---|---|---|---|
| yi | 0.63 → 0.56 s (-12.0%) | -1.9% | 0.56 → 0.50 s (-10.7%) | -1.7% |
| yandex | 3.76 → 3.21 s (-14.7%) | -1.9% | 3.36 → 2.98 s (-11.3%) | -1.6% |
| imagenet-clip | 5.50 → 5.46 s (-0.9%) | +0.6% | 4.63 → 4.17 s (-10.1%) | -0.7% |
| arxiv | 5.90 → 5.24 s (-11.1%) | -2.2% | 5.27 → 4.93 s (-6.8%) | -0.6% |
| agnews | 3.60 → 3.33 s (-7.9%) | -0.5% | 3.29 → 3.13 s (-4.5%) | -0.5% |

Leaf init was faster in 58 of 60 paired runs. With contiguous block ownership on
class-sorted imagenet, leaf updates already mostly stay within one owner, so
bucketing alone gains nothing there. Whole-build effects are about 0.5-2%,
within this run's noise on the larger datasets.

## Striped vertex ownership (2026-12-01; default since 2026-12-15)

Update application and leaf-join application are done by the thread owning
each destination vertex. Ownership was contiguous blocks of n / threads ids.
NN-descent generates updates from 16,384 consecutive rows at a time, so on data
whose order groups similar points the updates of a round land almost entirely
in one block and one thread applies them. imagenet-clip is stored sorted by
class: 70.6% of exact neighbours lie in the same eighth of the id range (12.5%
random; yi 22%, the other VIBE sets 12.4-12.6%), and update application cost
24 ns per record against 5-7 ns on the other datasets.

`RINND_STRIPED_OWNERS=1` deals out stripes of 64 consecutive vertices to threads
by a multiplicative hash (as lmcinnes/pynndescent#309), for both update and leaf
application. Each vertex still receives its updates in producer order, so the
graph is identical (tested; output graphs byte-identical on yi and imagenet,
recall deltas exactly 0 on all datasets). `NNDescentStats::apply_imbalance`
records, per iteration, the busiest owner's update records over the mean.

Same protocol as below (8 threads, interleaved, 3 seeds x 2 replicates, paired
95% CIs); the host was busier than for the cap runs, so baselines are 4-7%
slower. Mean wall seconds and paired deltas:

| dataset | baseline | striped | cap 1.5 + one-sided | cap 1.5 + one-sided + striped | imbalance (base → striped) |
|---|---|---|---|---|---|
| yi | 3.71 | 3.34 (-10.1%) | 3.06 (-17.6%) | 2.84 (**-23.6%**) | 1.53 → 1.05 |
| yandex | 26.76 | 25.99 (-2.9%) | 24.41 (-8.8%) | 24.01 (**-10.3%**) | 1.04 → 1.03 |
| imagenet-clip | 54.76 | 38.09 (**-30.4%**) | 43.57 (-20.4%) | 33.10 (**-39.6%**) | 4.62 → 1.07 |
| arxiv | 50.13 | 48.83 (-2.6%) | 44.90 (-10.4%) | 44.10 (**-12.0%**) | 1.08 → 1.07 |
| agnews | 31.73 | 30.91 (-2.6%) | 28.36 (-10.6%) | 27.87 (**-12.1%**) | 1.07 → 1.06 |

CIs were ±0.2-0.6%. On imagenet update application fell 21.6 → 5.9 s (3.6 s
with the cap and one-sided updates). Leaf initialization was 9-16% faster on
every dataset (imagenet 5.44 → 4.58 s, yandex 3.76 → 3.35 s), including those
without id locality. Striped ownership writes more update records where ids are
local (yi +4.7%, imagenet +48%): a two-sided update whose endpoints shared a
block was written once, and now usually goes to two owners. Even so, imagenet's
application time fell by 73%; the other datasets write the same records. It is
lossless and was faster everywhere; recommendation: make it the default
together with the candidate cap and one-sided updates.

## Candidate cap and one-sided updates (2026-12-01)

Since 2026-12-15 dense builds default to a cap of 1.5, as pynndescent's do
(`DEFAULT_CANDIDATE_CAP_MULTIPLIER`); sparse builds stay uncapped, as in
pynndescent. `graph_bench` follows the builder default unless
`RINND_CANDIDATE_CAP` is set.

This earlier experiment ported two build changes from lmcinnes/pynndescent#309.
Both were off by default at the time. The current default enables one-sided
updates as described in [the newer measurements](#candidate-sampling-and-update-routing).

- **Candidate cap** (`NNDescentParams::candidate_cap_multiplier`, builder
  `.candidate_cap_multiplier(m)`, `RINND_CANDIDATE_CAP` in `graph_bench`). Each
  iteration counts how many new-candidate lists each point could enter; a point
  in more than `m * max_candidates` lists is kept in each with probability
  `cap / occurrences` (hashed, so all passes agree), and dropped occurrences lose
  their new flag. Applies to the sequential, parallel and active candidate
  builders, not to the opt-in `blocked-candidates` builder.
- **One-sided updates** (`NNDescentParams::one_sided_updates`,
  `.one_sided_updates(true)`, `RINND_ONE_SIDED=1`). A local-join update is only
  bucketed for the endpoints whose heap threshold it beats; one-sided records are
  stored as `(target, !other)`. Heaps reject `d >= threshold` and thresholds only
  fall before application, so the graph is identical (tested; recall deltas were
  exactly 0 on all datasets). The `packed-updates` format stays two-sided.

`NNDescentStats` now records per-iteration `join_pairs` and `emitted_updates`, and
`CandidateBuildStats::occurrence_seconds`; with `bench-internals` and
`RINND_DISTINCT_PAIRS=1`, `distinct_join_pairs`.

Measurement: `graph_bench`, k=30, default forest, 8 threads pinned to 8 cores of
a shared 64-core host, arms interleaved per seed, seeds 42/43/44 x 2 replicates.
Recall against exact k=30 neighbours of 2,000 sampled rows (seed 20260930) of the
full VIBE `train` set (cosine/normalized sets L2-normalized; yi built as a
euclidean graph). Paired deltas vs baseline, mean ± 95% CI (n=6). imagenet,
arxiv and agnews use the progressive (sq8) path.

| dataset (n x d) | base wall s | cap 1.0 | cap 1.5 | cap 2.0 | cap 3.0 | one-sided | cap 1.5 + one-sided |
|---|---|---|---|---|---|---|---|
| yi 188K x 128 | 3.46 | -19.4% | -11.9% | -5.9% | -0.7% | -7.3% | **-17.8%** |
| yandex 1M x 200 | 25.3 | -9.7% | -4.3% | -1.1% | +1.0% | -4.9% | **-8.7%** |
| imagenet-clip 1.28M x 512 | 52.9 | -18.9% | -12.6% | -8.2% | -3.2% | -10.6% | **-20.8%** |
| arxiv 1.34M x 768 | 47.8 | -12.5% | -7.2% | -3.5% | -0.2% | -3.9% | **-10.4%** |
| agnews 769K x 1024 | 30.5 | -13.6% | -7.6% | -3.5% | +0.0% | -3.4% | **-10.3%** |
| recall@30 delta (range) | | -0.0003..-0.0026 | -0.0000..+0.0008 | +0.0003..+0.0010 | -0.0003..+0.0007 | 0 exactly | -0.0000..+0.0008 |

Wall-time CIs were ±0.1-0.5%. At cap 1.5 local-join pairs fell 7-17% and emitted
update records 16-29%; with one-sided updates as well, records fell 38-50%.
Iteration counts were unchanged except arxiv, which converged in 7 instead of 8
iterations with the cap. Counting occurrences cost 0.03-0.25 s per build. On yi,
49% of local-join pairs repeated a pair joined elsewhere in the same iteration
(59% in iteration 2); cap 1.5 removed 45.3M pairs but only 6.7M distinct ones,
so about 85% of the removed work was duplicate.

Cap 1.0 is fastest but loses 0.001-0.003 recall@30 on four of five datasets; cap
1.5 (PyNNDescent's default) is faster everywhere with equal or better recall, and
one-sided updates are a lossless 3-11% on their own. Recommendation: cap 1.5 plus
one-sided updates as the default, pending a decision; search QPS was not
measured.

## Current default decision (2026-11-28, progressive builds, SQ8 forests, hub search trees)

Three changes, each screened with interleaved A/Bs (graph builds with `graph_bench`
at 8 threads on 4 cores; searches with VIBE's `dev/explore_rinnd.py`, single-thread
QPS at 0.95 recall@100, 5000 queries, two replicates):

- **Progressive builds.** From 512 features (euclidean metrics, normalized cosine)
  the leaf join and first NN-descent iterations run on 8-bit codes with 1.25x wider
  heaps, then every entry is re-scored exactly. Builds of VIBE datasets took 18-39%
  less time than the previous release (arxiv 87 -> 57 s, gooaq 143 -> 91 s, agnews
  138 -> 85 s, landmark 52 -> 32 s) at unchanged search QPS (-1.7% to +3.3%).
  On 500K x 4096 (8 trees) the build took 83 -> 31 s, graph recall@30 0.9971 -> 0.9977.
- **SQ8 forests.** The breadth-first forest splits 8-bit codes (one code row
  against four trees' int8 weights) in progressive builds and from 128 features in
  any build. Forest time fell 37-53% at 128-384 features and 66-76% at 768-4096,
  with graph recall within +-0.002. Since 2026-12-15 only progressive builds
  split codes, as pynndescent's do, so builds at 128-511 features no longer get
  the faster forest.
- **Hub search trees.** Searches start from a single tree that `prepare()` builds
  from the k-NN graph (pynndescent's hub tree, 48-point leaves); the build keeps
  only forest leaves, and `search_tree`/`n_search_trees` are gone (API break).
  Against the first construction tree, on the same graph: yahoo +6.6%, imagenet-clip
  +4.2%, landmark +1.9%, arxiv +5.7%, gooaq +10.0%, agnews +9.4%; with query samples
  (the tree only sets the layout): yandex -0.1%, imagenet-align +0.8%, yi +0.4%.
  Building the tree adds 0.5-1.7 s at 0.7-1.3M points. A random projection tree
  with the same leaves searched as fast (within +-1%), so the gain comes from
  choosing the leaf size apart from construction; leaves of 32 and 48 points
  beat 64 by 1.2% and 2.1% on average, and 96 was slower on 3 of 4 datasets.

Run-to-run drift of single explore runs was +-3-5%, so only interleaved,
replicated comparisons were used. 192 core and 57 Python tests pass.

## Default decision (2026-10-16, hybrid forest for search indexes)

Search-capable indexes now build their forest with the hybrid builder (Python
`tree_build_strategy="auto"`), keeping the first `n_search_trees` trees as query
trees, and both breadth-first builders force splits instead of leaving oversized
leaves ([Hybrid forest for search-capable indexes](#hybrid-forest-for-search-capable-indexes-2026-10-16)).
This is not output-exact against the previous default; it was approved on
2026-10-16 on equal graph and query recall. The default wheel is
`target/wheels/default-regular-hybrid-v1/` (rinnd 0.4.1), installed into
`ann-benchmarks/.venv`; its native binary matches the validated
`target/regular-hybrid-v6` build. 167 default, 170 all-feature and 158
optimizations-off core tests and 53 Python tests pass. Earlier decisions below
otherwise still apply.

## Default decision (2026-10-16, forest scaling)

The hybrid forest's parallel restructuring and per-level overhead reduction
([Forest scaling at 64 threads](#forest-scaling-at-64-threads-2026-10-16)) are now
the default code path (no new feature flag; `hybrid-forest` remains the gate).
Approved on 2026-10-16 after 32 exact full default builds against the previous
default wheel. The default wheel is `target/wheels/default-forest-level-v1/`,
installed into `ann-benchmarks/.venv` (native binary hash matches the wheel); 165
default and 168 all-feature core tests and 52 Python tests pass. Earlier decisions
below otherwise still apply.

## Default decision (2026-10-16, generation prefetch)

Default builds now also enable `generation-prefetch` (ten features in total),
approved on 2026-10-16 after the exact full-corpus profile in
[Generation prefetch](#generation-prefetch-2026-10-16). Query tree-leaf seeding now
also uses the batched 1x4 kernels without a separate feature flag. Earlier
decisions below otherwise still apply.

## Default decision (2026-10-15, tiled leaves)

Default builds now also enable `tiled-leaves` (nine features in total), approved on
2026-10-15 after the exact full-corpus profile in
[Tiled leaf initialization](#tiled-leaf-initialization-2026-10-15). The minimum
supported Rust version was raised from 1.77 to 1.89 for stable AVX-512 target
features. Earlier decisions below otherwise still apply.

## Default decision (2026-10-15)

Default builds now also enable `hybrid-forest` (eight features in total), approved
on 2026-10-15 after the exact full-corpus profile in
[Hybrid forest](#hybrid-forest-2026-10-15). `compact-join-rows` was rejected and
removed. The 2026-10-14 and 2026-10-02 decisions below otherwise still apply.

## Default decision (2026-10-14)

Default builds now also enable `active-candidates` (seven features in total),
approved on 2026-10-14 after the exact full-corpus profile in
[Active-set candidates](#active-set-candidates-2026-10-14). The 2026-10-02 decision
below otherwise still applies.

## Previous default decision (2026-10-02)

Default Rust and Python builds now enable six optimization features:
`batched-euclidean`, `batched-angular`, `compact-candidates`, `batched-leaves`,
`candidate-membership`, and `candidate-workspace`. The latter includes worker-side
update-bucket allocation from the Fashion-MNIST regression fix. Python inherits
the core defaults. The first four were approved on 2026-09-30; the user approved
the two candidate features on 2026-10-02 after the lossless construction screens
and regression repair. Candidate-reference packing remains opt-in. Direct packing,
buffer tuning and the rejected FP16 features were removed on 2026-10-02.

The final fix validation checked 54 measured pairs and ten warm-up pairs across
four full corpora at degrees 15/30, including a direct old/new Fashion-MNIST
comparison. Graph indices, distance bits and iteration counts were identical.
That establishes unchanged graph quality for those builds; there is no lossy
recall tradeoff. All measured large-data pairs improved against the previous four
defaults, but individual image timings vary and peak RSS is mixed (for example,
NYTimes k30 was about 16 MB higher). This is an approved engineering default, not
a universal performance/memory guarantee or a claim that ten-seed statistical
confirmation passed. Query performance was not measured in these screens, and
the existing artifacts retain their original exploratory status.

Promotion validation: 158 release core tests pass with the new defaults and 158
with all six optimizations disabled. Cargo feature resolution confirmed packing,
buffer tuning and FP16 were off. The normal CPython 3.10 wheel was rebuilt
without explicit optimization flags into `target/wheels/default-candidates-v1/`
and installed into `ann-benchmarks/.venv` without changing dependencies. Its imported
native binary matches the wheel, and all 61 Python API/adapter/harness tests pass
without a `PYTHONPATH` override. Earlier isolated wheels remain unchanged.

Cleanup validation: 158 release core tests pass with defaults and with all six
optimizations disabled; 159 pass with all remaining features. All core targets,
including benchmarks, compile with all features. The replacement default CPython
3.10 wheel in `target/wheels/default-no-direct-packing-v1/` is installed into
`ann-benchmarks/.venv` without dependency changes. Its imported native binary matches
the wheel, and all 59 Python API/adapter/harness tests pass without a `PYTHONPATH`
override. The six approved defaults are unchanged.

Removed support includes the direct-record codec and destination layouts, configurable
source buffers, direct-only replay benchmark, buffer-sweep CLI/provenance, and FP16
kernels, runner, benchmarks and experimental build-stat fields. General construction
timings, candidate profiling, exact-output checks and candidate-reference replay
remain. The profiler no longer exposes FP16 encoding/recomputation categories;
archived timings for those phases fall into `other` if re-summarized with current
code. Saved results and isolated wheels are unchanged. No new performance screen
was run for this cleanup.

Use `cargo build -p rinnd-core --no-default-features --features std,rayon` for the
all-optimizations-off core configuration. For Python, add `--no-default-features`
to `maturin build --manifest-path crates/rinnd/Cargo.toml`; the binding supplies
`std,rayon` explicitly. Add individual `rinnd-core/<feature>` flags to build a subset.
The matrix runner already disables defaults explicitly, so its original four-feature
masks and candidate-profile baselines remain valid. To retain only the previous
four core optimizations, use:

```bash
cargo build -p rinnd-core --release --no-default-features \
  --features std,rayon,batched-euclidean,batched-angular,compact-candidates,batched-leaves
```

The sections below are a chronological experiment record. Their statements about
features being opt-in, defaults being unchanged, and promotion being blocked
describe the state at that time, superseded for the six promoted features by this
decision. Historical isolated
feature builds must use `--no-default-features` to reproduce their original masks.
FP16/direct-packing feature flags, buffer tuning, and their dedicated benchmark
options are no longer available in the current source.

## Optimization experiments

### Hybrid forest for search-capable indexes (2026-10-16)

Search-capable builds used the depth-first builder, which keeps every tree as a
`FlatTree` (only `n_search_trees`, default 1, survive) and runs one tree per
thread. Its sequential RNG makes it impossible to reproduce level by level. The
hybrid builder now optionally records split nodes for the first `n_search_trees`
trees and assembles them into `FlatTree`s numbered breadth first. Leaves are
unchanged, so the k-NN graph of a search-capable build equals the graph-only graph
for the same parameters. Only the query tree is a different (equally random)
tree. Tests check the leaf sets per retained tree, `n_nodes = 2 * leaves - 1`, and
that every training point routes to its own leaf. Python `tree_build_strategy`
`"auto"` now selects it for search indexes too, `"depth_first"` restores the
legacy builder, and `NNDescentBuilder` uses it unless `depth_first_tree_build()`
is set.

Default k30 builds, seeds 42/43, 10,000 test queries (`results/regular-hybrid-v1/`,
seed means, single runs):

| Dataset | Threads | Forest | Build | Recall@10 eps 0 / 0.1 / 0.2 |
| --- | --- | --- | --- | --- |
| GloVe | 64 | 2.08 -> 0.40 s | 25.2 -> 22.0 s | .437/.645/.798 -> .438/.642/.798 |
| GloVe | 8 | 2.23 -> 0.91 s | 82.6 -> 82.2 s | .438/.645/.798 -> .439/.644/.797 |
| NYTimes | 64 | 0.46 -> 0.12 s | 10.7 -> 10.3 s | .505/.645/.762 -> .507/.645/.762 |
| NYTimes | 8 | 0.73 -> 0.24 s | 44.1 -> 42.9 s | .507/.645/.762 -> .507/.647/.760 |
| Fashion | 64 | 0.21 -> 0.06 s | 0.80 -> 0.59 s | .871/.969/.994 -> .873/.969/.994 |
| Fashion | 8 | 0.33 -> 0.10 s | 1.56 -> 1.32 s | .871/.969/.994 -> .873/.969/.994 |

The GloVe 64-thread seed-42 baseline (27.0 s build, 2.5 s forest) looks
perturbed. Recall and QPS differences are within seed-to-seed variation.

Forced splitting (same day). The breadth-first/hybrid builders turned a node into
an oversized leaf when no split was found (zero-norm or identical sample points)
or the split put every point on one side; NYTimes query trees had 13 leaves above
`leaf_size`, up to 817 points. Both builders now retry like the depth-first
builder: up to 8 seeds for the split itself, then (after a one-sided partition) 7
more seeds partitioned serially, then a shuffled half split with a zero hyperplane
(queries take a random side). Tie breaking uses the seed of the split actually
chosen. Datasets without failed splits (GloVe, Fashion) give identical graphs;
graph-only output changes only where splits failed, which on NYTimes is mainly
caused by zero vectors. Every leaf now holds at most `leaf_size` points unless
the depth limit is reached (NYTimes query-tree max 150).

A 3-seed graph-recall check against exact k30 ground truth
(`results/regular-hybrid-v3/`) first suggested NYTimes was 0.004 below the
depth-first builder (0.8001 vs 0.7960, seeds 42-44). Individual trees were
equally good (same-leaf rate for true neighbours 0.0327 depth-first, 0.0332
hybrid), and neither depth-first leaf order nor depth-first zero-plane split
semantics changed the result. Eight more seeds (45-52, `results/regular-hybrid-v4/`)
reversed the gap: depth-first 0.7960 (sd 0.0016) and breadth-first 0.7973 (sd 0.0009).
The builders are equivalent in graph quality. GloVe 0.7773/0.7770 and Fashion
0.9984/0.9982 match within noise.

Query recall, 3 seeds, 64 threads (final wheel `target/regular-hybrid-v6`): GloVe
.438/.645/.798 -> .437/.643/.798, NYTimes .504/.644/.762 -> .505/.645/.762,
Fashion .871/.969/.994 -> .872/.969/.994. QPS measured with old and new runs
alternating, best of three, is within the ±10% run-to-run spread on this host.
Numbering query-tree nodes in preorder instead of breadth first gave no gain.
Promoted to the default wheel on 2026-10-16.

### Forest scaling at 64 threads (2026-10-16)

At 64 threads the forest was 23% of GloVe k15, 16% of NYTimes k15 and 40% of MNIST
k15 graph delivery, because it stopped scaling at about 16 threads (GloVe k15 forest
7.86 s at 1 thread, 1.63 s at 8, 1.31-1.41 s at 16-64) while other phases kept
scaling. Internal timing showed serial per-point node-assignment writes in
`classify`, partitioning parallel only across the six trees of a batch, sequential
tree batches, and a per-tree subtree phase.

The hybrid forest now writes assignments in parallel over disjoint permutation
ranges (and drops the redundant write after partitioning), partitions nodes in
parallel, classifies trees in parallel, builds tree batches concurrently, solves
all trees' deferred subtrees in one parallel pass, and reuses the sides buffer.
Leaves and their order are unchanged (hybrid-vs-breadth-first exactness tests;
graph hashes matched in every pair below). Seed 42, two alternating pairs per cell
(`results/forest-parallel-v1/`):

| Endpoint | 8 threads forest / total | 64 threads forest / total | 64-thread forest share |
| --- | --- | --- | --- |
| GloVe k15 | 1.65x / 1.058x | 2.88x / 1.148x | 23% -> 9% |
| GloVe k30 | 1.67x / 1.022x | 2.79x / 1.047x | 13% -> 5% |
| NYTimes k15 | 1.30x / 1.023x | 1.90x / 1.096x | 16% -> 9% |
| NYTimes k30 | 1.31x / 1.010x | 1.84x / 1.017x | 10% -> 5% |
| MNIST k15 | 1.15x / 1.036x | 1.57x / 1.207x | 39% -> 30% |
| MNIST k30 | 1.17x / 1.015x | 1.53x / 1.097x | 24% -> 17% |

A 64-thread parameter sweep (n_trees 4/6/8/12 x leaf_size default/2x, seed 42,
`results/forest-balance-v1/sweep/`) found the defaults near the recall/time
frontier for GloVe and NYTimes: fewer trees cost 0.005-0.06 recall for at most
1.1x. MNIST tolerated n_trees=6 (1.14-1.22x, recall -0.0001 to -0.002), measured
before the forest parallelization.

Per-level overhead. Timing the parallel version on MNIST at 64 threads showed
concurrently running tree batches stalling each other: a level could wait about
20 ms behind another batch's subtree task. The subtree phase then dominated, with
4 MiB row copies per subtree too large for per-core cache at 64 threads. Changes:
one breadth-first level loop over all trees (margins still computed in groups of
`tree_batch_width` trees, so arithmetic is unchanged), 1 MiB cache-local subtrees
(was 4 MiB), and row gathering only when `dim <= 128`. A sweep of 256 KiB-4 MiB
with and without gathering found 1 MiB best everywhere; gathering helped only
GloVe (d=100). Restricting the sides pass to still-active points was slower and
was dropped. Forest medians of five k15 builds, seed 42, against the previous
parallel version (identical hashes):

| Dataset | 64 threads | 8 threads |
| --- | --- | --- |
| GloVe | 0.470 -> 0.366 s (1.28x) | 0.985 -> 0.965 s (1.02x) |
| NYTimes | 0.165 -> 0.107 s (1.55x) | 0.291 -> 0.239 s (1.22x) |
| MNIST | 0.093 -> 0.057 s (1.64x) | 0.145 -> 0.106 s (1.37x) |

Promotion check (`results/forest-level-v1/`): full default builds (graph indices
and distances hashed) on GloVe, NYTimes, MNIST and Fashion-MNIST, k15/k30, seeds
42/43, at 64 and 8 threads, against the previous default wheel
`default-generation-prefetch-v1`. All 32 pairs were identical. Single runs, so
wall times are indicative only:

| Endpoint | 64 threads forest / wall | 8 threads forest / wall |
| --- | --- | --- |
| GloVe k15 | 1.32 -> 0.38 s / 8.32 -> 7.33 s | 1.62 -> 0.97 s / 29.2 -> 28.6 s |
| GloVe k30 | 1.26 -> 0.38 s / 19.3 -> 18.7 s | 1.56 -> 0.89 s / 81.2 -> 80.7 s |
| NYTimes k15 | 0.33 -> 0.14 s / 3.49 -> 3.32 s | 0.38 -> 0.24 s / 14.5 -> 14.3 s |
| NYTimes k30 | 0.34 -> 0.12 s / 8.92 -> 8.78 s | 0.36 -> 0.22 s / 42.7 -> 42.6 s |
| MNIST k15 | 0.16 -> 0.07 s / 0.40 -> 0.30 s | 0.17 -> 0.11 s / 0.63 -> 0.57 s |
| MNIST k30 | 0.16 -> 0.06 s / 0.61 -> 0.52 s | 0.16 -> 0.09 s / 1.38 -> 1.31 s |
| Fashion k15 | 0.16 -> 0.08 s / 0.38 -> 0.31 s | 0.18 -> 0.11 s / 0.64 -> 0.57 s |
| Fashion k30 | 0.15 -> 0.07 s / 0.58 -> 0.57 s | 0.17 -> 0.10 s / 1.35 -> 1.28 s |

(Seed means. The 64-thread parallel-forest table above was measured against the
older forest; these numbers include both forest changes.)

### Generation prefetch (2026-10-16)

**Decision: `generation-prefetch` promoted to default (vectors of at most 256
dimensions); batched query seeding adopted unconditionally.**

The earlier prefetch experiment (`angular-prefetch-v1`) ran on subsets and prefetched
generation and application together. This one prefetches only in update
generation, with modes screened from one binary on full corpora (2 seeds, 8 cores;
`results/gen-prefetch-v1/`): whole candidate vectors plus heap roots for the next
hub, the current hub, or two hubs ahead all gave GloVe generation 1.12-1.24x
(delivery 1.05-1.075x) and NYTimes 1.02-1.14x; first-line-only prefetch gave
1.00-1.03x. MNIST and Fashion-MNIST (784-d, 49 lines per vector) were slower in
every pair (delivery 0.98-0.99x), hence the 256-dimension limit.

Several screen runs coincided with external host load (one-minute load 15-36,
40k-130k involuntary context switches against about 100-900 normally); they were
rerun and the originals kept as `*.contaminated.json`. Check
`resources.involuntary_context_switches` before trusting a run on this shared host.

Full paired profile against the nine previous defaults (4 datasets, k15/k30,
seeds 42-44, 3 repeats, one warm-up pair per endpoint, 8 physical cores): all 72
measured and 8 warm-up pairs had identical graphs and update counts.

| Endpoint | Speedup | Range | Generation s |
| --- | --- | --- | --- |
| MNIST k15 / k30 | 1.001 / 0.999 | 0.989-1.013 | 0.24->0.24 / 0.76->0.76 |
| Fashion k15 / k30 | 1.001 / 0.999 | 0.982-1.009 | 0.23->0.23 / 0.71->0.71 |
| NYTimes k15 / k30 | 1.014 / 1.012 | 0.955-1.060 | 1.55->1.49 / 4.31->4.22 |
| GloVe k15 / k30 | 1.075 / 1.053 | 0.987-1.088 | 4.64->3.74 / 12.34->10.97 |

Image builds skip prefetch and are within noise. Five records (GloVe k15 and
NYTimes k15) had 5k-24k involuntary context switches and account for the low ends
of those ranges; medians are unaffected. Results: `results/gen-prefetch-confirm-v1/`.

Query traversal already used the batched kernels (`traverse_four`); only RP-tree
leaf seeding computed single-pair distances. Batching it, with unchanged push
order, gave identical query results and QPS 1.003-1.028x on GloVe, 1.008-1.038x on
Fashion-MNIST and 0.986-1.023x on NYTimes across epsilon 0-1 (1000 tuning queries,
3 repeats, alternating order; NYTimes from a clean rerun). Results:
`results/batched-seed-v1/`.

### Tiled leaf initialization (2026-10-15)

**Decision: `tiled-leaves` promoted to default.** Leaf initialization is a dense,
cache-resident all-pairs block, the cleanest target for register tiling (direction 8).
`Distance::distance_upper` fills a leaf's upper-triangle distance table; leaf
initialization then emits updates in the original pair order with the original
thresholds. Tiles keep each pair's accumulator layout, horizontal-sum order and
scalar tail, so distances are bit-identical (unit-tested against single-pair
distances for d = 8-784 and leaf sizes 2-64, and AVX2 vs AVX-512 tiles).

Preliminary measurements, with instrumentation since removed
(`results/edge-stats-v1/`): only 10-26% of join pairs pass the threshold, and
known-edge skipping (direction 7) was rejected because mutual edges are 2.6% of
GloVe pairs and membership checks roughly doubled generation time. A single-core
kernel microbenchmark gave bit-identical tile speedups of 1.06-1.15x at d = 100,
1.9-1.96x at d = 256 (dot) and 1.6-1.7x at d = 784 (L2).

AVX2 2x4 tiles (MSRV 1.77) gave leaf initialization 1.14-1.28x. With MSRV raised
to 1.89, AVX-512F/VL 6x4 tiles (32 vector registers, 256-bit arithmetic) improved
this to 1.15-1.36x. Cosine tiles stay limited to d >= 128: at d = 100 (GloVe) 6x4
tiles gave leaf initialization 0.94x at k15 and 1.04x at k30. Screens are in
`results/tiled-leaves-v{1,2,3}/`.

Full paired profile against the eight previous defaults (4 datasets, k15/k30,
seeds 42-44, 3 repeats, one warm-up pair per endpoint, 8 physical cores): all 72
measured and 8 warm-up pairs had identical graphs and update counts.

| Endpoint | Speedup | Range | Leaf init s | Peak RSS MB |
| --- | --- | --- | --- | --- |
| MNIST k15 / k30 | 1.059 / 1.067 | 1.053-1.078 | 0.184->0.143 / 0.346->0.256 | 384->378 / 545->541 |
| Fashion k15 / k30 | 1.062 / 1.069 | 1.050-1.071 | 0.185->0.145 / 0.348->0.258 | 376->373 / 525->524 |
| NYTimes k15 / k30 | 1.022 / 1.033 | 1.014-1.036 | 0.603->0.524 / 1.203->0.930 | 904->904 / 1134->1138 |
| GloVe k15 / k30 | 0.999 / 0.999 | 0.995-1.002 | 1.969->1.970 / 3.678->3.684 | 1900->1900 / 2626->2635 |

Every image and NYTimes pair was faster; GloVe takes the unchanged per-pair path
and is within noise. Results: `results/tiled-leaves-confirm-v1/`, artifacts
`target/tiled-leaves-confirm-v1/{wide,packed}`. The runner option
`--candidate-feature tiled-leaves` compares the eight previous defaults against the
same plus `tiled-leaves`.

### Hybrid forest (2026-10-15)

**Decision: `hybrid-forest` promoted to default; `compact-join-rows` rejected and
removed; `blocked-candidates` kept opt-in.** These came from an externally prepared
cache-blocking patch, merged onto the active-candidate code with `git apply --3way`.

`hybrid-forest` finishes graph-only RP subtrees of at most 4 MiB of vectors from a
contiguous copy, with output identical to the breadth-first builder.
`compact-join-rows` compacted each join row into one 4-wide kernel call; output was
identical. `blocked-candidates` scatters reverse edges into L2-sized destination
blocks with hash priorities; output changes and it bypasses the active-set build.

Screen (one wheel, runtime switches, 2 seeds, 8 cores; results in
`results/cache-blocking-v1/t8/`): blocked candidates gave GloVe k30 1.045x but
0.98-0.99x on images and mixed NYTimes, with k15 recall moves of -0.002 to -0.003
(noise-level at two seeds).

Full paired profile of `hybrid-forest,compact-join-rows` against the seven
defaults (4 datasets, k15/k30, seeds 42-44, 3 repeats, one warm-up pair per
endpoint, 8 physical cores): all 72 measured and 8 warm-up pairs had identical
graphs and update counts.

| Endpoint | Speedup | Range | Forest s | Generation s |
| --- | --- | --- | --- | --- |
| MNIST k15 / k30 | 1.084 / 1.029 | 1.024-1.116 | 0.22->0.18 / 0.18->0.17 | 0.25->0.23 / 0.76->0.73 |
| Fashion k15 / k30 | 1.151 / 1.041 | 1.026-1.164 | 0.28->0.18 / 0.21->0.17 | 0.23->0.22 / 0.71->0.70 |
| NYTimes k15 / k30 | 1.024 / 0.998 | 0.993-1.036 | 0.47->0.39 / 0.37->0.37 | 1.55->1.54 / 4.33->4.34 |
| GloVe k15 / k30 | 1.024 / 0.995 | 0.992-1.036 | 2.06->1.63 / 1.77->1.56 | 4.63->4.65 / 12.36->12.55 |

GloVe k30 was slower in all nine pairs because compacted join rows raised update
generation by about 0.19 s, cancelling the forest saving; the compacted join helped
only on images. Forest time fell at every endpoint except NYTimes k30, so the hybrid
forest was promoted alone without a separate timing run (its output is identical).
Peak RSS was 15-28 MB higher on images and GloVe in the combined profile, plausibly
from subtree buffers; not attributed separately. Results:
`results/hybrid-compact-confirm-v1/`, artifacts
`target/hybrid-compact-confirm-v1/{wide,packed}`.

Promotion: the runtime switches (`RINND_HYBRID_FOREST`, `RINND_FOREST_LOCAL_BYTES`)
were removed; the subtree budget is fixed at 4 MiB and opt-out is via Cargo
features. 162 release core tests pass with defaults, 158 with
`--no-default-features --features std,rayon`, 165 with all features. The default
wheel `target/wheels/default-hybrid-forest-v1/` is installed into
`ann-benchmarks/.venv`; its binary matches the wheel and 52 Python tests pass. The
runner option `--candidate-feature hybrid-forest` compares the previous seven
defaults against the same plus `hybrid-forest`.

### Active-set candidates (2026-10-14)

**Decision: promoted to default.** In late iterations candidate construction
dominated (GloVe k30: about 0.6 s per iteration against 0.04-0.4 s of update
generation in iterations 6-11), although few vertices still had new candidates. The
join skips old-old pairs, so a vertex without new candidates generates nothing and
its old list is never read. `build_from_graph_parallel_active` builds new lists,
marks active vertices, then replays each worker's RNG seed to push old edges only
into active rows (forward if the source is active, reverse if the destination is).
Per-row push order is unchanged, so outputs are bit-identical; a unit test checks
new lists, active old lists, flags and RNG state against the default build.

Active fraction per iteration, GloVe k30 seed 42: 1.0, 1.0, 1.0, 0.995, 0.94,
0.80, 0.60, 0.39, 0.23, 0.12, 0.06; candidate time fell from 0.74 to 0.12 s by the
last iteration. Early, fully active iterations cost the same as before.

Full paired profile, baseline = previous six defaults, candidate = plus
`active-candidates`; 4 datasets, k15/k30, seeds 42-44, 3 repeats, one warm-up pair
per endpoint, 8 physical cores. All 72 measured and 8 warm-up pairs had identical
graph hashes and per-iteration update counts.

| Endpoint | Baseline s | Active s | Median speedup | Range | Peak RSS MB |
| --- | --- | --- | --- | --- | --- |
| MNIST k15 | 0.766 | 0.743 | 1.019x | 0.988-1.032 | 360 -> 354 |
| MNIST k30 | 1.542 | 1.528 | 1.012x | 0.999-1.025 | 521 -> 517 |
| Fashion-MNIST k15 | 0.807 | 0.790 | 1.018x | 1.001-1.027 | 361 -> 353 |
| Fashion-MNIST k30 | 1.530 | 1.519 | 1.009x | 0.999-1.018 | 517 -> 513 |
| GloVe k15 | 15.089 | 13.913 | 1.082x | 1.073-1.099 | 1963 -> 1884 |
| GloVe k30 | 30.427 | 28.426 | 1.071x | 1.066-1.075 | 2693 -> 2628 |
| NYTimes k15 | 4.387 | 4.098 | 1.067x | 1.059-1.079 | 928 -> 900 |
| NYTimes k30 | 9.253 | 8.716 | 1.065x | 1.049-1.072 | 1139 -> 1138 |

Median process CPU time also fell everywhere (GloVe k30 221.2 -> 205.6 s). A few
image pairs were within noise of 1.0x (minimum 0.988x). Artifacts:
`target/active-candidates-confirm-v1/{wide,packed}` (`packed` is the legacy runner
label for the candidate variant), results in
`results/active-candidates-confirm-v1/`; the earlier 3-seed screen is in
`results/active-candidates-v1/`. This is an exact-output engineering default, not a
ten-seed statistical confirmation; query timing was not measured.

Promotion validation: 159 release core tests with defaults, 158 with
`--no-default-features --features std,rayon`, 160 with all features; all targets
compile with all features. The default CPython 3.10 wheel in
`target/wheels/default-active-candidates-v1/` is installed into
`ann-benchmarks/.venv`; its imported binary matches the wheel and 52 Python API and
harness tests pass without `PYTHONPATH`.

```bash
conda run -n uv --no-capture-output uv run --directory ann-benchmarks \
  python ../benchmarks/feature_matrix.py build-profile \
  --artifacts ../target/active-candidates-new --candidate-feature active-candidates
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 0,2,4,6,8,10,12,14 \
  conda run -n uv --no-capture-output uv run --directory ann-benchmarks \
  python ../benchmarks/feature_matrix.py profile-updates \
  --artifacts ../target/active-candidates-new \
  --output ../benchmarks/results/active-candidates-new \
  --candidate-feature active-candidates --seeds 42 43 44 --repeats 3
```

The `active-candidates` runner option compares against the current default feature
set, unlike the older candidate options, whose baseline is the original four.

Follow-up (2026-10-14): with `candidate-workspace`, the active build records its
active rows and the next iteration resets only those rows of the four candidate
arrays (every push lands in an active row). Paired against the promoted default
wheel (GloVe/NYTimes, k15/k30, seeds 42-44, one build per process, alternating
order), all 12 pairs had identical graphs and update counts and were faster:
GloVe 1.023x/1.019x, NYTimes 1.016x/1.008x (k15/k30 medians). Candidate reset time
fell from 0.57 to 0.18 s on GloVe k30. Results are in `results/dirty-reset-v1/`.

### Leaf-order permutation (2026-10-14, rejected)

Permuting data into first-RP-tree leaf order before NN-descent cost about 0.1 s on
GloVe, but the build was 9-16% slower: contiguous ownership blocks concentrated
updates on one thread (leaf initialization 3.7 -> 6.3 s, application 3.8 -> 5.0 s
at k30) while CPU time fell only about 4%. Only 7.6% of GloVe k-NN edges (about 20%
for NYTimes) fell within 16,384 positions after reordering; reverse Cuthill-McKee on
the final graph reached 17%. Owner-aligned scheduling recovered part of the loss but
shifted the imbalance into generation. The experiment code was removed; results
are in `results/leaf-order-v{1,2,3}/`.

### Lossless candidate-reference updates (2026-09-30)

`packed-updates` is a new opt-in feature, separate from the historical four-feature
matrix. The baseline is the current four defaults, not mask 00. Both update formats
now share disjoint mutable producer/heap slices and the same heap insertion logic.
Eight-byte records reference immutable candidate slots within the current 16,384-row
source block, preserving all FP32 distance bits, endpoint IDs, bucket ordering,
reciprocal updates and convergence. Widths above 64 use the twelve-byte fallback.
No reduced-precision distances or vectors are implemented by this feature.

`cargo bench -p rinnd-core --bench heap --features bench-internals -- update_replay`
compares both formats in one binary. An untimed diagnostic pass reports emitted
records (including cross-owner duplicates), duplicate records, nonempty bucket
observations across source blocks, peak live/capacity bytes and bucket-vector
metadata. Timed replay excludes these counters and input-heap cloning, but includes
buffer allocation, distance generation, packing/decoding and heap application.
Capacity is not RSS. Generation/application phase times are also available through
the existing build statistics; those exclude buffer allocation.

Initial synthetic screen: Xeon Platinum 8370C, affinity 0,2,4,6,8,10,12,14,
100-dimensional FP32 data, 256/4096 points, degree 15/30, 1/8 workers, ten Criterion
samples, 0.2 s warm-up and 0.5 s requested measurement. Packed live/capacity bytes
were exactly two thirds of wide bytes, with equal record/duplicate counts and
unchanged bucket metadata. Seven of eight cases were slower (roughly 17-39%);
the 4096-point, degree-30, eight-worker case was about 7% faster (21.65 to 20.19 ms).
These short synthetic timings are exploratory, not end-to-end improvement or
default-promotion evidence. Broader dataset, RSS, query and statistical gates remain
required. Historical matrix masks and benchmark artifacts are unchanged.

The source-matched CPython 3.10 wheels in `target/packed-updates-v1/{wide,packed}`
are isolated from the normal environment. A seed-42, one-repetition check used all
four 10k graph references (degrees 15/30) and full-training indexes with 200 tuning
queries (k10, epsilon 0/0.1/0.3/0.6/1). Graph IDs/distance bits, update counts,
query fingerprints and per-row recalls matched exactly. Results and binary
provenance are in `results/packed-updates-v1/`. Graph timing ratios ranged from
0.868x to 1.348x, including a Fashion-MNIST degree-30 regression; query ratios were
0.956x to 1.069x. One observation per endpoint cannot establish performance.
Core validation passed 153 tests with defaults, 154 with packed diagnostics,
153 with optimization opt-out, and seven focused unbatched packed tests. All 48
Python benchmark/adapter/API tests passed against the isolated packed wheel.
No FP16/FP24 modes or new defaults have been introduced.

### Full-corpus packed-update profiling (2026-09-30)

The follow-up focuses exclusively on graph production, including first delivery of
both Python arrays. Identical graph outputs give no algorithmic reason for update
packing to change query work; the earlier single-run query fluctuations are not
evidence of a packing regression. Shared-host contention, cache state and binary
layout can affect timing, but contention was not established for those earlier runs.

The new `profile-updates` action uses the source-matched isolated wide/packed wheels.
It checks native source, interpreter, feature and imported binary identities, then
runs one graph degree per fresh subprocess. For each dataset/degree there is one
excluded warm-up pair followed by seeds 42/43/44 with three paired repetitions each.
Wide/packed order alternates every pair; timed processes run serially on physical
cores 0,2,4,6,8,10,12,14 with BLAS/OMP/MKL thread counts set to one. Both graph arrays
are fingerprinted in full and iteration update counts must match on every pair.
All 72 measured pairs and eight warm-up pairs matched. This is repeated exploratory
profiling, not ten-seed statistical confirmation; recall scoring is omitted because
this comparison requires exact output equality.

Complete-delivery medians in seconds; speedup is the median of paired wide/packed
ratios, not the ratio of the two displayed medians:

| Dataset | Full Rows | Degree | Wide | Packed | Paired Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| GloVe-100 | 1,183,514 | 15 | 18.548 | 19.243 | 0.966x |
| GloVe-100 | 1,183,514 | 30 | 37.846 | 39.589 | 0.954x |
| NYTimes-256 | 290,000 | 15 | 5.124 | 5.310 | 0.965x |
| NYTimes-256 | 290,000 | 30 | 10.899 | 11.379 | 0.960x |
| MNIST | 60,000 | 15 | 0.882 | 0.898 | 0.977x |
| MNIST | 60,000 | 30 | 1.698 | 1.745 | 0.973x |
| Fashion-MNIST | 60,000 | 15 | 0.933 | 0.956 | 0.963x |
| Fashion-MNIST | 60,000 | 30 | 1.673 | 1.731 | 0.964x |

The existing native timers isolate generation and application. The harness now
adds disjoint phase summaries, including `update_bookkeeping = update_seconds -
generation - application` (allocation, clearing, destruction and surrounding work),
plus forest, leaf initialization, candidates, sorting, correction, export and a
residual `other` category. Each record retains its per-iteration native timings.
Median phase seconds for the largest corpora:

| Dataset | Degree | Generation Wide / Packed | Application Wide / Packed |
| --- | ---: | ---: | ---: |
| GloVe-100 | 15 | 5.791 / 6.143 | 1.976 / 2.324 |
| GloVe-100 | 30 | 14.646 / 15.624 | 4.920 / 5.707 |
| NYTimes-256 | 15 | 1.903 / 1.990 | 0.507 / 0.603 |
| NYTimes-256 | 30 | 5.005 / 5.221 | 1.296 / 1.565 |

Both large corpora were slower in every measured pair. Forest/leaf/candidate phases
were close, while packed generation and application consistently took longer.
Process CPU time rose too: GloVe degree 30 from 271.06 to 285.29 CPU seconds, and
NYTimes degree 30 from 76.02 to 80.03. This supports an implementation cost rather
than simply whole-process descheduling, without proving its microarchitectural cause.
The reference format does extra encoding and candidate-ID loads; it is not a
direct bucket-relative endpoint format. No hardware-counter conclusion is implied.

Peak process RSS barely changed on the large corpora (GloVe degree 30: 2.831 to
2.827 GB; NYTimes degree 30: 1.181 to 1.178 GB). Record payload still falls by one
third, but buffers cover at most 16,384 source rows, so their size does not scale
linearly with corpus size. RSS includes other phases and input/graph storage;
capacity reductions are not peak-RSS guarantees. Context switches, process CPU,
page faults and before/after host load are recorded outside the delivery timer.
Host load includes the benchmark itself and cannot attribute unrelated contention.

Raw records, excluded warm-ups, phase/resource summaries and provenance are in
`results/packed-updates-full-glove-v1/` and `results/packed-updates-full-other-v1/`.
The feature remains opt-in; current evidence does not justify enabling this
candidate-reference implementation. Direct bucket-relative packing remains a
separate unimplemented experiment that could avoid candidate lookup costs.

Reproduce from `ann-benchmarks` with the existing isolated wheels and a new output
directory (the runner refuses to overwrite results):

```bash
taskset -c 0,2,4,6,8,10,12,14 \
  env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  conda run -n uv --no-capture-output uv run python ../benchmarks/feature_matrix.py \
  profile-updates --artifacts ../target/packed-updates-v1 \
  --output ../benchmarks/results/packed-updates-full-rerun \
  --datasets glove-100-angular nytimes-256-angular \
  --seeds 42 43 44 --repeats 3 --threads 8
```

The standalone `benchmark_recall.py profile` mode also accepts `--degrees 15` or
`--degrees 30` for single-build resource measurements; its default remains both.

### Direct packing and buffer size (2026-10-01)

**Removed on 2026-10-02.** The following description and commands record the archived
experiment, not supported current build options. Its small, inconsistent delivery
gain did not justify the layout complexity and memory tradeoff. Saved results and
wheels remain; the direct replay benchmark and buffer sweep were also removed.

The opt-in `direct-packed-updates` implementation avoids candidate-array decoding.
It allocates 32 bits to the unchanged FP32 distance and splits the remaining 32
between a global neighbor ID and the local endpoint offset within its destination
bucket. Cross-bucket copies are oriented toward their local endpoint; same-bucket
pairs remain single records applied symmetrically. No global/public ID narrowing
or distance quantization is introduced. GloVe uses 21 global-ID bits and an
11-bit offset (2,048 vertices/bucket, 578 logical buckets); NYTimes uses 19+13 bits
(8,192 vertices/bucket, 36 buckets). Rayon workers and logical buckets are separate.
Layouts requiring more than 1,024 buckets or 8 MiB of producer-by-bucket vector
metadata fall back to the wide format (or candidate references if also enabled).

The independent `update-buffer-tuning` feature enables `RINND_UPDATE_BLOCK_ROWS`
in 1..=65536, read once per update iteration; unset retains 16,384. This setting
must stay fixed during a build. Normal builds ignore it. Candidate references
cannot encode larger source blocks and fall back to wide records above 16,384;
direct records have no such source-row limit. The profiler's `--buffer-rows`
option requires tuning-enabled wheels for both formats and records the value in
each subprocess's provenance. It requires exact full graph fingerprints and
iteration update counts to match between formats, repetitions and buffer sizes.

Source-matched isolated wheels/manifests are in `target/direct-updates-v1/{wide,packed}`;
the normal Python environment and feature defaults were not changed. The initial
full-corpus screen covered 4,096/16,384/65,536 rows on GloVe and NYTimes, degrees
15/30, seed 42, one measured pair and one excluded warm-up pair per configuration.
The 4,096-row setting did not show a benefit. Severe outliers occurred for both
wide and direct NYTimes builds, so those one-pair apparent speedups are not evidence.
All graph arrays and update counts matched, including across sizes.

The repeated run covered 16,384 and 65,536 rows on both corpora/degrees, seeds
42/43/44, three paired repetitions per seed and one excluded warm-up pair per
endpoint. It retained the physical-core affinity and serial, alternating fresh-
process protocol above. All 72 measured pairs and eight warm-up pairs matched
exactly, including across buffer sizes. No query timings were used as a gate.
Delivery medians are seconds; speedup is the median paired wide/direct ratio:

| Dataset | Degree | Buffer Rows | Wide | Direct | Paired Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| GloVe-100 | 15 | 16,384 | 18.574 | 18.854 | 0.995x |
| GloVe-100 | 30 | 16,384 | 37.651 | 38.446 | 0.979x |
| GloVe-100 | 15 | 65,536 | 18.380 | 18.187 | 1.013x |
| GloVe-100 | 30 | 65,536 | 37.694 | 37.176 | 1.011x |
| NYTimes-256 | 15 | 16,384 | 5.080 | 5.187 | 0.978x |
| NYTimes-256 | 30 | 16,384 | 10.821 | 10.995 | 0.987x |
| NYTimes-256 | 15 | 65,536 | 5.110 | 5.088 | 1.010x |
| NYTimes-256 | 30 | 65,536 | 10.703 | 10.775 | 0.994x |

GloVe degree 15 at 16,384 rows includes substantial timing interference indicators:
host load reached 48, unaffected phases also varied, and seed 43's paired median
was 1.478x versus 0.985x/0.988x for seeds 42/44. All observations remain in the
summary; no post-hoc exclusions were made. Host load cannot identify the cause.
The 65,536-row GloVe results were tighter: all nine pairs favored direct at each
degree, with ratios 1.002-1.020x (k15) and 1.008-1.018x (k30). NYTimes k15 had a
seed-level regression and k30 was slightly slower overall. Three seeds are still
exploratory evidence, not the predeclared ten-seed statistical confirmation.

At 65,536 rows, median phase seconds (wide / direct) show where the time goes:

| Dataset | Degree | Generation | Application | Update Bookkeeping |
| --- | ---: | ---: | ---: | ---: |
| GloVe-100 | 15 | 5.712 / 6.052 | 1.867 / 1.187 | 0.030 / 0.138 |
| GloVe-100 | 30 | 14.457 / 15.524 | 4.854 / 3.201 | 0.076 / 0.168 |
| NYTimes-256 | 15 | 1.888 / 1.957 | 0.413 / 0.408 | 0.145 / 0.018 |
| NYTimes-256 | 30 | 4.944 / 5.224 | 1.240 / 1.097 | 0.079 / 0.039 |

Larger buffers benefit direct application on GloVe, but generation still costs
more and bookkeeping can increase. Compared across the separate buffer-size runs,
direct GloVe k30 application falls from 4.497 to 3.201 s, while wide application
stays around 4.85 s; direct delivery falls from 38.446 to 37.176 s. This cross-size
comparison is descriptive, not an alternating paired estimate: buffer sizes were
swept sequentially, while record formats were paired within each size.

The memory tradeoff remains important. GloVe k30 median peak RSS at 65,536 rows
was 2.835 GB wide versus 3.047 GB direct (about 212 MB more), despite smaller
individual records. Direct uses more buckets and cross-bucket copies; reservation,
growth and phase high-water marks also matter. NYTimes k30 at that size was
1.394 GB wide versus 1.367 GB direct, both above their roughly 1.18 GB measurements
at 16,384 rows. Eight-byte records do not guarantee lower peak process memory.

The existing heap bench adds `direct_update_replay`: wide, wide with the same
logical buckets as direct, and direct, at all three buffer sizes. Its synthetic
131,073-point, dimension-100, width-6, eight-worker screen found at 65,536 rows
91.15/113.82/103.07 ms respectively. This separates bucket-count overhead from
record width locally; it is not a full-graph result or proof of the cause of the
large-corpus phase changes. Timings used ten samples, 0.2 s warm-up and 0.5 s
requested measurement time.

Results: `results/direct-updates-buffer-screen-v1/` and
`results/direct-updates-buffer-repeat-v1/`. Native validation passed 155 default,
156 combined experimental/diagnostic, and 155 unbatched-direct tests; 51 Python
benchmark/adapter/API tests passed with the isolated direct wheel. Focused tests
cover exact codec values, metadata fallback, reciprocal ownership and replay at
buffer sizes 1/7/4096/16384/65536. The current result supports retaining an opt-in
experiment, not changing defaults. Neither image-dataset performance nor newer
precision modes were measured in this direct-format follow-up.

Historical reproduction command (requires the removed profiler options), from
`ann-benchmarks` with the archived wheels and a new result directory:

```bash
taskset -c 0,2,4,6,8,10,12,14 \
  env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  conda run -n uv --no-capture-output uv run python ../benchmarks/feature_matrix.py \
  profile-updates --artifacts ../target/direct-updates-v1 \
  --output ../benchmarks/results/direct-updates-buffer-rerun \
  --packing direct --buffer-rows 16384 65536 \
  --datasets glove-100-angular nytimes-256-angular \
  --seeds 42 43 44 --repeats 3 --threads 8
```

### FP16 construction screen (2026-10-01)

**Removed on 2026-10-02.** The following description and commands record the archived
experiment, not supported current build options. Saved results and wheels remain.

**Decision: neither FP16 option is promoted.** The graph-production screen found
no end-to-end speedup, and each option has an endpoint with mean recall loss greater
than the agreed 0.001 absolute allowance. These are three-seed exploratory results,
not statistical confirmation. No query performance claims are made.

Two independent opt-in features were implemented:

- `fp16-update-probe`: apply round-to-nearest binary16 after the existing FP32
  generation filter, then widen into the unchanged twelve-byte record. The heap
  stays FP32 with mixed exact/rounded keys. Non-finite values and magnitudes above
  65,504 remain bit-exact; no saturation. This tests numerical viability only.
- `fp16-vectors`: convert a working copy once after the existing FP32 normalization;
  use FP16 storage with FP32 arithmetic/accumulation for candidate updates only.
  Trees and leaf initialization remain FP32. Any non-finite/out-of-range coordinate
  disables the whole copy. Supported metrics are squared Euclidean, AlternativeDot
  and DirectNormalizedCosine; custom metrics default to lossless behavior.

This Xeon 8370C supports F16C but not native AVX512-FP16 arithmetic. The kernels
independently detect AVX2, FMA and F16C, widen in registers, and preserve the existing
FP32 reduction order. Tests cover single/four-candidate equivalence, short/unaligned
vectors and tails, scalar references, all finite half encodings, escapes, changed
threshold/tie decisions, unsupported metrics and overflow fallback. The dependency
is pinned to `half = 2.4.1` (declared Rust minimum 1.70, below this project's 1.75).

Original FP32 vectors are retained. Both builder paths recompute every valid
retained-edge distance before sorting/correction. This restores distances for the
selected IDs, not missing neighbors. Build stats expose `vector_encoding_seconds`,
`fp16_vectors_used` and `distance_recompute_seconds`; total graph delivery includes
conversion, allocation/destruction, recomputation, correction and both Python arrays.
The half working copy increases live vector payload from four to six bytes per
coordinate, although iterative vector loads use two bytes per coordinate.

`fp16_screen.py` builds isolated source-matched baseline/update/vector wheels and
runs one degree per fresh process. The existing lossless fingerprint gate is
unchanged; this screen has a separate paired lossy comparison. It uses the original
full-corpus, 2,048-row exact references, seeds 42/43/44, one measured run per seed,
and one excluded warm-up per variant/endpoint. Variant order rotates across rounds;
all timed builds run serially on physical cores 0,2,4,6,8,10,12,14. Each screen has
72 measured builds and 24 warm-ups. CPU/resource and full phase records are retained.
Public distances on sampled rows are checked against original-data Float64 distances
with rtol 5e-5 / atol 5e-6, preserving the existing log-mode saturation at distance
one for nonpositive dot products. Native tests additionally require bit-exact
original-kernel distances for both builder APIs.

The first implementation retained out-of-line metric dispatch. Static metric
specialization reduced warmed-cache angular kernel cost and graph generation cost,
but did not produce a delivery win. Both screens are preserved. All 72 measured
graph fingerprints remained identical between versions. Final artifacts:
`target/fp16-screen-v2/{baseline,updates,vectors}`; final measurements:
`results/fp16-full-screen-v2/summary.json`. Native source hash:
`dc60e946a9b0b9acfbb41d44a6837bbb00fa79b068631daea1fdec24154a8113`.

Final complete-delivery medians (seconds); paired speedups are medians of baseline /
candidate ratios, not ratios of the displayed medians. Recall changes are mean
paired seed differences in tie-aware recall:

| Dataset | Degree | FP32 | Update Probe | Half Vectors | Paired Speedup Update / Vector | Recall Change Update / Vector |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| MNIST | 15 | 0.877 | 0.904 | 0.879 | 0.968x / 0.989x | 0 / 0 |
| MNIST | 30 | 1.675 | 1.780 | 1.727 | 0.940x / 0.970x | 0 / 0 |
| Fashion-MNIST | 15 | 0.913 | 0.963 | 0.942 | 0.939x / 0.961x | 0 / 0 |
| Fashion-MNIST | 30 | 1.666 | 1.775 | 1.700 | 0.941x / 0.981x | 0 / 0 |
| GloVe-100 | 15 | 18.396 | 18.782 | 19.320 | 0.981x / 0.953x | +0.000543 / -0.001161 |
| GloVe-100 | 30 | 37.781 | 38.544 | 40.758 | 0.981x / 0.927x | -0.000776 / +0.000570 |
| NYTimes-256 | 15 | 5.048 | 5.215 | 5.330 | 0.970x / 0.948x | -0.002865 / -0.000835 |
| NYTimes-256 | 30 | 10.864 | 11.081 | 11.456 | 0.980x / 0.957x | +0.000168 / +0.000760 |

Strict recall gives the same failure decision: NYTimes k15 update loss is 0.002962;
GloVe k15 vector loss is 0.001161. Some individual seeds lose more than 0.001 even
where the mean does not: GloVe k30 updates -0.001546, NYTimes k15 vectors -0.001367.
The harness reports insufficient seeds for every formal gate. Promotion would still
require at least ten paired seeds, five repetitions and simultaneous lower bounds;
there is no reason to spend that confirmation budget on these slower candidates.

For GloVe k30, FP32/vector generation is 14.594/16.971 s, application 4.856/4.838 s,
encoding 0.042 s and exact recomputation 0.561 s. Peak RSS is 2.800/3.011 GB.
NYTimes k30 generation is 4.970/5.316 s, application 1.306/1.300 s, encoding 0.026 s,
recomputation 0.221 s and RSS 1.189/1.332 GB. Thus conversion/finalization costs do
not alone explain the regressions: iterative generation is slower as well.

Warmed-cache four-candidate kernels (20 Criterion samples, 0.2 s warm-up, 0.5 s
measurement) also remain slower after specialization: normalized logarithmic dot
FP32/FP16 is 44.99/63.89 ns at dimension 100 and 61.62/91.30 ns at 256; squared L2
is 54.04/71.73 ns at 256 and 134.97/197.43 ns at 784. These microbenchmarks do not
establish cache/memory causality or performance on other hardware.

Both image datasets have zero coordinates changed by FP16 conversion. Their sampled
nearest-edge squared distances exceed 65,504 in 99.9984% (MNIST) and 99.9951%
(Fashion-MNIST) of cases. All six measured graphs per image dataset are bit-identical
across the three variants. FP16 update packing would therefore need predominantly
exact escapes on these unscaled distances; silently rescaling the metric was not
attempted. No eight-byte FP16-distance record, FP24 codec, FP16 heap or half-query
traversal was added after these screens.

Validation: release core tests pass for baseline (155), updates (162), vectors
(162); combined FP16/packing/tuning/diagnostics passes 163 tests. All 29 benchmark
tests and 25 Python API/adapter tests per isolated wheel pass. Editor Python
missing-import diagnostics remain an environment issue; the explicit benchmark
interpreter imports and tests pass. Default features and the normal installed wheel
are unchanged.

Historical reproduction commands (require the removed implementation and runner):

```bash
conda run -n uv --no-capture-output uv run --directory ann-benchmarks \
  python ../benchmarks/fp16_screen.py build --artifacts ../target/fp16-new
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 0,2,4,6,8,10,12,14 \
  conda run -n uv --no-capture-output uv run --directory ann-benchmarks \
  python ../benchmarks/fp16_screen.py run --artifacts ../target/fp16-new \
  --output ../benchmarks/results/fp16-new
cargo bench -p rinnd-core --features fp16-kernels --bench distance -- fp16_
```

### Candidate profiling and membership (2026-10-01)

**Decision: retain `candidate-membership` as opt-in; defaults are unchanged.**
The first candidate optimization improves large-corpus k30 delivery without changing
graph bits or convergence. This is repeated three-seed screening, not ten-seed
statistical confirmation. Allocation/workspace reuse, copy-free distance tiles and
profile-guided compilation have not yet been implemented.

Candidate construction now reports per-iteration `candidate_phases` through Python
build statistics: `initialization`, `forward`, `reverse`, `mark`, and `release`.
Coarse timers surround the existing loops, with an untimed native path retained for
equivalence tests. The sequential implementation interleaves reverse insertion with
forward processing, so its `reverse` timer is zero. Parallel `forward` includes
local reverse insertion and allocation/growth of cross-worker reverse buckets;
`reverse` measures their merge. `release` measures priority/bucket scratch disposal,
not later destruction of the returned candidate indices. Subphases partition
`candidate_seconds`; they are not added again to build totals. Unattributed overhead
is retained in summaries. Tests compare candidate arrays, graph flags, distances and
RNG state between timed and untimed paths.

A seed-42 diagnostic profile of both complete corpora, at eight physical cores,
gave the following cumulative candidate seconds:

| Dataset | Degree | Initialization | Forward | Reverse | Mark | Release |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe-100 | 15 | 0.908 | 2.200 | 1.989 | 0.155 | 0.044 |
| GloVe-100 | 30 | 1.381 | 4.228 | 4.917 | 0.324 | 0.071 |
| NYTimes-256 | 15 | 0.217 | 0.428 | 0.282 | 0.039 | 0.001 |
| NYTimes-256 | 30 | 0.309 | 0.948 | 0.815 | 0.108 | 0.009 |

All four graphs and update-count vectors match the previous FP32 baseline exactly.
These diagnostics are in `results/candidate-phases-v1/`, using the isolated wheel
in `target/candidate-phases-v1/mask-15`. The diagnostic process builds both degrees;
subsequent paired measurements use one degree per fresh process.

The selected optimization affects candidate-heap membership only. At widths >=16,
an integer equality/OR reduction replaces the scalar early-exit duplicate scan.
The measured release wheel contains SIMD `pcmpeqd`/`por` instructions in the candidate
builder; no manual ISA dispatch, new heap representation, RNG change or accumulation
change is introduced. Heap sift and flag marking are unchanged. Widths below 16
retain the scalar scan because the initial full reduction regressed the k15 replay.
Same-binary heap replays exclude initial allocation and compare exact priorities and
indices. At width30, the guarded reduction takes about 1.019 us versus scalar
1.109 us; width60 is 2.469 versus 3.819 us. These synthetic gains do not imply equal
end-to-end gains.

Final source-matched wheels are `target/candidate-membership-v1/{wide,packed}`.
The legacy runner labels mean baseline/optimized here: both use twelve-byte FP32
updates, and only the optimized wheel enables `candidate-membership`. Native hash:
`4153632914550dcab5ce5abf798ae1207bf5dc8c04397b35e89a7124d8de6b3e`.
The existing four-feature matrix masks remain unchanged. The new `build-profile`
action builds paired variants; `--candidate-feature candidate-membership` selects
this experiment instead of update packing and disallows buffer tuning in that run.

The full-corpus screen uses seeds 42/43/44, three paired repetitions per seed,
one excluded warm-up pair per dataset/degree, and alternating variant order.
Timed processes run serially on physical cores 0,2,4,6,8,10,12,14 with OMP/BLAS/MKL
threads set to one. All 72 measured pairs and eight warm-up pairs have identical
complete graph fingerprints and iteration update counts. Delivery includes both
Python arrays. Raw results and candidate subphase summaries are in
`results/candidate-membership-large-v1/` and `results/candidate-membership-images-v1/`.

| Dataset | Degree | Baseline Seconds | Optimized Seconds | Median Paired Speedup |
| --- | ---: | ---: | ---: | ---: |
| GloVe-100 | 15 | 18.387 | 18.405 | 0.998x |
| GloVe-100 | 30 | 37.697 | 36.597 | 1.030x |
| NYTimes-256 | 15 | 5.052 | 5.035 | 1.004x |
| NYTimes-256 | 30 | 10.761 | 10.608 | 1.017x |
| MNIST | 15 | 0.869 | 0.868 | 1.006x |
| MNIST | 30 | 1.685 | 1.686 | 0.998x |
| Fashion-MNIST | 15 | 0.912 | 0.904 | 0.997x |
| Fashion-MNIST | 30 | 1.669 | 1.656 | 1.004x |

Paired speedups are medians of paired ratios, not ratios of the displayed medians.
Every measured large-corpus k30 pair is faster: GloVe 1.015-1.045x, NYTimes 1.005-1.024x.
Candidate construction itself improves 1.096x and 1.072x, respectively. GloVe k30
forward time falls from 4.232 to 3.988 s and reverse merge from 4.798 to 4.104 s;
NYTimes k30 forward falls from 0.955 to 0.938 s and reverse from 0.805 to 0.706 s.
Median process CPU time also falls (GloVe 268.0 to 260.5 CPU-seconds; NYTimes 74.82
to 73.79). Degree 15 uses the scalar scan
and its near-neutral variation is not credited as an algorithmic gain.

The image endpoints show no established delivery benefit. Their candidate phase is
small, and some paired timings vary substantially (MNIST k30 minimum ratio 0.904x;
Fashion k15 range 0.873-1.126x). No observations were discarded. Large-corpus peak
RSS is near baseline, but not identically measured: GloVe k30 is 2.827/2.843 GB and
NYTimes k30 is 1.176/1.183 GB. The optimization adds no candidate payload buffers.
No hardware-counter or cross-platform performance conclusion is claimed.

Validation: 157 release core tests pass for baseline, optimized and optimized with
the four defaults disabled; 165 pass with membership plus FP16, packing, buffer
tuning and benchmark internals. 59 Python API/adapter/harness tests pass against the
isolated optimized wheel, including candidate timing partition checks across both
builder APIs and 1/4 workers. Native editor diagnostics are clean; Python editor
missing-import diagnostics remain, while the explicit benchmark interpreter passes.
The normal installed wheel is unchanged. No query-speed or formal recall gate is
claimed; exact full-graph equality is the lossless construction check here.

Reproduce from the repository root with unused output directories:

```bash
conda run -n uv --no-capture-output uv run --directory ann-benchmarks \
  python ../benchmarks/feature_matrix.py build-profile \
  --artifacts ../target/candidate-membership-new --candidate-feature candidate-membership
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 0,2,4,6,8,10,12,14 \
  conda run -n uv --no-capture-output uv run --directory ann-benchmarks \
  python ../benchmarks/feature_matrix.py profile-updates \
  --artifacts ../target/candidate-membership-new \
  --output ../benchmarks/results/candidate-membership-new \
  --candidate-feature candidate-membership --seeds 42 43 44 --repeats 3
cargo bench -p rinnd-core --features bench-internals --bench heap -- candidate_membership
```

### Candidate workspace reuse (2026-10-01)

**Decision: keep `candidate-workspace` opt-in.** Reusing candidate arrays lowers
large-corpus initialization time and gives small delivery gains, but the image
results are mixed and memory use is not uniformly lower. The comparison is against
the four current defaults, without `candidate-membership`; this screen does not
measure combined performance. See the later combined-feature screen below.
No defaults changed.

`CandidateWorkspace` retains both index arrays and both FP32 priority arrays across
NN-descent iterations. On each use, the arrays are resized as needed and fully reset
to -1 or infinity. Reverse-edge buckets are not retained. The candidate arrays are
recycled only after update application, so packed candidate references remain valid
throughout their use. No processing order, priority generation, flag policy, distance
calculation or convergence parameter changes. Repeated-build tests compare fresh
and reused outputs, graph state and RNG across changing shapes and 1/4/8 workers.

Resets are charged to candidate initialization. The final workspace destruction is
charged to the last candidate `release` phase and its containing `candidate_seconds`
entry; whole delivery also includes all resets, recycling, cleanup and both Python
arrays. The timing phases are not counted twice. Compared with fresh allocation,
the two priority arrays now stay live during update generation/application: an
additional `8 * n_points * max_candidates` bytes in that phase, about 284 MB for
GloVe k30. This is not necessarily an increase in process peak RSS, since candidate
construction already requires those arrays and other buffers can determine the peak.

Source-matched CPython 3.10 wheels are in
`target/candidate-workspace-v1/{wide,packed}`; `packed` is the legacy runner label
for the workspace variant here, not update packing. Native source hash:
`8ac4f46250dc367e4d9e5476a0c8b514d4d2e7435b6269ac0f8049d3c23a5d53`.
The full profile is in `results/candidate-workspace-full-v1/summary.json`, with raw
per-build records, binary identities, candidate subphases and process resources.

Protocol: four full corpora, degrees 15/30, seeds 42/43/44, three paired repetitions
per seed, one excluded warm-up pair per endpoint, alternating variant order, and
one graph build per process. Runs use eight physical cores 0,2,4,6,8,10,12,14 with
OMP/BLAS/MKL threads set to one. All 72 measured pairs and eight warm-up pairs have
identical full graph fingerprints and iteration update counts. Imported binary
hashes match their build manifests. This is exploratory profiling, not ten-seed
statistical confirmation; no query speed or lossy recall claim is made.

Complete-delivery medians in seconds. Paired speedups are medians of the paired
baseline/workspace ratios, not ratios of the displayed medians:

| Dataset | Degree | Baseline | Workspace | Paired Speedup | Paired Range |
| --- | ---: | ---: | ---: | ---: | --- |
| GloVe-100 | 15 | 18.410 | 17.978 | 1.022x | 1.014-1.033x |
| GloVe-100 | 30 | 37.589 | 37.047 | 1.014x | 0.997-1.028x |
| NYTimes-256 | 15 | 5.043 | 5.006 | 1.009x | 0.994-1.026x |
| NYTimes-256 | 30 | 10.782 | 10.669 | 1.015x | 0.973-1.032x |
| MNIST | 15 | 0.875 | 0.872 | 0.998x | 0.961-1.017x |
| MNIST | 30 | 1.705 | 1.680 | 1.014x | 1.006-1.136x |
| Fashion-MNIST | 15 | 0.916 | 0.934 | 0.979x | 0.952-1.232x |
| Fashion-MNIST | 30 | 1.677 | 1.673 | 1.002x | 0.997-1.025x |

The initialization reduction is consistent with the intended optimization:

| Dataset | Degree | Initialization Baseline / Workspace | All Candidate Work Baseline / Workspace |
| --- | ---: | --- | --- |
| GloVe-100 | 15 | 0.873 / 0.479 s | 5.181 / 4.774 s |
| GloVe-100 | 30 | 1.366 / 0.776 s | 10.826 / 10.262 s |
| NYTimes-256 | 15 | 0.228 / 0.126 s | 0.984 / 0.896 s |
| NYTimes-256 | 30 | 0.343 / 0.193 s | 2.237 / 2.112 s |

Large-corpus forward and reverse processing remain close to baseline. Every seed's
median delivery improves at these four endpoints, but individual pairs are slower
at three of them. Median process CPU changes are much smaller than wall-time gains
in some cases (GloVe k30: 268.16 / 267.85 CPU-seconds). These results do not establish
a general scaling or memory-bandwidth explanation. No observations were excluded.

Peak RSS medians (decimal GB) are GloVe k15 2.036 / 2.045, k30 2.826 / 2.815;
NYTimes k15 0.966 / 0.992, k30 1.180 / 1.185. The mixed image results also matter:
Fashion-MNIST k15 has a slower median for every seed, almost unchanged candidate
time (0.0524 / 0.0519 s), and peak RSS 0.363 / 0.390 GB. It is not treated as a
speedup or dismissed as host interference. MNIST k30 improves in every pair, but
has a wide timing range. The retained scratch is a workload-dependent tradeoff.

Validation: 158 release core tests pass for the source-matched baseline and workspace
wheels, and for workspace reuse with the four defaults disabled. All 166 tests pass
with workspace, membership, FP16, packing, buffer tuning and benchmark internals
enabled together. All 59 Python API/adapter/harness tests pass against the isolated
workspace wheel. Native editor diagnostics are clean; Python editor missing-import
diagnostics persist despite passing tests in the explicit benchmark interpreter.

Reproduce from the repository root, choosing unused artifact/output directories:

```bash
conda run -n uv --no-capture-output uv run --directory ann-benchmarks \
  python ../benchmarks/feature_matrix.py build-profile \
  --artifacts ../target/candidate-workspace-new --candidate-feature candidate-workspace
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 0,2,4,6,8,10,12,14 \
  conda run -n uv --no-capture-output uv run --directory ann-benchmarks \
  python ../benchmarks/feature_matrix.py profile-updates \
  --artifacts ../target/candidate-workspace-new \
  --output ../benchmarks/results/candidate-workspace-new \
  --candidate-feature candidate-workspace --seeds 42 43 44 --repeats 3
```

### Combined candidate features (2026-10-02)

**Decision: retain both candidate features as opt-in.** The combination improves
every measured large-corpus pair, especially degree 30, but consistently regresses
Fashion-MNIST degree 15. This screen compares the four approved defaults with those
same defaults plus `candidate-membership,candidate-workspace`. Neither packing,
buffer tuning nor FP16 is enabled. Native implementation and default features are
unchanged. The runner-only `--candidate-feature candidate-combined` option selects
the two existing Cargo features; it is not a new Cargo feature.

Isolated CPython 3.10 wheels: `target/candidate-combined-v1/{wide,packed}`.
The legacy `wide`/`packed` labels mean baseline/combined here, not update packing.
Both manifests match current native source hash
`8ac4f46250dc367e4d9e5476a0c8b514d4d2e7435b6269ac0f8049d3c23a5d53`.
Results: [full paired summary](results/candidate-combined-full-v1/summary.json),
with raw per-build records and logs alongside it. All endpoint summary fields were
recomputed from the raw records. Native binary and harness hashes, CPU affinity
and thread environment were verified against the profile manifest.

Protocol: the four complete training corpora, degrees 15/30, seeds 42/43/44 and
three paired repetitions per seed. One excluded warm-up pair per endpoint,
alternating variant order, one graph per process, eight physical cores
0,2,4,6,8,10,12,14, and OMP/OpenBLAS/MKL threads set to one. All **72 measured pairs
and eight warm-up pairs** have identical full graph hashes (indices and distance
bits) and iteration update counts, including across repetitions. Complete delivery
includes candidate resets, final workspace cleanup and both Python arrays. No
observations were discarded. Three seeds remain exploratory, not formal ten-seed
confirmation; query performance was not measured.

Complete-delivery medians in seconds; paired ratios are medians of baseline/combined
ratios, not ratios of the displayed medians:

| Dataset | Degree | Baseline | Combined | Paired Speedup | Paired Range | Faster Pairs |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| GloVe-100 | 15 | 18.313 | 17.971 | 1.020x | 1.011-1.025x | 9/9 |
| GloVe-100 | 30 | 37.598 | 36.062 | 1.046x | 1.005-1.066x | 9/9 |
| NYTimes-256 | 15 | 5.065 | 5.014 | 1.017x | 1.001-1.119x | 9/9 |
| NYTimes-256 | 30 | 10.913 | 10.454 | 1.037x | 1.022-1.061x | 9/9 |
| MNIST | 15 | 0.877 | 0.875 | 0.997x | 0.967-1.011x | 3/9 |
| MNIST | 30 | 1.696 | 1.672 | 1.011x | 1.001-1.022x | 9/9 |
| Fashion-MNIST | 15 | 0.913 | 0.936 | 0.972x | 0.961-0.993x | 0/9 |
| Fashion-MNIST | 30 | 1.665 | 1.653 | 1.008x | 0.991-1.022x | 8/9 |

Candidate-phase medians (baseline / combined, seconds):

| Dataset | Degree | Initialization | Forward | Reverse | Total Candidate Work |
| --- | ---: | --- | --- | --- | --- |
| GloVe-100 | 15 | 0.869 / 0.482 | 2.161 / 2.168 | 1.943 / 1.952 | 5.163 / 4.801 |
| GloVe-100 | 30 | 1.382 / 0.781 | 4.208 / 4.010 | 4.846 / 4.098 | 10.855 / 9.297 |
| NYTimes-256 | 15 | 0.225 / 0.127 | 0.445 / 0.453 | 0.279 / 0.281 | 0.988 / 0.901 |
| NYTimes-256 | 30 | 0.337 / 0.193 | 1.001 / 0.922 | 0.815 / 0.710 | 2.256 / 1.929 |

At degree 30 both intended improvements are visible: lower initialization/reset
time and lower duplicate-check processing time. Candidate time falls about 14% on
both large corpora. Degree 15 retains scalar membership, so its candidate savings
are mainly initialization. GloVe k30 process CPU medians fall from 268.80 to 260.62
CPU-seconds; NYTimes k30 from 75.97 to 74.00. These paired results establish the
combination's benefit against baseline here, not a direct ranking against the
earlier independently timed single-feature screens or a claim of additive gains.

Retained priority arrays still cost `8 * n_points * max_candidates` bytes during
updates, about 284 MB at GloVe k30. Process peak RSS medians (decimal GB,
baseline / combined): GloVe k15 2.048 / 2.043, k30 2.821 / 2.817;
NYTimes k15 0.966 / 0.991, k30 1.179 / 1.182; MNIST k15 0.388 / 0.390,
k30 0.534 / 0.540; Fashion-MNIST k15 0.363 / 0.390, k30 0.537 / 0.537.
The small lower peaks at some endpoints do not imply a memory-saving optimization.

Fashion-MNIST k15 regresses for every pair and every seed median. Candidate time is
essentially unchanged (0.0518 / 0.0520 s), while the measured update-bookkeeping
residual rises from 0.0016 to 0.0241 s. NYTimes k15 also has a larger residual
(0.0057 / 0.0611 s), partly offsetting its initialization savings. This residual is
total update time minus generation/application time; it does not identify a specific
allocator or cleanup cause. No such cause is asserted without further profiling.
The NYTimes k15 upper paired ratio of 1.119x is retained, not presented as typical.

Validation: source-matched baseline and combined wheels each passed 158 release
core tests. All 61 Python API/adapter/harness tests pass against the combined wheel,
including CLI dispatch and exact combined feature selection. Native editor
diagnostics are clean; the existing Python editor missing-import diagnostics remain
despite passing tests in the explicit benchmark interpreter. The normal installed
wheel is unchanged.

Reproduce from the repository root using unused output directories:

```bash
conda run -n uv --no-capture-output uv run --directory ann-benchmarks \
  python ../benchmarks/feature_matrix.py build-profile \
  --artifacts ../target/candidate-combined-new --candidate-feature candidate-combined
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 0,2,4,6,8,10,12,14 \
  conda run -n uv --no-capture-output uv run --directory ann-benchmarks \
  python ../benchmarks/feature_matrix.py profile-updates \
  --artifacts ../target/candidate-combined-new \
  --output ../benchmarks/results/candidate-combined-new \
  --candidate-feature candidate-combined --seeds 42 43 44 --repeats 3
```

### Fashion-MNIST allocation regression (2026-10-02)

The initial combined-feature regression is localized to recurring update-bucket
allocation, not distance calculations or final workspace cleanup. Originally,
`update_iteration_configured` reserved every producer's destination buckets serially
on the calling thread. Fashion-MNIST k15 reserves about 65 MB total bucket capacity.
Its original combined profile has roughly 6 ms of extra update residual per
iteration after the first, even in late iterations with little update work.

A temporary `RINND_PROFILE_UPDATE_STORAGE` probe separated allocation, reset and
release. In the combined wheel, later allocations cost about 5.3 ms each, release
0.14-0.56 ms, and reset less than 1 microsecond. Logging also made the baseline
allocations slow: an important observer effect, not a fair baseline for the original
regression. Disabling logging on the same wheels restored the total residual gap
(1.63 / 24.51 ms), with delivery 0.905 / 0.931 s.

On this glibc 2.39 host, a process-local `MALLOC_MMAP_THRESHOLD_=131072` diagnostic
reduced later allocations to about 0.16 ms in both logged variants, supporting
allocator-policy sensitivity. Complete delivery was worse (0.967 / 0.940 s), so
this setting is not recommended. The exact allocator-internal state transition
was not established. No system setting or persistent environment change was made.
Temporary probe code and logging were removed from the final source.

The retained fix is limited to `candidate-workspace`: allocate each producer's
bucket vector with an indexed Rayon parallel iterator. Default serial allocation
is unchanged. Indexed collection preserves producer/destination ordering; capacity,
candidate IDs, distances, update order and convergence are unchanged. Buffers still
drop each iteration, with all allocation/release charged to full update and graph
delivery time. No additional retained update workspace or metric changes.

Diagnostic artifacts are preserved separately:

- `target/candidate-storage-probe-v1`, native SHA
  `4c4af958f019e4d285b857469405e04ddc5fc68deb12ac6785a4db80e5e88646`;
  results `candidate-storage-probe-fmnist-v1`,
  `candidate-storage-probe-disabled-fmnist-v1`, and
  `candidate-storage-probe-mmap-fmnist-v1` under `benchmarks/results`.
  Each uses seed 42, one measured and one warm-up pair per degree. Per-build logs
  contain allocation details for the two logging-enabled runs.
- `target/candidate-storage-workers-v1`, native SHA
  `d1df6f74d3aefd3b595ffc57acef163e1802498c4d06bb1d26ec845708be4bb6`;
  results `candidate-storage-workers-fmnist-v1`. This intermediate worker-allocation
  variant still contained the disabled probe and is not the final implementation.
- Clean wheels: `target/candidate-storage-workers-v2/{wide,packed}`, native SHA
  `7b3f8522c30c9a0808f964145e41eef5d27443367baa6550f89e8ea3cbf5174f`.
  Here `wide` means approved defaults; `packed` means combined candidate features
  including worker allocation, not packed update records.

The direct [before/after comparison](results/candidate-storage-workers-fmnist-direct-v2/summary.json)
pairs the immutable pre-fix combined wheel in `target/candidate-combined-v1/packed`
with the clean fixed combined wheel. Both have identical Cargo feature sets; the
profile records their distinct source/binary identities. Full Fashion-MNIST,
seeds 42/43/44, three repetitions each, one excluded warm-up pair per degree,
alternating order, fresh processes, eight physical cores 0,2,4,6,8,10,12,14,
OMP/OpenBLAS/MKL threads one, no logging or allocator tuning. All 18 measured and
two warm-up pairs have identical full graph hashes and iteration counts.

| Degree | Before / Fixed Delivery | Paired Speedup | Paired Range | Update Residual Before / Fixed | Peak RSS Before / Fixed |
| ---: | --- | ---: | --- | --- | --- |
| 15 | 0.928 / 0.903 s | 1.028x | 1.018-1.038x | 23.913 / 2.276 ms | 390.5 / 372.5 MB |
| 30 | 1.642 / 1.632 s | 1.006x | 1.000-1.011x | 15.633 / 13.346 ms | 536.9 / 533.8 MB |

Every measured pair improves at both degrees, including all resets, release and
both Python arrays. CPU medians are 6.394 / 6.333 seconds at k15 and 11.909 / 11.877
at k30. RSS is decimal MB. This is three-seed evidence on this host/allocator,
not a portable guarantee or formal statistical confirmation.

A separate [default-versus-fixed screen](results/candidate-storage-workers-fmnist-v2/summary.json)
uses the same Fashion-MNIST protocol. Delivery medians are 0.922 / 0.918 s at k15
(median paired speedup 1.022x, range 0.983-1.038x), and 1.677 / 1.642 s at k30
(1.022x, range 1.004-1.028x). Every seed median improves, though individual k15
pairs still vary. All 18 measured and two warm-up pairs are exact. The baseline's
allocation residual/RSS varies between builds/runs; the direct old/new comparison
avoids crediting that unrelated baseline variation to the fix.

The [cross-dataset check](results/candidate-storage-workers-other-v2/summary.json)
uses the same cores, full corpora and three seeds, with one measured repetition
and one warm-up pair per endpoint. All 18 measured and six warm-up pairs are exact.
Paired ratios compare approved defaults to the fixed combined features:

| Dataset | Degree | Baseline / Fixed Delivery | Paired Speedup | Peak RSS Baseline / Fixed |
| --- | ---: | --- | ---: | --- |
| MNIST | 15 | 0.867 / 0.859 s | 1.012x | 387.9 / 380.8 MB |
| MNIST | 30 | 1.692 / 1.658 s | 1.021x | 537.1 / 547.4 MB |
| GloVe-100 | 15 | 18.414 / 17.968 s | 1.025x | 2036.6 / 2054.5 MB |
| GloVe-100 | 30 | 37.290 / 35.725 s | 1.043x | 2827.7 / 2826.5 MB |
| NYTimes-256 | 15 | 5.022 / 4.899 s | 1.026x | 967.9 / 972.6 MB |
| NYTimes-256 | 30 | 10.869 / 10.428 s | 1.033x | 1176.9 / 1192.9 MB |

Every large-data pair improves; MNIST k15 ranges 0.986-1.032x. Memory is mixed,
not uniformly reduced: NYTimes k30 is about 16 MB higher. This smaller check is
not a direct before/after measurement of the allocation fix on the large corpora.
All 54 measured and ten warm-up pairs across the three clean runs were rechecked
for graph hashes, iteration counts, binary provenance, affinity and every summary
field, including equality across runs. No observations were discarded.

Validation: 158 release core tests pass for both clean wheels and workspace reuse
with the four defaults disabled; 166 pass with all experimental features enabled.
All 61 Python API/adapter/harness tests pass against the fixed wheel. Native editor
diagnostics are clean. Defaults and the normal installed wheel remain unchanged.

Reproduce the clean Fashion-MNIST comparison using unused directories:

```bash
conda run -n uv --no-capture-output uv run --directory ann-benchmarks \
  python ../benchmarks/feature_matrix.py build-profile \
  --artifacts ../target/candidate-storage-new --candidate-feature candidate-combined
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  taskset -c 0,2,4,6,8,10,12,14 \
  conda run -n uv --no-capture-output uv run --directory ann-benchmarks \
  python ../benchmarks/feature_matrix.py profile-updates \
  --artifacts ../target/candidate-storage-new \
  --output ../benchmarks/results/candidate-storage-new \
  --candidate-feature candidate-combined --datasets fashion-mnist-784-euclidean \
  --seeds 42 43 44 --repeats 3
```

### Earlier distance batching experiments

The `rinnd-core/batched-euclidean` feature enables four-candidate AVX2/FMA distance
evaluation in NN-descent updates and greedy query traversal. Each candidate keeps
the original accumulation and reduction order. Heap insertion, candidate order,
termination bounds and convergence settings are unchanged. With this feature alone,
non-Euclidean metrics retain their original update/traversal loops; unsupported SIMD platforms retain
the scalar distance fallback. This feature is experimental and disabled by default.

At 784 dimensions, the pinned single-core Criterion benchmark measured four
existing distance calls at about 324 ns versus 133 ns for the new kernel. Complete
graph comparisons on 10,000-row subsets across all four datasets and three seeds
produced identical indices/distances and per-row recall. Early candidates were
also screened at 1, 8 and 16 physical threads. These are not release gates.

The final isolated wheel screen used eight physical cores, seed 42, three timing
repetitions, graph k=15/30, and full training corpora with 200 fixed official tuning
queries. Speedups are median paired baseline time / candidate time:

| Dataset | Graph k=15 | Graph k=30 | Query QPS range over epsilon 0/0.1/0.3/0.6/1 |
| --- | ---: | ---: | ---: |
| MNIST | 1.116x | 1.220x | 1.020-1.146x |
| Fashion-MNIST | 1.103x | 1.202x | 1.059-1.117x |
| GloVe-100 | 1.000x | 1.011x | 0.993-1.009x |
| NYTimes-256 | 1.019x | 1.258x | 0.993-1.027x |

Every graph and query-output fingerprint matched the baseline in this final screen.
NYTimes construction timings varied substantially across screens; its apparent
gain is not attributed to Euclidean SIMD, which it does not use. Angular query
changes are near measurement noise, not established improvements. Raw final data
is in `results/batched-final/`. Earlier experiments are in `leaf-buckets-compare`,
`four-build-compare`, `four-query-compare`, `four-isolated-query`, and `batched-scaling`.
The earlier combined traversal introduced an angular regression; the final version
isolates batching from original angular/quantized loops to remove that overhead.

Destination-bucket leaf initialization was tested first and rejected: output was
identical, but end-to-end gains were generally only 0-2%, with NYTimes regressions.
The production routing change was removed; its regression test remains.

Build the opt-in candidate from inside `ann-benchmarks`:

```bash
uv run --with maturin maturin build --release \
  --manifest-path ../crates/rinnd/Cargo.toml \
  --no-default-features \
  --features rinnd-core/batched-euclidean \
  --interpreter "$PWD/.venv/bin/python" --out ../target/wheels/batched-isolated-final
```

The candidate is installed only in `target/perf-python/batched-isolated-final`,
not in the ordinary benchmark environment. From `ann-benchmarks`, prefix harness
commands with `PYTHONPATH="$PWD/../target/perf-python/batched-isolated-final"` to
select it. Baseline imports are isolated in `target/perf-python/baseline`.
Binary hashes in measurement output verify which implementation ran.

Before enabling by default: finish the declared ten-seed, five-repeat paired
confirmation, full-corpus sampled graph recall, held-out query curves, memory/tail
checks and final-candidate scaling across threads/platforms. Exact outputs in these
screens are strong local evidence, not a universal recall or performance guarantee.

## Angular batching and cache experiments

`rinnd-core/batched-angular` independently enables batching for `Cosine`,
`InnerProduct`, `Dot`, `AlternativeDot`, and `DirectNormalizedCosine`. Euclidean
also exposes four-result square-root correction under `batched-euclidean`.
Other metrics keep their existing individual-distance implementation and default
four-call fallback; they are not silently opted into the batched traversal.

Raw cosine shares query loads and query-norm accumulation across four candidates.
Inner product and clamped dot use four independent accumulators. Normalized cosine
and logarithmic dot preserve the existing four accumulators *per candidate*,
including their horizontal reduction and scalar tail. Their four-result API uses
two paired-candidate kernels, avoiding sixteen simultaneously live accumulators
on AVX2. No log/clamp, normalization or search-bound policy is changed.

Pinned hot-data Criterion results (15 samples, 0.5 s warm-up, 1 s measurement):

| Kernel | 100 dimensions | 256 dimensions | 784 dimensions |
| --- | ---: | ---: | ---: |
| Raw cosine | 1.78x | 2.61x | 2.92x |
| Inner product | - | 2.02x | 2.66x |
| Logarithmic normalized dot | 1.15x | 1.21x | 1.42x |
| Direct normalized cosine | 1.06x | 1.10x | 1.35x |

These kernel ratios do not predict complete graph gains. A three-seed (42-44),
three-repeat, eight-physical-core screen on the same 10k graph subsets compared
`batched-angular-v1` against the previous Euclidean-only `batched-isolated-final`:

| Dataset | Graph delivery k=15 | Graph delivery k=30 |
| --- | ---: | ---: |
| MNIST | 1.009x | 1.001x |
| Fashion-MNIST | 1.006x | 1.007x |
| GloVe-100 | 1.008x | 1.016x |
| NYTimes-256 | 1.009x | 1.020x |

The full-training query screen used seed 42, five repetitions and 200 tuning
queries, compared at identical epsilon values. Query QPS speedups:

| Dataset | epsilon=0 | 0.1 | 0.3 | 0.6 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MNIST | 0.989x | 0.989x | 0.987x | 0.993x | 1.000x |
| Fashion-MNIST | 0.991x | 1.031x | 1.036x | 1.051x | 1.038x |
| GloVe-100 | 1.062x | 1.082x | 1.105x | 1.088x | 1.072x |
| NYTimes-256 | 0.983x | 1.050x | 1.069x | 1.093x | 1.102x |

Graph fingerprints (indices and distance bits), query fingerprints and per-row
recalls matched in every comparison. Image kernels are unchanged in this comparison;
their timing variation is not credited to angular batching. NYTimes at epsilon=0
is slower in this screen and must be included in confirmation, not averaged away.
Data: `results/angular-cache-graph/` and `results/angular-query/`.

Two separately gated cache experiments were implemented, measured and removed:

- Upcoming candidate-vector and destination-heap prefetching: graph speedups versus
  batching alone were 0.987/0.972x MNIST, 0.965/0.951x Fashion, 0.960/0.965x GloVe,
  1.011/1.027x NYTimes (k=15/30). Results in `angular-cache-graph` with the isolated
  `angular-prefetch-v1` wheel. Prefetching generation and application was tested
  together; these results do not identify which part caused the regressions.
- Compact heap-root threshold snapshots, refreshed before each update-generation
  block: 0.993/1.004x MNIST, 1.004/0.995x Fashion, 0.979/1.002x GloVe,
  0.979/1.005x NYTimes. Results in `results/angular-thresholds-graph/` with the
  `angular-thresholds-v1` wheel. Copy/allocation costs were included in timing.

All cache-experiment graph outputs also matched. These are subset results, not
evidence against those strategies at every corpus size. Update records remain
12 bytes, with natural 4-byte alignment; heap IDs/distances/flags remain separate
arrays totaling 9 bytes per neighbor. Padding updates to 16 bytes would add 33%
record traffic; padding to cache lines is not justified without false-sharing
evidence. Destination ownership already limits concurrent heap writes to disjoint
rows. Finer destination tiling and reusable candidate packing remain hypotheses:
measure full-scale generation/application times and cache/TLB misses separately,
and preserve per-row insertion order and block-level threshold timing.

The closest next metric kernel is Manhattan (existing AVX2 absolute-difference
reduction). Bit-packed Hamming/Jaccard need wider integer/popcount kernels;
probability metrics need metric-specific sqrt/log and zero-case handling.
Neither those kernels nor a new packed/aligned heap representation are implemented.

For the retained angular candidate, add
`--features rinnd-core/batched-euclidean,rinnd-core/batched-angular` to the build
command above and use a new output directory. The measured wheel is isolated in
`target/wheels/batched-angular-v1`, with imports in `target/perf-python/batched-angular-v1`.
The ordinary Python environment remains baseline. Tests cover exact kernel bits
at SIMD boundaries, signed/zero vectors, complete construction at multiple thread
counts and degrees, and reused query workspaces across epsilon values. Full recall
confirmation, performance confidence bounds, non-AVX2 execution and final scaling
remain outstanding. Neither batching feature is enabled by default.

## Profiling without perf

`build_stats` now includes per-iteration `update_generation_seconds` and
`update_application_seconds`. Each is wall time summed over source blocks around
the corresponding parallel phase, including scheduling and waiting. Timers are
outside worker inner loops. The existing `update_seconds` remains the enclosing
total: its remainder includes buffer setup/clear/drop and instrumentation overhead.
The new fields are subsets of that total, not extra terms in `nn_descent_seconds`.
They do not distinguish CPU arithmetic, memory stalls or individual worker imbalance.

The `profile` CLI mode measures graph construction through first array delivery
against the complete training corpus, without needing an exact graph reference:

```bash
# From ann-benchmarks, after building/installing an instrumented wheel separately:
PYTHONPATH="$PWD/../target/perf-python/phase-profile-v1" \
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
taskset -c 0,2,4,6,8,10,12,14 uv run python ../benchmarks/benchmark_recall.py \
  profile data/glove-100-angular.hdf5 ../benchmarks/results/profile-glove-t8.json \
  --threads 8 --seeds 42 --repeats 2
```

It records complete graph fingerprints, per-stage timings, binary provenance and
process peak RSS. Recall dictionaries are empty and `detail.recall_status` is
`not_evaluated`; this mode cannot satisfy recall promotion gates. Output paths
must be new. `--ordinary-index` measures graph delivery for a lazy search-capable
index, not search preparation or query traversal. Query profiling remains separate.

The first full-scale screen uses the isolated `phase-profile-v1` wheel with both
batching features, k=15/30, seed 42 and two repetitions at one/eight physical cores.
An uninstrumented `batched-angular-v1` wheel is compared at eight cores with
alternating binary order by dataset. Raw artifacts: `results/phase-profile-full/`.
This is bottleneck triage, not a statistically confirmed timing comparison.
Cross-thread speedups are operational measurements: candidate RNG/ordering depends
on thread count, so the amount of algorithmic work can differ between one and eight
cores. Fingerprints are compared between binaries at the same thread count.

The one-core GloVe run was stopped after more than eleven minutes; the original
series is incomplete. Completed MNIST/Fashion and eight-core GloVe artifacts remain
available. The subsequent candidate/leaf screen below covers all four full corpora
at eight physical cores, including NYTimes.

## Candidate and leaf experiments

Two additional features remain opt-in, with default behavior unchanged:

- `rinnd-core/compact-candidates`: stores each reverse-candidate record in 12 bytes,
  encoding the new/old flag in the sign of the nonnegative candidate ID. Destination
  routing, priorities, insertion order and RNG consumption are unchanged.
- `rinnd-core/batched-leaves`: uses the existing bit-preserving distance batches
  during leaf pair generation, preserving pair order and the strict update threshold.
  Requires the corresponding distance batching feature and dimension >= 32.

The isolated `compact-leaves-v1` wheel enables these plus `batched-euclidean` and
`batched-angular`. Its comparison baseline is `phase-profile-v1`, which already
enables both distance features. The following gains are incremental, not relative
to the original unoptimized build.

Full-corpus screen: eight physical cores, seeds 42/43, one repetition per seed,
baseline-first for seed 42 and candidate-first for seed 43. Ratios are medians of
paired baseline/candidate times, including first delivery of both graph arrays:

| Dataset | Graph k15 speedup | Graph k30 speedup | Baseline / candidate peak RSS (GB) |
| --- | ---: | ---: | ---: |
| MNIST | 1.080x | 1.093x | 0.582 / 0.547 |
| Fashion-MNIST | 1.088x | 1.096x | 0.581 / 0.551 |
| GloVe-100 | 1.030x | 1.035x | 3.464 / 2.737 |
| NYTimes-256 | 1.020x | 1.064x | 1.423 / 1.251 |

GloVe candidate construction improves 1.094/1.101x at k15/k30; NYTimes improves
1.102/1.142x. Image leaf initialization improves 1.439-1.460x. GloVe peak RSS is
about 21% lower, NYTimes about 12% lower. RSS is a process-lifetime high-water mark
covering both degrees, not isolated candidate storage. NYTimes build time varies
substantially by seed; paired comparisons are essential. All complete graph
fingerprints and update counts match. Artifacts: `results/compact-leaves-full/`.

Follow-up exact 10k-subset checks across all four datasets, three seeds and three
repetitions match graph fingerprints and per-row recalls. Query checks use the full
training corpora, 200 tuning queries, seed 42, three repetitions and epsilon
0/0.1/0.3/0.6/1: all query fingerprints and recalls match. Query speed ratios range
from 0.907x to 1.059x, with the largest slowdown on MNIST. A reversed-order MNIST
repeat with five repetitions yields 0.976-1.009x. There is no established query gain
from these construction changes, and query timing nonregression remains unresolved.
Artifacts: `results/compact-leaves-validation/`.

Three implemented alternatives were removed after isolated full-corpus screens
(seed 42, one repetition, eight physical cores). All preserved graph fingerprints:

- Gathering whole candidate-row vectors into reusable contiguous scratch: total
  speedups 0.865-0.952x across MNIST/GloVe/NYTimes; update generation 0.583-0.875x.
  The packing cost outweighed reuse in this implementation.
- Cached four-way tree projections: forest speedups 0.991-1.015x across those
  datasets, insufficient evidence of a benefit despite exact partitions and RNG.
- Hole-based candidate heap sift: GloVe candidate speedups 0.992/0.966x at k15/k30;
  reducing stores did not improve this workload.

Raw isolated artifacts are under `results/packed-vectors-full/`,
`results/batched-tree-full/`, and `results/candidate-hole-full/`. Positive isolated
screens are under `results/compact-candidates-full/` and `results/batched-leaves-full/`.
Rejected wheels remain separate immutable artifacts; their features are removed.

Next hypotheses worth measuring are candidate allocation/reset versus reverse merge
cost, and small two-dimensional distance tiles that reuse vector loads without
gathering full rows or changing accumulation order. Tree hyperplane scratch reuse
is another bounded experiment. The existing breadth-first tree builder changes
random choices, so it is not an exact-output substitution. Without hardware counters,
these are hypotheses, not diagnosed cache or bandwidth bottlenecks.

Validation: 141 core tests pass with default features and with all four features
in release mode; 45 benchmark/adapter/Python API tests pass against the combined
wheel. These screens remain exploratory. Ten paired seeds, five repetitions,
held-out query curves, full-corpus sampled exact references and platform/thread
checks are still required before promotion. The normal Python installation is
unchanged; the combined wheel is in `target/wheels/compact-leaves-v1`, with an
isolated import target at `target/perf-python/compact-leaves-v1`.

## Feature matrix and default confirmation

`feature_matrix.py` builds all 16 combinations of the four optimization flags.
Bit order is Euclidean batching (1), angular batching (2), compact candidates (4),
leaf batching (8). Mask 0 is the control and mask 15 enables all four. Each build
uses `--no-default-features`, explicit core features, an isolated Python target,
source/binary manifests and release core tests. The binding crate explicitly
forwards core defaults only through its own default feature, preserving an opt-out.
The runner guards resumption with job manifests and verifies imported binary hashes.

All 16 variants passed 141 release core tests each. The initial screen used seed 42,
three repetitions, eight physical cores, all four exact 10k graph subsets, and full
training corpora with 200 tuning queries per query run. Every graph and query
fingerprint and per-row recall matched mask 0. Raw files:
`results/feature-matrix-screen/`; binaries: `target/feature-matrix-v1/mask-*/`.

Mask 15 is the fixed confirmation candidate, chosen before inspecting held-out data:

| Dataset | Subset graph speedup k15 / k30 | Tuning query QPS speedup range |
| --- | ---: | ---: |
| MNIST | 1.215 / 1.316 | 1.079-1.177 |
| Fashion-MNIST | 1.205 / 1.315 | 1.069-1.146 |
| GloVe | 1.005 / 1.015 | 1.041-1.153 |
| NYTimes | 1.044 / 1.295 | 1.019-1.074 |

These are exploratory ratios against the all-flags-off control. No defaults have
yet changed. The user chose the original full confirmation rather than a relaxed
local promotion. The frozen confirmation protocol is:

- Masks 0/15; fresh seeds 100-109; five timing repetitions; eight physical cores
  0,2,4,6,8,10,12,14; BLAS/OMP/MKL threads one. Binary order alternates by seed.
- Graph k15/30 on each full corpus, scored on 2,048 sampled training rows searched
  exhaustively against the full corpus. Reference seed 20260930; immutable references
  `results/ground_truth/*-full-s2048-k30.hdf5`. Full graph fingerprints also compared.
- Query k10 on the entire untouched 80% confirmation split, epsilon
  0/0.1/0.3/0.6/1, unchanged constructor/search parameters. Invalid NYTimes official
  truth rows remain reported; no post-selection filtering or repair.
- Recall family: 36 endpoints (four datasets times two graph degrees times two
  recall metrics, plus four datasets times five query epsilons). One-sided 95%
  Student-t/Bonferroni bounds on paired seed means; minimum difference -0.001.
- Timing family: 28 endpoints (eight graph cases and twenty query cases). Within
  each seed take the median timing over repetitions, then bound the mean log paired
  speedup with the same simultaneous one-sided confidence level. Require lower
  speedup bound >= 1.0 at every endpoint; inconclusive endpoints block promotion.
- Report process peak RSS and query p99 ratios separately. Seed-level inference is
  conditional on evaluated rows. Identical full graph fingerprints establish zero
  observed graph recall difference on every row for those seeds, not just the sample;
  if fingerprints differ, stop rather than infer full-corpus quality from seed-only
  bounds. This does not establish guarantees for unseen seeds or other machines.

The confirmation report refuses missing/unpaired repetitions and seeds. No candidate
switching or epsilon retuning is allowed based on confirmation results. This confirms
the unchanged policy's measured curve, not a newly tuned high-recall Pareto frontier.
Defaults remain unchanged if any required endpoint fails or remains inconclusive.

### Confirmation blocked by degenerate leaf

The original angular confirmation stopped at NYTimes seed 105, mask 15, before
the first graph record: leaf initialization requested 2,070,458,127,744 bytes.
A bounded diagnostic reproduced the identical abort in mask 0, so this is a
shared baseline defect, not evidence of a feature-specific regression. The eager
reserve multiplied the global maximum leaf size across every leaf in a block.
It now uses saturating arithmetic and caps the initial reserve at 1,048,576 update
records per worker; vectors can still grow to hold actual updates. Pair generation,
filtering and insertion order are unchanged. This is not a total-memory bound.

Both repaired configurations pass 142 release core tests. Their isolated artifacts
are in `target/feature-matrix-reserve-v2/` (masks 0/15). Under a 16 GiB address-space
limit both passed the failed reservation but remained in leaf initialization until
a 180-second diagnostic timeout each. Oversized leaves still require exhaustive
pair work; completion and full-output equality for seed 105 are not yet verified.
Changing degenerate tree partition policy would be a separate correctness change
and require a new source-matched confirmation, not resuming mixed binaries.

Original artifacts and the failure log remain in `results/feature-default-confirmation/`.
All image graph confirmation runs completed and passed; angular runs completed
GloVe seeds 100-105 and NYTimes seeds 100-104 before the abort. Held-out query
confirmation has not run. Default promotion is blocked; no benchmark is running.

### Degenerate split repair

The production depth-first builder now rejects non-finite planes and retries
empty-sided partitions, up to eight attempts. A regression fixture reproduces
empty-sided angular partitions on nearly collinear float32 vectors: normalizing
their tiny directional difference can produce a plane that puts every point on
the same side. Previously a single such partition terminated the entire node as
an oversized leaf.

If every attempt fails, construction shuffles the node's indices and divides them
at the midpoint, storing a zero plane and zero offset for retained trees. Query
traversal uses the existing randomized tie behavior for that plane. This is a
non-geometric fallback, not an assertion that duplicate vectors are separable.
Successful ordinary splits and successful randomized tie partitions retain their
existing behavior. An initial attempt to reject all zero planes was discarded
after it changed NYTimes low-epsilon tuning recall substantially.

The configured maximum geometric-tree depth remains enforced. At leaf
initialization, all inputs are subdivided into borrowed groups no larger than the
configured leaf size (minimum one), after removing sentinel tails. This bounds
pair work for a leaf with N valid IDs to O(N * leaf_size), rather than O(N^2).
It deliberately omits cross-group initialization pairs; ordinary NN-descent still
refines the graph afterward. Retained query-tree leaves are not truncated. This
handling safeguard also covers depth-limited and experimental breadth-first
leaves; the breadth-first split policy itself is unchanged. The earlier bounded
eager-reserve fix remains in place.

Final artifacts: `target/feature-matrix-tree-v4/`, masks 0/15, and
`results/degenerate-tree-repair-v4/`. Both configurations pass 146 release core
tests, including near-collinearity, duplicates, zero/non-finite planes, depth
limits, point coverage, retained/leaf-only agreement and bounded initialization
with sentinels. The final wheel passes 48 Python benchmark/adapter/API tests.

Full NYTimes seed 105 now completes graph k15/k30 and retained-tree query
preparation/search. Graph delivery took about 5-12 seconds in this one-repeat
diagnostic, with 1.19-1.39 GB process peak RSS, instead of an allocation abort or
the earlier 180-second leaf-initialization timeout. Both feature configurations
produce identical graph/query fingerprints and recalls on this seed.

An all-four-dataset seed-42 tuning check also produces identical outputs between
repaired masks 0/15. Compared with the original tree policy, all query fingerprints
match, as do MNIST/Fashion/GloVe subset graph fingerprints. NYTimes subset graphs
change: strict recall delta -0.0001533 at k15 and +0.0003800 at k30 (tie-aware
-0.0001600/+0.0003733). This is exploratory evidence, not a statistical recall gate.
Timings were variable; no new speedup claim is made from these diagnostic runs.

The repair changes construction semantics for formerly degenerate leaves. The
original frozen default-confirmation results cannot be combined with these new
binaries. Default features are unchanged; full source-matched confirmation must
restart before promotion. No held-out queries were used to tune this repair, and
no benchmark is currently running.

### NYTimes repeated timing check

After suspected shared-host interference, the source-verified `tree-v4` masks
0/15 were rerun on the same eight physical cores with five repetitions. Separate
artifacts are in `results/nytimes-rerun-tree-v4/`; earlier results are preserved.
The subset graph and 200-tuning-query runs use seeds 42/43/44, alternating binary
order. Summaries below take each seed's median timing, then the median paired ratio.

| Query epsilon | QPS speedup | Mean recall across three seeds, both binaries |
| --- | ---: | ---: |
| 0 | 1.019x | 52.750% |
| 0.1 | 1.034x | 65.683% |
| 0.3 | 1.039x | 85.550% |
| 0.6 | 1.071x | 97.650% |
| 1 | 1.078x | 99.733% |

The severe earlier query slowdown did not repeat. Epsilon-zero seed 42 is still
0.974x, so this is not an all-endpoint statistical nonregression result. Subset
graph median speedups are 1.054x/1.053x at k15/k30, with seed ratios spanning
0.895-1.309x and 0.942-1.102x respectively: timing variability remains substantial.

Full-corpus graph seed 105, five repetitions, gives median delivery times
5.662 -> 5.128 seconds at k15 (1.104x), and 12.309 -> 11.246 seconds at k30
(1.094x). Strict sampled full-corpus recall is 0.678158/0.790706; tie-aware recall
is 0.686198/0.795443. Process peak RSS is 1.411 -> 1.259 GB. All paired graph/query
fingerprints and per-row recalls match exactly throughout these reruns.

Host load averages were 1.13/2.96/6.12 before and 5.32/5.65/5.97 after the runs.
These snapshots do not establish which processes interfered or prove causality.
Results are consistent with transient interference, but remain exploratory;
defaults and the full confirmation requirement are unchanged.

## Protocol

- Required datasets: MNIST, Fashion-MNIST, GloVe-100-angular, NYTimes-256-angular.
- Graph output degree: 15 and 30; query result count: 10.
- Graph timing starts with a canonical in-memory float32 array and includes the
  constructor, internal normalization/copies, sorting and first delivery of both
  NumPy arrays. Disk loading, canonical input conversion and scoring are excluded.
  `--ordinary-index` measures ordinary lazy indices instead of `graph_only=True`.
- Query mode always indexes the full training corpus. Adapter fitting explicitly
  prepares search structures, so preparation is charged to query-ready build time.
  Each epsilon receives a warm-up query. Timings include the Python adapter call;
  result validation and reference-distance calculation are outside the timed region.
- Query recall uses ann-benchmarks' distance function and `get_recall_values` with
  its stored kth test-neighbor distance and default additive 0.001 tolerance.
  This distance tolerance is unrelated to the 0.001 recall non-inferiority margin.
- Test-query IDs have a fixed 20% tuning / 80% confirmation split. Query limits
  are accepted only on the tuning split. Never tune on the confirmation split.
- Results retain per-row recall, all repetitions, latency samples, binary hashes,
  source provenance, CPU affinity, thread environment and build-stage statistics.
  RSS is the process lifetime high-water mark, not an incremental index-size metric.
  Recent graph runs also record an untimed complete indices/distances fingerprint.
- Output JSON files are exclusive-create. All measurements are labelled
  `exploratory_only`; these tools do not automatically promote configurations.

## Exact training graphs

`ground_truth.py` uses SciPy exhaustive float64 distances on canonical float32
input, in bounded query/reference blocks. It stores the top 30 non-self neighbors;
the first 15 give the smaller reference. No approximate backend or dimensionality
reduction is used. Neighbor IDs are local to `corpus_ids`; that array maps back to
original dataset rows. `query_rows` addresses rows within that corpus.

Subset sampling is deterministic and nested by membership for a fixed seed.
Ties sort by distance and then original dataset row ID, including ties spanning
reference blocks. Self exclusion is by row identity; distinct duplicate vectors
remain eligible. Graph scoring reports both strict ID overlap and distance-based
tie-aware recall with a fixed 1e-12 numerical tolerance. Missing, self, invalid or
duplicate returned IDs cannot earn additional credit.

HDF5 references contain source/generator hashes, numerical-library versions,
sampling/metric conventions and completion metadata. Block completion is flushed
before progress advances. Repeating a command resumes only with an identical
manifest; after generator or configuration changes, select a new output path.
Existing references remain usable for scoring; the measurement file records their
original manifest and checksum.

### NYTimes zero vectors

The downloaded NYTimes dataset has 239 zero training vectors and 9 zero test
vectors. Its official test-distance array contains non-finite values. Training
references explicitly define angular distance involving a zero vector as 1.0,
consistent with RINND's cosine zero-vector convention; this extension is recorded
in each manifest. Zero rows are not silently discarded.

Query mode leaves official ground truth and recall semantics unchanged, reporting
invalid kth-distance rows separately, both in the evaluated split and across the
test set. Claims about meaningful accuracy on undefined ground truth require a
separately agreed dataset repair; do not treat the retained official score as such
a guarantee. The initial 200-query tuning sample contains no invalid truth rows.

## Run locally

Use the `uv` conda environment, then run these commands inside `ann-benchmarks`.
The dataset loader downloads missing official files:

```bash
uv run python -c 'from ann_benchmarks.datasets import get_dataset; data, _ = get_dataset("mnist-784-euclidean"); data.close()'
uv run python ../benchmarks/ground_truth.py \
  data/mnist-784-euclidean.hdf5 \
  ../benchmarks/results/ground_truth/mnist-n10000-k30-new.hdf5 --size 10000
```

Substitute each required dataset name. Run a small subset pilot before increasing
the size. With `--size 0 --sample-rows 2048`, every sampled row is compared against
the complete training corpus. This produces sampled full-corpus truth, not a
complete full-corpus exact graph. The corpus is held in RAM; only distance matrices
are block-bounded. The default 128-by-8192 distance block is 8 MiB, with additional
top-k merge arrays and float64 input blocks.

Build/install the source-matched wheel for the local interpreter before measuring:

```bash
uv run --with maturin maturin build --release \
  --manifest-path ../crates/rinnd/Cargo.toml \
  --no-default-features \
  --interpreter "$PWD/.venv/bin/python" --out ../target/wheels/performance-baseline
uv pip install --python "$PWD/.venv/bin/python" --force-reinstall --no-deps \
  ../target/wheels/performance-baseline/rinnd-0.2.0-cp310-cp310-manylinux_2_34_x86_64.whl
```

The wheel filename is the one produced in this checkout; use the actual build
output after changing package version or platform. The baseline wheel was built
without introducing new Rust compiler flags. Keep flags identical in comparisons.

Example runs on this host's eight physical cores in socket 0 (adapt affinity on
other hosts; do not use SMT siblings accidentally):

```bash
taskset -c 0,2,4,6,8,10,12,14 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run python ../benchmarks/benchmark_recall.py graph \
  data/mnist-784-euclidean.hdf5 ../benchmarks/results/graph-new.json \
  --reference ../benchmarks/results/ground_truth/mnist-n10000-k30-new.hdf5 \
  --threads 8 --seeds 42 43 44 --repeats 2

taskset -c 0,2,4,6,8,10,12,14 env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run python ../benchmarks/benchmark_recall.py query \
  data/mnist-784-euclidean.hdf5 ../benchmarks/results/query-new.json \
  --threads 8 --seeds 42 --repeats 2 --query-limit 200

uv run python -m pytest ../benchmarks/test_benchmark_recall.py \
  test/rinnd_adapter_test.py ../tests/test_rinnd.py -q
```

Use `--parameters '{"n_trees": 8, "n_iters": 12}'` to test explicit build policies.
Query mode also accepts adapter search/quantization parameters; use `--epsilons`
for an epsilon sweep. Do not assume every binding option is forwarded by the
adapter. Standalone graph mode forwards its parameters directly to the binding.
Single-query measurements are not batch-throughput results. Official benchmark
runs remain available through `uv run python run.py --local --algorithm rinnd
--dataset <name> --count 10 --runs 5` with a scoped definitions set.

## Initial measurements (2026-09-30)

Complete exact graphs were generated for all four 10,000-row subsets, seed 42.
Artifacts are in `results/ground_truth/*-n10000-k30.hdf5`. Approximate graph runs
used three build seeds, two repetitions and eight threads. Times below are median
constructor-through-return times; recall is mean strict ID recall across runs.

| Dataset | k=15 seconds | k=15 recall | k=30 seconds | k=30 recall |
| --- | ---: | ---: | ---: | ---: |
| MNIST | 0.1471 | 0.991233 | 0.3192 | 0.998330 |
| Fashion-MNIST | 0.1371 | 0.994998 | 0.3127 | 0.999513 |
| GloVe-100 | 0.1021 | 0.796798 | 0.1987 | 0.937997 |
| NYTimes-256 | 0.1419 | 0.616122 | 0.2567 | 0.827338 |

Raw records are in `results/baseline-graph/`. The separate
`results/baseline-query-pilot/` contains full-corpus builds with one seed, 200 fixed
tuning queries, two repetitions and epsilon 0/0.1/0.3/0.6/1.0 on all four datasets.
These older pilot records include a small array-coercion overhead that the final
query harness excludes; rerun both sides with the same harness before comparison.
Neither suite is sufficient for release decisions, a tuned frontier or a claimed
speedup. Historical artifacts keep their original code fingerprints.

Leaf initialization consumed roughly 14-25% of measured subset construction;
export was below 0.4 ms. Candidate updates dominate, especially at k=30. Therefore
the first proposed optimization is destination-bucket routing in leaf initialization,
following the existing iteration implementation, not a new graph-export API.
Preserve per-destination insertion order and threshold snapshots, test bitwise
output equality, then measure scaling at 1/8/16 physical cores before proceeding.

## Remaining promotion work

1. Generate full-corpus sampled references and establish baseline graph/query
   frontiers, including attainable high-recall endpoints. The subset defaults above
   are not target-quality configurations for the angular datasets.
2. Add a paired baseline/candidate experiment driver with alternating run order,
   fixed targets and independent confirmation seeds. `paired_gate` is a tested
   primitive, not a complete promotion workflow: it applies a paired Student-t
   bound to seed means conditional on the evaluated rows. Sampled full-corpus
   inference also needs row-sampling uncertainty.
3. Require at least ten paired build seeds, five timing repetitions, and simultaneous
   one-sided 95% bounds across all declared datasets/degrees/targets. The lower
   recall-difference bound must be at least -0.001 everywhere. Declare the full
   multiplicity family before testing; the primitive's `family_size` must include
   the entire family, not just one file. Insufficient/inconclusive evidence blocks
   promotion. Pairing and family bookkeeping are not yet automated.
4. Profile and implement one work-preserving construction change, then validate
   both graph and query outputs. Optimize allocation, distance and heap hotpaths
   before exploring convergence or quantization tradeoffs.
5. Confirm on untouched official test queries, with full recall curves, matched-
   recall timing confidence intervals, memory and tail-latency checks. Retain FP32
   fallbacks and baseline paths whenever a workload or recall endpoint regresses.

Generated datasets and results are local ignored artifacts. The adapter changes
and its tests belong to the nested `ann-benchmarks` Git repository; the harness
and this documentation belong to the outer RINND repository.
