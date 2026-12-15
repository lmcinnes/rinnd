# RINND

A high-performance Rust implementation of the [NN-Descent](https://dl.acm.org/doi/10.1145/1963405.1963487) algorithm for approximate k-nearest neighbor graph construction and search.
This is an AI enabled port and optimization of [PyNNDescent](https://github.com/lmcinnes/pynndescent) designed to take advantage of the benefits that a rust compiled backend can offer.

## Crate Structure

```
rinnd/
├── crates/
│   ├── rinnd-core/         # Core algorithm library
│   │   ├── src/
│   │   │   ├── distance/   # 30+ distance metrics with SIMD acceleration
│   │   │   ├── heap/       # Neighbor and candidate heaps
│   │   │   ├── graph/      # k-NN graph and CSR search graph
│   │   │   ├── tree/       # Random projection trees
│   │   │   ├── nndescent/  # NN-Descent algorithm
│   │   │   └── search/     # Greedy graph search
│   │   └── benches/        # Criterion benchmarks
│   ├── rinnd-simd/         # SIMD distance kernels (AVX2, AVX-512)
│   └── rinnd/              # Python bindings (PyO3 + maturin)
```

## Features

- **Fast k-NN graph construction** via NN-Descent with random projection tree initialization
- **30+ distance metrics**: Euclidean, Cosine, Inner Product, Manhattan, Chebyshev, Minkowski, Canberra, Bray-Curtis, Hamming, Jaccard, Dice, Correlation, Hellinger, Jensen-Shannon, and many more
- **SIMD acceleration**: AVX2+FMA for Euclidean, Cosine, Inner Product, and Manhattan distances
- **Parallel execution**: Multi-threaded via Rayon
- **Python bindings**: Drop-in use from Python via PyO3/maturin
- **Graph diversification and pruning** for improved recall

## Building

```bash
# Build all crates (release mode recommended)
cargo build --release

# Run tests
cargo test --release

# Run benchmarks
cargo bench --release

# Time single-query search on a raw dataset dump (see the example's documentation)
cargo run --release -p rinnd-core --example search_bench -- <dump dir> nn=30 quant=sq8 cpu=2
```

### Default Optimizations

Default Rust and Python builds enable `batched-euclidean`, `batched-angular`,
`compact-candidates`, `batched-leaves`, `candidate-membership`,
`candidate-workspace`, `active-candidates`, `hybrid-forest`, `tiled-leaves`, and `generation-prefetch`. These enable distance batching, compact reverse-candidate
storage, batched leaf initialization, vectorizable duplicate checks, candidate
array reuse with worker-side update-bucket allocation, old-candidate lists built
only for vertices with new candidates, a cache-local finish for graph-only RP
forests, register-tiled leaf initialization, and candidate-vector prefetch during
update generation. Unsupported SIMD platforms
retain the existing distance fallbacks. The minimum supported Rust version is 1.89
(stable AVX-512 target features).

To disable all ten optimizations for a core-only build:

```bash
cargo build -p rinnd-core --release --no-default-features --features std,rayon
```

Rust dependencies can use `default-features = false, features = ["std", "rayon"]`
and add individual optimization features as needed. Cargo features are additive;
another dependency enabling core defaults will re-enable the optimizations.
For Python:

```bash
maturin build --release -m crates/rinnd/Cargo.toml --no-default-features
```

The installed wheel determines the features; there is no runtime toggle.
See [benchmark notes](benchmarks/README.md)
for the measurements and remaining confirmation limitations.

### Experimental Packed Updates

The opt-in `packed-updates` feature stores NN-descent iteration updates in eight
bytes instead of twelve. It encodes a 14-bit source-row offset, two 6-bit candidate
slots, a new/old-list bit, and the original 32-bit distance. Global IDs and public
distances are unchanged; candidate widths above 64 use the unpacked fallback.
Leaf initialization is unchanged. This reduces update-buffer payload by one third,
not total index memory, and the extra candidate lookups can make updates slower.
It is not enabled by default.

```bash
cargo build -p rinnd-core --release --features packed-updates
maturin build --release -m crates/rinnd/Cargo.toml --features packed-updates
```

The existing heap benchmark can compare both formats in the same binary:

```bash
cargo bench -p rinnd-core --bench heap --features bench-internals -- update_replay
```

Direct packing and its buffer-tuning experiment were removed on 2026-10-02:
the roughly 1% best-case gain was inconsistent and sometimes increased memory use.
All builds use fixed 16,384-row source blocks. Candidate-reference packing above
remains opt-in. Historical
[direct-packing results](benchmarks/README.md#direct-packing-and-buffer-size-2026-10-01)
are retained.

### FP16 Experiments (Removed)

The experimental FP16 update and vector-storage features were removed on 2026-10-02.
Full-corpus screening found no delivery speedup and recall losses above the 0.001
allowance at some endpoints. The historical
[FP16 results](benchmarks/README.md#fp16-construction-screen-2026-10-01) are retained.

### Candidate Membership

The default-enabled `candidate-membership` feature uses a vectorizable integer equality
reduction for candidate-heap duplicate checks at widths of 16 or more, retaining
the scalar early-exit scan below that. Candidate insertion order, heap priorities,
RNG consumption and FP32 distances are unchanged. No update packing is enabled.

Independent full-corpus paired screening found 1.030x graph-delivery speedup for GloVe k30 and
1.017x for NYTimes k30, with exact graph outputs. Degree-15 and image delivery were
near neutral. All builds expose
per-iteration candidate subphase timings in `build_stats["candidate_phases"]`;
these are components of `candidate_seconds`, not additional build time.
See the [candidate results](benchmarks/README.md#candidate-profiling-and-membership-2026-10-01)
for phase attribution, variability and reproduction commands.

### Candidate Workspace

The default-enabled `candidate-workspace` feature reuses the four candidate
index/priority arrays across NN-descent iterations. Arrays are reset before each
build; reverse-edge buckets are still released each iteration. Candidate order,
flags, RNG state and FP32 graph distances are unchanged.

Initial independent screening found roughly 1-2% delivery improvements on GloVe and
NYTimes, but mixed image results, including a 2% slowdown on Fashion-MNIST k15.
Priority arrays remain live during updates, so lower allocation cost does not imply
lower memory use. Final workspace destruction is included in the last candidate
release phase and in complete delivery time.
See the [workspace results](benchmarks/README.md#candidate-workspace-reuse-2026-10-01).

The initial combination of `candidate-membership,candidate-workspace` gave 1.046x paired
graph-delivery speedup on GloVe k30 and 1.037x on NYTimes k30 in the combined
full-corpus screen, with exact graph outputs. That initial screen found a
Fashion-MNIST k15 regression (0.972x median paired ratio).
See the [combined results](benchmarks/README.md#combined-candidate-features-2026-10-02)
for timing ranges, memory costs and reproduction commands. `candidate-combined`
is only a benchmark-runner option, not a Cargo feature.

The subsequent [Fashion-MNIST investigation](benchmarks/README.md#fashion-mnist-allocation-regression-2026-10-02)
localized the extra time to update-bucket allocation. With `candidate-workspace`,
these buckets are now allocated on Rayon workers, preserving producer order.
Direct before/after k15 delivery improved from 0.928 to 0.903 seconds with exact
outputs; peak RSS fell from 391 to 372 MB on this host. Both features, including
this fix, were promoted to defaults on 2026-10-02. Full graph indices and distance
bits remained identical in the tested builds, so graph quality was unchanged.
Timing varies and some workloads use slightly more peak memory; this is not a
universal speed or memory guarantee. Candidate-reference packing remains opt-in.

### Active Candidates

The default-enabled `active-candidates` feature builds new-candidate lists first, then
replays each worker's RNG stream to build old-candidate lists only for vertices that
have at least one new candidate. The local join never reads the old list of a vertex
without new candidates, and every active vertex receives the same push sequence as
before, so graph indices, distance bits, flags and RNG state are unchanged. It applies
to the parallel candidate build (at least 256 points and more than one thread).
`build_stats["candidate_active_vertices"]` reports the active count per iteration
(zero when the feature is disabled or the sequential build is used). With
`candidate-workspace`, each iteration resets only the rows that were active in the
previous one, since no other rows are written.

The full-corpus paired profile (four datasets, k15/k30, three seeds, three repeats)
found identical graphs and update counts in all 72 measured pairs, with median
graph-delivery speedups of 1.07-1.08x on GloVe, 1.065-1.067x on NYTimes and
1.01-1.02x on the image datasets, and lower peak RSS at every endpoint. See the
[active-candidate results](benchmarks/README.md#active-set-candidates-2026-10-14).

### Hybrid Forest

The default-enabled `hybrid-forest` feature replaces the breadth-first RP forest used
by graph-only builds. It runs breadth-first levels while nodes are large, then
gathers each node of at most 4 MiB of vectors into a contiguous buffer and finishes
its subtree locally. Seeds, splits, the dot-product kernel, tie rule and partition
match the breadth-first builder, and leaves are emitted in the same order, so leaves
and graphs are identical. Index builds use the same forest (it only provides leaves).

The full-corpus paired profile found identical graphs in all measured pairs and
forest time 10-35% lower; see the
[hybrid forest results](benchmarks/README.md#hybrid-forest-2026-10-15). The opt-in
`blocked-candidates` feature (hash-priority, cache-blocked candidate construction)
is experimental: it changes the sampled candidates and replaces the active-set build.

### Tiled Leaves

The default-enabled `tiled-leaves` feature computes each leaf's pairwise distances
with register-tiled kernels: 6x4 tiles on CPUs with AVX-512F/VL (for the extra
vector registers; arithmetic stays 256-bit) and 2x4 AVX2 tiles otherwise. Each pair
keeps the accumulator layout, reduction order and scalar tail of the single-pair
kernel, and updates are emitted in the original pair order, so graphs are identical.
It covers squared Euclidean (all dimensions) and the normalized-dot cosine
distances at dimension 128 or more; other cases use the previous path.

The full-corpus paired profile found identical graphs in all measured pairs, leaf
initialization 1.15-1.36x faster, and graph delivery 1.06-1.07x faster on the image
datasets and 1.02-1.03x on NYTimes; GloVe (d = 100, below the cosine threshold)
was unchanged. See the
[tiled leaf results](benchmarks/README.md#tiled-leaf-initialization-2026-10-15).

### Generation Prefetch

The default-enabled `generation-prefetch` feature prefetches every cache line of the
next hub's candidate vectors, plus their heap-root distances, while update
generation processes the current hub. It applies only to vectors of at most 256
dimensions: at 784 dimensions the prefetch traffic slowed generation by about 3%,
and the hardware prefetcher already handles long vectors. Outputs are unchanged.

The full-corpus paired profile found identical graphs in all measured pairs and
graph delivery 1.05-1.08x faster on GloVe and about 1.01x on NYTimes; the image
datasets are unaffected. See the
[generation prefetch results](benchmarks/README.md#generation-prefetch-2026-10-16).

Query seeding from RP-tree leaves uses the same batched 1x4 distance kernels as
graph traversal when the batched distance features are enabled, with unchanged
results (query QPS 1.00-1.04x on GloVe and Fashion-MNIST, neutral on NYTimes).

## Python Bindings

### Install

```bash
# Requires maturin: pip install maturin
maturin develop --release -m crates/rinnd/Cargo.toml
```

### Usage

```python
import numpy as np
import rinnd

# Check whether a named distance is supported
assert "euclidean" in rinnd.named_distances

# Build index
data = np.random.rand(10000, 128).astype(np.float32)
index = rinnd.RINND(data, metric="euclidean", n_neighbors=15)

# Get the k-NN graph
indices, distances = index.neighbor_graph

# Query new points
query = np.random.rand(100, 128).astype(np.float32)
indices, distances = index.query(query, k=10)

# Check SIMD support
print(rinnd.simd_info())
```

Pass `n_jobs=-1` to use all logical cores available to the process, or a
positive integer to give an index its own pool with exactly that many worker
threads:

```python
index = rinnd.RINND(data, n_neighbors=15, n_jobs=4)
```

An explicit `n_jobs` setting controls the pool for construction, lazy
preparation and parallel queries. On a prepared SQ4 or SQ8 index,
`query_one_indices_quantized` searches and reranks one vector on the
calling thread. Omitting `n_jobs`, or passing `None`, preserves the existing Rayon
global-pool behavior, including `RAYON_NUM_THREADS`. Values of `0` and values
less than `-1` are rejected.

Construction produces the k-NN graph without building query-only structures.
Accessing `neighbor_graph` does not trigger that extra work. Call
`index.prepare()` explicitly when query latency must not include preparation;
otherwise the first query prepares the index automatically. Quantized index
modes currently prepare eagerly because encoding depends on the final physical
layout.

For cosine data that is already row-normalized, set `input_normalized=True` to
avoid repeating normalization:

```python
index = rinnd.RINND(
    normalized_data,
    metric="cosine",
    normalize=True,
    input_normalized=True,
    n_neighbors=15,
)
```

RINND still normalizes query vectors when `normalize=True`. The input array is
copied into Rust-owned memory because retaining borrowed NumPy memory after the
constructor returns would be unsafe.

To construct and retain only the k-NN graph, use `graph_only=True`:

```python
index = rinnd.RINND(data, n_neighbors=15, graph_only=True)
indices, distances = index.neighbor_graph
```

Graph-only construction borrows a C-contiguous input array synchronously when
no normalization is needed, then retains only the graph arrays. It does not
retain the input data or query structures, so `query()`, `prepare()`,
`search_graph`, and search-tree export are disabled. `storage_info()` reports
`graph_only=True`, graph allocation bytes, and zero retained FP32 data bytes.
Graph-only indexes use breadth-first RP forest construction with a tree batch
width of 6 by default. Set `tree_build_strategy="depth_first"` to use the
legacy builder, or set `tree_batch_width` to tune breadth-first batching.
Search-capable indexes use the same breadth-first forest by default. Their
sampling schedule can differ from graph-only builds as described below.
Searches start from a tree built from the graph (see [Search trees](#search-trees)).

### Progressive builds

The RP-tree leaf join and early NN-descent iterations can use integer
dot products on affine codes. Construction keeps extra neighbours, rescores
all survivors with the original float32 rows, trims to `n_neighbors` and uses
any remaining iterations for float32 refinement. Reported graph distances
use the original metric. The choice of neighbours remains approximate.

| `progressive_build` | Construction on supported metrics |
| --- | --- |
| `None` or `"auto"` | SQ8 for Euclidean and normalized cosine at any dimension. MIPS uses SQ8 from 512 augmented features up. |
| `True` or `"sq8"` | SQ8 with `round(1.25 * k)` heap slots |
| `"sq4"` | Packed SQ4 with `k + ceil(k / 3)` slots |
| `False` | Float32 distances throughout |

These modes support Euclidean distances, normalized cosine and the augmented
Euclidean space of MIPS indexes. The breadth-first forest of a progressive
build reuses its codes for splits, as pynndescent's does; float32 builds split
the data. No build runs progressively above 65,793 features, where the codes'
integer dot products could overflow (pynndescent's `MAX_CODE_BYTES`). As in
pynndescent, a forest that splits no codes is built from 1024 features up
(Euclidean metrics and normalized cosine, unless `progressive_build=False`) on
a 128-feature Gaussian projection of the data, with 1.5 times the trees; by
default that is data wider than 65,793 features. For datasets with at most
`k + 1` points, construction skips the progressive stage.

For **graph-only** progressive builds below 512 features with at least
three iterations, the sampler gives new candidates one chance in each
of the first two rounds. Retries resume after that. SQ4 refreshes the
three nearest rescored edges and uses ordinary float convergence.
SQ8 uses the adaptive handoff described below. If it switches in
the first two rounds with fewer insertions than points in the last
round, it also refreshes up to three edges per row to start float
refinement. The [five-dataset
comparison](https://github.com/lmcinnes/rinnd/blob/b2e835f2a36dea3b309f8b83d689a82c3b20008a/benchmarks/precision-policy.md) measured both schedules.

Both graph-only and searchable builds use automatic precision. For cosine,
use `normalize=True` to enable it. Unnormalized cosine stays on float32.
Pass `progressive_build=False` to restore float32 construction and avoid
the extra memory for codes and wider heaps. Search quantization is independent.
Pass `initial_single_pass_rounds=0` or `adaptive_handoff=False`
to restore ordinary retries in graph-only builds. Explicit single-pass
or adaptive settings take precedence. Check `build_stats["initial_single_pass_rounds"]`
and `build_stats["adaptive_handoff"]` for the selected schedule.
`build_stats["rescore_refresh"]` reports the edge refresh limit.

SQ4 is experimental. It packs two features per byte, with signed 8-bit
query weights prepared once per row. Below 512 features it switches to
float32 after at most two approximate iterations. Wider builds stay on
codes until convergence or the iteration limit. Each candidate list stays
bounded by the requested `k`. See [the VIBE measurements](benchmarks/README.md#packed-sq4-progressive-construction)
for the speed and recall tradeoffs.

The `n_iters` budget covers both code and float rounds. Rescoring
survivors alone cannot find missing neighbors. In the
[short-vector handoff benchmarks](https://github.com/lmcinnes/rinnd/blob/b2e835f2a36dea3b309f8b83d689a82c3b20008a/benchmarks/vibe-handoff.md), limiting
refinement to one float round after two code rounds cost over 17 points
of sampled graph recall on GloVe for both precisions.

```python
index = rinnd.RINND(data, n_neighbors=30, progressive_build="sq4")
ids, distances = index.neighbor_graph
```

The default parallel builder skips empty old-candidate lists in the first
round. On Arm with dot-product support, progressive SQ8 and SQ4 builds
score dense local joins in 4×4 tiles. These optimizations preserve update order.
On x86-64, the experimental Cargo feature `x86-tiles` selects 4×4 for
AVX-512 VNNI, 2×4 for AVX-VNNI or AVX2, and ordinary scoring elsewhere.
The AVX2 SQ4 kernel handles the four columns in two pairs. Check
`build_stats["join_tile_kernel"]` and `build_stats["join_tile_rows"]`
to see the selected path. See [hardware dispatch and validation](https://github.com/lmcinnes/rinnd/blob/b2e835f2a36dea3b309f8b83d689a82c3b20008a/benchmarks/x86-tiles.md).

On AArch64 with NEON, exact local joins can also score four queries
against two targets at a time for squared Euclidean and pre-normalized
cosine or dot distances. The kernel uses 64–512 features and candidate
lists up to width 60. Each SIMD lane follows the original FP32 addition
order. This helps short SQ4 builds that switch to exact scoring while
many edges are still new. See the [update generation measurements](https://github.com/lmcinnes/rinnd/blob/b2e835f2a36dea3b309f8b83d689a82c3b20008a/benchmarks/sq4-generation.md).

With ordinary sampling, new neighbors missed by the candidate sampler
can be tried again in the next iteration. To reduce work on wide heaps, try
`single_pass_candidates=True`. Each edge gets one round
as a new candidate. The sampler favors reverse edges to give less
frequently nominated points more chances to participate. With this option,
both SQ4 and SQ8 switch to float after at most two iterations below 512
features. On these short builds, SQ8 halves the candidate limit during
float refinement. SQ4 keeps the full limit and marks the three closest
rescored neighbors new for the first float pass.

The setting `initial_single_pass_rounds=2` applies that
sampling rule only during the first two iterations. Later iterations
resume retries. SQ8 keeps its usual precision schedule and full float
candidate width. Short SQ4 builds refresh the three nearest edges at
rescore. This setting and `single_pass_candidates=True` are mutually
exclusive. See the [join and single-query benchmarks](https://github.com/lmcinnes/rinnd/blob/b2e835f2a36dea3b309f8b83d689a82c3b20008a/benchmarks/sq4-joins.md).

For searchable indexes, try `progressive_build="sq8", adaptive_handoff=True`
or the same option with `"sq4"`. The adaptive policy controls its
own first two sampling rounds. SQ8 checks how often FP32 rescoring
changes the top neighbors in a small sample of heaps. Both precisions
use successful insertions to decide how long to refine. The option
requires a progressive build below 512 internal dimensions and a budget
of at least three iterations to take effect. Leave both single-pass
settings at their defaults. The [adaptive handoff study](https://github.com/lmcinnes/rinnd/blob/b2e835f2a36dea3b309f8b83d689a82c3b20008a/benchmarks/adaptive-handoff.md)
reports graph and query recall separately.

Use `degree_weighting=True` in Python or `.degree_weighting(true)` on
the Rust builder to favor candidates with fewer sampled incoming
edges. The builder estimates in-degree before each round. In rounds
two and three it also filters old candidates using a packed signature
of each new list. This option works for graph-only and searchable
builds and needs no calibration. It leaves the precision schedule and
stopping rules in place. It is off by default. Check
`build_stats["degree_weighting"]` for the selected setting. In the
[comparison allocation study](https://github.com/lmcinnes/rinnd/blob/b2e835f2a36dea3b309f8b83d689a82c3b20008a/benchmarks/comparison-allocation.md),
graph recall improved on all 20 graph-only builds. GloVe took about 6%
longer and some searchable SQ8 builds lost recall.

A separate option, `candidate_cap_multiplier=1.5`, samples frequent
points less often using per-iteration occurrence counts. It is off by
default. On GloVe, all-round single-pass SQ8 lost
11.45 percentage points of graph recall@30. Check graph and query recall
on representative data before enabling it. See the
[VIBE results](https://github.com/lmcinnes/rinnd/blob/b2e835f2a36dea3b309f8b83d689a82c3b20008a/benchmarks/vibe-joins.md).

`build_stats["join_pairs"]` counts potential candidate pairs per iteration,
including self matches skipped during scoring. `build_stats["emitted_updates"]`
counts records queued for heap updates. A record can cover two endpoints
owned by one worker. `build_stats["updates"]` counts successful heap
insertions, including entries that are subsequently evicted.

`progressive_build` and search `quantization` are independent. Both graph-only
and searchable builds report `progressive_bits`, `approximate_width`,
`progressive_bytes`, `code_seconds`, `approximate_iterations` and
`rescore_seconds` in `build_stats`. The byte count covers the padded code
and weight arrays, row records and stored code norms. It excludes heaps,
the input matrix, other scratch space and search structures.

### Quantized search

With `quantization="sq8"` or `"sq4"` (euclidean metrics, and `metric="cosine"`
with `normalize=True`), searches run over per-feature affine 8-bit or 4-bit
codes, scored with integer dot products (AVX-512 VNNI where available), and
the best candidates are reranked with exact distances. `rerank_precision="float16"`
reranks from a float16 copy of the data. Each 4-bit feature's codes span its
0.3%-99.7% quantiles by default (`quantization_clip`), and `quantization_dims`
codes a PCA projection instead.

Use `candidate_width` to control the number of approximate finalists.
`rerank_width` sets how many get rescored. For explicit positive widths,
choose `k <= rerank_width <= candidate_width`. Use `rerank_width=0` to
return approximate results from the explicit-width query methods. When
`candidate_width=0`, those methods keep `max(k, rerank_width)` and rerank
only if `rerank_width > k`. The ordinary `query_one` and `query_one_indices`
methods use the index's constructor settings. By default they keep and
rerank `2*k` finalists for affine search. Single-vector methods run on the calling
thread. The IDs-only method skips distance output and conversion for
affine SQ4 and SQ8.

```python
index = rinnd.RINND(data, n_neighbors=30, quantization="sq4", rerank_precision="float16")
settings = dict(k=10, epsilon=0.01, candidate_width=150, rerank_width=100)
ids = index.query_one_indices_quantized(q, **settings)
ids, distances = index.query_one_quantized(q, **settings)
```

### Adapting to a sample of the queries

When the queries come from a different distribution than the data, pass a
sample of them and the indices of their nearest data points:

```python
index = rinnd.RINND(data, n_neighbors=30, query_sample=learn, query_neighbors=learn_neighbors)
```

The search graph gains edges among each sample query's nearest data points,
and searches start from a tree over the sample queries.
`query_sample_options` (a dict of `edges`, `pivots`, `candidates`,
`tree_leaf_size`, `tree_entries`, `tree_ranks`) tunes both.

### Maximum inner product search

`metric="mips"` appends `sqrt(M^2 - |x|^2)` to each point (`M` the largest
norm) and pads queries with a zero, so that euclidean order is inner-product
order; distances are returned as negative inner products. It supports
quantization (the codes hold the original features) and query samples, but
not `quantization_dims`, `graph_only` or `neighbor_graph`.

For SQ4 and SQ8, pass `expansion_budget` to `query_one_indices_quantized`,
`query_one_quantized` or `query_quantized` to limit the number of vertices
expanded for each query. The budget replaces epsilon stopping for that
call. Omit it or use `None` to restore the usual epsilon search. A vertex
can expose many neighbors, so this controls expansions, not distance
computations or elapsed time. Very small budgets can leave missing matches
(ID `-1`). Each single-vector call runs on the calling thread.

`query_aware_sq4=True` fits the rounding of MIPS search codes to a
representative `query_sample` of finite vectors. It uses up to 4,096
evenly spaced rows. With 8 through 512 features it uses a mean direction
and seven covariance directions. Other widths use the mean with a
diagonal variance estimate. Set `query_sample_options={"sq4_rank": 1}`
to use the cheaper fit on short vectors. Supplying `query_neighbors`
also adapts the graph and tree. For rounding alone, omit the labels.
The default is ordinary SQ4.

For example, try the following on 128-dimensional MIPS data. Tune the
expansion budget and the number of finalists independently. Setting both
widths to the same value reranks every finalist.

```python
index = rinnd.RINND(
    data, metric="mips", n_neighbors=30, quantization="sq4",
    rerank_precision="float16", query_aware_sq4=True,
    query_sample=learn, query_neighbors=learn_neighbors, n_jobs=1,
)
ids = index.query_one_indices_quantized(
    query, k=100, expansion_budget=264, candidate_width=200, rerank_width=200,
)
```

For quantized MIPS search, `mips_entry_points` adds starting points
outside the selected tree leaf. Each range of the index's physical order
contributes one point far from the mean of the encoded training data.
At query time, each group of four points contributes its best scoring
member to the same search beam. The default is zero. A nonzero count
must be at most the number of rows. The list costs four bytes per point
and needs no sample queries.

In the [four-dataset VIBE comparison](https://github.com/lmcinnes/rinnd/blob/b2e835f2a36dea3b309f8b83d689a82c3b20008a/benchmarks/vibe-mips.md),
256 extra candidates improved recall at both k = 10 and k = 100
on every tested build without a query sample. Try this count first
when balancing recall and single-query latency. With a query sample,
the extra starts had much smaller benefits and could slow searches.

For example, the following settings improved recall on
[VIBE Yi](https://github.com/lmcinnes/rinnd/blob/b2e835f2a36dea3b309f8b83d689a82c3b20008a/benchmarks/yi-mips.md) while keeping the faster build.
Measure on your own queries before adopting them.

```python
index = rinnd.RINND(
    data, metric="mips", n_neighbors=30,
    progressive_build="sq8", adaptive_handoff=True,
    quantization="sq4", mips_entry_points=1024,
)
ids = index.query_one_indices_quantized(
    query, k=100, epsilon=0.01, candidate_width=200, rerank_width=200,
)
```

On Yi, setting both widths to 160 traded some of the recall gain for
lower latency. That reduction hurt recall on Llama.

### Search graph options

`diversify_alpha` (default 1.0) relaxes the search graph's diversification:
an edge is dropped only when a retained neighbour is closer to its end by that
factor, so values above 1 keep more long edges (a denser graph that can help
out-of-distribution queries). `vertex_order="rcm"` numbers the points by
reverse Cuthill-McKee on the search graph instead of by search-tree leaf
order, placing graph neighbours close together in memory.

### Search trees

Searches start from the points in their query's leaf of a search tree, which
`prepare()` builds from the k-NN graph, as pynndescent does: each node splits
on the hyperplane between two of its three highest in-degree points ("hubs"),
taking the most balanced pair, or moving it to the median margin when no pair
puts 10% of the points on its smaller side. Its leaf size,
`search_tree_leaf_size` (default 30, as in pynndescent), is the number of
points a search starts from, and `search_tree_leaf_budget` (default 1) visits
more leaves. When the leaves hold fewer than `min(k, n_neighbors + 1)` points,
the search adds random points up to that many, as pynndescent's does. The tree
also sets the default (`vertex_order="tree"`) layout. The construction forest
only provides the graph's initial neighbours, so the build keeps just its
leaves.

### Sparse input

`RINND` accepts any scipy sparse matrix or array (CSR, CSC, COO, ...) as data
and as queries; scipy is not needed for dense input. The data is converted
to CSR with float32 values, sorted column indices, duplicates summed and
zeros dropped, leaving the caller's object unchanged.

```python
import scipy.sparse as sp

X = sp.random(10000, 50000, density=0.001, format="csr")
index = RINND(X, metric="cosine", n_neighbors=15)
indices, distances = index.query(X[:10], k=10)
```

Distances match the dense index on the densified data. Sparse input supports
the metrics `euclidean`/`l2`, `sqeuclidean`, `manhattan`, `chebyshev`,
`canberra`, `braycurtis`, `cosine`, `correlation`, `inner_product`,
`hellinger`, `jensen-shannon`, `symmetric-kl` and the binary metrics
`hamming`, `jaccard`, `matching`, `dice`, `kulsinski`, `rogerstanimoto`,
`russellrao`, `sokalmichener`, `sokalsneath` and `yule`, plus
`graph_only=True` and pickling. Quantization, normalization, query samples
and progressive or breadth-first builds raise `ValueError`.

The sparse path follows pynndescent's handling of sparse data:
- The build uses sparse random projection trees (hyperplanes between two
  points). They are angular for pynndescent's angular metrics, which include
  dice, jaccard, hellinger and hamming.
- Searches start from a hub search tree built over the k-NN graph, as for
  dense data.
- Searches expand while a candidate is within `(1 + epsilon)` times the
  current k-th distance, as pynndescent's sparse search does. Dense searches
  use `kth + epsilon * (kth - min_distance)`.
- A row sharing no column with a tree node's hubs has a zero margin there, and
  a search takes a random side at such a node. On data whose clusters share no
  columns, this can start a query in another cluster, as it does in pynndescent.

A sparse index converts dense queries; a dense index rejects sparse queries
with `TypeError`.

### Pickling

Indexes support `pickle` and `copy.deepcopy`, with every configuration
(quantized, `metric="mips"`, query-sample adapted, sparse and
`graph_only=True` indexes included):

```python
import pickle

blob = pickle.dumps(index)    # prepares the index first if needed
index = pickle.loads(blob)    # answers queries at once, with identical results
```

A pickle holds the index's data and search structures, so loading it does not
rebuild anything. It also holds the constructor arguments, which an index
keeps as read-only attributes, as pynndescent does (`index.n_trees`,
`index.metric`, ...), and the thread setting (`n_jobs`). Search kernels are
chosen again for the loading machine's CPU, so pickles move between machines
and architectures. Pickles store named fields, so later rinnd releases load
them, filling in defaults for fields they added, and older releases skip
fields they do not know. Only a change of the pickle format version, reserved
for changes defaults cannot cover, makes a release reject a pickle, with an
error naming the version that wrote it: rebuild the index then. Pickling
copies the index into one `bytes` object, so memory peaks at about twice the
index's size while it runs.

In Rust, the `serde` feature of `rinnd-core` derives `Serialize` and
`Deserialize` for `NNDescentIndex`, `sparse::SparseNNDescentIndex` and their
parts. A deserialized index lacks
its `distance_correction` (a function pointer), which the caller sets again.

## Rust Usage

Add `rinnd-core` as a dependency in your `Cargo.toml`:

```toml
[dependencies]
rinnd-core = { path = "crates/rinnd-core" }
```

```rust
use rinnd_core::index::NNDescentBuilder;
use rinnd_core::distance::SquaredEuclidean;

let data: Vec<f32> = /* your data */;
let n_points = 10000;
let dim = 128;

let index = NNDescentBuilder::new(&data, n_points, dim)
    .n_neighbors(15)
    .build::<SquaredEuclidean>();

let (indices, distances) = index.query(&query_data, n_queries, k, epsilon);
```

## License

BSD-2-Clause. See [LICENSE](LICENSE) for details.
