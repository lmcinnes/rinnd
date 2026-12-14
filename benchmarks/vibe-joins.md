# Progressive builds on VIBE

**Keep retries on by default.** The [original two datasets](README.md#candidate-comparison)
favored single-pass sampling for graph recall. The new tests found substantial
losses on two short-vector SQ8 workloads. The useful speedup comes from
scoring the same SQ8 pairs faster.

## Sampling on five additional full datasets

Each arrow goes from the default to single pass. These are searchable
release builds of the same revision before the kernel changes, Apple M2 Max,
eight workers, build seed 42, k = 30, no learn set. For each graph we
sampled the same 2,048 training rows without replacement (seed 37139) and
computed exact top-30 IDs against the entire training set in float64,
excluding self. We use cosine on normalized and cosine datasets and
Euclidean on AG News. We count a neighbor ID once. Intervals use the
paired per-row differences with finite-population correction. They
describe 95% sampling uncertainty conditional on this seed.

For query recall we searched all 1,000 test rows using SQ4, float32 rerank,
both widths 200, epsilon 0.01. We used the supplied 100th distance with
VIBE's 0.001 tolerance. SQ4 and SQ8 in the table refer to **build**
precision. Delta columns are percentage points. Wall time includes
search preparation and encoding. Each timing is one observation with
the default run first, so small time differences are inconclusive.

| Build | Rows | Wall (s) | Graph R@30 | Δ graph [95% CI] | Query R@100 | Δ query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe SQ4 | 1,192,514 | 41.88 → 39.98 | 0.70483 → 0.70975 | +0.492 [+0.140, +0.843] | 0.73492 → 0.73981 | +0.489 |
| GloVe SQ8 | 1,192,514 | 33.57 → 30.44 | 0.73265 → 0.61812 | -11.453 [-11.958, -10.948] | 0.73943 → 0.72700 | -1.243 |
| Yahoo SQ4 | 677,305 | 23.55 → 21.63 | 0.97204 → 0.97537 | +0.334 [+0.212, +0.455] | 0.96766 → 0.96971 | +0.205 |
| Yahoo SQ8 | 677,305 | 17.37 → 17.36 | 0.97721 → 0.95861 | -1.860 [-2.073, -1.648] | 0.97055 → 0.96980 | -0.075 |
| Landmark SQ4 | 760,757 | 20.51 → 18.18 | 0.99582 → 0.99541 | -0.041 [-0.108, +0.027] | 0.99957 → 0.99967 | +0.010 |
| Landmark SQ8 | 760,757 | 23.59 → 20.63 | 0.99614 → 0.99544 | -0.070 [-0.129, -0.011] | 0.99957 → 0.99955 | -0.002 |
| AG News SQ4 | 769,382 | 26.30 → 24.66 | 0.98602 → 0.98620 | +0.018 [-0.085, +0.121] | 0.97117 → 0.97094 | -0.023 |
| AG News SQ8 | 769,382 | 30.82 → 28.85 | 0.98449 → 0.98527 | +0.078 [-0.033, +0.190] | 0.97105 → 0.97121 | +0.016 |
| iNaturalist SQ4 | 499,000 | 25.35 → 23.70 | 0.85446 → 0.85160 | -0.286 [-0.435, -0.138] | 0.80791 → 0.80693 | -0.098 |
| iNaturalist SQ8 | 499,000 | 30.46 → 27.55 | 0.97570 → 0.97524 | -0.046 [-0.129, +0.038] | 0.80749 → 0.80642 | -0.107 |

Yahoo illustrates why the graph sample matters. SQ8 query recall lost
only 0.075 points while graph recall lost 1.86. On GloVe the direction
reversed between precisions. SQ4 single pass also lost graph recall on
iNaturalist, where the SQ4 baseline already trailed SQ8 by 12.12 points
despite similar query results.

### Does a wider float pass rescue short SQ8 builds?

Single pass switches to float after two iterations below 512 features and
halves the candidate limit. We repeated GloVe and Yahoo with the new SQ8
kernel and restored the full limit of 30 for single pass. The control
kept the default sampler. For both datasets its per-row hits, query IDs,
pair counts and update counts matched the earlier control exactly.

| Dataset | Default → full-width single pass (s) | Graph R@30 | Query R@100 |
| --- | ---: | ---: | ---: |
| GloVe | 28.71 → 37.57 | 0.73265 → 0.70915 | 0.73943 → 0.73904 |
| Yahoo | 14.76 → 19.39 | 0.97721 → 0.97357 | 0.97055 → 0.96942 |

Widening the float pass recovered 9.10 points of graph recall on GloVe
and 1.50 on Yahoo relative to the half-width run. The remaining graph
deficits were 2.35 and 0.36 points. Single pass still generated fewer
pairs (3.81 vs 5.01 billion for GloVe), but doing more of them in float
roughly doubled generation time. This comparison leaves the earlier
precision switch and the sampling rule coupled.

To repeat this check, build the extension with
`--features rinnd-core/bench-internals`, set
`RINND_FULL_SQ8_REFINEMENT=1` and add `--modes sq8` to the command below.

Run from the repository root with a release extension on the Python path.
Set VIBE to the directory with the [VIBE HDF5 files](https://huggingface.co/datasets/vector-index-bench/vibe).

```sh
for d in glove-200-cosine yahoo-minilm-384-normalized landmark-nomic-768-normalized \
         agnews-mxbai-1024-euclidean inaturalist-resnet-2048-cosine
do
    python benchmarks/progressive_vibe.py "$VIBE/$d.hdf5" --sample 2048 --sample-seed 37139 \
        --graph-hits --seeds 42 --runs 1 --sampling default single-pass > "$d.jsonl"
done
```

## Lossless join changes

The active parallel builder skips its old-edge pass only on the all-new
round after leaf insertion or when there are no active vertices. In the
first round the old IDs and priorities would cost 240 bytes per vertex
at width 30. Their allocation is deferred and the update buckets reserve
for a triangle. Later rounds, including the handoff to exact distances,
can contain both new and old edges. The old-row shortcut saves no distance
evaluations since those slots used to contain sentinels.

SQ8 on Arm with dot-product support uses signed byte dots. XOR with 128
maps each unsigned code to its value minus 128 as a signed byte. Adding
128 times the weight sum **before** converting to float restores the
unsigned dot. The correction fits in the padding of the row record. The
local join reuses four target rows across four queries for lists with at
least eight valid new entries. Only a strip of integer dots is buffered.
It emits original list slots in the same row order. Disassembly of the release build showed 16
independent SDOT accumulators with no spills in the inner loop. The leaf and tail
paths also benefit from the 1×4 kernel. VNNI tiles are available for
experiments and need x86 timing before enabling them by default.

Median seconds across seeds 42, 43 and 44 on the first 60,000 CCNews
rows, squared L2, eight RP trees, k = 30. The Yi column repeats the SQ8
comparison on the first 60,000 Yi rows with a 129th coordinate for MIPS
augmentation within the prefix. The control keeps the original old-list
pass and scoring. All other rows skip the empty work. Generation includes
exact rounds. Total time includes graph construction and sorting.

| SQ8 scoring | CCNews generation | CCNews total | Yi generation | Yi total |
| --- | ---: | ---: | ---: | ---: |
| Control | 0.716 | 1.303 | 0.303 | 0.703 |
| Original, skip empty work | 0.685 | 1.250 | 0.296 | 0.688 |
| 1×4 | 0.619 | 1.190 | 0.287 | 0.689 |
| 2×4 | 0.447 | 1.004 | 0.232 | 0.621 |
| 4×4 | 0.422 | 0.968 | 0.226 | 0.620 |

The 4×4 kernel won on CCNews and essentially tied 2×4 on Yi. In the
separate SQ4 controls, skipping empty work cut first-round candidate
construction from 24.69 to 23.62 ms for CCNews and 27.64 to 24.78 ms
for Yi. Whole-build differences for SQ4 were small (1.099 to 1.086 s
and 0.807 to 0.803 s). Across 48 pilot builds including controls and
repeats, the sorted graph ID hashes and per-round counts of potential
pairs, emitted records and insertions agreed within each dataset, seed
and precision.

### Full-index checks against the earlier extension

We compared the release extensions before and after the lossless changes
on all 495,328 CCNews rows with the default sampler. SQ8 used build seeds
42, 73 and 101 and SQ4 used seed 42. Control ran first on seeds 42 and 73.
Each pair had identical SHA-256 fingerprints for the full kNN graph
(IDs and distances), prepared search graph and all 100,000 returned IDs.
We also checked the per-iteration pair, emitted record and insertion counts,
and the 2,048 sampled hit counts. Query settings match the five-dataset
screen. Times are medians per implementation and recall is averaged over
the builds. Graph time sums the reported stages including sorting.

| Build | Seeds | Generation (s) | Graph (s) | Searchable wall (s) | Graph R@30 | Query R@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SQ8 | 3 | 6.805 → 4.108 | 12.613 → 9.654 | 16.024 → 13.051 | 0.98197 | 0.98035 |
| SQ4 | 1 | 5.216 → 4.983 | 10.881 → 10.523 | 14.301 → 13.858 | 0.98291 | 0.98094 |

The SQ8 wall-time reduction ranged from 18.2% to 19.0% across the three
matched builds. SQ4 had one timing pair, so the size of any end-to-end
benefit there remains uncertain.

```sh
python benchmarks/progressive_vibe.py "$VIBE/ccnews-nomic-768-normalized.hdf5" \
    --baseline-extension "$BEFORE" --seeds 42 --sample 2048 --sample-seed 37139 --graph-hits --runs 1
python benchmarks/progressive_vibe.py "$VIBE/ccnews-nomic-768-normalized.hdf5" \
    --baseline-extension "$BEFORE" --modes sq8 --seeds 73 101 --sample 2048 --sample-seed 37139 --graph-hits --runs 1
```

### Hierarchical e-means

This benchmark-only variant replaces RP trees with independent hierarchical
partitions. Each node draws up to 16 prototypes without replacement, fits
four mini-batches of eight points per center with 0.75 decay on the
previous sums and counts, then assigns each point once. The update follows
[Faiss e-means](https://github.com/facebookresearch/faiss/blob/main/contrib/e_means/README.md).
Angular splits use normalized centers. Overflow nodes recurse, with
bounded chunks for degenerate splits. Zero batches gives the random
prototype control. All variants use the same leaf join and downstream
NN-descent implementation.

Same CCNews prefix and seeds as above with tiled SQ8. Times are medians.
Graph recall is the mean over seeds for 2,048 fixed sampled rows (seed 7021)
against exact squared-L2 neighbors within the prefix. Tree counts are
matched in the six-partition comparisons. Leaf sizes and pair counts
can differ.

| Initialization | Forest (s) | Leaf join (s) | Generation (s) | Total (s) | Graph R@30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6 RP | 0.025 | 0.120 | 0.462 | 1.005 | 0.98591 |
| 5 RP | 0.021 | 0.109 | 0.475 | 1.005 | 0.98559 |
| 5 RP + 1 random | 0.087 | 0.122 | 0.451 | 1.056 | 0.98540 |
| 5 RP + 1 e-means | 0.113 | 0.125 | 0.453 | 1.079 | 0.98500 |
| 4 RP + 2 e-means | 0.201 | 0.129 | 0.444 | 1.146 | 0.98387 |
| 6 e-means | 0.523 | 0.117 | 0.408 | 1.399 | 0.98140 |

Six e-means partitions saved 54 ms in generation but added 498 ms in
partitioning. The reduction in later work would need to be much larger
to justify the fit and assignment cost.

In a full CCNews check we replaced one of eleven RP trees with an
angular e-means partition (seed 42, same 2,048-row sample and 1,000
queries as the full-index comparison). The mixed build used the
benchmark feature. There was no recall gain for either precision.

| Build | Initialization | Wall (s) | Graph R@30 | Query R@100 |
| --- | --- | ---: | ---: | ---: |
| SQ8 | 11 RP | 13.00 | 0.98180 | 0.98095 |
| SQ8 | 10 RP + 1 e-means | 13.87 | 0.98081 | 0.97933 |
| SQ4 | 11 RP | 13.86 | 0.98291 | 0.98094 |
| SQ4 | 10 RP + 1 e-means | 14.71 | 0.98268 | 0.97986 |

To repeat, run the full CCNews comparison with a benchmark-enabled
extension, `RINND_EMEANS_TREES=1`, and no baseline extension.

### Binary → SQ4 → FP32

The binary pass encodes each coordinate relative to the training mean in
one bit, in physical graph order. It routes the float hub tree normally
and searches using XOR and popcount. It then scores **all** retained
vertices with SQ4 in batches of four and optionally expands a fresh SQ4
beam. Resetting the visited epoch allows SQ4 to rediscover vertices
that Hamming distance rejected. Only SQ4 scores enter the second bound.
The usual FP32 rerank returns original vertex IDs.

Each dataset used one shared prepared index, seed 42, default progressive
build, normalized cosine, epsilon 0.01 and all 1,000 queries. The Rust
example interleaves policies and reports median single-thread QPS from
three passes. Query encoding, both traversals and reranking are timed.
The examples use the exact distance to the supplied 100th neighbor plus
0.001 for recall. The comparison spans ten binary configurations and
three SQ4 widths. The tables here show width 150 for both the SQ4 heap
and exact rerank, with maximum expansion counts for the two passes.
The direct SQ4 search uses its usual stopping condition.

| Binary shortlist | Hamming steps | SQ4 steps | CCNews R@100 | CCNews QPS | Yahoo R@100 | Yahoo QPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct SQ4 | — | uncapped | 0.96715 | 4,747 | 0.95247 | 5,624 |
| 200 | 32 | 32 | 0.69904 | 6,590 | 0.73098 | 6,865 |
| 200 | 32 | 120 | 0.94065 | 4,929 | 0.92114 | 5,204 |
| 400 | 128 | 128 | 0.95856 | 3,633 | 0.94348 | 3,669 |
| 800 | 400 | 0 | 0.96395 | 2,397 | 0.94651 | 2,517 |
| 800 | 128 | 160 | 0.96825 | 3,213 | 0.95676 | 2,996 |

No binary policy beat SQ4 at the recall of any of the three direct
baselines. At width 200 direct SQ4 reached 0.97995 on CCNews and
0.96972 on Yahoo, beyond every binary setting tested. The extra codes
and means used 47.55 MB on CCNews (65 ms to encode) and 32.51 MB on
Yahoo (45 ms). A short Hamming pass leaves too much of the graph for
SQ4 to explore. This finding is specific to the centered-sign beam.
A binary screen within an SQ4 traversal would have different costs.

### Rust controls

The experimental policies are available through the benchmark feature.
For graph runs use row-major little-endian float32 input. Set
`RINND_SQ8_TILE` to 0 for the old scoring path, 1 for the new 1×4
kernel, or 2 or 4 for the corresponding strip height. On Arm without
dot-product support and x86 without VNNI the original kernel remains
in use. `RINND_SKIP_EMPTY_OLD=0` restores the old-list pass.
For e-means set the total tree count, then the number to replace.
For search use a [raw dump](../crates/rinnd-core/examples/search_bench.rs)
and specify shortlist width, Hamming expansion budget and SQ4 expansion
budget separated by slashes.

```sh
cargo build --release -p rinnd-core --features bench-internals --example graph_bench --example search_bench
export RAYON_NUM_THREADS=8 RINND_PROGRESSIVE=sq8
RINND_SKIP_EMPTY_OLD=0 RINND_SQ8_TILE=0 target/release/examples/graph_bench ccnews60k.f32 60000 768 30 42 bfs6 ref.i32
RINND_SQ8_TILE=4 target/release/examples/graph_bench ccnews60k.f32 60000 768 30 42 bfs6 tile.i32
cmp ref.i32 tile.i32
RINND_N_TREES=6 RINND_EMEANS_TREES=1 RINND_EMEANS_STEPS=4 \
    target/release/examples/graph_bench ccnews60k.f32 60000 768 30 42 bfs6
target/release/examples/search_bench "$DUMP" threads=8 cw=120,150,200 eps=0.01 runs=3 \
    binary=200/32/32,200/32/80,200/32/120,200/64/64,200/64/120,400/64/0,400/64/80,400/128/128,800/400/0,800/128/160
```
