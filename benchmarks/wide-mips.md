# Query-aware SQ4 on high-dimensional VIBE MIPS

**Keep query-aware rounding opt-in.** LeMUR gained recall at all six
settings on all three seeds. At ε = 0.01 and width 200 it recovered
1.303 of the 1.320 percentage points separating ordinary SQ4 from SQ8.
It used 45.7% less single-query time than SQ8 and 6.8% more than SQ4.
On MUVERA, the extra encoding work bought no consistent recall
improvement. No public default changed.

## Build time, peak memory and graph quality

These are fresh searchable builds, including encoding. All use the
default progressive SQ8 graph builder for these dimensions. The
search encoder is the independent variable. Times are means across
three seeds. Peak RSS shows the mean of the three process peaks and
the largest observed peak.

| Data | Search | Build s | Encoding s | Peak GiB, mean / max | Graph R@30 % |
| --- | --- | ---: | ---: | ---: | ---: |
| LeMUR | SQ4 | 25.45 | 2.76 | 11.38 / 11.39 | 57.720 |
| LeMUR | Aware SQ4 | 26.46 | 4.98 | 11.46 / 11.47 | 57.720 |
| LeMUR | SQ8 | 24.53 | 2.32 | 11.38 / 11.40 | 57.720 |
| MUVERA | SQ4 | 56.49 | 7.67 | 23.94 / 24.98 | 89.173 |
| MUVERA | Aware SQ4 | 65.63 | 13.66 | 24.12 / 25.93 | 89.173 |
| MUVERA | SQ8 | 54.96 | 6.17 | 24.29 / 24.74 | 89.173 |

The three methods produced identical raw graph IDs and distance bits,
pruned graphs and hub trees for every dataset and seed. The graph
recall differences across representations measure the quality of
the common builder. They cannot explain recall changes between
encoders on a given graph.

Relative to SQ4, mean end-to-end build time rose 4.0% on LeMUR and
16.2% on MUVERA. Encoding alone added 2.22 s and 5.99 s respectively.
These estimates need separate interpretation. The first MUVERA build
with query-aware rounding took 74.83 s, followed by 62.10 and 59.94 s.
Its encoding times were much closer at 13.85, 13.56 and 13.58 s.
Use the encoding differences to estimate the repeatable cost of the
extra pass. Peak RSS changes include file residency and transient
allocations. Both SQ4 variants use the same packed bytes per vector.

## Single-query latency and query recall

The following point uses ε = 0.01, candidate and rerank widths of
200 and k = 100. Times are milliseconds per serial Python call.
Intervals refer to the paired recall difference from ordinary SQ4,
in percentage points (pp).

| Data | Search | R@100 % | Δ pp [95% interval] | Mean ms | p50 ms | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LeMUR | SQ4 | 46.723 | — | 2.828 | 1.977 | 7.545 |
| LeMUR | Aware SQ4 | 48.026 | +1.303 [+1.154, +1.450] | 3.019 | 2.043 | 8.143 |
| LeMUR | SQ8 | 48.043 | +1.320 [+1.165, +1.481] | 5.561 | 3.715 | 15.953 |
| MUVERA | SQ4 | 73.741 | — | 2.440 | 2.353 | 3.357 |
| MUVERA | Aware SQ4 | 73.742 | +0.001 [−0.091, +0.097] | 2.453 | 2.331 | 3.397 |
| MUVERA | SQ8 | 73.663 | −0.078 [−0.178, +0.027] | 3.931 | 3.674 | 5.800 |

LeMUR's gains were +1.308, +1.300 and +1.302 pp. Relative to SQ8,
the difference was −0.017 pp [−0.124, +0.095]. Query-aware SQ4
expanded 5,129 vertices per query on average versus 4,691 for SQ4
and 5,047 for SQ8. It scored 4.5% more neighbors than ordinary SQ4.
The codes change which vertices survive and how long the search runs
at fixed epsilon. MUVERA expanded about 571 vertices with either
SQ4 variant.

### All six settings

Each search column shows **recall@100 in percent / mean latency in ms**.
The last column compares query-aware and ordinary SQ4.

| Data | ε | Width | SQ4 | Aware SQ4 | SQ8 | Δ pp [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LeMUR | 0.002 | 120 | 18.914 / 0.457 | 19.472 / 0.462 | 19.660 / 0.680 | +0.557 [+0.246, +0.865] |
| LeMUR | 0.005 | 150 | 30.325 / 0.830 | 31.311 / 0.851 | 31.457 / 1.430 | +0.986 [+0.698, +1.261] |
| LeMUR | 0.005 | 200 | 33.360 / 1.029 | 34.084 / 1.074 | 34.311 / 1.760 | +0.725 [+0.458, +0.989] |
| LeMUR | 0.005 | 400 | 39.974 / 1.834 | 40.638 / 1.885 | 40.613 / 2.963 | +0.663 [+0.451, +0.867] |
| LeMUR | 0.01 | 200 | 46.723 / 2.828 | 48.026 / 3.019 | 48.043 / 5.561 | +1.303 [+1.154, +1.450] |
| LeMUR | 0.01 | 400 | 51.661 / 4.721 | 52.287 / 4.933 | 52.327 / 8.799 | +0.625 [+0.536, +0.715] |
| MUVERA | 0.002 | 120 | 53.331 / 1.127 | 53.299 / 1.251 | 53.168 / 1.560 | −0.031 [−0.250, +0.185] |
| MUVERA | 0.005 | 150 | 61.817 / 1.682 | 61.747 / 1.524 | 61.710 / 2.202 | −0.070 [−0.215, +0.074] |
| MUVERA | 0.005 | 200 | 66.140 / 1.969 | 66.100 / 1.910 | 66.097 / 3.065 | −0.041 [−0.207, +0.116] |
| MUVERA | 0.005 | 400 | 75.515 / 3.644 | 75.543 / 3.604 | 75.553 / 5.652 | +0.028 [−0.084, +0.138] |
| MUVERA | 0.01 | 200 | 73.741 / 2.440 | 73.742 / 2.453 | 73.663 / 3.931 | +0.001 [−0.091, +0.097] |
| MUVERA | 0.01 | 400 | 81.751 / 4.704 | 81.770 / 4.702 | 81.736 / 7.218 | +0.019 [−0.040, +0.078] |

Each LeMUR interval is above zero. Each MUVERA interval includes
zero. The smaller and larger MUVERA latency changes at the short
settings also vary by seed and timing order.

### Fastest observed mean times at a recall target

Each cell gives **ms (ε / width)**. These are the fastest settings
whose three-seed mean recall met the threshold. We selected the
targets after inspecting the measurements. These are discrete
observations from six settings, with no interpolation.

| Data | Target R@100 % | SQ4 | Aware SQ4 | SQ8 |
| --- | ---: | ---: | ---: | ---: |
| LeMUR | 45 | 2.828 (0.01 / 200) | 3.019 (0.01 / 200) | 5.561 (0.01 / 200) |
| LeMUR | 47 | 4.721 (0.01 / 400) | 3.019 (0.01 / 200) | 5.561 (0.01 / 200) |
| LeMUR | 50 | 4.721 (0.01 / 400) | 4.933 (0.01 / 400) | 8.799 (0.01 / 400) |
| MUVERA | 65 | 1.969 (0.005 / 200) | 1.910 (0.005 / 200) | 3.065 (0.005 / 200) |
| MUVERA | 70 | 2.440 (0.01 / 200) | 2.453 (0.01 / 200) | 3.931 (0.01 / 200) |
| MUVERA | 75 | 3.644 (0.005 / 400) | 3.604 (0.005 / 400) | 5.652 (0.005 / 400) |
| MUVERA | 80 | 4.704 (0.01 / 400) | 4.702 (0.01 / 400) | 7.218 (0.01 / 400) |

LeMUR illustrates why the choice of target matters. At 47%,
query-aware SQ4 can use width 200 where ordinary SQ4 needs 400
on this grid. At 45% or 50%, both can use the same width and
ordinary SQ4 is faster. A finer width sweep between 200 and 400
would be needed to size the advantage at 47%.

## Isolating rounding from clipping

The encoder under test changes two things. It fixes the set of
database rows used for clipping, then adjusts rounding to limit dot
product errors along the average query direction. The first column
below changes only the clipping sample. The second adds rounding at
the same limits. Both effects are measured on the same index at width
200. Values are paired differences in recall@100, in pp.

| Data | ε | Fixed clipping vs stock | Rounding vs fixed clipping | Combined vs stock |
| --- | ---: | ---: | ---: | ---: |
| LeMUR | 0.005 | −0.047 | +0.772 | +0.725 |
| LeMUR | 0.01 | −0.030 | +1.333 | +1.303 |
| MUVERA | 0.005 | −0.029 | −0.012 | −0.041 |
| MUVERA | 0.01 | +0.005 | −0.004 | +0.001 |

At ε = 0.01 the rounding-only interval is [+1.177, +1.495] pp
for LeMUR and [−0.044, +0.033] pp for MUVERA.

## Why the gain varies

The [encoder](../crates/rinnd-core/src/distance/affine/mips_fit.rs)
targets a rank-one term in the query second moment. On LeMUR, most
query energy lies in a shared direction. MUVERA queries have much
less in common along that direction. A useful statistic available
during fitting is the ratio of the squared norm of the sample mean
to the mean squared query norm.

We also removed traversal entirely. For each test query we used
the Rust integer dot kernel to score its 100 true neighbors with
fixed clipping, first with ordinary rounding and then with the
query-aware rounding. Within each query we subtracted the mean
score error, since constant offsets preserve ordering. RMSE is
over all 100,000 centered errors relative to FP64 inner products.
The inversion rate counts incorrectly ordered pairs within these
neighbors, excluding exact ties and counting approximate ties as
half. The same original-ID sample sets the clipping limits in both
cases. Test neighbors are used only for evaluation.

| Data | Energy in mean | Mean test cosine to learn mean | Score RMSE, ordinary → aware | Inversions, ordinary → aware |
| --- | ---: | ---: | ---: | ---: |
| LeMUR | 74.96% | 0.865 | 0.12162 → 0.07316 | 23.99% → 16.77% |
| MUVERA | 1.38% | 0.118 | 5.57917 → 5.54510 | 8.52% → 8.48% |

The error scale differs by representation. Within LeMUR the
relative reduction was 39.8%, versus 0.6% for MUVERA. Better
local ordering on LeMUR is visible even when the candidate set
cannot change. This diagnostic cannot attribute the full recall
gain to ordering because the real traversal changes too.

A sensible next experiment would select the encoder by estimating
dot error on a small, separate set of learn queries and nearby
database rows. The mean-energy ratio is a cheap candidate for
skipping that work. Two representations of one corpus are too
little evidence to choose a universal cutoff.

## How to read the comparison

Both [VIBE files](https://huggingface.co/datasets/vector-index-bench/vibe/tree/main)
encode the **same CQADupStack collection**. Each has 457,149 training vectors
and 1,000 test queries. LeMUR has 2,048 dimensions and MUVERA has 5,120.
The two encodings give different query distributions but only one corpus.

- **Calibration.** The [runner](wide_mips.py) takes 32 blocks of 128
  vectors centered in equal intervals of the 1,331,947-row learn split.
  The local train and test copies lacked learn data, so we read these
  blocks from the originals over HTTP. The same 4,096 queries were used
  for all three seeds. No calibration vector was identical to a test
  vector. No labels entered fitting. A preliminary split of the test
  queries used while locating the learn files was discarded. The
  [previous study](centered-mips.md) supplied the rounding rule and
  coefficient before this experiment.
- **What varies.** Stock SQ4 uses its normal layout-dependent clipping
  sample and nearest rounding. Query-aware SQ4 samples clipping ranges
  by original row ID at the same 0.003 quantile. It uses one pass to
  minimize the error along the mean learn query plus four times the
  variance-weighted coordinate error. Stock SQ8 uses its normal full
  ranges. After measuring the query-aware build, the runner replays
  the learned encoder from independent NumPy moments and checks all
  1,000 result lists at one setting. A second replay keeps the stable
  ranges and turns rounding back to nearest at both width-200 settings.
- **Construction.** All three arms request automatic construction,
  which selected ordinary SQ8 progressive construction on the lifted
  vectors. SQ4 and SQ8 in these tables refer to search codes. All
  builds used 30 neighbors, default pruning, hub-tree layout, zero
  extra MIPS entries and FP16 reranking. On the learned arm the
  binding receives placeholder neighbor IDs of −1. Setting both
  query-induced edges and query-tree leaf size to zero leaves the graph
  and entry tree independent of calibration. This isolates the encoder
  from supervised graph adaptation.
- **Build measurements.** Each arm ran in a fresh Python process on an
  Apple M2 Max using eight build workers and the release extension with
  `bench-internals`. We rotated the order across seeds 14011, 14033
  and 14051. Each method ran first, second and third once per dataset.
  Wall time covers the constructor and preparation, including the
  encoder and FP16 rows. It excludes opening the input arrays,
  retrieving calibration data and scoring. Encoding includes the FP16
  copy. Peak resident set size is the process high-water mark through
  preparation, including resident memory-mapped input pages. File cache
  and memory pressure affect both time and RSS.
- **Graph recall.** The [exhaustive reference](progressive_vibe.py)
  removes self and ranks all 457,149 rows for each of 4,096 sampled
  training vertices (seed 100499). It reproduces the FP32 lift and
  ranks squared Euclidean distances in FP64. The score counts exact
  IDs found in the raw 30-neighbor graph before pruning. The
  [summary](summarize_wide_mips.py) rejects mismatched hashes of
  training data, query inputs and thresholds, sampled reference,
  construction IDs and distances, pruned graph or hub tree. Graph
  hashes are compared within each seed.
- **Search.** We used six points from the [VIBE grid](vibe_mips_grid.py).
  Candidate and rerank widths match. At each point there were 32
  warm-ups and one pass over all 1,000 test queries using serial Python
  `query_one_indices_quantized` calls. Timing includes returning the IDs.
  Work counters, checks and scoring run outside each timer. The order
  of settings is shuffled per seed and matched across arms. All 100
  returned IDs per query must be unique and in range. Recall@100
  counts negative inner products recomputed in FP64 at or below the
  100th VIBE distance plus 0.001.
- **Uncertainty.** Recall and latency means give equal weight to each
  seed. Latency percentiles pool individual calls. Paired 95% intervals
  use 5,000 bootstrap samples of query IDs, averaging the paired seed
  differences for each query first. They are conditional on this
  calibration sample and these graphs. They do not cover timing noise,
  selection across settings or new corpora. Three build seeds and one
  latency pass per setting make this an exploratory result.

## Reproduction

Put a release `rinnd` Python extension built with `bench-internals` on
`PYTHONPATH`. With the full HDF5 files, run the following from the repo
root. A trimmed file requires `--learn` with the corresponding 4,096-row
NumPy sample. The separate results archive includes the range downloader,
the score diagnostic, original JSON measurements and aggregate CSVs.

~~~sh
set -e
export RAYON_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p target/wide/records
for seed in 14011 14033 14051; do
    case "$seed" in
        14011) arms="aware sq4 sq8" ;;
        14033) arms="sq8 aware sq4" ;;
        14051) arms="sq4 sq8 aware" ;;
    esac
    for data in lemur-2048 muvera-5120; do
        for arm in $arms; do
            python benchmarks/wide_mips.py "target/mips-vibe/cqadupstack-$data-ip.hdf5" \
                --seed "$seed" --arm "$arm" --truth-cache target/precision-policy/truth \
                >"target/wide/records/$data-$seed-$arm.json"
        done
    done
done
python benchmarks/summarize_wide_mips.py --builds target/wide/records/*.json >target/wide/builds.csv
python benchmarks/summarize_wide_mips.py target/wide/records/*.json >target/wide/settings.csv
~~~
