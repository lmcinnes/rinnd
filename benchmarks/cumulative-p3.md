# Progressive construction since 0.5.2 and the effect of P3

**Keep the P3 changes to candidate construction and memory management.**
Across five full VIBE datasets the current SQ8 searchable index took
**22.2% less time** and used **7.9% less peak RSS** than 0.5.2. All 15
SQ8 seed pairs matched on the graph, update histories, search tree
and query results. These are measurements on one Apple M2 Max.

The clean comparison for P3 is the **second block**. With the same
construction precision and seed, P3 reduced peak RSS in all 30 pairs
and build time in 28. Graph and query recall were unchanged down to
the individual returned IDs. The strongest effect is on larger graphs.
I would keep SQ8 as the first choice on these workloads. SQ4 can
increase construction graph recall significantly on the MIPS datasets,
but the improvement does not reliably transfer to search.

## Cumulative comparison before P3

The reference is tag `release-0.5.2` at
`593974fa3ec4db75e6cb34cf65a5e75a50ba255e`. **Pre** is a source
snapshot containing the earlier optimization work before this change.
The tag supports SQ8 progressive construction and both SQ4 and SQ8
search. It has no SQ4 constructor. Every release comparison therefore
uses the released SQ8 builder, keeping SQ4 search and FP32 reranking
fixed. Only the SQ8 rows isolate changes to the same construction
algorithm.

The first 45 searchable builds establish the baseline. SQ8 took
**18.4% less time** and used **1.6% less peak RSS** across datasets.
Time fell in all 15 matched pairs. Yahoo used slightly more memory.
Graph and query outputs were identical to the release for SQ8.
**G / Q** gives mean sampled graph recall@30 and mean VIBE query
recall@100, both in percent.

| Dataset | 0.5.2 s | Pre SQ8 s | Time Δ | Peak MiB, release → pre SQ8 | SQ8 G / Q | Pre SQ4 s | Pre SQ4 MiB | SQ4 G / Q |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Yi | 3.27 | 2.65 | -19.0% | 901 → 854 | 92.403 / 64.847 | 3.02 | 952 | 99.122 / 64.935 |
| Llama | 4.83 | 3.96 | -18.0% | 1,111 → 1,077 | 89.865 / 84.578 | 4.79 | 1,124 | 97.598 / 84.291 |
| Yahoo | 18.28 | 15.41 | -15.7% | 4,771 → 4,834 | 97.978 / 97.114 | 23.11 | 4,669 | 97.401 / 96.938 |
| CCNews | 17.51 | 13.60 | -22.4% | 6,381 → 6,344 | 97.917 / 97.984 | 13.86 | 6,247 | 97.974 / 98.045 |
| GloVe | 35.27 | 29.37 | -16.7% | 5,934 → 5,913 | 74.199 / 74.194 | 41.03 | 5,739 | 71.718 / 73.723 |

## Incremental effect of P3

These 60 searchable builds include fresh interleaved controls. All 30
control repeats matched the first block. In this block, SQ8 took
**3.7% less time** with **6.6% lower peak RSS**. SQ4 took **1.3% less
time** with **8.2% lower peak RSS**. Treat sub-percent timing changes as
inconclusive. In particular Yi SQ4 was 0.6% slower by ratio of medians
despite winning two of three within-seed comparisons. All 30 P3 pairs
matched their controls exactly on outputs and per-round counters.

| Build | Pre → P3 s | Time Δ | Faster / 3 | Pre → P3 MiB | Peak Δ | Lower / 3 | Candidate time Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Yi SQ8 | 2.61 → 2.52 | -3.3% | 3 | 863 → 839 | -2.9% | 3 | -18.6% |
| Yi SQ4 | 3.01 → 3.03 | +0.6% | 2 | 915 → 849 | -7.2% | 3 | -15.8% |
| Llama SQ8 | 3.94 → 3.83 | -2.8% | 3 | 1,078 → 1,053 | -2.3% | 3 | -18.9% |
| Llama SQ4 | 4.72 → 4.69 | -0.7% | 2 | 1,122 → 1,040 | -7.3% | 3 | -20.6% |
| Yahoo SQ8 | 14.99 → 14.38 | -4.0% | 3 | 4,844 → 4,452 | -8.1% | 3 | -33.2% |
| Yahoo SQ4 | 22.83 → 22.37 | -2.0% | 3 | 4,647 → 4,320 | -7.0% | 3 | -32.8% |
| CCNews SQ8 | 13.51 → 13.28 | -1.7% | 3 | 6,352 → 6,029 | -5.1% | 3 | -31.2% |
| CCNews SQ4 | 13.58 → 13.47 | -0.8% | 3 | 6,185 → 5,812 | -6.0% | 3 | -29.8% |
| GloVe SQ8 | 29.39 → 27.46 | -6.6% | 3 | 5,886 → 5,064 | -14.0% | 3 | -30.5% |
| GloVe SQ4 | 41.65 → 40.23 | -3.4% | 3 | 5,647 → 4,902 | -13.2% | 3 | -32.2% |

### Where the time went

The largest candidate savings came from applying remote reverse
candidates. Median reverse time fell by about half on Yahoo and GloVe
at both precisions. The main gain was in dense iterations. On GloVe
SQ8 seed 3001, candidate time fell from 706 to 440 ms on the first
iteration and from 88 to 73 ms on the last, where 2.4% of vertices
were active. The reduction in candidate cost has a smaller effect on
the entire build. For example, GloVe SQ4 still spends over 24 seconds
in update generation. This is the first place to investigate for the
next SQ4 speed improvement.

These are medians of each phase summed over iterations. Generation now
includes pair counting, which previously ran in a separate untimed
pass. Phase totals omit other work and do not sum to wall time.

| Build | Candidates s | Generation s | Application s |
| --- | ---: | ---: | ---: |
| Yi SQ8 | 0.34 → 0.28 | 0.81 → 0.84 | 0.34 → 0.34 |
| Yi SQ4 | 0.29 → 0.25 | 1.29 → 1.35 | 0.30 → 0.30 |
| Llama SQ8 | 0.57 → 0.46 | 1.23 → 1.28 | 0.46 → 0.47 |
| Llama SQ4 | 0.47 → 0.37 | 2.20 → 2.25 | 0.38 → 0.39 |
| Yahoo SQ8 | 1.89 → 1.26 | 4.64 → 4.71 | 1.60 → 1.59 |
| Yahoo SQ4 | 1.60 → 1.07 | 12.97 → 13.08 | 1.34 → 1.34 |
| CCNews SQ8 | 1.28 → 0.88 | 4.28 → 4.40 | 1.14 → 1.17 |
| CCNews SQ4 | 1.38 → 0.97 | 4.38 → 4.48 | 1.07 → 1.07 |
| GloVe SQ8 | 5.69 → 3.95 | 10.75 → 10.65 | 3.63 → 3.52 |
| GloVe SQ4 | 4.87 → 3.31 | 24.19 → 24.44 | 2.85 → 2.90 |

## Current searchable builds against 0.5.2

These are direct ratios of the final medians to the release medians in
the first block. The comparison spans two measurement blocks. The
interleaved table above is the control for attributing any change to
P3. Percentage savings from the two experiments should not be added.

| Build | Time s | Time Δ | Peak MiB | Peak Δ | G / Q | Δ G / Q, points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Yi SQ8 | 2.52 | -22.8% | 839 | -6.9% | 92.403 / 64.847 | +0.000 / +0.000 |
| Yi SQ4 | 3.03 | -7.3% | 849 | -5.8% | 99.122 / 64.935 | +6.719 / +0.088 |
| Llama SQ8 | 3.83 | -20.7% | 1,053 | -5.2% | 89.865 / 84.578 | +0.000 / +0.000 |
| Llama SQ4 | 4.69 | -2.9% | 1,040 | -6.4% | 97.598 / 84.291 | +7.734 / -0.287 |
| Yahoo SQ8 | 14.38 | -21.3% | 4,452 | -6.7% | 97.978 / 97.114 | +0.000 / +0.000 |
| Yahoo SQ4 | 22.37 | +22.4% | 4,320 | -9.5% | 97.401 / 96.938 | -0.577 / -0.175 |
| CCNews SQ8 | 13.28 | -24.2% | 6,029 | -5.5% | 97.917 / 97.984 | +0.000 / +0.000 |
| CCNews SQ4 | 13.47 | -23.1% | 5,812 | -8.9% | 97.974 / 98.045 | +0.058 / +0.061 |
| GloVe SQ8 | 27.46 | -22.1% | 5,064 | -14.7% | 74.199 / 74.194 | +0.000 / +0.000 |
| GloVe SQ4 | 40.23 | +14.1% | 4,902 | -17.4% | 71.718 / 73.723 | -2.481 / -0.471 |

SQ4 used 9.7% less peak RSS than released SQ8 across the five
datasets, with a 0.7% reduction in time overall. That average conceals
a 22.4% slowdown on Yahoo and a 14.1% slowdown on GloVe. Both had lower
recall than SQ8. On Llama, SQ4 gained 7.734 points of graph recall
and gave up 0.287 points of query recall. These are differences between
construction precisions. P3 preserved the results of each one.

## Graph-only delivery

For Yi and Llama, this measures the graph built directly on the
augmented Euclidean points. Augmentation is outside the timer.
Short-vector graph-only construction uses two single-pass rounds for
SQ4 and adaptive handoff for SQ8. CCNews is the wider control with
ordinary retries. There is no search stage or query recall for this
separate workload.

Each three-value sequence is **released SQ8 → pre-P3 at the stated
precision → P3 at the same precision**. Total time compares the last
to the first. P3 deltas compare the last to the second. Graph recall
shows the release and final graphs. Timings and peak RSS include
export through the first access to `neighbor_graph`.

| Build | Delivered s | Total time Δ | P3 time Δ | Delivered peak MiB | P3 peak Δ | Graph R@30 % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Yi SQ8 | 2.88 → 2.04 → 1.97 | -31.7% | -3.5% | 994 → 872 → 837 | -4.0% | 92.403 → 96.493 |
| Yi SQ4 | 2.88 → 2.36 → 2.41 | -16.5% | +1.8% | 994 → 913 → 845 | -7.5% | 92.403 → 99.157 |
| Llama SQ8 | 4.27 → 3.03 → 3.04 | -28.9% | +0.2% | 1,205 → 1,118 → 1,065 | -4.7% | 89.865 → 94.647 |
| Llama SQ4 | 4.27 → 4.02 → 3.70 | -13.4% | -8.0% | 1,205 → 1,158 → 1,049 | -9.4% | 89.865 → 97.623 |
| CCNews SQ8 | 14.15 → 10.38 → 10.04 | -29.1% | -3.3% | 4,707 → 4,719 → 4,423 | -6.3% | 97.917 → 97.917 |
| CCNews SQ4 | 14.15 → 10.55 → 11.75 | -17.0% | +11.4% | 4,707 → 4,545 → 4,298 | -5.4% | 97.917 → 97.974 |

All 18 P3 graph-only pairs preserved graph IDs, distance bits, active
counts and update histories. All 18 had lower delivered peak RSS.
The graph recall gains over 0.5.2 on Yi and Llama come from the earlier
graph-only schedules and the difference in precision for the SQ4
rows. For SQ8, the current graph reached the caller about 29–32%
sooner across these three datasets.

### Follow-up on two SQ4 timing results

The tables above retain every original measurement. The following
checks were selected after inspecting those results. They are excluded
from the five-dataset averages.

**Yi.** P3 increased median SQ4 graph delivery time by 1.8% and
searchable time by 0.6% in the first three pairs. Seven fresh seeds
(3389, 3511, 3631, 3761, 3889, 4007 and 4133) all finished faster
with P3 in both workloads. Across all ten, median delivery fell from
2.503 to 2.483 s (−0.8%, 8 wins) and median searchable time fell from
3.159 to 3.066 s (−3.0%, 9 wins). Median peak RSS fell 5.8% and
5.5%, respectively. The medians of the ten within-seed time changes
were −0.7% and −1.8%. The timing difference here is small.

**CCNews.** The original SQ4 delivery ratio was +11.4% despite P3
winning two of the three pairs. The first six CCNews runs were slower
across several phases, including the forest, and the timing shifted
partway through one pair. Reversing the order on the original seeds
flipped the ratio to −11.4%. Four new seeds (3389, 3511, 3631, 3761)
all favored P3, with median delivery 10.294 → 9.900 s (−3.8%) and
peak RSS 4,510 → 4,250 MiB (−5.8%). Across ten pairs including the
repeats, P3 won nine on time and all ten on peak RSS. The median
within-pair changes were −3.5% and −5.6%. The data do not support a
repeatable 11% change in either direction.

All 21 additional matched pairs preserved outputs exactly, including
query results on the seven additional searchable pairs. The experiment
contains 192 measured constructors, excluding verification replays.

## What changed in P3

The hot path is the parallel active-set sampler. It builds new lists, then
replays the same per-producer RNG draws to populate old lists for rows
with new candidates. Those phases never need two priority matrices at
once.

- [Candidate lists](../crates/rinnd-core/src/nndescent/candidates.rs)
  share a priority array and reset active rows between passes. At width
  30 this removes 114.4 MiB of logical scratch per million rows once both
  passes run. Empty rows skip the reset. If there are no active rows the
  old pass is skipped entirely.
- Each producer still interleaves local reverse updates with forward
  pushes. Remote reverse updates are grouped by destination ranges of
  4,096 rows, then applied in producer and scan order within each row.
  When the producer span is 4,096 through 1,048,576 rows, a 20-bit source
  offset and 12-bit destination offset fit in a single word. The f32
  priority stays intact. This makes the buffered record 8 bytes instead
  of 12 with the default compact feature. Smaller and larger spans use
  full offsets. The partitions use disjoint mutable slices.
- The priority heap shifts children into a hole, writing the incoming
  value once. Marking old edges uses the same membership reduction as
  the insertion check. Neither change alters which edges are sampled.
- [Generation](../crates/rinnd-core/src/nndescent/mod.rs) counts pairs
  in the producer loop and skips rows with no possible join. The previous
  separate full scan disappears. The generation timer now includes
  counting. Compare end-to-end times across versions.
- [Refinement](../crates/rinnd-core/src/nndescent/progressive.rs) keeps
  the first-visit permutation and drops the forest leaves after seeding.
  Computing the permutation now counts toward initialization. The code
  phase releases candidate scratch before allocating the exact heap.
  [Index preparation](../crates/rinnd-core/src/index.rs) moves the
  sorted distance buffer, retaining the proxy for pruning only when
  public distance correction is necessary.

I left the optional occurrence cap, sampling schedules, graph widths,
search parameters and architecture dispatch unchanged. The cap is off
for these comparisons. No persistent cross-iteration update buffer was
added. In the pre-P3 block, the median residual inside the update timer
after subtracting generation and application was 0.17–1.09% of wall
time across the ten settings. That residual includes bookkeeping and
excludes any growth or page faults inside generation. More aggressive
buffer retention would need a separate memory measurement.

## Method

- Apple M2 Max, macOS arm64, eight build threads. Release extensions
  built from the locked workspace with Rust 1.100.1, default features,
  no benchmark hooks. Python 3.10.10, NumPy 1.24.2 and h5py 3.8.0.
  The measured current builds reported the four-row NEON dot-product
  kernel. There is no Intel or AMD timing evidence in this comparison.
- Full [VIBE](https://huggingface.co/datasets/vector-index-bench/vibe)
  training and test splits. Yi 187,843 × 128 and Llama 256,921 × 128
  use MIPS. Yahoo MiniLM 677,305 × 384 and CCNews Nomic 495,328 × 768
  use normalized cosine. GloVe 1,192,514 × 200 uses cosine. Cosine
  inputs used normalization and direct cosine distance.
- Seeds 3001, 3137 and 3259. One fresh process per measured build.
  The first block rotated three arms per seed. The second block
  repeated the previous code next to P3, varying order and keeping
  each precision paired. The graph-only block rotated all five arms.
  No simultaneous measured builds. Three seeds give a useful screen
  for regressions but limited precision on small timing differences.
- Times and peak RSS are medians across build seeds. Percent changes
  divide these medians, so rounding the displayed times can change the
  apparent delta. A negative time or memory delta is better. Aggregate
  percentage changes use the geometric mean of the per-dataset ratios,
  weighting datasets equally. Recall is the arithmetic mean across
  seeds. Differences in recall are percentage points.
- The searchable timer starts with a resident float32 training matrix
  and stops on return from the search-ready constructor. Peak RSS is the
  process high-water mark at that point, including Python, the input
  and the index. It is neither a sum of logical capacities nor a
  measurement of retained index size. The graph-only measurements
  additionally cover the first export of both NumPy arrays. Training
  references, graph verification, MIPS replay and queries run outside
  these measurements.
- Forced progressive construction at k=30. On current code the
  approximate heaps have width 38 for SQ8 and 40 for SQ4, with
  candidate width 30. Searchable builds use ordinary retries. The
  automatic precision threshold would choose FP32 for the four inputs
  under 512 dimensions.
- **G** is strict graph recall@30. A fixed uniform sample of 4,096
  training rows per dataset (seed 100499) is compared against the
  entire corpus in float64, excluding the row itself. A true ID can
  count only once. MIPS construction is evaluated in augmented L2
  space. The public MIPS index hides this graph, so the benchmark
  replays the same seed and schedule on the augmented matrix after
  measuring the index. It checks per-round histories against the
  original build. The graph hash uses Euclidean distances including
  their square root. The MIPS query score uses the original vectors.
- **Q** is recall@100 on all 1,000 held-out queries per dataset, with
  SQ4 traversal, 200 candidates, 200 FP32 reranks and epsilon 0.01.
  Single-query calls use no query sample or extra MIPS entries.
  The scorer recomputes the distance of each distinct returned ID
  against the published 100th distance with VIBE's 0.001 tolerance.
  Missing and repeated IDs are misses. One CCNews query returned 92
  IDs for each SQ4 construction seed and for SQ8 seed 3259. The first
  incomplete run was repeated with scoring for padded results enabled.
  All completed comparisons include the eight misses where applicable.
- Hash comparisons cover ordered neighbor IDs and float32 distance
  bytes, the pruned graph, exported hub tree and ordered query IDs.
  The checker also compares individual sample and query hits, update
  histories, active counts and additional diagnostics where available.

### Independent checks

On Yi and Llama, a separate squared-Euclidean replay reproduced the
original benchmark-only MIPS construction graph hashes for both
precisions and all three seeds. Taking the square root of those
distances also reproduced all 12 public replay digests. Individual
graph hits, pruned graphs, trees, query hits and ordered SQ4 search
IDs matched the earlier direct-export runs. The two distance conventions
give the same neighbor membership.

A further 24 synthetic cases with duplicate rows compared pre-P3
and P3 extensions at FP32, SQ8 and SQ4. They covered k from 15 to 60,
one to four threads, partial producer ranges, the priority cap, early
single-pass sampling, very small graphs and an odd final destination
bucket. Graph digests and update, active, emitted and join counts
matched for every case.

Release-mode core unit tests passed with defaults (220 tests) and
all features (226 tests). The Python API and comparison suites passed
with the production extension (109 passed, seven benchmark-only tests
skipped) and the benchmark extension (116 passed). Workspace checks
also passed for all targets and features.

## Reproducing the measurements

[build_comparison.py](build_comparison.py) launches a separate worker
for each constructor and verifies which extension it imported.
[summarize_builds.py](summarize_builds.py) checks pairing, input hashes,
recall accounting and, with `--exact`, output and iteration equality.
Each extension directory should contain only that build's `rinnd.so`.
Use the same compiler and build settings in separate Cargo target
directories for the tag, pre-P3 snapshot and current source. For
example on macOS, in each source tree run the following with a fresh
absolute `OUT` directory and Python with NumPy and h5py.

```bash
export PYO3_PYTHON="$(python3 -c 'import sys; print(sys.executable)')"
export CARGO_TARGET_DIR="$OUT/cargo"
cargo rustc --release --locked -p rinnd -- -C link-arg=-undefined -C link-arg=dynamic_lookup
cp "$CARGO_TARGET_DIR/release/librinnd.dylib" "$OUT/rinnd.so"
```

For one dataset the first block and its validation can be reproduced
as follows, using `RELEASE`, `PRE`, `P3` and `DATA` for the three
extension directories and one HDF5 file.

```bash
python3 benchmarks/build_comparison.py "$DATA" --truth-cache target/truth \
    --arms release_sq8="$RELEASE"=sq8 pre_sq8="$PRE"=sq8 pre_sq4="$PRE"=sq4 \
    --seeds 3001 3137 3259 >baseline.jsonl
python3 benchmarks/summarize_builds.py baseline.jsonl --pairs \
    release_sq8=release_sq8 pre_sq8=release_sq8 pre_sq4=release_sq8 \
    --exact pre_sq8 >baseline.csv
```

For the second block keep controls and treatments adjacent and reverse
order across seeds. This is one seed of the four-arm experiment.

```bash
python3 benchmarks/build_comparison.py "$DATA" --truth-cache target/truth \
    --arms p3_sq8="$P3"=sq8 pre_sq8="$PRE"=sq8 pre_sq4="$PRE"=sq4 p3_sq4="$P3"=sq4 \
    --seeds 3001 >incremental.jsonl
python3 benchmarks/summarize_builds.py incremental.jsonl --pairs \
    pre_sq8=pre_sq8 p3_sq8=pre_sq8 pre_sq4=pre_sq4 p3_sq4=pre_sq4 \
    --exact p3_sq8 p3_sq4 >incremental.csv
```

Use `--graph-only` for delivery time and peak RSS through NumPy export.
On MIPS datasets that mode builds a Euclidean graph on the augmented
input. Store graph-only and searchable records in separate files.
