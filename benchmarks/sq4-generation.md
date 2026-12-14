# SQ4 update generation on VIBE

**Keep the exact join optimization on AArch64.** SQ4 searchable
construction took **27.0% less time on GloVe** and **30.4% less on
Yahoo**. All 16 pairs on the four short-vector datasets finished
faster. All 40 searchable comparisons, including SQ8, reproduced
the same ordered graph IDs, distance bits and query IDs as the
previous implementation at the same precision.

The biggest cost in short-vector SQ4 builds was exact FP32 refinement.
The new join scores four queries together, reuses the target loads
and preserves the original floating-point addition order. It evaluates
the same logical joins, produces the same update history and requires
no extra full-dataset allocation. The precision handoff is unchanged.

**SQ8 remains my first choice on GloVe and Yahoo.** The new SQ4
builder is within 6% of the tuned SQ8 builder on both. Its peak RSS
is lower, while SQ8 still has better graph and query recall.
The larger graph-recall advantage for SQ4 on MIPS does not consistently
translate to better query results.

## Searchable index builds

Each arrow compares the P3 implementation immediately before this
change with the optimized implementation at fixed precision. Times
and RSS are medians of four fresh seeds. **Time Δ** compares the
medians, **Paired Δ** is the median of the four within-seed changes,
and **Faster** counts faster builds. A negative change means less
time or memory.

| Build | Seconds | Time Δ | Paired Δ | Faster | Peak RSS, MiB | RSS Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe SQ4 | 39.33 → 28.69 | -27.0% | -27.0% | 4/4 | 4,906 → 4,889 | -0.3% |
| GloVe SQ8 | 27.50 → 27.44 | -0.2% | -0.3% | 3/4 | 5,022 → 5,077 | +1.1% |
| Yahoo SQ4 | 22.93 → 15.95 | -30.4% | -30.6% | 4/4 | 4,317 → 4,332 | +0.3% |
| Yahoo SQ8 | 14.95 → 15.07 | +0.8% | +0.9% | 0/4 | 4,452 → 4,395 | -1.3% |
| Yi SQ4 | 3.05 → 2.62 | -14.0% | -13.7% | 4/4 | 860 → 856 | -0.5% |
| Yi SQ8 | 2.61 → 2.56 | -1.9% | -1.3% | 2/4 | 851 → 845 | -0.8% |
| Llama SQ4 | 4.72 → 3.86 | -18.3% | -18.4% | 4/4 | 1,037 → 1,037 | +0.1% |
| Llama SQ8 | 3.80 → 3.80 | 0.0% | -0.3% | 2/4 | 1,045 → 1,045 | +0.1% |
| CCNews SQ4 | 13.41 → 13.47 | +0.5% | +0.6% | 0/4 | 5,824 → 5,781 | -0.7% |
| CCNews SQ8 | 13.25 → 13.21 | -0.3% | -0.3% | 2/4 | 6,011 → 6,038 | +0.5% |

Across all five datasets SQ4 took **18.6% less time** and used
**0.2% less peak RSS**, using geometric means of dataset ratios.
Restricting that aggregate to the four inputs under 512 dimensions
gives **22.7% less time**. SQ8 took 0.3% less time overall with
0.1% lower peak RSS and won nine of twenty pairs. I would treat SQ8
timings and the overall memory differences as effectively flat.

## Where the time went

All columns are seconds except the percentage change in generation.
The code and FP32 columns split the same generation timer at each
build's actual handoff. Application is measured separately.

| Build | Code gen. | FP32 gen. | Total gen. | Gen. Δ | Application |
| --- | ---: | ---: | ---: | ---: | ---: |
| GloVe SQ4 | 3.02 → 3.07 | 20.79 → 10.02 | 23.81 → 13.08 | -45.1% | 2.80 → 2.84 |
| GloVe SQ8 | 10.73 → 10.75 | 0.04 → 0.04 | 10.76 → 10.79 | +0.2% | 3.53 → 3.54 |
| Yahoo SQ4 | 2.18 → 2.19 | 11.10 → 4.20 | 13.28 → 6.37 | -52.0% | 1.42 → 1.41 |
| Yahoo SQ8 | 4.90 → 4.97 | 0.02 → 0.02 | 4.92 → 4.99 | +1.4% | 1.70 → 1.72 |
| Yi SQ4 | 0.56 → 0.57 | 0.78 → 0.37 | 1.34 → 0.94 | -29.7% | 0.31 → 0.30 |
| Yi SQ8 | 0.84 → 0.82 | 0.01 → 0.01 | 0.84 → 0.83 | -2.1% | 0.35 → 0.35 |
| Llama SQ4 | 0.68 → 0.66 | 1.59 → 0.74 | 2.26 → 1.41 | -37.6% | 0.39 → 0.39 |
| Llama SQ8 | 1.25 → 1.23 | 0.01 → 0.01 | 1.26 → 1.24 | -2.0% | 0.47 → 0.47 |
| CCNews SQ4 | 4.50 → 4.54 | 0.02 → 0.02 | 4.52 → 4.58 | +1.1% | 1.11 → 1.10 |
| CCNews SQ8 | 4.34 → 4.31 | 0.02 → 0.02 | 4.36 → 4.33 | -0.5% | 1.15 → 1.15 |

Generation fell by **10.73 seconds on GloVe** and **6.91 seconds on
Yahoo** with SQ4. On these same workloads, generation during FP32
refinement cost just 20–40 ms for SQ8. CCNews uses 768 dimensions,
outside the optimized range. Only the final sparse round uses FP32
there. The data show little opportunity for this particular change
to accelerate those builds.

## Quality and choice of precision

**G** is sampled training graph recall@30 and **Q** is VIBE query
recall@100. Values are percentages averaged over seeds. A single
number covers both implementations because every per-row hit count
was identical within a precision. The two right columns compare the
optimized SQ4 and SQ8 builders. Positive time means SQ4 took longer.

| Dataset | SQ4 G | SQ8 G | SQ4 Q | SQ8 Q | SQ4 time vs SQ8 | SQ4 peak vs SQ8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe | 71.680 | 74.059 | 73.720 | 74.097 | +4.6% | -3.7% |
| Yahoo | 97.409 | 97.991 | 96.944 | 97.050 | +5.8% | -1.4% |
| Yi | 99.128 | 92.404 | 64.336 | 64.739 | +2.5% | +1.3% |
| Llama | 97.549 | 89.870 | 84.303 | 84.106 | +1.4% | -0.8% |
| CCNews | 98.018 | 97.881 | 98.055 | 98.006 | +2.0% | -4.2% |

The GloVe graph gap is 2.379 percentage points in favor of SQ8. On Yi,
SQ4 gains 6.724 graph points but loses 0.404 query points. These are
existing differences between construction precisions. All 80 searchable
indexes returned 100 valid distinct IDs for every query.

## Graph-only construction

Separate builds used the short-vector graph defaults on GloVe and
Yahoo, including early single-pass sampling for SQ4 and adaptive
handoff for SQ8. Delivery time and peak RSS include the first NumPy
export. Graph-only indexes have no query stage.

| Build | Seconds | Time Δ | Paired Δ | Faster | Peak RSS, MiB | RSS Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe SQ4 | 35.02 → 24.21 | -30.9% | -31.3% | 4/4 | 3,900 → 3,917 | +0.4% |
| GloVe SQ8 | 23.11 → 22.78 | -1.4% | -1.3% | 3/4 | 4,052 → 4,037 | -0.4% |
| Yahoo SQ4 | 17.84 → 11.91 | -33.3% | -33.4% | 4/4 | 3,353 → 3,364 | +0.3% |
| Yahoo SQ8 | 10.55 → 10.54 | -0.1% | -0.2% | 3/4 | 3,459 → 3,482 | +0.7% |

P3 → optimized graph delivery saved **30.9% on GloVe** and **33.3%
on Yahoo** with SQ4. All eight SQ4 pairs were faster. All 16 pairs,
including SQ8, matched the control graph and histories exactly. Graph
recall here reflects the separate graph-only defaults, so it differs
from the searchable table.

| Dataset | SQ4 G | SQ8 G | SQ4 time vs SQ8 | SQ4 peak vs SQ8 |
| --- | ---: | ---: | ---: | ---: |
| GloVe | 71.925 | 74.367 | +6.3% | -3.0% |
| Yahoo | 97.653 | 98.109 | +13.0% | -3.4% |

## Timing sensitivity

Two controls were slightly slower on all four seeds in the main block.
We repeated those exact pairs in reverse order. These additional 16
measurements are separate from the main comparison. Repeating the
same seeds checks timing stability without adding independent graphs.

- Yahoo SQ8 moved from +0.83% in the main block to +0.09% in the
  repeat. The tuned version won three of the four repeated pairs.
  The median within-pair change across the eight measurements was
  +0.26%. Exact generation was only about 0.02 s.
- CCNews SQ4 moved from +0.48% to −0.09%, with two wins in the
  repeat. Across eight pairs the median within-pair change was
  +0.50%. The 768-dimensional rows bypass the new kernel. This is
  a useful indication of how much timing can vary on an unchanged
  path.

All eight repeated pairs reproduced their original graphs and search
outputs. I would treat both small timing effects as inconclusive.

## Why SQ4 was spending so much time in generation

SQ4 uses an approximate heap of 40 neighbors at k=30. For inputs
shorter than 512 dimensions it switches to FP32 after at most two
coded rounds. The many surviving new edges then generate expensive
exact distance evaluations. The ordinary searchable SQ8 builder has a
38-entry approximate heap and usually converges on codes before the
switch. Both use 30 candidates. In the initial P3 profiles, FP32
accounted for about 87% of SQ4 generation time on GloVe and 83% on
Yahoo. The corresponding SQ8 fractions were below 1%.

The ARM code already scored four queries by four targets for dense
quantized joins. In contrast, the exact four-target path called the
scalar FP32 kernel separately for each target on this machine. The
exact path is shared by progressive builds and FP32 construction.

## Implementation

- [Exact local joins](../crates/rinnd-core/src/nndescent/mod.rs)
  compact valid IDs while retaining their original candidate slots.
  A strip contains up to four new candidates. It scores the remainder
  of the new list followed by the old list. The results are replayed
  in the original query and neighbor order, skipping self-pairs
  between lists and the unused part of the triangle. This preserves
  ties, packed-update slot references and heap flags.
- [The FP32 kernel](../crates/rinnd-core/src/distance/strip.rs)
  transposes four query rows into at most 8 KiB of stack space and
  loads two target vectors at a time. Each NEON lane accumulates
  one independent query. The code preserves left-to-right addition
  within each group of four features, then adds the group to the
  running sum and handles remaining dimensions in order. It uses
  separate multiplies and adds to match scalar rounding.
- If two or three query rows remain, the final lane values are
  repeated and only real rows are emitted. A singleton uses the
  existing path. With generation prefetch enabled, the kernel requests
  the next hub's rows and heap roots in L2. These are read hints.
  The scratch space is bounded per worker regardless of corpus size.
- Dispatch is opt-in by distance implementation. With the default Cargo
  features, AArch64 builds with compile-time NEON use the new path for
  squared Euclidean, direct normalized cosine and the logarithmic dot
  distance. It requires 64–512 features and supports lists of width
  4–60. Other cases keep the existing scoring path. x86 kernels are
  unchanged. The automatic precision threshold, sampling, pruning and
  query settings are unchanged.

### Screening on a separate seed

A development run on seed 3001 compared the initial full strips to
the final version, which also handles short strips and prefetches the
next hub. FP32 generation on Yahoo fell from 4.82 to 4.03 seconds and
on GloVe from 13.68 to 10.22 seconds. These runs matched the saved P3
graphs and query IDs. This was a joint change, so the screening does
not identify the contribution of either addition in isolation. Seed
3001 is excluded from the main tables.

## Measurement details

- Apple M2 Max, eight build threads, Rust 1.100.1, release Python
  extensions with the same locked dependencies, standard features and
  no benchmark hooks. The control is the P3 binary from the
  [preceding comparison](cumulative-p3.md), with SHA-256
  `eadec96c9423dbf0a2ab325dc4b1edbc94fcd58ea947a2eb99ff3a6e593dca43`.
  All timing controls were rebuilt as indexes during this experiment.
- Full [VIBE](https://huggingface.co/datasets/vector-index-bench/vibe)
  training sets. GloVe has 1,192,514 rows of 200 features, Yahoo
  MiniLM 677,305 × 384, Yi 187,843 × 128, Llama 256,921 × 128 and
  CCNews Nomic 495,328 × 768. GloVe, Yahoo and CCNews use normalized
  direct cosine. Yi and Llama use maximum inner product search (MIPS).
- Four fresh build seeds (4211, 4337, 4463 and 4583). The four arms
  rotate across seeds so each occupies each position once per dataset.
  The two versions within each precision run consecutively, with their
  order reversed twice. Each constructor runs in its own process. The
  searchable block contains 80 measured builds. The additional
  graph-only block contains 32. Verification and screening runs are
  separate.
- Time and peak RSS are the medians of four runs. Δ divides the new
  median by the old median and subtracts one. Paired Δ is the median
  percentage change computed *within* seeds. Lower is better for both
  metrics. Aggregates use geometric means of the per-dataset ratios.
  The timing and memory medians are independent. The same applies to
  phase medians, so the displayed components need not sum to the
  median total. Small effects are uncertain on a single machine with
  four observations per arm.
- Constructor time includes normalization, graph construction,
  preparation and quantization of a searchable index. Loading the
  resident float32 input, building truth, exporting diagnostic arrays
  and running queries are outside this timer. Peak RSS is the process
  high-water mark through construction, including Python and the input.
  Graph-only delivery additionally times and measures RSS through
  first export of both NumPy arrays.
- Graph recall is the fraction of exact top-30 training IDs recovered
  on 4,096 uniformly sampled rows (fixed seed 100499), excluding self.
  Truth uses float64 scores against the full training set. For MIPS the
  graph lives in augmented Euclidean space. The public API hides that
  graph, so the harness replays the searchable schedule on augmented
  points after timing and checks the per-round histories. The
  [prior validation](cumulative-p3.md#independent-checks) compared this
  procedure with direct construction graph exports.
- Query recall uses the full 1,000 held-out queries for each dataset.
  Every arm uses SQ4 search, width 200, epsilon 0.01 and FP32 reranking
  of 200 candidates to return 100. The benchmark keeps entry points
  at zero and uses no adaptation sample. Distinct IDs are rescored on
  the original data using the VIBE 0.001 additive tolerance around
  the supplied 100th distance. Missing or repeated IDs count as misses.
- [The runner](build_comparison.py) records input, truth and output
  hashes plus per-row hit counts. [The comparison checker](summarize_builds.py)
  requires identical graph IDs and distance bits, active counts,
  update histories, emitted records, join counts and handoff decisions.
  For searchable indexes it also compares the pruned graph, hub tree,
  ordered query IDs and per-query hits. Generation times are split at
  each run's own count of approximate iterations.

## Additional validation

The FP32 kernel tests cover odd lengths, cancellation, signed zeros,
and scalar tails. A separate test replays candidate rows containing
holes, partial strips and overlapping new and old IDs. It compares
original slots, emission order and distance bits for squared Euclidean
and both normalized dot metrics.

Rust core release tests passed with default features (222 tests) and
all features (228 tests). The Python API and VIBE measurement suites
passed with the production extension (110 passed, seven requiring
benchmark hooks skipped) and with the benchmark extension (117 passed).
Cargo checks passed with minimal features and for the workspace with
all targets and features.

A separate extension comparison on 99 synthetic graphs also matched
on the complete graph digests and iteration counters. It used 11 input
and parameter combinations, each with FP32, SQ4 and SQ8 construction
and three metrics. The data contain duplicate rows. The cases exercise
dimensions 63 through 513, one to four threads, k up to 60, capped
sampling and single-pass options. This includes both sides of the
optimized dimension range.

## Reproduction

Use the [previous build comparison instructions](cumulative-p3.md#reproducing-the-measurements)
to compile separate stock release extensions with identical compiler
settings. For this experiment `CONTROL` points to the pre-change P3
directory and `TUNED` to the new directory. `DATA` is one VIBE HDF5 file.

```bash
python3 benchmarks/build_comparison.py "$DATA" --truth-cache target/truth \
    --arms control_sq4="$CONTROL"=sq4 tuned_sq4="$TUNED"=sq4 \
           tuned_sq8="$TUNED"=sq8 control_sq8="$CONTROL"=sq8 \
    --seeds 4211 >builds.jsonl
python3 benchmarks/summarize_builds.py builds.jsonl --pairs \
    control_sq4=control_sq4 tuned_sq4=control_sq4 \
    control_sq8=control_sq8 tuned_sq8=control_sq8 \
    --exact tuned_sq4 tuned_sq8 >builds.csv
```

For the full experiment run one seed per invocation and append to
one file per workload. In dataset order Yahoo, GloVe, Yi, Llama,
CCNews and seed order 4211, 4337, 4463, 4583, use the following
cycle for the four arms. Advance by one position for each seed and
shift the start by one for each successive dataset.

1. Original SQ4, tuned SQ4, tuned SQ8, original SQ8
2. Tuned SQ4, original SQ4, original SQ8, tuned SQ8
3. Original SQ8, tuned SQ8, tuned SQ4, original SQ4
4. Tuned SQ8, original SQ8, original SQ4, tuned SQ4

Use a separate file with `--graph-only` for the delivery comparison,
starting the cycle with GloVe followed by Yahoo. The check for exact
equality must compare the same precision. Cross-precision comparisons
are quality measurements.
