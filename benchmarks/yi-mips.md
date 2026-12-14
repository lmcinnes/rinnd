# Why a better Yi graph can give worse search results

**Use the faster schedules by default for graph-only progressive builds
on short vectors.** For searchable Yi indexes, the strongest result was
to keep the faster construction policy, keep the beam at 200 and add
1,024 MIPS entry candidates. With either construction precision, query
recall@100 reached about 76%, up from about 65%. The raw construction
graph, pruned search graph and hub tree were bit-identical with and
without the extra entries at any fixed construction setting.

## What changed on Yi

Yi is maximum inner product search (MIPS). The training rows are lifted
to a sphere by appending `z(x) = sqrt(M² − ‖x‖²)`, where M is the largest
training norm. Up to a constant, nearest training neighbors maximize

```text
x · y + z(x) z(y)
```

A query gets a zero in that final coordinate. Its preferred points
maximize `q · y`. Better local neighbors in the first geometry can
replace useful routes for the second. The discrepancy matters on Yi.
The median distance from the original training mean is 9.63 over the
corpus and 12.57 across the 100,000 exact query-neighbor positions.

There are three ways a construction change reaches search.

1. [Diversification and degree capping](../crates/rinnd-core/src/graph/search_graph.rs)
   change which neighbors can be reached while following the beam.
   On the original SQ8 pairs the search graph lost about 65,537
   directed edges and gained 61,229. Mean augmented L2 lengths of the
   removed and added edges were 6.76 and 6.71, versus 6.39 for shared
   edges. The largest strongly connected component still covered over
   99.98% of points on average. Only about three of the 100,000 true
   neighbor positions per build were outside it in either SQ8 arm.
   A graph can be connected and still be hard to navigate within a beam.
2. [Hub selection](../crates/rinnd-core/src/tree/hub_tree.rs) depends
   on raw in-degrees. Small changes can replace a split near the root
   and move a query into a different starting leaf.
3. By default the tree also determines physical row order. The
   [SQ4 range estimator](../crates/rinnd-core/src/distance/affine.rs)
   samples evenly spaced rows after reordering. On Yi it samples every
   second row. A new tree can therefore change the search codes even
   when traversal starts from exactly the same original IDs.

### Replaying one change at a time

I exported all 40 Yi indexes from the [original study](precision-policy.md)
and crossed the search graph, tree and physical layout independently
within each matched pair. Reordering the swapped objects into a common
ID space keeps the graph and starting leaves fixed when refitting the
codes. The layout effect includes any tie-breaking from renumbering.
For these diagnostic replays, the qualifying members of the best 200
candidates were counted up to 100. All **40,000** unmodified per-query
counts reproduced the production FP32 reranker exactly.

The table allocates the change in query recall, in percentage points,
by averaging the marginal effect of each swap across all six orders
(Shapley attribution). Each row sums to the observed mean change up to
rounding. These estimates describe these paired runs. The individual
effects fluctuate across seeds.

| Construction | Pruned graph | Starting tree | Layout and search codes | Total |
| --- | ---: | ---: | ---: | ---: |
| SQ4 | +0.019 | −0.086 | −0.109 | −0.177 |
| SQ8 | −0.293 | −0.084 | −0.060 | −0.437 |

Swapping only the SQ8 search graph reduced mean recall in all four
combinations of layout and tree, by 0.22 to 0.38 points. Swapping
the SQ8 tree alone moved individual queries by an average of 7.21
points in absolute value, with gains and losses largely cancelling.
The graph component for SQ4 was close to zero.

To distinguish missing neighbors from pruning decisions, I also split
the changes to directed search edges into two groups. A pair present
in either direction in both raw graphs was available to both pruners.
If the pair was absent in one raw graph, only one build could have
used it. I exchanged those two groups independently, preserving shared
edges and sorted row order. These diagnostic hybrids need not obey the
original degree cap. Averaging across all 24 orders gives the following
four-way allocation.

| Build | Pair absent from one raw graph | Pruning on shared pairs | Tree | Layout |
| --- | ---: | ---: | ---: | ---: |
| SQ4 | +0.029 | −0.007 | −0.086 | −0.112 |
| SQ8 | −0.304 | +0.025 | −0.090 | −0.068 |

The SQ8 loss tracks changes in which pairs are available to search.
A pruner cannot retain a useful connection missing from its input.
Changing the decomposition slightly redistributes interactions.
This does not imply that every inaccurate neighbor is a useful shortcut.

## Giving the beam more ways in

The new `mips_entry_points` option is available with `metric="mips"`
and SQ4 or SQ8 search quantization. The default is zero. The option is
independent of the construction precision and the query sample API.

- After search encoding, split the physical order into equal-sized
  ranges (sizes differ by at most one). In each range, select the
  original vector farthest from the decoded feature mean, excluding
  the augmenting coordinate. The encoder already computed the mean.
  In tree order this spreads the choices over different parts of the tree.
- Store the selected internal IDs. At 1,024 candidates this takes
  4 KiB. The additional pass reads the data once and uses no queries
  or labels. Query-time work grows with the requested count.
- Score four candidates together and enqueue their best member unless
  it was already visited. Other members remain available for discovery.
  The ordinary leaf and these extra starts share a single visited set,
  frontier, result heap and rerank budget.

On the earlier faster builds, the extra 1,024 candidates contained
an average of 4.70 (SQ4) and 4.58 (SQ8) of the exact top 100 query
IDs, even before filtering to group winners. In about 18% of cases
they contained none. Even in that subset, replaying with extra starts
gained 11.39 and 11.28 points respectively. Following a new route
accounts for gains that direct hits alone cannot explain.

### Fresh paired measurements

On an M2 Max with eight build threads I crossed ordinary and faster
construction with 0 and 1,024 entries for each precision, using ten
fresh seeds. SQ4 uses `initial_single_pass_rounds=2`, ordinary FP32
convergence and a three-edge refresh. SQ8 uses `adaptive_handoff=True`.
All search runs use SQ4 traversal, FP32 reranking and epsilon 0.01.
Each graph is evaluated against the same 4,096 exact training rows
as the earlier study and each index uses all 1,000 test queries.
No query samples are supplied to construction. A separate 800-query
sample from the learn split informed the choice of 1,024 candidates.

The full crossing uses 80 searchable builds. Both width parameters
are 200 in this table. Mean recalls are percentages. The construction
times here are the medians from the full crossing only.

| Construction | Sampling | Entries | Build seconds | Graph R@30 | Query R@100 |
| --- | --- | ---: | ---: | ---: | ---: |
| SQ4 | Ordinary | 0 | 3.525 | 99.116 | 64.578 |
| SQ4 | Early | 0 | 3.220 | 99.157 | 64.253 |
| SQ4 | Ordinary | 1,024 | 3.581 | 99.116 | 75.943 |
| SQ4 | Early | 1,024 | 3.205 | 99.157 | 76.130 |
| SQ8 | Ordinary | 0 | 3.106 | 92.409 | 64.741 |
| SQ8 | Adaptive | 0 | 2.773 | 96.506 | 64.634 |
| SQ8 | Ordinary | 1,024 | 3.074 | 92.409 | 75.824 |
| SQ8 | Adaptive | 1,024 | 2.746 | 96.506 | 76.046 |

The faster schedule alone lost 0.325 and 0.107 query points respectively.
Adding entries helped both schedules. Holding the new entry strategy
constant, the faster schedules averaged +0.187 and +0.222 points.
The respective lower bounds for this smaller difference were −0.67
and −0.74 points. A universal change to the searchable schedule is
still hard to justify. The large gain comes from seeding. Faster
construction preserves that gain on average in this experiment.

### Where search time goes

The full crossing alternated precision order but always built ordinary
SQ4 and adaptive SQ8 first within each precision. I therefore repeated
the 40 endpoint builds in the opposite order on the final binary.
All construction graph, search graph, tree and returned ID hashes
matched, including 60,000 repeated searches. These timing repeats
do not add independent recall observations.

For the combined comparison I averaged the two constructor timings
within each seed before taking the median across seeds. Single-query
latency uses the median of four batch averages per seed (two passes
per build), then the median over seeds. Each pass times 1,000 serial
Python calls after 64 warm-ups. Graph exports, hashing, truth
calculation, data loading and recall scoring are outside the timers.
The reference always uses 200 for both widths. The faster build
includes 1,024 extra entry candidates.

| Construction | Build seconds | Saved | Query µs, baseline → 200 → 160 |
| --- | ---: | ---: | ---: |
| SQ4 | 3.501 → 3.218 | 8.1% | 279.7 → 277.1 → 224.7 |
| SQ8 | 3.058 → 2.804 | 8.3% | 273.7 → 271.2 → 226.0 |

The median within-seed build savings were 8.8% and 9.8% respectively.
The faster configurations won 38 of 40 individual timing pairs and
all 20 after averaging both orders. The ratio of medians can differ
from the median of ratios, especially on a shared machine. During
the full crossing baseline SQ4 build times ranged from 3.02 to 3.81
seconds. Treat the roughly 1% latency difference at width 200 as
noise. At width 160 both run orders favored the extra entries and
narrower beam, with combined latency reductions of 19.6% and 17.4%.

Relative to ordinary construction and no entries at width 200,
the mean query changes at width 200 were +11.55 points for SQ4 and
+11.30 for SQ8. Both configurations improved on every seed. Using
the same conservative [paired seed and row bounds](precision-policy.md#decision-rule)
with 0.05/20 in each tail gives lower bounds of +9.25 and +9.20.
For graph recall the changes were +0.041 and +4.097 with lower bounds
of −0.016 and +3.794. Both clear the −0.10-point margin. These bounds
are for the fresh build seeds and reused queries at this operating
point. They cannot establish generalization to a new query distribution.

Width 160 saved query time and still gained 6.94 and 6.71 points
on average. Width 128 only gained 1.83 and 1.48, with lower bounds
of −0.46 and −0.62. Even at 160 a substantial fraction of individual
queries lost a little recall. The largest gains occurred on previously
difficult queries. The groups below were fixed using the average
ordinary recall across both precisions and the earlier seeds.

| Earlier query recall | Queries | SQ4 baseline → 200 → 160 | SQ8 baseline → 200 → 160 |
| --- | ---: | ---: | ---: |
| Under 30% | 45 | 17.7 → 76.3 → 72.0 | 21.6 → 74.9 → 71.0 |
| 30% to under 70% | 534 | 54.7 → 69.9 → 64.9 | 55.6 → 69.9 → 64.9 |
| 70% and up | 421 | 82.1 → 84.0 → 79.9 | 80.9 → 84.0 → 79.8 |

### Transfer to Llama

I repeated the full comparison over four seeds on Llama, the other
128-dimensional MIPS dataset. Its original search worked considerably
better. These four-seed results are descriptive. The same width
reduction that helped Yi cost roughly five points on Llama.

| Build | Seconds | Graph R@30 | Query baseline → 1,024 entries at 200 → 160 |
| --- | ---: | ---: | ---: |
| SQ4 ordinary → early | 5.315 → 5.061 | 97.560 → 97.625 | 84.487 → 84.972 → 79.450 |
| SQ8 ordinary → adaptive | 4.893 → 4.737 | 89.852 → 94.678 | 84.272 → 84.522 → 78.982 |

At width 200, adding the entries to the faster Llama builds moved
recall from 84.558 to 84.972 for SQ4 and 84.136 to 84.522 for SQ8.
I would retain the default beam width when trying the new option on
another dataset.

## Graph-only defaults

When a graph-only build actually runs progressively below 512 features
and has at least three iterations, SQ4 now uses early sampling with
ordinary refinement and SQ8 uses adaptive handoff. A positive all-round
single-pass request or explicit schedule takes precedence.
`initial_single_pass_rounds=0` or `adaptive_handoff=False` restores ordinary
retries. Automatic precision selection stays unchanged. Short vectors
still use FP32 in `auto`. These defaults apply to the Rust graph builder
and the Python `graph_only=True` path. Searchable indexes retain
their previous defaults.

I compared one full graph-only build at seed 509 for each dataset
and precision with the earlier explicitly configured searchable build.
For Yi and Llama the graph-only input was the same augmented matrix,
using Euclidean distance. Python's MIPS wrapper still only supports
searchable indexes. The sampled per-vertex hits, iteration counts,
join counts, emitted updates, successful insertions and handoff
decisions matched in all ten comparisons.

| Graph-only dataset | SQ4 R@30 | SQ8 R@30 |
| --- | ---: | ---: |
| GloVe | 71.903% | 74.429% |
| Llama | 97.672% | 94.716% |
| Yahoo | 97.646% | 98.031% |
| Yandex | 99.001% | 99.248% |
| Yi | 99.161% | 96.480% |

These are checks of the implementation against the [ten-seed
study](precision-policy.md). Some overlapped compilation and tests,
so their timings are excluded.

### Sparse SQ8 handoffs

The existing clustered-data Rust quality test flagged a small-graph
regression. Single-pass sampling retires old edges. After the second
SQ8 iteration, only 114 successful insertions across 1,500 points in
a two-thread reproduction left too few new edges to seed a productive
exact join. When adaptive SQ8 hands off during the first two rounds
with fewer insertions than rows in the final code round, it now refreshes
up to three closest rescored edges per heap. This uses the existing SQ4
refresh, respects the iteration limit and is observable in
`build_stats["rescore_refresh"]`. It applies to explicitly requested
adaptive SQ8 too.

I checked the fix against exhaustive neighbors on all 1,500 rows
of the 64-dimensional fixture with eight trees, two threads and five
build seeds. The original Rust quality thresholds are unchanged.

| k | Adaptive SQ8 without refresh | With sparse refresh |
| ---: | ---: | ---: |
| 5 | 94.293% | 96.848% |
| 8 | 97.197% | 98.900% |
| 10 | 98.245% | 99.468% |
| 12 | 98.387% | 99.626% |
| 15 | 99.011% | 99.849% |
| 20 | 99.525% | 99.959% |
| 24 | 99.773% | 99.976% |
| 30 | 99.919% | 99.997% |

The full VIBE crossing and graph-only checks preceded the sparse
refresh fix. The smallest number of second-round insertions per
point among early adaptive SQ8 switches in the original and fresh
VIBE runs was 6.94. None meet the sparse criterion of less than one.
The reversed Yi timing check uses the final release build.

## Reproduction

Build the Python extension [with benchmark internals](adaptive-handoff.md#reproduce-the-experiment).
Put it on `PYTHONPATH` and set `VIBE` to the data directory. The
[runner](mips_entries.py) exports per-row hit counts, single-query
timings and complete graph and tree hashes.

```sh
seeds=(1777 1901 2027 2153 2287 2417 2549 2677 2803 2939)
run_mips_check() {
    python benchmarks/mips_entries.py "$1" --jobs 8 --entries 1024 \
        --truth-cache target/precision-policy/truth --runs 2 "${@:2}"
}
run_mips_check "$VIBE/yi-128-ip.hdf5" --seeds "${seeds[@]}" --widths 200 160 128 > yi.jsonl
run_mips_check "$VIBE/yi-128-ip.hdf5" --seeds "${seeds[@]}" --widths 200 160 --reverse-pair > reverse.jsonl
run_mips_check "$VIBE/llama-128-ip.hdf5" --seeds 1777 1901 2027 2153 --widths 200 160 > llama.jsonl
python benchmarks/progressive_vibe.py "$VIBE/yi-128-ip.hdf5" \
    --graph-only --handoff ordinary default --modes sq4 sq8 --seeds 509 \
    --graph-hits --sample 4096 --sample-seed 100499 --jobs 8
```

