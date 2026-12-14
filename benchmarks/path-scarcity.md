# Can we predict which NN-Descent candidates have another useful path?

**Keep degree weighting with the packed filter as the available option.**
A count of repeated partners adds useful information on GloVe. Its
cheap approximation improved graph-only recall by 0.043 points on SQ4
and 0.046 on SQ8 across five datasets. Build time rose 1.24% and
0.26%. Query changes varied with the dataset, build precision and
seed. Neither new rule is ready to replace the option.

The [fixed-budget trace](#what-remains-at-the-same-comparison-budget)
shows two different ways to improve recall. GloVe benefits from
meeting new partners. On Yi, most of the gain from the radius rule
came from pairs both builds already had access to. A second meeting
in FP32 often mattered.

## What could improve on degree?

When a hub offers candidate q a slot, the relevant question is how many
missing neighbors of q this slot would let us discover or improve. An
approximate measure of its value per comparison is

```text
sum over potential partners p at the hub of
    P(the comparison improves either heap and no other route supplies
      an equally useful comparison in time | this slot is kept)
divided by the number of comparisons this slot adds
```

The events are dependent. Similar hubs attract similar partners, and
an SQ4 meeting may leave useful work for FP32. Counting incoming edges
approximates the number of chances q has, ignoring who else is there.

The control uses the [public option](../README.md) `degree_weighting=True`
or `.degree_weighting(true)`. One sampled row per block of eight gives an
incoming count d for q. The offset rotates by block and round. Smaller
keys win, with key `draw × (2 + d)`. Every policy here keeps the same
[packed old-list filter](comparison-allocation.md#trading-quality-for-speed)
in rounds two and three. All new rules are confined to `bench-internals`.

### First screen on full Yi and GloVe

For each sampled hub h listing q, look at current outgoing neighbors N.
A one-way link adds a hub outside N(q). Shared neighbors give an estimate
of routes to useful partners. For each p in N(q) let c be the number of
these hubs listing p. Support sums c, breadth counts positive c, and
redundancy sums max(c − 1, 0). Thus support = breadth + redundancy.
Mix each statistic equally with d after matching their global means.
In each case, **more evidence reduces priority**.

The last two rules estimate redundancy for individual old offers.
Hash a fixed one-eighth sample of partner IDs into a 64-bit mask per
new list. For each q, union masks of lists where q is new. Intersect
with the offering hub's mask, subtract expected chance overlap and
clamp at zero. Multiply or divide the degree key by one plus that
excess, rebuilding the masks each round.

| Evidence | Yi graph Δ, pp | GloVe graph Δ, pp | GloVe time |
| --- | ---: | ---: | ---: |
| Degree + packed control | 0.000 | 0.000 | 25.88 s |
| Reciprocal links | −0.042 | −0.217 | 29.03 s |
| One-way links | +0.087 | +0.179 | 29.61 s |
| Support | −0.023 | +0.396 | 39.66 s |
| Breadth | −0.082 | +0.291 | 42.28 s |
| Redundancy | +0.004 | +0.515 | 44.10 s |
| Avoid scheduled partners | +0.042 | +0.061 | 27.62 s |
| Prefer scheduled partners | −0.027 | +0.126 | 27.57 s |

The sampled intersections were expensive. On GloVe, counting repeated
partners raised candidate time from 5.13 to 22.85 seconds. We tested
two cheaper approximations in a second binary on the same SQ8 seed
(11503). Control graph hashes matched across binaries.

* **Radius** adds three to the counter when the h → q heap score is
  worse than q's worst retained score, one otherwise. This approximates
  a one-way link. Ties, unfilled heaps and asymmetric scores limit it.
* **Repeat** packs each N into 56 bits. Before adding the current hub
  to q's running union, intersect that union with q's mask to get B.
  For hub mask A, add one plus the rounded positive part of
  `popcount(A & B) − popcount(A) × popcount(B) / 56`. This estimates
  repeated partners. Collisions can obscure them. Counters saturate at
  255 and both rules scale the offset by the mean increment.

Radius gained 0.083 points on Yi and 0.139 on GloVe. Repeat lost
0.011 on Yi and gained 0.277 on GloVe in 26.79 seconds against a
24.88-second control. Counting all shared bits without the running
union gained at most 0.134 on GloVe. Combining this count with radius
gained 0.225 there and lost 0.031 on Yi.

## Five full datasets, two fresh paired seeds

These are marginal changes **over degree weighting plus packed filtering**.
Both new rules ran through completion with ordinary stopping. Graph-only
and searchable builds use different defaults. Each row compares ten
builds using seeds 12157 and 12269 with the matched controls. Time is
build time, joins are logical pairs and records are emitted updates.

| Workload | Build | Rule | Graph Δ, pp | Query Δ, pp | Time Δ | Peak RSS Δ | Joins Δ | Records Δ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Graph | SQ4 | Radius | +0.006 | — | +1.11% | 0.00% | +0.26% | −0.29% |
| Graph | SQ8 | Radius | +0.021 | — | +0.27% | +0.21% | +0.27% | −0.25% |
| Graph | SQ4 | Repeat | +0.043 | — | +1.24% | +0.54% | +0.46% | −0.29% |
| Graph | SQ8 | Repeat | +0.046 | — | +0.26% | −0.07% | +0.51% | −0.21% |
| Search | SQ4 | Radius | +0.046 | +0.003 | −1.18% | −0.30% | +0.36% | −0.32% |
| Search | SQ8 | Radius | −0.009 | −0.007 | +1.53% | +0.64% | +0.53% | −0.14% |
| Search | SQ4 | Repeat | +0.088 | +0.011 | −0.56% | +0.90% | +0.93% | +0.33% |
| Search | SQ8 | Repeat | +0.059 | +0.079 | +1.82% | +0.31% | +1.14% | +0.75% |

Repeat improved graph-only recall on 15 of 20 pairs and was faster
on seven. Candidate time increased by 9.0% on SQ4 and 5.6% on SQ8.
The measurable extra work casts doubt on the small apparent SQ4
searchable speedup. It disappears without Yi, where one control build
took 3.12 seconds. Repeat took longer in all ten searchable SQ8 builds.

| Dataset | Build | Rule | Graph only Δ, pp | Graph time Δ | Index graph Δ, pp | Query Δ, pp | Index time Δ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| CCNews | SQ4 | Radius | +0.023 | −1.22% | +0.023 | +0.015 | +1.37% |
| CCNews | SQ4 | Repeat | +0.043 | +0.21% | +0.043 | −0.051 | +2.75% |
| CCNews | SQ8 | Radius | +0.015 | +0.75% | +0.015 | +0.007 | +0.16% |
| CCNews | SQ8 | Repeat | +0.030 | +1.99% | +0.030 | −0.001 | +1.41% |
| GloVe | SQ4 | Radius | −0.059 | +1.33% | +0.132 | +0.064 | +1.55% |
| GloVe | SQ4 | Repeat | +0.057 | +0.65% | +0.297 | +0.050 | +2.06% |
| GloVe | SQ8 | Radius | +0.114 | +0.15% | +0.026 | −0.020 | +0.53% |
| GloVe | SQ8 | Repeat | +0.202 | +1.55% | +0.270 | +0.210 | +2.01% |
| Llama | SQ4 | Radius | +0.023 | +2.80% | +0.020 | +0.067 | −0.29% |
| Llama | SQ4 | Repeat | +0.022 | +0.44% | +0.026 | +0.209 | −0.26% |
| Llama | SQ8 | Radius | −0.044 | −1.71% | −0.032 | −0.145 | +2.95% |
| Llama | SQ8 | Repeat | −0.012 | −0.23% | +0.005 | +0.061 | +2.46% |
| Yahoo | SQ4 | Radius | +0.042 | +0.52% | +0.053 | −0.023 | +0.23% |
| Yahoo | SQ4 | Repeat | +0.091 | +5.27% | +0.067 | +0.030 | −0.47% |
| Yahoo | SQ8 | Radius | +0.021 | −1.63% | −0.009 | −0.045 | +1.36% |
| Yahoo | SQ8 | Repeat | +0.003 | −1.09% | +0.003 | −0.090 | +1.45% |
| Yi | SQ4 | Radius | +0.003 | +2.19% | +0.002 | −0.107 | −8.40% |
| Yi | SQ4 | Repeat | +0.003 | −0.28% | +0.007 | −0.183 | −6.60% |
| Yi | SQ8 | Radius | −0.003 | +3.91% | −0.047 | +0.166 | +2.69% |
| Yi | SQ8 | Repeat | +0.009 | −0.90% | −0.013 | +0.214 | +1.77% |

Repeat's strongest result was GloVe SQ8. Its graph-only gains were
0.187 and 0.217 points. Searchable query gains were 0.124 and 0.297.
On Yahoo SQ8, mean query recall fell despite similar graph recall.
CCNews query 578 (zero-based) returned 92 of 100 IDs in ten of twelve
builds, including three controls. Each missing result counted as a miss.
No other queries were short. All sampled graph rows were complete with
unique IDs and no self edges.

### Sensitivity to the build seed

The first two Yi seeds gave opposite signs for SQ8 query changes.
We added searchable seeds 12373, 12487, 12589 and 12697 on both MIPS
datasets. These results stay separate from the balanced panel above.

| Dataset | Build | Rule | Extra four query Δ, pp | All six query Δ, pp | Range, pp | All six graph Δ, pp |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Yi | SQ4 | Radius | +0.035 | −0.012 | −1.050 to +0.737 | +0.004 |
| Yi | SQ4 | Repeat | +0.042 | −0.033 | −0.616 to +0.401 | +0.012 |
| Yi | SQ8 | Radius | +0.826 | +0.606 | −0.299 to +1.304 | −0.026 |
| Yi | SQ8 | Repeat | +0.363 | +0.314 | −0.441 to +0.880 | −0.003 |
| Llama | SQ4 | Radius | +0.065 | +0.065 | −0.133 to +0.426 | +0.046 |
| Llama | SQ4 | Repeat | −0.016 | +0.059 | −0.097 to +0.240 | +0.053 |
| Llama | SQ8 | Radius | −0.181 | −0.169 | −0.384 to −0.098 | −0.021 |
| Llama | SQ8 | Repeat | −0.209 | −0.119 | −0.370 to +0.237 | +0.028 |

Radius lost query recall on all six SQ8 Llama seeds. Repeat lost on
five. Both gained on average on Yi SQ8, where both lost a little
construction graph recall.

## Do the proxies actually find scarce routes?

Freeze the initial SQ8 graph before any joins, on seed 11503. For
each sampled q and each missing true neighbor p, count the hubs to
which **both** can be offered, using either edge direction. Exclude
every sampled hub used for the incoming counts. Among missing true
edges with a remaining route, how often is there a second one?

* Yi had 36,313 such edges out of 39,916 reachable (91.0%).
* GloVe had 12,522 out of 28,712 (43.6%).

The table gives the probability that a multiple-route edge receives a
larger penalty score than a single-route edge, splitting ties evenly
(AUC). Compare all such edge pairs within the indicated degree strata.
A value of 0.5 is chance. The full in-degree column uses all hubs,
including the held-out ones. It is a diagnostic reference. Repeated
edges from one row are correlated, so the pair counts are unsuitable
for computing independent-sample error bars.

| Dataset | Match on | Sampled degree | Full degree | Radius | Repeat | Exact repeat count |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Yi | None | 0.646 | 0.687 | 0.636 | 0.657 | 0.660 |
| Yi | Sampled degree | — | 0.615 | 0.485 | 0.534 | 0.545 |
| Yi | Sampled and full degree | — | — | 0.480 | 0.519 | 0.528 |
| GloVe | None | 0.655 | 0.681 | 0.669 | 0.664 | 0.673 |
| GloVe | Sampled degree | — | 0.593 | 0.577 | 0.546 | 0.570 |
| GloVe | Sampled and full degree | — | — | 0.552 | 0.529 | 0.549 |

The repeat signal survives matching on both degrees, especially on
GloVe. Radius reverses direction on Yi. These are **potential** paths.
The partners still have to win slots, meet at a useful precision and
survive refinement. Even full degree, which predicts potential paths
well, [previously gave little extra graph recall](degree-weighting.md#are-more-precise-or-cheaper-estimates-better).

## What remains at the same comparison budget?

On the same SQ8 seed, match the control's code rounds, refresh and
total rounds. Cap cumulative non-self comparisons at the control's
actual count after **every** round, carrying unused work forward.
The [allocator](comparison-allocation.md#measurement) trims whole
old slots, so some budget can remain unused. These instrumented runs
are excluded from timing.

Free and capped columns give sampled graph R@30 changes in percentage
points. Distinct partners and repeated encounters count each sampled
endpoint's meetings across all rounds. The last columns partition net
hits into pairs available to only one build and pairs available to both.
A pair was available if initially present or compared in a local join.

| Dataset | Rule | Free | Capped | Budget used | Distinct Δ | Repeats Δ | Exclusive | Shared | Net hits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Yi | Radius | +0.083 | +0.083 | 100.000% | +0.22% | +0.10% | +15 | +87 | +102 |
| Yi | Repeat | −0.011 | −0.011 | 99.682% | −0.25% | −0.10% | +10 | −23 | −13 |
| Yi | Exact repeats | +0.004 | +0.004 | 99.716% | −0.21% | −0.23% | +42 | −37 | +5 |
| GloVe | Radius | +0.139 | +0.046 | 100.000% | +0.19% | −0.51% | +56 | 0 | +56 |
| GloVe | Repeat | +0.277 | +0.131 | 100.000% | +0.15% | +0.39% | +162 | −1 | +161 |
| GloVe | Exact repeats | +0.515 | +0.335 | 100.000% | +0.44% | +0.11% | +414 | −2 | +412 |

**GloVe.** The packed estimate used 269 fewer comparisons out of
5,373,590,093 and emitted 0.80% fewer updates. Low and middle initial
in-degree rows gained 82 and 90 hits. High-degree rows lost 11.
The exact count gained 412 hits, including 395 on edges without a
possible first-round hub. Sampled repeat encounters rose under both
rules. Which partners met mattered more than minimizing repeats.

**Yi.** Of the 87 net shared gains for radius, 69 came from cases where
only the winning build joined the pair on floats (800 gains, 731 losses).
Even restricting to pairs both runs compared on codes leaves +63.
These counts exclude heap rescoring. They are associations on one seed.

The next experiment worth trying is to estimate repeated partners
only on the code rounds, where we can reuse the packed new lists.
At handoff, test separately whether to protect a float comparison
for pairs close to the heap boundary. Measure the recovery of shared
edges on Yi and newly reached edges on GloVe at the same work budget.

## Measurement and reproduction

Use the [same full VIBE files and metrics](comparison-allocation.md#measurement)
on Apple M2 Max with eight Rayon workers. Graph R@30 uses exhaustive
FP64 references excluding self on 4,096 training rows (seed 100499).
For MIPS the construction metric is augmented Euclidean distance.
Measure the searchable index's own construction graph and score
1,000 VIBE queries at R@100 with tolerance 0.001, SQ4 traversal,
FP32 reranking, both widths 200, epsilon 0.01 and ordinary entry points.

Each timed build ran in a fresh process. Graph time includes first
NumPy export. Searchable time covers construction alone. Peak RSS is
the process high-water mark. Use median paired ratios within datasets,
geometric means across datasets and arithmetic means for recall
differences. Two fresh seeds are a screening test. The same sample
of training rows is reused, and timing changes near 1% are inconclusive.

The production extension matched the earlier benchmark policy on 20
full builds covering both workloads and precisions (11503 for graph,
11731 for search). Four unweighted Yi controls matched too. Checks
included construction graph hashes, sampled hits, per-round work and,
for searchable builds, pruned graphs, search trees and query IDs.
An additional eight Yi checks matched after the final sampling refactor.
The production MIPS graph check replays the augmented graph outside
the timer and checks per-round agreement. The experimental extension
exports the original construction graph directly.

Build a release Python extension with `bench-internals` in `$EXT`.
Set `$VIBE` to the directory of HDF5 files and `$CACHE` to the truth cache.

```sh
set -- "$VIBE/yi-128-ip.hdf5" "$VIBE/llama-128-ip.hdf5" \
  "$VIBE/ccnews-nomic-768-normalized.hdf5" \
  "$VIBE/yahoo-minilm-384-normalized.hdf5" "$VIBE/glove-200-cosine.hdf5"
run_panel() {
  python benchmarks/candidate_exposure.py --extension "$EXT" --truth-cache "$CACHE" \
    --control degree-2-99+fast-12-3 "$@"
}
for panel in graph search; do
  flag=
  if [ "$panel" = graph ]; then flag=--graph-only; fi
  run_panel "$@" $flag --seeds 12157 12269 \
    --arms base radius-2-99+fast-12-3 repeat-1-99+fast-12-3 > "$panel.jsonl"
  python benchmarks/summarize_exposure.py builds "$panel.jsonl" "$panel.csv"
done
run_panel "$1" "$2" --seeds 12373 12487 12589 12697 \
  --arms base radius-2-99+fast-12-3 repeat-1-99+fast-12-3 > extra.jsonl
run_panel "$1" "$5" --graph-only --modes sq8 --budget 100 --coverage --seeds 11503 \
  --arms base radius-2-99+fast-12-3 repeat-1-99+fast-12-3 redundant-50-99+fast-12-3 > fixed.jsonl
for kind in alternatives partners recovery; do
  python benchmarks/summarize_exposure.py "$kind" fixed.jsonl "$kind.csv"
done
```

For the pilot, use the same two files as the fixed-budget run and
omit `--budget` and `--coverage`. Use one priority per arm followed
by `+fast-12-3`. The first screen used `mutual`, `external`, `support`,
`breadth` and `redundant` at `-50-99` plus `avoid` and `prefer` at
`-1-99`. The second used `radius-2-99`, `radius-6-99`, `sketch-2-99`,
`sketch-1-99`, `repeat-1-99` and `combined-2-99`. Distinct partner
counts in the exact pilot require heap widths at most 64.
