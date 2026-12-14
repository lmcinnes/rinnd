# Prioritizing candidate heaps and reducing repeated joins

**Give popular points worse odds of winning a slot, while retaining
the random draw.** In these experiments, the biggest improvement was
better graph recall at roughly the original cost. Weighting by estimated
in-degree and filtering with a packed sample raised sampled graph recall
on nine of ten searchable dataset/precision combinations. On GloVe the
gains were **1.12 points with SQ4 and 1.29 with SQ8**. Yi SQ8 and both
Llama builds illustrate why this is still experimental. The same policy
lost 0.85 points of query recall on Yi SQ8 and about 0.3 on Llama.

For **graph-only delivery**, the packed filter with degree weighting
improved graph recall in **all 20 matched pairs** and delivered faster
in 15. The mean recall gains were 0.31 and 0.33 points on SQ4 and SQ8.
Average time savings were only 1.24% and 0.74%. Weighting without pruning
improved graph recall even more, at a cost of about 2.2% more joins.

**Keep the defaults.** All code here is opt-in under `bench-internals`.
Each comparison uses paired seeds, full datasets and eight workers
on one Apple M2 Max. Two seeds per timed comparison are enough to
screen ideas, well short of the ten required for the recall gate.
Results from successive screens have fresh baselines and should be
compared within each table. Changes in graph R@30 and query R@100 are
in percentage points. Negative time, memory and work changes mean
reductions. See [measurement details](#comparison-design) and
[reproduction](#reproduction).

## Frequency-weighted heap priorities

The new and old candidate heaps keep the smallest keys. Ordinary parallel sampling
uses the forward uniform draw in both directions. Single-pass sampling
already gives reverse offers the complementary draw at half scale.
The [weighted sampler](../crates/rinnd-core/src/nndescent/priority.rs)
retains the corresponding draw u and assigns candidate q the key

```text
key(q) = u × (8 + count[q])
```

For two independent uniform draws, a point with eight sampled appearances
beats one with zero a quarter of the time. Neither is excluded. The
reverse key uses the source ID, and the forward key the destination ID.
All offers use a frozen snapshot for the duration of a pass. Worker order
cannot decide which point got seen first. There is no shared counter in
the offer loop, no additional draw and no hard cap. A point facing no
competition still gets into the list.

We inspect one row in each group of eight, changing the offset with
block and round. Counts use a saturating byte per point and a serial
sample scan. The three estimates answer different questions.

* **Old only** uses appearances in completed new lists to prioritize
  offers to old lists in the same round. On Yi SQ8 the stronger penalty
  with scale 4 cut repeated offers in round two by only 0.53%.
* **History** also uses the latest completed new lists to prioritize the
  next new pass. The first new pass in each workspace has no history.
  The workspace resets at the transition to full precision. History
  tracks actual sampled membership, with a one-round lag for new offers.
* **Degree** samples the current outgoing graph rows before either pass,
  estimating how many other vertices list q. This is a proxy for exposure
  that works from the first round. It ignores flags and reverse offers.

Weighting ran through round three. The packed filter at level 12 removes
selected old candidates in rounds two and three. Both operations happen
before distance generation. Losing a new offer can leave it eligible for
a retry. That explains how more diverse lists can also create more work.

### Did the priorities spread the slots?

On Yi SQ8 seed 7411, the most frequent point appeared in **475** new
lists in round two. The packed filter touches only old candidates.
Adding history weighting reduced the maximum to **356** and degree
weighting to **308**. Effective coverage, computed as the square of the
sum of actual new-list memberships divided by their sum of squares,
increased by **9.9%** and **17.5%** respectively.

Across the whole build, the sampled number of distinct pairs summed
over rounds changed by −1.8% with the filter alone, +1.2% with history
and +5.1% with degree. Repeated offers fell by 20.6%, 21.0% and 22.7%.
The degree policy changes the first join, so later comparisons include
changes in the graph. These counts cannot identify which individual
pairs would have survived in another build.

On GloVe SQ8 seed 8867 the effect was larger. The table uses exact
membership counts in completed new lists for the first two columns.
The final three columns are percentage changes in sampled counts summed
over **all** iterations. Baseline effective coverage was about 529,000
of 1.19 million points.

| Rule | Max new lists per point, round 2 | Effective coverage, round 2 | Distinct pairs | Cross-hub repeats | Repeated offers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 2,499 | 529,143 | — | — | — |
| History | 1,388 | 669,078 | +2.59% | −4.03% | −3.62% |
| Packed | 2,499 | 529,143 | −0.58% | −1.88% | −4.06% |
| Packed + history | 1,388 | 669,078 | +1.84% | −5.85% | −7.36% |
| Packed + degree | 286 | 938,826 | +5.95% | −11.15% | −11.99% |

This is why ranking is useful even when the number of comparisons
rises. It can move work from repeatedly comparing the same popular
pairs to exploring more distinct pairs. In this build the combination
introduced 1.38% more logical joins across the full corpus and produced
7.13% fewer physical records. All five instrumented builds reproduced
the corresponding uninstrumented graphs, trees, ordered query IDs and
iteration counts.

### Searchable builds with weighted sampling

The following comparison uses seeds 8867 and 8999. The history rows
isolate the effect of changing the key with and without filtering. The
degree combination and packed-only rows isolate the additional effect
of the in-degree estimate at fixed filter settings.

| Build | Filter | Time Δ | Faster | Peak RSS Δ | Joins Δ | Records Δ | Graph Δ | Query Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SQ4 | Packed sample | -1.23% | 5/10 | -1.15% | -7.44% | -11.85% | -0.106 | -0.073 |
| SQ4 | Packed + degree | -0.73% | 7/10 | -1.46% | -4.84% | -14.66% | +0.364 | -0.033 |
| SQ4 | Packed + history | -0.68% | 8/10 | -1.00% | -6.61% | -12.48% | -0.011 | -0.021 |
| SQ4 | History | +0.58% | 4/10 | -0.53% | +0.66% | -1.08% | +0.087 | +0.006 |
| SQ8 | Packed sample | -2.03% | 9/10 | -0.73% | -7.30% | -11.80% | -0.087 | -0.344 |
| SQ8 | Packed + degree | -1.08% | 7/10 | -0.95% | -3.96% | -13.43% | +0.352 | -0.198 |
| SQ8 | Packed + history | -1.40% | 8/10 | -1.13% | -5.87% | -12.26% | +0.081 | -0.157 |
| SQ8 | History | -0.07% | 6/10 | -0.55% | +1.21% | -1.09% | +0.201 | -0.115 |

History by itself spent most of the saving on additional joins. For
SQ8, history plus the filter eliminated 12.26% of records and saved
1.40% of time. Adding the degree estimate instead saved 1.08% and
eliminated 13.43% of records. Degree weighting delivered the larger graph recall gain.

### Packed plus degree by dataset

Times and peak RSS compare medians. Recall compares means. The aggregate
time column above uses paired ratios, so a small timing change can be
hidden by rounding the two medians.

| Build | Baseline → filtered (s) | Peak MiB | Records Δ | Graph R@30 (%) | Query R@100 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CCNews SQ4 | 13.42 → 13.17 | 5778 → 5798 | -17.90% | 98.032 → 98.125 | 97.995 → 97.949 |
| CCNews SQ8 | 13.16 → 12.87 | 6090 → 6032 | -18.48% | 97.869 → 98.042 | 98.031 → 98.010 |
| GloVe SQ4 | 28.37 → 28.75 | 4944 → 4941 | -7.31% | 71.740 → 72.859 | 73.722 → 73.826 |
| GloVe SQ8 | 28.15 → 27.56 | 5070 → 5101 | -7.13% | 74.110 → 75.398 | 74.182 → 74.333 |
| Llama SQ4 | 3.83 → 3.85 | 1053 → 1043 | -13.32% | 97.565 → 97.804 | 84.716 → 84.413 |
| Llama SQ8 | 3.83 → 3.87 | 1053 → 1043 | -11.34% | 89.845 → 89.960 | 84.567 → 84.299 |
| Yahoo SQ4 | 15.69 → 15.52 | 4349 → 4274 | -15.08% | 97.327 → 97.562 | 96.946 → 96.980 |
| Yahoo SQ8 | 14.56 → 14.28 | 4504 → 4459 | -12.91% | 97.933 → 98.175 | 97.040 → 97.041 |
| Yi SQ4 | 2.65 → 2.59 | 879 → 837 | -19.19% | 99.119 → 99.255 | 63.830 → 63.877 |
| Yi SQ8 | 2.57 → 2.57 | 855 → 833 | -16.83% | 92.439 → 92.382 | 65.575 → 64.724 |

### Graph delivery with weighted sampling

The graph-only comparison uses fresh seeds 9127 and 9257. It crosses
degree weighting with the packed filter at fixed settings. Short vectors
use the existing graph-only handoff policy. This measures the graph
through NumPy export without constructing a search index.

| Build | Filter | Time Δ | Faster | Peak RSS Δ | Joins Δ | Records Δ | Graph Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SQ4 | Degree | +0.86% | 4/10 | -0.31% | +2.20% | -3.78% | +0.372 |
| SQ4 | Packed sample | -0.17% | 9/10 | -0.79% | -5.48% | -8.75% | -0.080 |
| SQ4 | Packed + degree | -1.24% | 8/10 | -0.42% | -3.08% | -11.78% | +0.309 |
| SQ8 | Degree | -0.35% | 7/10 | -0.88% | +2.19% | -3.65% | +0.432 |
| SQ8 | Packed sample | -1.36% | 8/10 | -0.76% | -5.00% | -7.86% | -0.141 |
| SQ8 | Packed + degree | -0.74% | 7/10 | -0.58% | -2.62% | -10.83% | +0.328 |

**Degree weighting is the most promising change for graph quality.**
It improved all 20 paired graph-only recalls with or without the
packed filter. With the filter, the smallest gain was 0.035 points
and the largest 1.243. The packed filter by itself lowered mean recall.
Weighting alone added 2.2% more joins in both precisions, even as
emitted records fell. The two measures answer different questions.

GloVe shows the effect most clearly. Degree weighting alone improved
graph-only R@30 by 1.08 and 1.10 points on SQ4 and SQ8. The combined
policy gained 1.03 and 1.16 points. The gains there are largely from
the priorities. Even on Yahoo and CCNews, where the combined rule cut
SQ8 records by 9% and 18%, delivery time was within 1% of baseline.
The extra work in the sampler matters.

The next useful comparison is a ten-seed graph-only run of degree
weighting with and without the packed word. Vary the strength of
the penalty and stop it before the first exact round. Keep measuring
late retries. The searchable policy needs a separate check on Yi and
Llama with the search budget fixed.

## Packing the overlap test into one word

The original two-direction filter needs two random signature lookups
per old candidate and observes each incoming edge during routing.
The compact test uses the completed **new** list as a sample of incoming
and outgoing neighbors. It writes one signature when the destination
bucket finishes and consumes it while finishing the old buckets.
There is no separate pass over the completed old lists or per-edge
update to the signature. The alternative called *packed + outgoing*
also includes the outgoing heap in the candidate's signature to capture
more old relationships. In both cases the hub side is the new list alone.

Each signature stores 56 bits of membership and its popcount in the
upper byte. An old candidate costs one word load, an intersection
popcount and integer arithmetic using the stored occupancy. A separate
exact check protects against hash collisions when removing local overlap.
Each rule uses 8 bytes per vertex. The score uses 56 as the denominator
in place of 64. A level of 12 requires three excess bits and 16 requires
four. The one-word method approximates a different pair of sets, so it
cannot reproduce the full rule exactly.

On the Yi diagnostic, the packed sample at level 12 cut repeated offers
by 30.76% and distinct comparisons by 4.09%. Adding outgoing neighbors
at level 16 cut 30.42% and 2.34% respectively. Against that diagnostic,
the latter is the more selective of the two. The paired timing check used
fresh seeds 8597 and 8731, with the original two-direction rule rerun in
the same binary. The first join and its update counts matched before the
filters took effect.

| Build | Filter | Time Δ | Faster | Peak RSS Δ | Joins Δ | Records Δ | Graph Δ | Query Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SQ4 | Packed + outgoing | -2.29% | 7/10 | -1.26% | -6.37% | -11.38% | -0.053 | +0.053 |
| SQ4 | Either direction | -2.53% | 8/10 | -1.51% | -7.15% | -13.27% | -0.054 | +0.013 |
| SQ4 | Packed sample | -3.12% | 9/10 | -1.49% | -7.44% | -11.87% | -0.093 | +0.020 |
| SQ8 | Packed + outgoing | -1.29% | 6/10 | -0.06% | -6.25% | -11.35% | -0.049 | +0.170 |
| SQ8 | Either direction | -0.52% | 7/10 | -0.04% | -6.98% | -13.19% | -0.022 | -0.004 |
| SQ8 | Packed sample | +0.33% | 4/10 | +0.08% | -7.30% | -11.81% | -0.082 | -0.028 |

On the common round-two input, candidate generation took 10.38% more
time than the control with the two-direction rule, 7.82% more with just
the packed sample and 8.11% more with the augmented word. These figures
include the heap builder. Adding the outgoing neighbors was competitive
on both precisions. Packing alone gave the fastest SQ4 result and no SQ8
speedup. SQ8 timing differences are small enough that the order of the
variants should be checked again before specializing the implementation.

## Where the duplicates are

These are instrumented SQ8 runs with a fixed sample of target IDs. Each
percentage in the first two columns uses actual comparisons as its
denominator. Repeated offers are duplicates of a directed target/neighbor
offer within the same round. The last column describes when they occur.

| Dataset | Repeats within a hub | Repeats across hubs | Repeated offers | Share of repeats in rounds 2–3 |
| --- | ---: | ---: | ---: | ---: |
| Yi | 3.9% | 48.5% | 81.7% | 77.3% |
| Yahoo | 3.0% | 33.1% | 74.9% | 80.2% |
| GloVe | 1.4% | 15.7% | 57.6% | 38.4% |

On GloVe, only 9% of comparisons in round two were repeats across
hubs. That share rose to 26% in round four. Yi was already at 57% in
round two. This difference limits what a fixed early-round policy can
achieve. The gap between records emitted and heap changes exaggerates
the opportunity. Even after removing duplicate offers, IDs already in
the starting heap account for another 15–20% of all directed offers
on these datasets.

### Which test is selective?

Round two starts from the same graph, the same candidate lists and the
same random draws across filters. In subsequent rounds the graphs can
diverge. The comparison below uses only that second round on Yi SQ8,
seed 7411. Reductions are percentages against the unfiltered sample.
A smaller loss of distinct comparisons is preferable. The final column
counts the change in the number of distinct directed offers for IDs absent
at the start of the round. That count is a proxy for useful work. It
cannot tell us which individual offers survived.

| Rule | Fewer comparisons | Fewer distinct comparisons | Fewer repeated offers | Fewer offers of new IDs |
| --- | ---: | ---: | ---: | ---: |
| Remove local overlap only | 5.61% | 0.00% | 9.66% | 0.60% |
| Random thinning | 16.03% | 6.49% | 20.84% | 3.99% |
| Reserved hubs | 18.82% | 4.17% | 30.34% | 2.62% |
| Forward | 16.30% | 2.29% | 32.11% | 2.06% |
| New vs incoming | 11.13% | 0.92% | 23.66% | 1.23% |
| Shared incoming | 13.94% | 1.36% | 28.49% | 1.67% |
| Either direction | 17.88% | 2.81% | 34.88% | 2.65% |
| Either direction, stricter threshold | 12.65% | 1.08% | 26.54% | 1.37% |

For a comparable reduction in total comparisons, the forward test lost less than
half as many distinct comparisons as random thinning. New versus incoming
lost the fewest distinct pairs among the level-18 rules. The two-direction
test cut repeated offers by 16.85% on Yahoo and 13.32% on GloVe in round
two, giving up 1.84% and 1.01% of distinct comparisons respectively.
Every Yahoo and GloVe audit reproduced the ordered graph, tree, queries
and iteration histories of its uninstrumented run.

## Searchable construction

All rows use the same baseline for a given seed and precision. Time,
RSS, joins and records are relative changes. Negative values denote
reductions. Graph and query changes are arithmetic means in percentage
points. The main experiment uses seeds 8081 and 8209. All rules use
level 18 and stop after round three. The appendix defines the rules.

| Build | Filter | Time Δ | Faster | Peak RSS Δ | Joins Δ | Records Δ | Graph Δ | Query Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SQ4 | Either direction | -2.93% | 9/10 | +0.66% | -7.14% | -13.27% | -0.050 | +0.059 |
| SQ4 | Shared incoming | -2.78% | 9/10 | -0.85% | -6.17% | -11.78% | -0.026 | -0.026 |
| SQ4 | New vs incoming | -1.39% | 8/10 | -0.41% | -4.60% | -8.50% | -0.015 | +0.016 |
| SQ4 | Forward | -1.33% | 7/10 | -0.25% | -6.50% | -12.12% | -0.046 | +0.008 |
| SQ8 | Either direction | -1.96% | 9/10 | -0.75% | -6.99% | -13.21% | -0.064 | -0.063 |
| SQ8 | Shared incoming | -1.88% | 8/10 | -1.10% | -6.11% | -11.81% | -0.049 | -0.132 |
| SQ8 | New vs incoming | -0.92% | 6/10 | -0.89% | -4.50% | -8.44% | -0.039 | +0.136 |
| SQ8 | Forward | -1.67% | 7/10 | -0.31% | -6.38% | -12.10% | -0.055 | -0.107 |

**Does reverse information add anything beyond forward information?**
On SQ4 the forward rule alone saved 1.33% and shared incoming saved
2.78%. Checking either direction saved 2.93%. On SQ8 the corresponding
figures were 1.67%, 1.88% and 1.96%. The incremental SQ8 result is small
relative to the timing variation. Checking both raises candidate time
by 4.5% on SQ4 and 6.3% on SQ8. Generation time falls 6.3% and 4.6%
respectively, and application time falls 7.3% and 6.2%. The smaller
overall gain is consistent with these costs and with unaffected phases
such as leaf initialization and search preparation.

### Either direction by dataset

The arrows compare medians for time and memory, means for recall.
Medians of paired ratios above can differ from ratios of these medians.

| Build | Baseline → filtered (s) | Peak MiB | Records Δ | Graph R@30 (%) | Query R@100 (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| CCNews SQ4 | 13.64 → 13.13 | 5799 → 5815 | -20.95% | 98.005 → 97.939 | 98.012 → 98.047 |
| CCNews SQ8 | 13.55 → 13.15 | 6051 → 6038 | -21.43% | 97.912 → 97.835 | 98.026 → 97.966 |
| GloVe SQ4 | 29.96 → 29.93 | 4949 → 5041 | -2.84% | 71.700 → 71.659 | 73.559 → 73.749 |
| GloVe SQ8 | 29.24 → 28.76 | 5067 → 5068 | -2.56% | 74.202 → 74.179 | 74.047 → 74.216 |
| Llama SQ4 | 3.87 → 3.80 | 1040 → 1043 | -10.08% | 97.603 → 97.555 | 84.419 → 84.459 |
| Llama SQ8 | 3.89 → 3.92 | 1051 → 1058 | -9.97% | 89.840 → 89.731 | 84.322 → 84.349 |
| Yahoo SQ4 | 16.75 → 15.88 | 4310 → 4368 | -11.79% | 97.328 → 97.286 | 96.956 → 96.901 |
| Yahoo SQ8 | 15.09 → 14.88 | 4413 → 4471 | -11.80% | 97.942 → 97.939 | 97.074 → 97.049 |
| Yi SQ4 | 2.68 → 2.58 | 875 → 871 | -19.41% | 99.133 → 99.081 | 64.769 → 64.853 |
| Yi SQ8 | 2.64 → 2.52 | 860 → 812 | -18.99% | 92.436 → 92.330 | 65.314 → 64.883 |

### Earlier screen of explicit pair exposure

Seeds 7547 and 7673, separate matched controls. The reserved-hub sketch
tracks actual sampled partners in other lists. It removes more joins than
the forward score but costs more to build. It uses atomic OR on scattered
writes to candidate histories. The incoming-neighbor rule taps an
existing ordered stream instead. This earlier driver rotated orders by
mode position, so the individual comparisons were less balanced than
in the main run. The raw files include run position.

| Build | Filter | Time Δ | Faster | Peak RSS Δ | Joins Δ | Records Δ | Graph Δ | Query Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SQ4 | Reserved hubs | -2.03% | 9/10 | -1.33% | -8.29% | -12.79% | -0.036 | -0.088 |
| SQ4 | Forward | -2.41% | 9/10 | -0.63% | -6.50% | -12.13% | -0.045 | -0.036 |
| SQ8 | Reserved hubs | -2.57% | 9/10 | -1.07% | -8.31% | -12.82% | -0.090 | +0.086 |
| SQ8 | Forward | -2.47% | 8/10 | -2.02% | -6.38% | -12.09% | -0.070 | +0.067 |

## Graph-only construction

These builds use the graph-only defaults. Short SQ4 takes two rounds of
single-pass sampling and short SQ8 uses adaptive handoff. CCNews has 768
features and retains the ordinary schedule. There is no pruned search graph
or query phase. Times include the first export. The two incoming tests use
seeds 7817 and 7949. The combined rule was measured against fresh controls
on seeds 8329 and 8461, with a separate arm limited to round two.

| Build | Filter | Time Δ | Faster | Peak RSS Δ | Joins Δ | Records Δ | Graph Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SQ4 | Shared incoming | +0.60% | 6/10 | -1.21% | -4.91% | -10.13% | -0.015 |
| SQ4 | New vs incoming | -0.16% | 7/10 | -0.28% | -2.96% | -5.88% | -0.016 |
| SQ8 | Shared incoming | -0.72% | 6/10 | -0.74% | -4.49% | -9.05% | -0.141 |
| SQ8 | New vs incoming | -0.63% | 7/10 | -0.90% | -2.41% | -4.88% | -0.043 |

| Build | Filter | Time Δ | Faster | Peak RSS Δ | Joins Δ | Records Δ | Graph Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SQ4 | Either, round 2 | -0.15% | 7/10 | +0.01% | -2.47% | -4.90% | -0.009 |
| SQ4 | Either direction | -1.92% | 7/10 | -0.23% | -4.82% | -9.47% | -0.033 |
| SQ8 | Either, round 2 | -3.34% | 10/10 | -0.86% | -2.86% | -5.70% | -0.063 |
| SQ8 | Either direction | -2.74% | 8/10 | -0.26% | -4.33% | -8.61% | -0.074 |

With either direction, round two alone won all ten SQ8 timings. It
preserved more of the sampled graph than including round three. The two
SQ8 policies are within 0.6% of each other on aggregate time. For SQ4 the
round-two-only result includes a large timing outlier on Yi, where one
seed slowed down by over 20%. Both estimates include that observation.
The shared incoming rule lost 0.35 points of graph recall on Yi SQ8.
The new-versus-incoming rule kept the loss to 0.04 points there.

### Later GloVe rounds

Extending the two-direction filter through round five gave **worse**
results on GloVe in all four paired graph-only timings. SQ4 delivery
rose from 23.90 to 24.83 s and SQ8 rose from 22.67 to 23.61 s. The
builders emitted 5.24% and 4.76% fewer records, but join counts only fell
1.94% and 1.71%. Candidate time rose 7.91% and 9.75%, and graph recall
fell 0.07 and 0.16 points. The graph-only controls reproduced the same
graph fingerprints as the previous run. The longer schedule exactly
matched the shorter one through the first three rounds in join counts,
records and heap changes. More late duplication does not guarantee an
inexpensive opportunity to remove it.

## Yi query variability

I replayed the default SQ8 schedule and the two 40-slot schedules with
two and three initial single-pass rounds from the [previous study](sq8-schedule.md).
All 30 search graphs, trees and ordinary ordered query outputs matched the
saved fingerprints. The replay changes only the search codes and number of
extra MIPS entries. Across the 30 builds, SQ4 search went from **65.09%**
recall with no extras to **76.31%** at 1,024. The root mean square of
the individual queries' standard deviations across builds fell from
13.52 to 6.27 percentage points. The standard deviation of whole-build
recall barely moved, from 0.50 to 0.49. At 4,096 entries the two measures
fell to 2.78 and 0.22 points.

To isolate latency, a second run used only the ten baseline graphs with
no other benchmark or compilation running. It reproduced every ordered
query output for all ten search configurations. Latency is the median
across graphs of the per-graph p50 and p95 single-query time in µs,
including Python overhead. Each search setting has two passes, in
opposite entry-count order, with 64 warmups before each pass.

| Scoring | Entries | Recall@100 | p50 | p95 |
| --- | ---: | ---: | ---: | ---: |
| SQ4 | 0 | 64.94% | 218.6 | 416.8 |
| SQ4 | 256 | 71.85% | 209.9 | 406.0 |
| SQ4 | 1,024 | 76.17% | 215.0 | 409.9 |
| SQ4 | 4,096 | 80.56% | 261.1 | 444.8 |
| SQ8 | 0 | 70.01% | 227.7 | 470.2 |
| SQ8 | 1,024 | 81.92% | 222.9 | 454.6 |
| SQ8 | 4,096 | 86.57% | 274.1 | 488.1 |

The ten-seed comparison of build schedules still fails the simultaneous
query non-inferiority check at every tested entry count. For the main
two-seed candidate study, the SQ8 construction change using either
direction scored −0.430 points against baseline under ordinary SQ4 search,
+0.756 with 1,024 extra entries, and −0.098 with 4,096. Both sides of
each comparison used the same entry budget. These reversals are a reason
to separate routing sensitivity from construction quality. They cannot
justify changing the general search default. For Yi specifically,
`mips_entry_points=1024` is a useful existing setting.

Replaying the degree-weighted packed graphs on seeds 8867 and 8999
showed a different pattern. The SQ4-search deficit against their own
controls was 0.851 points without extra entries and 0.804 with 1,024.
At 4,096 the difference was +0.051 points. The 1,024-entry setting
improves absolute recall on Yi but does not reliably eliminate the gap
between different construction choices.

## How the filters work

A hub h has a new candidate list N and an old list O. Ordinarily its join
costs |N|(|N|−1)/2 + |N||O| comparisons before self skips. Removing one
old candidate q saves up to |N| comparisons, one whole column of the
join. Each filter preserves the sampled new candidates and their
new/new join, the retry policy and the new-edge marking step. Separate
weighting experiments modify selection before filtering.
The filters compact the surviving old candidates in their original order before
the join. No distance kernel, update record or heap operation changes.

First discard q from O if q also belongs to N, with an exact membership
check after a bit-mask prefilter. This preserves the **unordered pairs**
reachable in that round. The direction used to score a pair on codes
and the order of equal offers can change, so even this control does
not promise identical graphs. The other tests can also remove unique
pairs. Most runs filter rounds 2 and 3, including the first float round
when short SQ4 switches after two rounds.

### One word per neighborhood

For a set of IDs, hash each ID into one of 64 bits and OR the bits
together. For masks A and B estimate excess overlap in bits with

```text
popcount(A & B) − popcount(A) × popcount(B) / 64
```

The second term is the expected intersection if the bits were placed
independently at those occupancies. The actual comparison uses integer
arithmetic. Level 18 means at least 4.5 excess bits. A saturated mask
cannot trigger this rule by itself. Negative estimates count as zero.
High overlap is evidence for dropping a whole column. It cannot certify
that another hub compared every pair in that column.

| Benchmark name | Sets compared for each old q at h | What it estimates |
| --- | --- | --- |
| `triangle` | N(h) and outgoing neighbors of q | How many new partners q may already know |
| `reverse` | N(h) and incoming neighbors of q | How many new partners may already know q |
| `common` | Incoming neighbors of h and of q | How often other vertices connect to both h and q |
| `both` | Larger of the triangle and reverse scores | Evidence from either direction of the partner relationship |
| `shared` | Outgoing neighbors of h and of q | Similarity of the two outgoing neighborhoods |

The [reverse pass](../crates/rinnd-core/src/nndescent/candidates.rs)
already routes every reverse offer to its destination. Before the heap
samples this offer, the destination's owner sets the source bit. Local
writes finish before the remote buckets are replayed. Each row has one
writer in each phase, so relaxed loads and stores suffice. There is no
additional scatter, reverse adjacency list or atomic read-modify-write
per edge. New and old passes contribute to the same word. Old offers to
inactive rows never enter that pass, so their signatures are incomplete.
We tested the masks against an explicit transpose with the same active
row rule in both bucket layouts. The incoming-only methods use 8 bytes
per vertex during the filtered rounds. The two-direction test also needs
the outgoing sketch, bringing that to 16 bytes per vertex.

### Recording actual exposure at other hubs

The `anchor` test reserves roughly one hub in eight by a deterministic
hash that changes each round. For every candidate q there, it adds the
hub's sampled **new** IDs to q's 64-bit history. These are partners q
will meet at that reserved hub. A quarter of IDs are sampled consistently
across hubs and hashed into 64 bins. Parallel writers combine the masks
by atomic OR. Readers start only after all those writes finish.

At other hubs, drop old q when at least three sampled bits are set for N
and at least 80% of them are present in q's history. Never use a decision
to drop a column as evidence for another drop. This avoids circular
suppression. It still has false positives from collisions and from new
partners that were never sampled. The `adjusted` variant estimates the
unseen fraction relative to the history's fraction of clear bits and
ignores histories with fewer than eight clear bits. The earlier
`forward` and `random` controls thin outgoing or arbitrary old candidates
by a hash threshold out of 256.

### Counting repeats

The optional [observer](../crates/rinnd-core/src/nndescent/exposure.rs)
samples roughly 1/256 of target IDs by a fixed hash, independently of the
overlap hash. For each sampled target it retains every partner occurrence
at every hub. It skips self and counts both roles of a candidate appearing
in both lists. Deduplicating (target, partner, hub) measures within-list
repetition. Deduplicating (target, partner) then measures additional
repetition across hubs. A pair with two sampled endpoints contributes
both directed observations. Each iteration starts fresh.

Separately it decodes actual bucket records and counts directed heap
offers at those targets. A shared record may offer two directions. A
record copied to two owners contributes once per owned endpoint. Among
distinct offers we also check how many IDs were already in that target's
heap at the start of the round. A new ID may still lose the heap test.
Repeated offers are not necessarily identical in distance or effect.
The audit uses extra memory and sorting and is excluded from all timings.
The full-run emitted counts refer to physical records. The reported join
counts are the existing upper bound, which includes self slots.

## Comparison design

Release builds on one Apple M2 Max, eight Rayon workers, k = 30, no
learn set. Every timed observation runs in a fresh process. All arms in
a comparison use the same extension and inputs. We report the median
within-seed percentage change per dataset and geometric means of these
ratios across datasets. Peak memory is process high-water RSS including
training data. Searchable time includes pruning, layout, tree and SQ4
encoding. Graph-only time and RSS include the first NumPy export.
Candidate time includes the filter. Only the optional diagnostic observer
runs outside the reported comparisons.

Graph recall uses the same 4,096 training rows per dataset, sampled
without replacement with seed 100499. Truth is exhaustive float64
top-30 on the entire training set excluding self, using cosine or the
augmented Euclidean training metric for MIPS. Query recall uses all
1,000 official test queries at k = 100 with SQ4 traversal, FP32 reranking,
both widths 200, epsilon 0.01 and the VIBE 0.001 tolerance. Missing and
duplicate IDs receive no credit. CCNews query 578 returned 92 IDs
in 24 of the 340 timed searchable
builds, including controls. The eight missing positions counted as misses
on each occasion. All sampled graph rows contained 30 distinct non-self
IDs. The graph scored for a searchable index
is its own pre-pruning graph. Graph-only construction uses separate
defaults and has no query result.

These are exploratory comparisons. Two paired seeds cannot establish
non-inferiority at the repository's 0.10 percentage point margin. The
10-seed Yi replay answers a different question. None of these results
predicts the cost of popcount, atomics or memory traffic on Intel or AMD.

## Reproduction

Build the release extension with the default core features plus
`bench-internals`. The reverse variants require the active parallel
builder with workspace reuse. Set `YI`, `LLAMA`, `CCNEWS`, `YAHOO` and
`GLOVE` to the five full [VIBE HDF5 files](https://huggingface.co/datasets/vector-index-bench/vibe).
The files are yi-128-ip, llama-128-ip, ccnews-nomic-768-normalized,
yahoo-minilm-384-normalized and glove-200-cosine. Use a machine with
sufficient RAM for the float64 reference calculation. For the schedule
replay set `REFERENCE` to the previous SQ8 schedule JSONL.

```sh
mkdir -p target/exposure/ext
case "$(uname)" in
  Darwin)
    cargo rustc --locked --release -p rinnd --features bench-internals -- \
      -C link-arg=-undefined -C link-arg=dynamic_lookup
    cp target/release/librinnd.dylib target/exposure/ext/rinnd.so ;;
  Linux)
    cargo build --locked --release -p rinnd --features bench-internals
    cp target/release/librinnd.so target/exposure/ext/rinnd.so ;;
esac
export PYTHONPATH="$PWD/target/exposure/ext"
export RAYON_NUM_THREADS=8
out=target/exposure
run_exposure() {
  python3 benchmarks/candidate_exposure.py --extension "$PYTHONPATH" \
    --truth-cache "$out/truth" "$@"
}
set -- "$YI" "$LLAMA" "$CCNEWS" "$YAHOO" "$GLOVE"

run_exposure "$@" --seeds 8081 8209 --arms base triangle-18-3 reverse-18-3 \
  common-18-3 both-18-3 >"$out/reverse.jsonl"
run_exposure "$@" --graph-only --seeds 7817 7949 --arms base reverse-18-3 \
  common-18-3 >"$out/graph.jsonl"
run_exposure "$@" --graph-only --seeds 8329 8461 --arms base both-18-2 \
  both-18-3 >"$out/combined.jsonl"
run_exposure "$GLOVE" --graph-only --seeds 8329 8461 --arms base both-18-5 \
  >"$out/late.jsonl"
run_exposure "$@" --seeds 7547 7673 --arms base anchor-80-3 triangle-18-3 \
  >"$out/main.jsonl"
run_exposure "$YI" --audit --seeds 7411 --modes sq8 --arms base disjoint-0-3 \
  anchor-80-3 triangle-18-3 reverse-18-3 common-18-3 both-18-3 both-22-3 \
  random-48-3 >"$out/reverse-audit.jsonl"
run_exposure "$YAHOO" "$GLOVE" --audit --seeds 8081 --modes sq8 --arms base \
  triangle-18-3 reverse-18-3 common-18-3 both-18-3 >"$out/large-audit.jsonl"

run_exposure "$@" --seeds 8597 8731 --arms base both-18-3 fast-12-3 blend-16-3 \
  >"$out/fast.jsonl"
run_exposure "$@" --seeds 8867 8999 --arms base history-8-3 fast-12-3 \
  fast-12-3+history-8-3 fast-12-3+degree-8-3 >"$out/rank.jsonl"
run_exposure "$@" --graph-only --seeds 9127 9257 --arms base fast-12-3 \
  degree-8-3 fast-12-3+degree-8-3 >"$out/rank-graph.jsonl"
run_exposure "$YI" --audit --seeds 7411 --modes sq8 --arms base both-18-3 \
  common-18-3 fast-12-3 fast-16-3 fast-18-3 blend-12-3 blend-16-3 blend-18-3 \
  >"$out/fast-audit.jsonl"
run_exposure "$YI" --audit --seeds 7411 --modes sq8 --arms base old-4-3 \
  old-16-3 history-4-3 history-16-3 degree-4-3 degree-16-3 fast-12-3 \
  fast-12-3+old-8-3 fast-12-3+history-8-3 fast-12-3+degree-8-3 >"$out/rank-audit.jsonl"
run_exposure "$GLOVE" --audit --seeds 8867 --modes sq8 --arms base history-8-3 \
  fast-12-3 fast-12-3+history-8-3 fast-12-3+degree-8-3 >"$out/glove-audit.jsonl"
python3 benchmarks/yi_stability.py "$YI" "$out/rank.jsonl" --arms base history-8-3 \
  fast-12-3 fast-12-3+history-8-3 fast-12-3+degree-8-3 \
  --entries 0 1024 4096 --runs 1 >"$out/yi-rank.jsonl"

python3 benchmarks/yi_stability.py "$YI" "$REFERENCE" >"$out/yi.jsonl"
python3 benchmarks/yi_stability.py "$YI" "$REFERENCE" --arms w38r0 >"$out/latency.jsonl"
python3 benchmarks/yi_stability.py "$YI" "$out/reverse.jsonl" \
  --arms base triangle-18-3 reverse-18-3 common-18-3 both-18-3 \
  --entries 0 1024 4096 --runs 1 >"$out/yi-reverse.jsonl"

for study in main reverse graph combined late fast rank rank-graph; do
  python3 benchmarks/summarize_exposure.py builds "$out/$study.jsonl" "$out/$study.csv"
done
for study in reverse-audit large-audit fast-audit rank-audit glove-audit; do
  python3 benchmarks/summarize_exposure.py audit "$out/$study.jsonl" "$out/$study.csv"
done
for study in yi latency yi-reverse yi-rank; do
  python3 benchmarks/summarize_exposure.py yi "$out/$study.jsonl" "$out/$study.csv"
done
```

The driver clears inherited `RINND_*` variables before launching each
process. Filter names are method, level and last active round. Priority names
are policy, additive scale and last active round. A plus sign combines
one of each. All the priority studies use the active parallel builder. No
environment variable enables these experiments in an ordinary build.
