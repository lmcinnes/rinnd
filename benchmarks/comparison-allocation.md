# Adaptive comparison budgets in NN-Descent

Can we get a better kNN graph without making more comparisons?
**Yes, in all 20 paired graph builds here.** With a cap matching ordinary
NN-Descent, sampled graph R@30 rose by **0.375 percentage points on SQ4**
and **0.503 on SQ8**. Graph delivery time changed by **−0.36% and +0.51%**
respectively. Peak process RSS changed by −0.32% and +0.54%. Only seven
of the 20 builds finished faster. Treat this as a quality improvement
at approximately the same elapsed time.

For a direct build without calibration, try the [packed filter with
degree weighting](#trading-quality-for-speed). With ordinary stopping
it gained 0.66 and 0.77 points in graph recall. This cost more time
on GloVe. For a tighter budget, packing preserved the gain on every
SQ8 graph but lost recall on GloVe SQ4.

The cap is an experimental control. It uses a separate, untimed
calibration per dataset, precision, workload and seed. Production builds
do not run a pilot or change defaults. [Measurement](#measurement)
describes what these timings cover.

## Where the gain came from

For a hub with n distinct new candidates and m distinct old candidates,
the number of non-self comparisons is

```text
n(n−1)/2 + n × m − |new ∩ old|
```

An old slot costs n comparisons, or n−1 if that ID is also new.
In the latter case every partner pair also occurs in the new triangle.
Removing this old slot preserves the set of unordered pairs within the
hub and frees the work for a different hub or later round. The order of
updates and the orientation of approximate scores can still change.

The [previous degree study](degree-weighting.md) found gains of
0.71 and 0.92 points with about 4–5% more logical joins. This time we
hold the cumulative budget fixed and add one change at a time.

| Policy | Build | Graph Δ, pp | Time Δ | Candidate time Δ | Update records Δ |
| --- | --- | ---: | ---: | ---: | ---: |
| Degree | SQ4 | +0.248 | +0.24% | +14.0% | −9.6% |
| Degree + disjoint lists | SQ4 | +0.341 | +0.93% | +18.3% | −11.0% |
| Also protect rare new candidates | SQ4 | +0.375 | −0.36% | +17.6% | −11.3% |
| Degree | SQ8 | +0.367 | +1.35% | +13.1% | −9.7% |
| Degree + disjoint lists | SQ8 | +0.458 | +2.75% | +21.1% | −10.5% |
| Also protect rare new candidates | SQ8 | +0.503 | +0.51% | +18.2% | −10.9% |

* **Degree** multiplies the usual random key by two plus sampled
  in-degree. Smaller keys win. We sample one outgoing row per eight,
  changing the offset by block and round. Both passes use the same
  counters. When necessary we cut old work proportionally across hubs.
* **Disjoint** first removes every old candidate that is also new at
  the same hub. This can save comparisons even before the cap binds.
* **Adaptive** also changes which hubs lose old partners. Rank hubs by
  the mean sampled in-degree of their new endpoints, clipping each
  count at eight before averaging and rounding. Protect hubs with
  rarer endpoints. For a cut of up to half the old work, concentrate
  the cut in the more popular half, by work. If a larger cut is
  needed, exhaust the more popular half first. Split ties proportionally.
  The rule applies within blocks of 4,096 hubs.

Most of the quality gain comes from priorities and disjoint lists.
Shifting work among hubs alone added 0.035 and 0.045 points beyond
those two changes. It helped in 16 pairs, was neutral in two and
lost less than 0.006 points in the other two. The strongest evidence
for that last step is on GloVe and CCNews.

The first three deltas below are **cumulative changes in graph recall**
versus the same baseline in percentage points. Timing, RSS and emitted
records compare the adaptive policy to baseline. Percentage time
changes use paired ratios, which can differ from the ratio of the
two displayed times.

| Dataset | Build | Base R@30 % | Degree | + disjoint | + adaptive | Seconds | Time Δ | Peak MiB | Records Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CCNews | SQ4 | 97.955 | +0.201 | +0.290 | +0.359 | 10.12 → 10.38 | +2.55% | 4292 → 4263 | −11.5% |
| CCNews | SQ8 | 97.931 | +0.169 | +0.272 | +0.334 | 9.75 → 9.91 | +1.62% | 4400 → 4431 | −11.2% |
| GloVe | SQ4 | 71.997 | +0.498 | +0.641 | +0.728 | 25.62 → 24.68 | −3.66% | 3940 → 3961 | −16.0% |
| GloVe | SQ8 | 74.497 | +0.983 | +1.048 | +1.162 | 24.68 → 23.94 | −2.58% | 4094 → 4080 | −18.5% |
| Llama | SQ4 | 97.558 | +0.207 | +0.329 | +0.332 | 3.02 → 3.05 | +0.99% | 1050 → 1040 | −8.6% |
| Llama | SQ8 | 94.727 | +0.264 | +0.390 | +0.396 | 2.55 → 2.60 | +2.11% | 1063 → 1062 | −7.1% |
| Yahoo | SQ4 | 97.651 | +0.225 | +0.293 | +0.306 | 12.10 → 12.15 | +0.44% | 3351 → 3388 | −9.7% |
| Yahoo | SQ8 | 98.110 | +0.255 | +0.260 | +0.301 | 10.85 → 10.97 | +1.13% | 3468 → 3497 | −8.4% |
| Yi | SQ4 | 99.137 | +0.106 | +0.151 | +0.151 | 2.06 → 2.02 | −2.00% | 853 → 840 | −10.6% |
| Yi | SQ8 | 96.451 | +0.162 | +0.321 | +0.325 | 1.75 → 1.75 | +0.31% | 844 → 856 | −9.1% |

## What is degree predicting?

A graph row gains credit for a previously missing directed neighbor.
Offering that row at a hub can also help another row discover it as
a neighbor. Both directions matter. A useful old slot can expose
many new candidates at once, and its cost scales with their count.
With the new list fixed, the immediate return per comparison is the
sum, over its new partners, of the expected number of still-missing
true directions that would otherwise go undiscovered, divided by the
number of non-self partners. For final graph recall, this expectation
also depends on survival through approximate scoring and on later
paths unlocked by that comparison.

This suggests **averaging** a measure of remaining need over the new
partners at a hub. A sum would reward a hub simply for having a
longer, more expensive list. Low in-degree might indicate few routes
into the row or a relatively unexplored part of the graph. Recent
radius change is a different signal. A row can make little progress
because it is nearly complete or because it has few routes left.
We tested both directions instead of assuming that a stalled heap
was worth more work.

### Tests on one SQ8 seed

For the endpoint rules, start with degree priorities and proportional
cuts. Let progress be the fractional decrease in the worst heap score
since the previous round in this precision, multiplied by ten and
clamped to [0, 1]. Use zero at a new precision or with invalid radii.
Favoring moving rows divides the penalty by one plus progress.
Favoring stalled rows multiplies it instead. Tapering blends toward a
common penalty at the same rate. For the flag rules substitute the
fraction of new flags, which includes some deferred edges.

The four hub rules keep degree priorities and vary where cuts fall.
They test both directions for average clipped popularity and for
new-list occupancy. None of these screens uses the disjoint filter
except the explicitly labeled row. Entries are graph R@30 in percent.

| Rule | Yi | GloVe |
| --- | ---: | ---: |
| Ordinary baseline | 96.534 | 74.446 |
| Degree, uncapped | 96.849 | 77.563 |
| Degree, proportional cuts | 96.678 | 75.605 |
| Favor stalled rows | 96.669 | 75.622 |
| Favor moving rows | 96.676 | 75.491 |
| Taper after progress | 96.680 | 75.354 |
| Favor more new flags | 96.671 | 75.540 |
| Favor fewer new flags | 96.685 | 75.596 |
| Protect rare new endpoints | 96.652 | 75.706 |
| Protect common new endpoints | 96.686 | 75.102 |
| Protect busy hubs | 96.631 | 75.462 |
| Protect sparse hubs | 96.701 | 75.371 |
| Degree + disjoint, proportional cuts | 96.807 | 75.677 |

On Yi the largest improvement came from cutting repeated comparisons
before reducing old-list widths. It reduced the additional cut needed
in the last round from 18.80 to 3.69 comparisons per point. On GloVe
protecting rarer new candidates beat the reverse rule by 0.604 points.
It beat proportional cuts by only 0.101. The broader comparison tests
whether the same signal still helps once disjoint lists are in place.

### What happened to repeated pairs?

We tracked every partner encountered by each sampled ID across all
local joins, separately recording which reference edges ever met
on codes or on floats. We then checked that every final true edge
was either in the initial heap or encountered during a join. This
audit uses graph-only SQ8, seed 11503. Graph hashes and per-round
work match the corresponding uninstrumented builds.

Here a repeat counts every encounter after the first with the same
partner, even at another hub or another precision. Each sampled
endpoint counts its own partner. The global budget covers the full
corpus, so the sampled endpoints can get more or fewer encounters.
Low means initial in-degree below half the code heap width. High
means at least twice that width. “As old” measures encounters where
the sampled ID was on the old list. The last two columns give net
additional correct directed edges, first restricted to missing pairs
without any possible shared first-round hub, then for all pairs.

| Dataset | Degree | Rows | Encounters Δ | As old Δ | Distinct Δ | Repeats Δ | Initially unreachable | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GloVe | all | 4096 | +1.7% | −3.6% | +10.3% | −17.8% | +1644 | +1424 |
| GloVe | high | 430 | −30.4% | −40.6% | −19.2% | −47.2% | −137 | −220 |
| GloVe | middle | 2418 | +8.0% | +3.9% | +14.8% | −8.0% | +611 | +441 |
| GloVe | low | 1248 | +26.1% | +23.8% | +28.2% | +17.9% | +1170 | +1203 |
| Yi | all | 4096 | +0.6% | +0.0% | +5.2% | −2.2% | +64 | +418 |
| Yi | low | 1334 | +21.5% | +21.3% | +16.2% | +26.0% | +59 | +242 |
| Yi | middle | 2336 | +0.7% | +1.0% | +3.9% | −1.3% | +6 | +187 |
| Yi | high | 426 | −27.4% | −26.9% | −12.8% | −33.7% | −1 | −11 |

On **GloVe**, the adaptive policy reached 7,595 correct edges that
the baseline could never have returned from its initial heaps and
comparisons. The baseline had 6,172 such edges of its own. The net
difference was **1,423 of the 1,424 additional hits**. The remaining
one came from pairs available to both builds. Low-degree rows gained
3.21 points while high-degree rows lost 1.71. Repeats **increased**
on the low-degree rows. Reducing duplicate work globally is useful
only if the saved work reaches rows that can use it.

On **Yi**, the equivalent difference was just 462 − 361 = 101
of 418. For pairs available in both builds, the adaptive policy
returned 1,610 additional hits and lost 1,293. Of those, 1,282 gains
and 988 losses had a float join only in the build that ultimately
returned that edge. This accounts for **294 of the 317 net shared
gains**. Even requiring that both builds joined the pair on codes
leaves a net 259. The adaptive policy met 82,664 sampled true edges
on both codes and floats on Yi, compared with only 70 on GloVe.
A float join here means an NN-Descent comparison
after handoff, separate from rescoring the heap during handoff.
These are matched observations. They do not establish that forcing
a specific extra comparison will cause the same gain.

The useful quantity seems to be the likelihood of **another useful
meeting at the right precision**. Degree helps estimate the scarcity
of routes. It cannot identify every pair that needs to meet again.
An exact pair cache carried over from a lower precision risks losing
useful work. A promising next experiment is to protect scarce new
endpoints and reset any pair-history penalty at handoff. Compare
against an independently measured estimate of marginal true-edge
yield per new-old slot, stratified by precision and in-degree.

## Trading quality for speed

A second graph-only experiment protected round one and limited
subsequent comparisons to **95%** of baseline. This removes roughly
4% of total work. We repeated the same two seeds with a fresh timed
baseline. The ordinary uncapped arm in this experiment uses the
[packed filter](candidate-exposure.md) and degree weighting, with no
calibration input, budget accounting, fixed handoff or adaptive hub
allocation. Its time is the cost of building one graph directly.

The packed filter uses a 56-bit signature of the selected new list
and an occupancy byte. It checks for a shared neighborhood after
correcting for accidental bit overlap. At level 12 it discards an
old slot when excess overlap is at least three bits. It also removes
old IDs that occur in the new list. We ran this filter in rounds
two and three only, replacing the all-round disjoint pass. Outside
those rounds the budget still applies to capped arms.

| Rule | Build | Graph Δ, pp | Better graphs | Time Δ | Faster | Peak RSS Δ | Records Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 95% ordinary priorities | SQ4 | −0.23 | 0/10 | −3.83% | 10/10 | +0.28% | −3.7% |
| 95% adaptive, disjoint | SQ4 | +0.12 | 9/10 | −4.56% | 9/10 | −0.01% | −15.3% |
| 95% adaptive, packed | SQ4 | +0.14 | 8/10 | −3.76% | 10/10 | −0.09% | −16.9% |
| Ordinary stopping, packed + degree | SQ4 | +0.66 | 10/10 | −1.23% | 6/10 | −0.80% | −13.9% |
| 95% ordinary priorities | SQ8 | −0.29 | 0/10 | −1.87% | 9/10 | +0.24% | −3.6% |
| 95% adaptive, disjoint | SQ8 | +0.14 | 6/10 | −0.54% | 8/10 | +0.15% | −14.9% |
| 95% adaptive, packed | SQ8 | +0.24 | 10/10 | −0.97% | 8/10 | −0.14% | −16.6% |
| Ordinary stopping, packed + degree | SQ8 | +0.77 | 10/10 | +3.51% | 3/10 | +0.13% | −13.0% |

**Preserve the quality setting for GloVe SQ4.** Both packed 95%
runs lost recall there, averaging −0.115 points and reaching −0.202
on one seed. On GloVe SQ8 the same policy gained 0.395 points.
With ordinary stopping, the packed rule gained **2.19 and 2.80
points** on GloVe, at **5.89% and 6.32%** longer build times. The
uncapped rule spent 7.4% and 9.8% more logical comparisons on
GloVe, while cutting comparisons on every other corpus. Deciding
when to stop is particularly important for GloVe.

## Searchable indexes

The following aggregates give each of the five datasets equal
weight. We included two additional seeds on Yi and Llama after seeing
the spread of MIPS results. RSS and timing comparisons use separate,
interleaved ordinary controls with identical graph and query hashes.

| Rule | Build | Graph Δ, pp | Query Δ, pp | Time Δ | Peak RSS Δ |
| --- | --- | ---: | ---: | ---: | ---: |
| 100% adaptive, disjoint | SQ4 | +0.566 | +0.224 | +1.28% | +0.10% |
| 100% adaptive, disjoint | SQ8 | +0.518 | +0.120 | +1.79% | −0.18% |
| Ordinary stopping, packed + degree | SQ4 | +0.815 | +0.189 | −1.73% | −0.38% |
| Ordinary stopping, packed + degree | SQ8 | +0.807 | +0.112 | +2.22% | −0.92% |

For the **100% adaptive rule**, the mean query change was positive
on nine of ten dataset and precision combinations. Llama SQ8 lost
0.025 points. Yi SQ8 had a gain of 0.294 despite losing 0.015 in
graph recall. The two metrics answer different questions.

| Dataset | Build | Seeds | Graph Δ, pp | Query R@100 % | Query Δ, pp | Seed range, pp | Time Δ | Peak RSS Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CCNews | SQ4 | 2 | +0.364 | 98.042 → 98.082 | +0.040 | +0.038 to +0.041 | −0.08% | +1.99% |
| CCNews | SQ8 | 2 | +0.310 | 97.956 → 98.031 | +0.075 | +0.074 to +0.077 | −1.18% | −0.62% |
| GloVe | SQ4 | 2 | +1.171 | 73.724 → 73.964 | +0.240 | +0.239 to +0.241 | +0.72% | +0.62% |
| GloVe | SQ8 | 2 | +1.712 | 74.190 → 74.368 | +0.178 | +0.170 to +0.186 | +1.57% | +0.17% |
| Llama | SQ4 | 4 | +0.545 | 84.411 → 84.442 | +0.031 | −0.291 to +0.178 | +2.77% | −0.06% |
| Llama | SQ8 | 4 | +0.057 | 84.488 → 84.462 | −0.025 | −0.230 to +0.206 | +1.57% | −0.35% |
| Yahoo | SQ4 | 2 | +0.514 | 96.907 → 97.013 | +0.106 | +0.011 to +0.201 | +0.05% | +0.41% |
| Yahoo | SQ8 | 2 | +0.526 | 97.044 → 97.122 | +0.077 | +0.068 to +0.086 | +1.83% | −0.75% |
| Yi | SQ4 | 4 | +0.235 | 64.136 → 64.841 | +0.705 | +0.144 to +1.875 | +2.97% | −2.38% |
| Yi | SQ8 | 4 | −0.015 | 64.840 → 65.134 | +0.294 | −0.669 to +1.045 | +5.27% | +0.64% |

The **packed rule with ordinary stopping** also improved mean query
recall across corpora. Both SQ8 MIPS construction graphs lost recall.
The large apparent speed gain on Yi SQ4 reflects slow baseline runs.
The SQ4 aggregate timing advantage disappears if Yi is omitted.
We kept all timed observations.

| Dataset | Build | Seeds | Graph Δ, pp | Query R@100 % | Query Δ, pp | Seed range, pp | Time Δ | Peak RSS Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CCNews | SQ4 | 2 | +0.387 | 98.042 → 98.079 | +0.036 | +0.010 to +0.063 | −1.37% | −1.81% |
| CCNews | SQ8 | 2 | +0.309 | 97.956 → 98.008 | +0.052 | +0.008 to +0.096 | −0.53% | −0.52% |
| GloVe | SQ4 | 2 | +2.557 | 73.724 → 73.979 | +0.255 | +0.184 to +0.326 | +2.64% | +0.60% |
| GloVe | SQ8 | 2 | +3.407 | 74.190 → 74.555 | +0.364 | +0.351 to +0.378 | +6.32% | +0.42% |
| Llama | SQ4 | 4 | +0.464 | 84.411 → 84.414 | +0.003 | −0.193 to +0.326 | −0.12% | −0.01% |
| Llama | SQ8 | 4 | −0.052 | 84.488 → 84.412 | −0.076 | −0.169 to +0.101 | +1.87% | −2.15% |
| Yahoo | SQ4 | 2 | +0.441 | 96.907 → 97.019 | +0.111 | −0.021 to +0.244 | +1.54% | +1.22% |
| Yahoo | SQ8 | 2 | +0.471 | 97.044 → 97.093 | +0.049 | +0.021 to +0.076 | +0.59% | −0.55% |
| Yi | SQ4 | 4 | +0.227 | 64.136 → 64.672 | +0.537 | −0.104 to +1.540 | −10.73% | −1.86% |
| Yi | SQ8 | 4 | −0.101 | 64.840 → 65.010 | +0.170 | −0.350 to +1.429 | +3.00% | −1.79% |

A few CCNews searches returned 92 of 100 requested results. Each
missing ID counted as a miss. In the adaptive arm this affected one
query in each precision on seed 11731. For ordinary stopping with
the packed filter it affected one SQ4 query on that seed. The baseline
had one short SQ4 query on seed 11839. No other corpus had a short
result. All scored construction graphs had complete, unique rows
with no self IDs.

## Recommendation

Use degree weighting with offset two throughout the build and the
packed filter in rounds two and three as the **single-build quality
candidate**. It improved graph-only recall on every paired seed
without needing a reference schedule. Check GloVe time separately
and retain the 100% adaptive experiment as a control for work.
The latter is the better test of whether the allocation itself
helps. Running a full calibration on a new dataset would more
than erase the timing gains.

Keep the production defaults for now. The next practical step is to
estimate the allowable cut during the existing candidate passes.
For example, measure how much old work is concentrated at hubs
containing popular new endpoints and cap the fraction removed there.
Use ordinary convergence and handoff, with no pilot. Test against
the same direct packed policy and the fixed-budget reference, with
ten held-out paired seeds, the degree bands above and a separate
query gate. The SQ4 losses on GloVe argue against a blanket 5% cut.

## Measurement

* Apple M2 Max, eight Rayon workers. Two paired graph seeds (11503 and
  11621), two paired searchable seeds (11731 and 11839), two additional
  searchable MIPS seeds (11941 and 12043). Seed 9811 was for tuning.
  Use the same full training data and exhaustive R@30 reference for
  4,096 sampled training rows (seed 100499) in every arm. The reference
  excludes self and uses the construction metric, including augmented
  Euclidean distance for MIPS.
* Score the construction graph of the actual searchable index, then
  measure query R@100 on the 1,000 VIBE queries. SQ4 traversal and
  float reranking use width 200 and epsilon 0.01. Use ordinary search
  entry points everywhere. The graph-only and searchable construction
  defaults differ, so their graph figures are separate.
* Every timed constructor runs in a fresh worker, alternating treatment
  order. Time includes candidate counting, filtering, budget checks,
  and the first NumPy graph export for graph-only runs. Searchable
  timing is the constructor alone. Peak RSS is the process high-water
  mark. Report median paired ratios within each corpus and geometric
  means across corpora. Recall changes are arithmetic means of paired
  differences. These runs cannot establish non-inferiority at the
  ten-seed gate. Treat sub-percent timing differences cautiously.
* The calibration build uses the ordinary policy with counting enabled.
  Its graph hash must match the timed, unmetered baseline. Freeze its
  code and float iteration counts and refresh setting for each capped
  trial. Leave the first all-new join at 30 slots. After that, add
  the requested percentage of each baseline round's non-self work
  to the allowance. Carry unused credit forward, including across
  the transition to float. No borrowing from future rounds.
* The [allocator](../crates/rinnd-core/src/nndescent/allocation.rs)
  runs before join generation. It uses exact membership checks after
  a bitmask prefilter. Keep all new candidates because their retry
  flags have already been updated. Reject caps too small to retain
  all new-new pairs. Distribute cuts proportionally to old comparison
  volume among blocks, then according to policy within a block. Trim
  whole old slots in heap order, starting with the worst retained key
  when full. Each nonempty bin can overshoot the requested cut by
  less than one slot per block. Verify every cumulative prefix. The
  100% graph panels spent 99.81–100% of the allowance.
* This measures local join comparisons, including repeated non-self
  meetings. It excludes forest and leaf work, rescore distances and
  SIMD padding. One exact distance can cost more than one code
  distance. Equal comparison counts do not guarantee equal CPU time.
  Diagnostics retain exact sampled partners and are excluded from
  timing. No labels enter the priority, filtering or allocation rules.

### Reproduction

Build the release Python extension with `bench-internals`. Use eight
workers and a directory containing the full [VIBE files](https://huggingface.co/datasets/vector-index-bench/vibe).
The runner uses a fresh process per arm, clears inherited `RINND_*`
options and checks the training and query results. The summarizer
checks matched hashes, budgets and precision schedules.

```sh
set -- "$VIBE/yi-128-ip.hdf5" "$VIBE/llama-128-ip.hdf5" \
  "$VIBE/ccnews-nomic-768-normalized.hdf5" \
  "$VIBE/yahoo-minilm-384-normalized.hdf5" "$VIBE/glove-200-cosine.hdf5"
run_candidates() {
    python benchmarks/candidate_exposure.py --extension "$EXT" \
        --truth-cache target/precision-policy/truth "$@"
}
degree=degree-2-99
separate=$degree+disjoint-0-99
adaptive=rare+$separate
packed=$degree+fast-12-3
run_candidates "$@" --graph-only --budget 100 --seeds 11503 11621 \
    --arms base "$degree" "$separate" "$adaptive" > graph.jsonl
run_candidates "$@" --graph-only --budget 95 --seeds 11503 11621 \
    --arms base uniform "$adaptive" "rare+$packed" "free+$packed" > save.jsonl
run_candidates "$@" --budget 100 --seeds 11731 11839 \
    --arms base "$degree" "$separate" "$adaptive" > search.jsonl
run_candidates "$1" "$2" --budget 100 --seeds 11941 12043 \
    --arms base "$degree" "$separate" "$adaptive" > extra.jsonl
run_candidates "$@" --seeds 11731 11839 --arms base "$packed" > fast.jsonl
run_candidates "$1" "$5" --graph-only --modes sq8 --budget 100 --coverage \
    --seeds 11503 --arms base "free+$degree" "$degree" "$separate" "$adaptive" > paths.jsonl
run_candidates "$1" "$2" --seeds 11941 12043 --arms base "$packed" > fastextra.jsonl
for panel in graph save search extra fast fastextra
do
    python benchmarks/summarize_exposure.py builds "$panel.jsonl" "$panel.csv"
done
for table in partners coverage recovery
do
    python benchmarks/summarize_exposure.py "$table" paths.jsonl "$table.csv"
done
```

To run the packed degree policy without any pilot, omit `--budget`
and use `--arms base degree-2-99+fast-12-3`. The `free+` prefix exempts
a single arm in a budget comparison. For a control with the frozen
schedule use `uniform`. The endpoint screens substitute `moving`,
`stalled`, `taper`, `fresh` or `quiet` for `degree`. Hub screens use
`rare+`, `common+`, `busy+` or `sparsehub+` before the degree policy.
