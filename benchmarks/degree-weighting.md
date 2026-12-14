# Degree weighting in NN-Descent candidate heaps

**Degree weighting improved sampled graph recall in all 100 paired
builds.** Giving popular candidates lower odds in every round raised
mean graph R@30 by **0.71 percentage points for SQ4 and 0.92 for SQ8**.
The largest gains were on GloVe. Graph construction took 2.74% and
1.83% longer respectively. Average peak RSS changed by −0.42% and
+0.24%. The packed filter was off in every run.

**The biggest gain came from discovering paths later.** On one
GloVe SQ8 seed, weighting found fewer true edges in the first join.
Of 3,830 net additional correct edges in the final sampled rows,
3,608 could not have been joined in the first round under either
policy. Initial degree identified rows at risk of staying incomplete
better than counting the lists they actually entered.

**Keep this as an opt-in experiment.** Use the linear penalty with
offset two as the quality reference. Stronger penalties helped GloVe
a little more but reduced recall on popular rows. Narrowing the heaps
and limiting the rounds reduced work but gave no reliable speedup.
Two searchable seeds showed some query losses. The existing
`mips_entry_points` option remains available independently.

## Ten paired graph seeds

We compared the original sampler with `degree-2-99`, which weights
both new and old candidate priorities through completion. The number
of neighbors, candidate slots, code widths, convergence tests, retry
rules and handoff settings were held fixed. The ten seeds were
separate from the tuning runs. Every simultaneous one-sided lower
bound on graph recall gain was positive. See
[measurement and reproduction](#measurement-and-reproduction).

| Dataset | Build | Time, s | Time Δ | Peak MiB | Graph R@30 % | Gain | Lower bound | Joins | Records |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CCNews | SQ4 | 11.00 → 11.12 | +2.42% | 4290 → 4257 | 97.997 → 98.411 | +0.414 | +0.341 | +6.18% | −4.25% |
| CCNews | SQ8 | 11.19 → 11.39 | +3.38% | 4427 → 4431 | 97.934 → 98.316 | +0.382 | +0.310 | +6.09% | −3.73% |
| GloVe | SQ4 | 24.36 → 26.28 | +7.09% | 3916 → 3934 | 71.966 → 74.333 | +2.366 | +2.125 | +8.90% | −6.86% |
| GloVe | SQ8 | 24.39 → 24.65 | +3.07% | 4067 → 4048 | 74.382 → 77.419 | +3.036 | +2.820 | +10.64% | −8.87% |
| Llama | SQ4 | 3.01 → 3.08 | +2.80% | 1049 → 1041 | 97.649 → 97.955 | +0.306 | +0.239 | +2.53% | −5.45% |
| Llama | SQ8 | 2.54 → 2.58 | +1.37% | 1058 → 1068 | 94.731 → 95.183 | +0.452 | +0.343 | +1.11% | −5.78% |
| Yahoo | SQ4 | 12.16 → 12.06 | +1.07% | 3373 → 3374 | 97.638 → 97.974 | +0.336 | +0.270 | +2.70% | −5.71% |
| Yahoo | SQ8 | 10.77 → 10.82 | +0.91% | 3480 → 3493 | 98.117 → 98.463 | +0.346 | +0.285 | +4.04% | −4.01% |
| Yi | SQ4 | 2.05 → 2.07 | +0.45% | 862 → 854 | 99.161 → 99.279 | +0.118 | +0.080 | +1.35% | −8.23% |
| Yi | SQ8 | 1.77 → 1.77 | +0.47% | 852 → 854 | 96.488 → 96.857 | +0.369 | +0.291 | +1.30% | −7.56% |

On average, candidate construction took **11.32% more time on SQ4**
and **10.08% more on SQ8**. Join counts went up 4.29% and 4.58%,
while physical update records fell 6.11% and 6.01%. The time spent
applying updates fell by just 0.73% and 1.54%. Replacing duplicate
proposals with more useful work can improve recall even when the
net cost rises. Only 25 of 100 weighted builds delivered faster.

The strongest next experiment is to **hold the join budget fixed**.
Start with the current 30-slot first join. Spend more of the later
slots on rows with few incoming links, tapering the penalty when a
row has already made substantial progress. Compare both policies at
the same cumulative pair count and again at the same elapsed time.
Track initially unreachable true edges and each degree band. Cutting
the first round indiscriminately can change the precision handoff.

## What should a heap slot be worth?

For graph R@k, each directed edge in the exact k-nearest-neighbor
graph is worth the same amount. A rare *row* matters just as much
as a hub's row. A frequent *neighbor* may be useful to thousands
of distinct rows. Those are different roles for the same vertex.
Equalizing membership in candidate lists can hurt the second role.

Consider a single join on a fixed graph. Let T(q,p) be one if p is
a missing true neighbor of q, and let H(q,p) contain the hubs at which
q and p could meet. A legal meeting has at least one new endpoint.
For the first round, every endpoint is new. Write S for the selected
lists. Then the observable one-step coverage objective is

```text
F(S) = sum over q,p of T(q,p) × 1{some h in H(q,p) joins q and p in S}
```

This credits a pair once per missing direction, even if twenty hubs
generate it. On exact scores with distinct distances and ordinary
top-k heaps, a discovered true edge stays in the heap. On codes this
is only an opportunity. A true edge can lose to a quantization error,
be evicted, or fail to survive rescoring. A useful approximate edge
can also unlock a path in a later round.

Hold every other slot fixed. For a slot in hub h, the marginal gain
of inserting q is the following sum over legal partners p already there.

```text
(T(q,p) + T(p,q)) × 1{no other selected hub joins this pair}
```

For a full heap, subtract the gain of retaining the displaced entry,
evaluating both candidates against the same remaining lists. The
marginal *expected* value conditions on what is known when choosing the
slot. For final recall it must also include survival and future changes
in discovery probability. For speed at a given recall, charge for the
extra distances, emitted records and future retries. The exact quantity
depends on the partner and the alternatives at other hubs. There is no
generally optimal priority that depends only on a vertex's degree.
For example, two equally frequent points can have the same true partner
in a hub. One pair already met elsewhere, the other has no alternative
meeting. Only the second insertion adds coverage. Even the benefit of
a candidate can rise when another endpoint joins the same empty list.

### Approximations we can test

If selection at different hubs were independent, the chance a pair
has no other meeting would be the product over other hubs of
`1 − P(both endpoints selected there)`. This is roughly
`exp(−expected other meetings)` for small probabilities. The chance
depends on **shared** opportunities. Degree discards where they occur.
It works to the extent that popular vertices also have more redundant
routes to the *same* partners.

At a fixed heap cutoff t, a uniform draw u multiplied by a penalty w
wins with probability `min(1, t / w)`, assuming a single offer and an
independent cutoff. Thus `u × (b + d)` approximates inverse
opportunity weighting at contested hubs. The offset b protects useful
hubs and damps sampling noise. It is not exact weighted sampling without
replacement. The actual heap rejects duplicate IDs, offers can be
reciprocal, the two orientations share a draw and single-pass rounds
favor the reverse draw. A losing new offer can retry on ordinary rounds.

A more explicit prior for the first round counts the union of incoming
and outgoing neighbors of q, then sums `min(1, width / |N(h)|)` over
those hubs h. Here N(h) is the same undirected union at h. This estimates
how often q gets a slot under uniform sampling of unique proposals.
It discounts busy hubs, counts reciprocal links once and includes reverse
offers. It still ignores partner identity and the demand for q. We use
the same static model on later rounds as an approximation, ignoring
flags. Building this union is expensive, so its purpose is to test the
hypothesis.

Another factor is local affinity. A short edge to h can predict that q
and other candidates at h will be close to one another. Measuring that
edge against q's own heap radius instead asks whether h is unusually
close *for q*. A dense vertex with a tight radius can be quite far
from h by this measure even when it is a good neighbor of h. All
distance rules use the scores already in the heap. No candidate-pair
distance is computed to assign priorities.

## The missing edges that explain the gain

A pair is reachable in round one if both endpoints could be offered
to at least one common hub. We reconstruct those lists by taking the
union of incoming and outgoing edges before the join. We then intersect
the lists that actually retained each endpoint. Comparisons here are
directed with respect to the exact reference. The initial wider heap
can already contain a true neighbor of q in slot 31 or beyond. We count
that edge as present.

The following instrumented runs use the **same leaf graph** within
each dataset, seed 9811, SQ8, 4,096 sampled rows and 122,880 true
directed edges per dataset. Every arm has the same first-round pair
budget. “Meet” counts distinct missing true edges joined at least once.
“Repeat” counts additional joins of those same edges. These are not
estimates of all repeated updates. The near rule favors candidates
close to the hub, using the fourth power of normalized distance.

| Dataset | Rule | Reachable missing | Meet | Repeat | Final R@30 % |
| --- | --- | ---: | ---: | ---: | ---: |
| GloVe | Uniform priorities | 30,931 | 8,513 | 1,348 | 74.446 |
| GloVe | Sampled degree | 30,931 | 6,240 | 832 | 77.563 |
| GloVe | Squared penalty | 30,931 | 5,516 | 799 | 77.790 |
| GloVe | Online | 30,931 | 6,611 | 855 | 77.229 |
| GloVe | Near | 30,931 | 12,947 | 5,783 | 73.162 |
| Yi | Uniform priorities | 40,666 | 32,082 | 59,109 | 96.534 |
| Yi | Sampled degree | 40,666 | 29,861 | 52,787 | 96.849 |
| Yi | Squared penalty | 40,666 | 27,589 | 52,149 | 96.977 |
| Yi | Online | 40,666 | 30,626 | 54,431 | 96.803 |
| Yi | Near | 40,666 | 31,864 | 85,218 | 95.991 |

**Optimizing first-join hits alone would have pointed the wrong way.**
On GloVe, favoring close points met 52% more missing true edges and
finished 1.28 points worse. Squaring the degree penalty met 35% fewer
and finished 3.34 points better.

### Follow the same true edges to the end

Each audited sample row has 30-bit masks for initial presence,
potential meetings, actual meetings and final hits. The table partitions
all 122,880 GloVe edges into disjoint sets. The first weighted round
is identical for the two degree variants. “First only” restores the
baseline sampler from round two. The last two columns give net extra
final hits versus baseline within each set.

| Edge in the first round | Count | Baseline final hits | First only Δ | Every round Δ |
| --- | ---: | ---: | ---: | ---: |
| Already in the wide heap | 7,574 | 7,574 | 0 | 0 |
| Missing, no common hub | 84,375 | 54,757 | +744 | +3,608 |
| Could meet, met in neither | 21,039 | 19,363 | +9 | +229 |
| Met in both | 4,861 | 4,861 | 0 | 0 |
| Met only in baseline | 3,652 | 3,652 | −138 | −114 |
| Met only with weighting | 1,379 | 1,272 | +107 | +107 |
| **Total** | **122,880** | **91,479** | **+722** | **+3,830** |

With only the first round changed, the direct trade on changed
meetings was **−31** final hits. The net gain still reached **+722**.
With weighting throughout, 3,538 of 3,652 first-round misses were
recovered and 94.2% of the total net gain came from edges initially
lacking any two-hop path. In this group 7,663 edges were gained and
4,055 lost. Some of this improvement may come from the extra joins
and iterations that weighting induces.

Yi had many more initial hits. Only 2,098 edges lacked a possible
meeting. Weighting throughout gained 53 final hits there, 168 on
edges already present, and 124 on edges that met in both runs. The
remaining three groups added a net 42, giving 387 extra hits overall.
The first-round-only rule recovered 4,307 of the 4,517 meetings it
skipped. An initial hit can still disappear from a quantized heap.

### Which rows benefit?

Grouping by the target row's **initial** in-degree isolates a fixed
population across arms. Low is below half the coded heap width, high
is at least twice the width. Here width is 38. “Lists” counts the
first-round memberships of the sampled targets, including reverse
memberships. Gains use the final graph.

| Dataset | Initial degree | Rows | Lists, baseline → weighted | R@30 gain, points | Squared gain, points |
| --- | --- | ---: | ---: | ---: | ---: |
| GloVe | Low | 1,247 | 31,861 → 41,357 | +5.301 | +5.993 |
| GloVe | Middle | 2,435 | 71,212 → 72,403 | +2.563 | +2.721 |
| GloVe | High | 414 | 20,090 → 9,496 | −0.201 | −0.974 |
| Yi | Low | 1,307 | 31,121 → 42,130 | +0.645 | +0.949 |
| Yi | Middle | 2,375 | 70,262 → 69,518 | +0.199 | +0.276 |
| Yi | High | 414 | 20,338 → 11,107 | −0.064 | −0.201 |

The high-degree losses matter even when mean recall is up. A hub
with many chances to appear as a neighbor can also carry a useful
path for other rows. This is one reason to retain a random component
and a soft penalty.

### Is degree just an exposure counter?

Select the bottom quarter of the same 4,096 rows by each initial
signal, sharing ties fractionally. Each column gives the percentage
of **all final baseline misses** or **all net gains from weighting**
in those 1,024 rows. An uninformative ranking would give 25% on average.
We use exact counts here to separate the signal from estimator noise.

| Low initial signal | GloVe misses | GloVe gain | Yi misses | Yi gain |
| --- | ---: | ---: | ---: | ---: |
| In-degree | 42.1% | 44.8% | 38.1% | 57.9% |
| Distinct possible hubs | 38.2% | 37.4% | 33.5% | 47.6% |
| Actual baseline lists | 29.7% | 35.8% | 37.6% | 44.9% |
| In-degree / distinct possible hubs | 42.0% | 46.1% | 38.4% | 58.8% |

In-degree picked out difficult rows at least as well as the actual
list count in this sample. A more precise membership counter would
therefore optimize a different property. The fraction of possible
hubs that actually list the point was a slightly better ranking for
net gains on both datasets. It is expensive to compute exactly,
and the differences are small. We evaluated the ratio as a predictor
only. Its value as a sampling policy remains open.

### A better target for the next experiment

For a fixed remaining budget, estimate the difference in expected
**final directed true edges** when a candidate replaces the next best
offer. A useful approximation has two parts.

1. Credit a direct hit in proportion to its chance of surviving and
   the chance the edge would otherwise still be missing at the end.
2. Credit the expected downstream gain from a newly inserted link
   that gives the row access to a previously inaccessible neighborhood.
   Discount paths that overlap other likely entries.

The second term can dominate. A cheap model could predict the chance
of remaining incomplete from sampled degree, recent changes to a row's
heap and the number of distinct routes that have already been tried.
A useful next diagnostic would compare fixed join budgets while
conditioning that prediction on the same sampled target rows. Predict
final improvement on unseen seeds. Training a model on first-join
acceptance would reward easy, redundant routes. The measurements
above support this interpretation on two datasets and one seed.
They do not identify the best score for every distribution.

## How far to push the penalty

For the main rule we inspect one row per block of eight, changing
the offset by block and round, and increment a saturating byte per
neighbor. Each candidate q competes with key
`u × (b + count[q])`. A smaller key wins. At width 38 the mean sample
count is about 4.75 if the rows are full. An offset of two corresponds
roughly to 16 incoming edges in an unsampled count. With b = 2, a
point with count 10 beats one with count 1 in one eighth of contests
between independent uniform draws. It can still enter any list with
a free slot.

The initial graph-only screen used one seed, 9431, on all five full
datasets. Time is through graph export. A positive time change costs
more. All recall deltas in this report are **percentage points**.

| Offset | Last weighted round | SQ4 graph | SQ8 graph | SQ4 time | SQ8 time | SQ4 joins | SQ8 joins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 3 | +0.20 | +0.25 | +1.75% | +1.27% | +0.98% | +0.97% |
| 8 | 3 | +0.36 | +0.46 | +0.89% | +2.11% | +2.20% | +2.20% |
| 2 | 3 | +0.51 | +0.61 | +2.09% | +1.86% | +3.35% | +3.35% |
| 1 | 3 | +0.52 | +0.59 | +2.22% | +2.95% | +3.64% | +3.66% |
| 2 | 1 | +0.22 | +0.38 | +1.41% | +2.45% | +1.25% | +1.43% |
| 2 | All | +0.75 | +0.93 | +4.28% | +3.29% | +4.31% | +4.57% |

Strength largely saturated at two. **Duration mattered more.**
On GloVe, using b = 2 for round one, three rounds or every round gave
+0.59, +1.48 and +2.49 points for SQ4 and +0.73, +1.47 and +2.95
for SQ8. On Yi SQ8 the adaptive schedule already finished in three
rounds. All-round weighting cost an extra GloVe iteration on both
precisions in this screen.

### Are more precise or cheaper estimates better?

The following SQ8 screen on Yi and GloVe used seed 9547. Values are
changes from the unweighted control for each dataset. All rules run
through completion except the last two, which share a three-round
limit. A change of machine load affected this screen, so use it to
compare recall and logical work. The raw times are in the results.

| Rule | Yi graph | GloVe graph | GloVe joins | GloVe records |
| --- | ---: | ---: | ---: | ---: |
| One row in eight, b = 2 | +0.364 | +3.001 | +10.61% | −8.88% |
| One row in eight, b = 1 | +0.350 | +3.005 | +11.36% | −9.16% |
| Squared penalty, b = 2 | +0.288 | +3.305 | +14.18% | −10.23% |
| All incoming edges, b = 16 | +0.346 | +2.975 | +10.62% | −9.34% |
| All incoming edges, b = 1 | +0.369 | +3.028 | +11.95% | −10.05% |
| One row in sixteen, b = 1 | +0.334 | +2.801 | +10.63% | −8.40% |
| Reuse until precision switch | +0.335 | +1.816 | +8.82% | −5.22% |
| Reverse draw divided by four | +0.013 | +1.826 | +8.08% | +1.44% |
| Near, relative to hub | −0.527 | −1.332 | −5.92% | +7.57% |
| Margin, relative to candidate | +0.093 | +1.632 | +0.96% | −2.97% |
| Sampled degree × near | −0.022 | +1.959 | +2.60% | −4.33% |
| Sampled degree, three rounds | +0.364 | +1.436 | +4.95% | −4.35% |
| Expected list appearances, three rounds | +0.321 | +1.265 | +4.25% | −4.68% |

Counting all incoming edges produced very little extra quality.
The simple direction bias needs no counters, but it helped GloVe
much more than Yi. The distance tests multiply the draw by the
fourth power of the stored edge score divided by the relevant heap
radius, clamping the ratio to [0.25, 4]. The combined rule multiplies
the near penalty by the sampled degree penalty. Expected list
appearances are rescaled to mean heap width with an offset of one.
Constructing that union took the Yi build from 1.73 to 2.71 seconds.

### Count inside the existing loop

The online rule uses one saturating byte per ID **per producer**.
Every source block starts empty. On the new pass, take both priorities
from local counts before incrementing the destination. Count old
edges in the same scan. The old pass reuses the completed local
histogram. For a producer that has processed t rows, divide the
penalty by `1 + t × heap_width / n` so reverse offers arriving from
later rows compete on approximately the same scale. There is one
uncontended scratch-buffer lock per producer per pass and no per-edge
synchronization. This is deterministic for a fixed worker count and
input order. It is sensitive to correlations within input blocks and
requires eight times the counter storage at eight workers.

The following results use seed 9811. An extra record is a physical
write to an update bucket. The logical join count is an upper bound
that can include self pairs. These are two different costs.

| Weighted lists | Yi SQ4 graph | Yi SQ8 graph | GloVe SQ4 graph | GloVe SQ8 graph | GloVe SQ8 joins | GloVe SQ8 records |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| New only | +0.11 | +0.34 | +2.04 | +2.27 | +8.84% | −3.46% |
| Old only | +0.02 | −0.05 | +0.44 | +0.71 | +1.01% | −4.95% |
| Both | +0.13 | +0.31 | +2.37 | +3.12 | +10.62% | −8.86% |
| Both, online | +0.10 | +0.27 | +2.22 | +2.78 | +9.76% | −9.06% |
| Both, squared | +0.14 | +0.44 | +2.78 | +3.34 | +14.18% | −10.20% |

On GloVe SQ8 the sampled prepass and other unassigned candidate
overhead together accounted for 0.294 seconds of a 24.92 second
build, calculated by subtracting the timed candidate phases from
total candidate time. The online algorithm removed this separate
scan but took 4.41 seconds in candidate construction versus 4.55
for regular weighting. Writing more counters in the hot loop and
using a noisier estimate left little reason to adopt it. In both
precisions, weighting new lists was responsible for most of the
extra joins and most of the recall gain.

## Can we spend the gain on fewer joins?

Reducing the candidate width affects the number of sampled offers
and the timing of retries. The requested graph stays at k = 30.
Seed 9661 gives a useful warning about the interaction with precision
handoff. At width 24 on Llama SQ8, updates went from 17.80 to 17.81
per point between rounds one and two. The adaptive handoff requires
a decreasing count. It stayed on codes for seven rounds instead of
two, losing 5.55 points of sampled recall at constant width. Restoring
width 30 after round two still lost 5.15 points. The precision rule
was unchanged throughout.

At width 28, unweighted sampling lost 0.30 and 0.31 points averaged
over the five datasets. Weighting throughout gained 0.53 and 0.69
points versus the original 30-slot baseline. It still cost 1.45%
and 0.21% more time. This motivated two lighter schedules.

* **Early new** weights both lists on the all-new first round and
  during initial single-pass sampling. It then weights only the old
  lists, leaving retries on new lists unaffected by the penalty.
  All weighting ends after round five.
* **Light** uses the same rule and caps both candidate lists at
  28 slots throughout the build.

The table compares both schedules with all-round weighting on the
same two graph-only seeds, 10009 and 10103. “Candidates” measures
candidate construction time. Every percentage compares the named
schedule with the ordinary 30-slot control.

| Rule | Build | Time | Peak | Candidates | Joins | Records | Graph gain | Faster pairs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Every round | SQ4 | +3.43% | −0.48% | +11.24% | +4.30% | −6.11% | +0.702 | 0/10 |
| Every round | SQ8 | +4.59% | +0.03% | +10.44% | +4.56% | −6.03% | +0.913 | 1/10 |
| Early new | SQ4 | +3.28% | −0.94% | +8.55% | +1.57% | −6.06% | +0.409 | 1/10 |
| Early new | SQ8 | +1.95% | −0.09% | +5.66% | +1.71% | −5.60% | +0.523 | 4/10 |
| Light | SQ4 | +0.25% | +0.99% | +5.05% | −4.61% | −10.53% | +0.134 | 6/10 |
| Light | SQ8 | +0.06% | +1.12% | +3.40% | −4.60% | −10.05% | +0.228 | 6/10 |

Light improved sampled graph recall in 19 of 20 pairs. The exception
was a 0.005 point loss on Llama SQ4. Removing about one in ten update
records and 4.6% of the joins left elapsed time close to unchanged.
On GloVe SQ8, peak RSS increased by around 6%. These results do not
justify replacing the existing schedule for speed.

## Searchable indexes

Searchable defaults differ from graph-only defaults. They use ordinary
sampling, including on short vectors. The two seeds here are 11083 and
11197. The first five numeric columns refer to all-round weighting at
width 30. The last two show the lighter schedule versus the same
baseline. Query recall comes from the actual index whose construction
graph was scored. We left extra MIPS starts disabled in both arms.

| Dataset | Build | Time Δ | Peak Δ | Graph gain | Query R@100 % | Query gain | Light graph gain | Light query gain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CCNews | SQ4 | +1.08% | −1.26% | +0.411 | 98.015 → 98.108 | +0.093 | +0.090 | +0.066 |
| CCNews | SQ8 | +2.62% | −0.16% | +0.440 | 98.007 → 97.982 | −0.025 | +0.151 | −0.005 |
| GloVe | SQ4 | +4.43% | +1.09% | +2.730 | 73.852 → 74.312 | +0.461 | +0.040 | −0.256 |
| GloVe | SQ8 | +5.70% | −1.38% | +3.384 | 74.086 → 74.572 | +0.487 | +0.161 | +0.358 |
| Llama | SQ4 | +4.13% | −0.05% | +0.520 | 84.424 → 84.284 | −0.141 | +0.094 | +0.300 |
| Llama | SQ8 | +4.14% | +1.13% | +0.144 | 84.356 → 84.413 | +0.056 | −0.109 | −0.038 |
| Yahoo | SQ4 | +2.18% | −0.01% | +0.570 | 96.961 → 97.089 | +0.128 | +0.080 | +0.030 |
| Yahoo | SQ8 | +0.75% | +0.71% | +0.483 | 97.083 → 97.156 | +0.073 | +0.108 | −0.006 |
| Yi | SQ4 | +4.10% | −1.92% | +0.271 | 64.031 → 64.251 | +0.221 | +0.135 | +0.590 |
| Yi | SQ8 | +5.04% | +0.37% | +0.005 | 64.196 → 64.506 | +0.309 | −0.117 | +0.130 |

Average graph gains were +0.90 and +0.89 points. Average query gains
were +0.15 and +0.18 for SQ4 and SQ8 construction. Weighted builds
took 3.17% and 3.64% longer. Llama SQ4 lost 0.14 points of query
recall, and Yi SQ8 varied from −0.49 to +1.11 points. The lighter
rule lost 0.26 query points on GloVe SQ4 and about 0.11 graph points
on both MIPS datasets with SQ8. These two seeds cannot establish
non-inferiority for search. CCNews query 578 returned 92 IDs in
five builds, including one baseline. All missing IDs counted as misses.

The public [MIPS entry option](../README.md#maximum-inner-product-search)
was already available in a regular release. Both SQ4 and SQ8 search
accept `mips_entry_points` from zero through the number of rows.
Zero is the default. Try 256 first for unadapted MIPS search. The
[prior MIPS study](vibe-mips.md) discusses latency. Testing this
option in a build without benchmark features confirmed graph and
tree preservation, single and batched results, FP32 reranking and
validation. It is independent of the priority experiments.

## Measurement and reproduction

We used full VIBE Yi, Llama, CCNews, Yahoo and GloVe on an Apple
M2 Max with eight workers. One fresh process per build. The graph-only
default for short SQ4 includes two initial single-pass rounds. Short
SQ8 uses the adaptive handoff. CCNews uses ordinary sampling. SQ4
starts with a 40-slot coded heap and SQ8 with 38. Both use 30 candidate
slots unless the experiment explicitly narrows them. The sampler
changes the heap keys. It preserves candidate cap decisions, RNG
draw order and the retry rule. None of the runs used a packed
filter or a candidate cap.

* **Graph R@30** compares 4,096 fixed random training rows (sample
  seed 100499) against an exhaustive FP64 reference over the whole
  training set. For Yi and Llama use the lifted L2 space actually
  used by construction. This differs from query MIPS.
* **Query R@100** uses all 1,000 VIBE queries, tolerance 0.001,
  SQ4 traversal with FP32 reranking, widths 200 and epsilon 0.01.
  Changing the construction precision keeps search precision fixed.
* **Time and memory** use constructor time and process peak RSS for
  searchable builds. Graph-only measurements extend through the
  first NumPy export. Reference work and searches are outside these
  measurements. Wall and RSS changes are median paired ratios per
  dataset, combined geometrically. Recall deltas are arithmetic
  means with equal weight for each dataset. Times in seconds and
  raw MiB values are medians, so their ratios can differ from the
  median paired ratios.
* **Bounds** use the repository's one-sided paired Student-t check
  across ten graph comparisons with family error 0.05 and a 0.1 point
  non-inferiority margin. The reported bound conservatively sums
  variance across seeds and variance across the shared sampled rows
  with finite-population correction. The same 4,096 rows are reused.
  The graph gate is for the all-round linear rule only. Other schedules
  and queries are exploratory.
* **Timing sensitivity** was visible on this shared machine. We
  repeated entire four-arm blocks in the same order for Yahoo seed
  10103 and GloVe seed 10009, both precisions, after a period of high
  CPU and memory pressure. During the eight additional seeds we
  repeated both arms once for
  each GloVe pair where either time exceeded 30 seconds. This affected
  SQ4 seeds 10429, 10531 and 10639 and SQ8 seed 10531. The same 24
  raw graphs, sampled hits, update counts, joins and emitted counts
  reproduced exactly. The primary tables use these repeated blocks.
  Using only the original measurements gives +3.27% and +0.90% for
  graph delivery versus +2.74% and +1.83% after repeats. Treat small
  timing and memory differences cautiously.

Use a release Python extension compiled with `bench-internals`.
The new branches are confined to the [benchmark sampler](../crates/rinnd-core/src/nndescent/priority.rs)
and the active parallel builder. The Python runner removes inherited
`RINND_*` overrides and alternates treatment order over paired seeds.
Set EXT to the folder containing the extension and VIBE to the
directory containing the [VIBE files](https://huggingface.co/datasets/vector-index-bench/vibe).

```sh
run_degree() {
    python benchmarks/candidate_exposure.py --extension "$EXT" \
        --truth-cache target/precision-policy/truth "$@"
}
set -- "$VIBE/yi-128-ip.hdf5" "$VIBE/llama-128-ip.hdf5" \
    "$VIBE/ccnews-nomic-768-normalized.hdf5" \
    "$VIBE/yahoo-minilm-384-normalized.hdf5" "$VIBE/glove-200-cosine.hdf5"
run_degree "$@" --graph-only --seeds 10009 10103 \
    --arms base degree-2-99 front-2-5 front-2-5+width-28-99 > pilot.jsonl
run_degree "$@" --graph-only --seeds 10211 10313 10429 10531 10639 10753 10859 10973 \
    --arms base degree-2-99 > more.jsonl
python -c 'import json,sys
for line in sys.stdin:
    if json.loads(line)["arm"] in ("base","degree-2-99"):
        print(line, end="")' < pilot.jsonl > ten.jsonl
cat more.jsonl >> ten.jsonl
python benchmarks/summarize_exposure.py builds ten.jsonl ten.csv

run_degree "$@" --seeds 11083 11197 \
    --arms base degree-2-99 front-2-5+width-28-99 > search.jsonl
python benchmarks/summarize_exposure.py builds search.jsonl search.csv

run_degree "$1" "$5" --graph-only --modes sq8 --coverage --seeds 9811 \
    --arms base degree-2-1 degree-2-99 front-2-5 online-1-99 square-2-99 near-4-99 > edges.jsonl
python benchmarks/summarize_exposure.py coverage edges.jsonl bands.csv
python benchmarks/summarize_exposure.py recovery edges.jsonl recovery.csv
```

The coverage run materializes incoming and outgoing adjacency and
exact list membership. It reads reference IDs after candidate selection
and cannot be used for timing. The build summarizer rejects instrumented
runs. The archive also includes the original separate coverage runs,
all screen configurations, a verification script, the per-seed records
and snapshots of the experimental code.

Arm names use `method-level-lastRound`. A last round of 99 covers
all iterations in this experiment. The level is the additive offset
for `degree`, `square`, `newdegree`, `olddegree`, `front`, `sparse`,
`frozen`, `online`, `full` and `traffic`. It is the reverse divisor
for `direction`, the exponent for `near`, `margin` and `bridge`
(bridge also uses degree offset 2), or the slot limit for `width`.
The two parts of a combined rule have independent durations.
