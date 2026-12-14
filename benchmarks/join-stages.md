# Faster progressive construction and selective exact refinement

**Keep the threshold gather and both leaf changes. Keep the current
exact refinement policy.** The release changes saved
8.16% of graph delivery time and 7.96% of searchable index construction
time on five full VIBE datasets. Ordered graph IDs and distances matched
the baseline across all 40 comparisons, as did every measured recall
value. The changes apply to progressive SQ4 and SQ8 construction.
Search, pruning, public options and precision schedules stay unchanged.

## Release comparison against 0c88561

| Workload | Build | Faster | Wall time | Peak RSS | Leaf time | Quantized update generation |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Graph | SQ4 | 10/10 | −7.55% | −2.55% | −30.64% | −11.14% |
| Graph | SQ8 | 10/10 | −8.76% | −2.17% | −32.14% | −9.42% |
| Searchable | SQ4 | 10/10 | −7.66% | −2.03% | −31.75% | −14.44% |
| Searchable | SQ8 | 10/10 | −8.26% | −1.33% | −33.23% | −10.51% |

Changes are geometric means of paired new-to-old ratios, weighting
each dataset, construction precision and seed equally within a group.
Negative percentages mean less time or memory. The tables below show
arithmetic means of seconds, MiB and recall over two seeds. The time
change uses the paired ratios. Each recall column applies to both
implementations. Peak memory includes the training matrix. Peak RSS
fell in 34 of 40 comparisons. All 40 took less time, with savings
ranging from 1.69% to 15.73%. Counts of compared pairs, emitted
records, accepted updates and active vertices matched in each round.

This is evidence from one Apple M2 Max with eight workers. The second
seed reverses the order of the two binaries for each dataset and
precision. Two seeds give a useful check on direction and equivalence
but limited precision for small differences. The partition check
and direct writes are portable. On x86-64 the existing `x86-tiles`
feature must be enabled for the quantized gather and tiled leaf
scoring to run on supported CPUs. Intel and AMD timings remain open.

### Graph construction through first NumPy export

Graph seeds were 13109 and 13513. The complete datasets contain 187,843
Yi vectors, 256,921 Llama, 495,328 CCNews, 677,305 Yahoo and 1,192,514
GloVe vectors.

| Dataset | Build | Old seconds | New seconds | Time Δ | Peak MiB | Graph R@30 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Yi | SQ4 | 2.048 | 1.837 | −10.35% | 858 → 804 | 99.152% |
| Yi | SQ8 | 1.834 | 1.564 | −14.73% | 852 → 811 | 96.503% |
| Llama | SQ4 | 3.001 | 2.752 | −8.28% | 1057 → 996 | 97.618% |
| Llama | SQ8 | 2.528 | 2.351 | −6.99% | 1060 → 1021 | 94.731% |
| CCNews | SQ4 | 10.228 | 9.492 | −7.15% | 4234 → 4236 | 97.979% |
| CCNews | SQ8 | 9.954 | 9.312 | −6.44% | 4422 → 4364 | 97.878% |
| Yahoo | SQ4 | 12.016 | 11.302 | −5.95% | 3340 → 3339 | 97.639% |
| Yahoo | SQ8 | 10.857 | 10.022 | −7.70% | 3469 → 3437 | 98.125% |
| GloVe | SQ4 | 24.642 | 23.173 | −5.95% | 3923 → 3901 | 71.967% |
| GloVe | SQ8 | 22.935 | 21.178 | −7.67% | 4030 → 4027 | 74.410% |

A separate single-worker check on Yi used seed 13709 with degree
weighting and the packed filter enabled. Ordered outputs and work
counts matched. Graph time changed by −7.40% for SQ4 and −7.61%
for SQ8. This check covers the interaction with the optional sampler.

### Searchable index construction

Index seeds were 13217 and 13613. These builds use the search index
schedule. Its graph recall can differ from the graph-only schedule.
For Yi and Llama the release API does not expose the augmented
construction graph. The benchmark therefore replayed the same schedule
on the augmented data outside the timer, checking per-round work and
handoff settings against the original build. Search results, search
graph and tree came from the actual index on every dataset.

| Dataset | Build | Old seconds | New seconds | Time Δ | Peak MiB | Graph R@30 | Query R@100 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Yi | SQ4 | 2.740 | 2.446 | −10.67% | 846 → 828 | 99.117% | 64.126% |
| Yi | SQ8 | 2.763 | 2.387 | −13.62% | 826 → 822 | 92.420% | 64.736% |
| Llama | SQ4 | 3.987 | 3.674 | −7.85% | 1049 → 1009 | 97.573% | 84.419% |
| Llama | SQ8 | 3.941 | 3.655 | −7.27% | 1056 → 1008 | 89.948% | 84.338% |
| CCNews | SQ4 | 13.637 | 13.183 | −3.35% | 5818 → 5789 | 98.016% | 98.047% |
| CCNews | SQ8 | 13.371 | 12.592 | −5.82% | 6052 → 5983 | 97.892% | 97.954% |
| Yahoo | SQ4 | 16.470 | 14.987 | −8.97% | 4353 → 4241 | 97.373% | 96.969% |
| Yahoo | SQ8 | 14.679 | 13.823 | −5.82% | 4413 → 4446 | 97.952% | 96.989% |
| GloVe | SQ4 | 29.156 | 27.029 | −7.30% | 4931 → 4876 | 71.619% | 73.654% |
| GloVe | SQ8 | 28.473 | 26.050 | −8.51% | 5125 → 5066 | 74.181% | 74.178% |

All 20 pairs matched on the pruned graph, search tree, single-query IDs,
batch IDs, reranked distance hashes and per-query hit counts. The one
short result occurred in both CCNews SQ8 builds with seed 13217.
Query 578 (zero-based) returned 92 neighbors. The eight padded slots
count as misses. The validator checks for changes to padding and
rejects any difference in returned IDs in the release comparisons.

## What changed

### P1. Thresholds in dense local joins

I compared the baseline with two additional paths in a benchmark build
on full Yi and Yahoo, seed 11503. In one path each hub gathered its
heap roots once, along with the target norms for SQ4 and squared L2.
In the second I also compared four scores against both sets of roots,
packed the results into two nibbles, and walked the union of passing
bits in original pair order. The masks used NEON on this machine.
The scalar tail used strict comparisons in both cases.

| Path vs off in the same binary | Quantized update time | All update generation | Graph time |
| --- | ---: | ---: | ---: |
| Gather | −15.41% | −10.51% | −4.16% |
| Gather and masks | −12.78% | −8.27% | −2.29% |

These are geometric means of four paired ratios. The masks did not
justify the extra complexity. FP32 generation showed little benefit on
SQ4, which has the most work in this phase. The implementation therefore
only stages roots and norms on the tiled quantized path. The FP32
scorer continues to look up roots during replay. No extra graph-wide
snapshot or per-pair duplicate test is required.

The benchmark build itself had slower leaf processing than the
independent production control. In a second comparison, I built
the simpler change alone without benchmark hooks. On Yi, Llama and
Yahoo, seed 11621, quantized update generation took 7.74% less time
and graph time fell 1.00% overall. Graph time improved in five of six pairs. Yi SQ8 slowed 6.1%.
This screen is too small for a reliable per-dataset time estimate.

### P2. Progressive leaf initialization

The progressive builder previously scored one query row against its
suffix and materialized owner buckets for each block of leaves. Two
independent changes were tested on top of P1.

* Reuse the integer dot-product tiles in the upper triangle. Keep the
  order and orientation of every comparison. SQ4 and SQ8 approximate
  scores can be asymmetric. The existing hardware selector decides
  the tile height. Short, oversized and residual rows use ordinary scoring.
* Verify that the non-padded leaf chunks form a sequence of complete
  partitions before any write. Process each partition in parallel with
  one writer per leaf and a barrier between partitions. Each heap sees
  its updates in the same order. Malformed partitions fall back to the
  existing bucketed algorithm. The check uses one byte per point plus
  partition boundaries, with no new per-pair metadata.

The table compares four full-size graph builds per arm, SQ4 and SQ8
on Yi and Llama, seed 11503. Each arm used the same benchmark binary.
All ordered graph hashes and per-round work matched.

| Variant | Leaf time | Graph time | Peak RSS | Faster builds |
| --- | ---: | ---: | ---: | ---: |
| Tiles alone | −10.92% | −2.88% | +0.48% | 3/4 |
| Direct writes alone | −22.55% | −6.13% | −3.13% | 4/4 |
| Both | −32.97% | −8.71% | −2.68% | 4/4 |

I kept both changes. Direct writes do not depend on SIMD availability.
The `tiled-leaves` feature and the existing tile selection still govern
whether the integer kernel can score multiple queries together.

### P3. Who benefits from exact refinement?

On a separate set of untimed builds I recorded the sampled graph at
the handoff, after exact rescoring and before the first FP32 join.
The reference contains 4,096 uniformly sampled training rows per
dataset. The trace uses only their IDs for selection. The benchmark
compares them to exhaustive FP64 neighbors in the construction metric
and verifies the final graph against the uninstrumented release run.

| Dataset | Build | At handoff | At end | Rows improved | Gain in most active half | Most promoted half | Smallest gaps | Best possible half |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Yi | SQ4 | 96.15% | 99.17% | 46.9% | 69.7% | 72.1% | 54.9% | 100.0% |
| Llama | SQ4 | 91.20% | 97.63% | 71.0% | 72.9% | 58.2% | 50.4% | 89.1% |
| Yahoo | SQ4 | 90.52% | 97.63% | 57.6% | 85.3% | 57.6% | 52.9% | 96.4% |
| GloVe | SQ4 | 35.05% | 71.88% | 97.1% | 60.9% | 50.5% | 51.7% | 73.8% |
| Yi | SQ8 | 91.28% | 96.49% | 62.2% | 72.4% | 66.9% | 47.1% | 92.2% |
| Llama | SQ8 | 86.13% | 94.84% | 86.5% | 65.3% | 56.9% | 49.4% | 79.7% |

The last four columns show the share of the net gain in true edges
falling in the top half of rows ranked by each signal. Ties follow
the random sample order. Activity counts surviving new flags before
any refresh. Promotions count the approximate reserve entries that
reached the exact top 30. Gap measures the exact difference between
ranks 30 and 29 divided by the spread between ranks 30 and 1. The
final column ranks by realized gains, using hindsight. This is an
upper bound on gain concentration. The work required to realize
those gains includes neighboring rows that enable discovery.

Activity gave the most consistent signal. But those active rows already
have more edges to propagate. Predicting which rows gain neighbors does
not establish where **another** comparison is most valuable. On GloVe
the rescored SQ4 graph contained 35.05% of the true edges. Even adding
every missing neighbor reachable by two outgoing hops would only reach
56.21%. Later rounds and reverse routes matter.

For each sampled row I subtracted the number of missing true neighbors
within two outgoing hops from its final net gain, then summed only
positive differences. At least 43.1% of the SQ4 gain on GloVe cannot
be explained by those initial paths. The corresponding lower bounds
are 30.1% on Yahoo, 21.4% on Llama and 11.2% on Yi. A row with no
surviving new flags can still benefit. Such rows account for 12.7%
of Yi's SQ4 gain.

### First exact join experiments

The benchmark-only variants leave global precision decisions alone.
The public short SQ4 graph builder refreshes the nearest three
neighbors at rescore, keeping existing new flags. Extra flags create
new comparisons through forward and reverse lists.

- **Sparse** and **busy** pair consecutive rows and transfer one extra
  flag toward the row with fewer or more surviving new neighbors.
  **Gap** transfers it toward the smaller normalized gap. Transfers
  require a valid donor and recipient. Each pair keeps exactly the
  same total number of new flags as ordinary refresh. The number of
  comparisons can change.
- **Thin** reduces the refresh width from three to two on complete
  row pairs where the individual row has at least six surviving new
  neighbors. **Two** reduces it for every row as a control.
- **Trim** leaves the new lists intact. On the first FP32 iteration
  only, if the old list is full and the new list at least half full,
  remove the first four slots of the old max heap. This includes the
  worst draw and three internal nodes. This variant also applies to
  SQ8, which had no additional refresh flags on the sampled builds.

The SQ4 graph runs used Yi, Llama and Yahoo with seed 13309. Each variant is
compared with ordinary refresh in the same benchmark build. The time
and exact pair columns are geometric means of within-dataset ratios.
The final columns are changes in sampled graph recall in percentage
points.

| Variant | Time Δ | FP32 pairs Δ | Yi | Llama | Yahoo |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sparse | −0.35% | +0.56% | −0.019 | −0.017 | −0.001 |
| Busy | −0.02% | +0.30% | +0.002 | +0.007 | −0.003 |
| Gap | +0.20% | +0.50% | −0.004 | −0.003 | +0.011 |
| Thin | −0.51% | −2.96% | −0.016 | −0.043 | −0.017 |
| Trim | −1.43% | −3.03% | −0.033 | −0.073 | −0.042 |
| Two | −2.81% | −8.20% | −0.077 | −0.066 | −0.017 |

The equal-flag rules shifted tens to hundreds of thousands of flags.
None gave a meaningful average improvement in graph quality or time.
Reducing the uniform refresh width saved the most time of the variants
tested, but lost graph recall on all three datasets. Variations this
small in a single-seed trial need independent confirmation.

I also tested **trim** on graph-only SQ8 with seeds 13309 and 13411.
It removed 3.46% of exact comparisons and saved 1.29% of graph time
across the four pairs, winning two timings. Recall fell in all four
pairs. The losses were 0.059 and 0.068 percentage points on Yi and
0.163 and 0.151 on Llama. Both Llama losses exceed the existing 0.10-point margin.
Across 16,384 sampled row observations over the two seeds, 524 lost
at least one true neighbor and none improved. This was a consistent
loss on the rows affected.

### GloVe follow-up

This SQ4 graph experiment uses the same seed 13309 and the same
benchmark binary. The default is labeled **Off**.

| Variant | Wall time | Time Δ | FP32 pairs Δ | Graph R@30 | Graph Δ (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 23.341 s | +0.00% | +0.00% | 72.209% | +0.000 |
| Busy | 22.932 s | −1.75% | −0.02% | 72.026% | −0.182 |
| Thin | 22.963 s | −1.62% | −0.40% | 72.131% | −0.077 |
| Trim | 22.772 s | −2.44% | −0.38% | 72.078% | −0.131 |
| Two | 22.668 s | −2.89% | −0.41% | 72.110% | −0.098 |

All four rules lost sampled recall. Busy changed hit counts for 1,602
of 4,096 rows, with 772 improving and 830 getting worse. The audit
also explains why Thin and Two behave so similarly here. At handoff
99.6% of sampled rows already had six or more surviving new flags.
All four variants removed less than 0.5% of FP32 pairs. The baseline
spent 2.08 s on leaf initialization against 1.82–1.86 s in the other
arms, before the intervention. Timing variation in this stage alone
accounts for a substantial part of the apparent gain.

The refinement experiments stay behind `bench-internals`. None met
the graph quality and speed goals for promotion, so I stopped before
running query tests for those variants. If revisiting refinement,
measure which hub supplies a unique exact improvement per comparison.
A row gaining an edge and the hub that enabled it can be different
vertices.

## Measurement and reproduction

The baseline was the existing uninstrumented release extension for
`0c88561`. The comparison extension was built in release mode with
P1 and P2, without benchmark features. The main comparisons used an Apple
M2 Max, eight construction workers and k = 30. Timing started with data resident.
Graph runs included first NumPy export, with MIPS augmentation performed
before the clock. Searchable runs measured the complete constructor.
Peak RSS is process-wide and includes inputs. The worker runs once per
fresh process, varying arm order by dataset, precision and seed.

Graph recall@30 uses the same 4,096 sampled training rows per dataset,
seed 100499. Ground truth is an exhaustive FP64 comparison with self
excluded. Yi and Llama use augmented Euclidean geometry for the graph
and inner product for queries. CCNews, Yahoo and GloVe use cosine.
All 1,000 VIBE queries use SQ4 traversal, candidate and rerank widths
200, epsilon 0.01 and FP32 reranking at k = 100, with the official
distance threshold plus 0.001. The SQ4 and SQ8 table labels always
denote construction. Validation and reference calculations occur
outside the construction timers.

In [join_stages.py](join_stages.py), arguments after an arm's name
and extension folder set benchmark-only environment variables with
the `RINND_` prefix. For release comparisons both extension directories
must contain a separately built `rinnd` module. For the exploratory
leaf and refinement runs use `--features bench-internals`.
[build_comparison.py](build_comparison.py) is the worker.
[summarize_join_stages.py](summarize_join_stages.py) emits a CSV of
paired changes. For example, from the repository root, with `VIBE`
pointing to the HDF5 directory, use

```sh
python benchmarks/join_stages.py "$VIBE/yi-128-ip.hdf5" \
    --arms old,target/baseline new,target/optimized \
    --truth-cache target/truth --seeds 13109 --graph-only >graph.jsonl
python benchmarks/summarize_join_stages.py graph.jsonl --control old

python benchmarks/join_stages.py "$VIBE/yi-128-ip.hdf5" \
    --arms off,target/bench,CODE_LEAVES=off tile,target/bench,CODE_LEAVES=tile \
    direct,target/bench,CODE_LEAVES=direct both,target/bench,CODE_LEAVES=both \
    --truth-cache target/truth --seeds 11503 --graph-only >leaves.jsonl

python benchmarks/join_stages.py "$VIBE/yi-128-ip.hdf5" \
    --arms off,target/bench --truth-cache target/truth --seeds 13109 \
    --graph-only --refinement-audit >audit.jsonl
python benchmarks/summarize_join_stages.py audit.jsonl --audit

python benchmarks/join_stages.py "$VIBE/yi-128-ip.hdf5" \
    --arms off,target/bench busy,target/bench,REFINE=busy \
    --truth-cache target/truth --seeds 13309 --graph-only --modes sq4 \
    --allow-changes >refine.jsonl
```

Remove `--graph-only` to test searchable builds. Use
`--degree-weighting` to exercise degree weighting and the packed
filter. The experimental refresh rules require a schedule with extra
refresh flags. The old-list cut requires at least one exact iteration.
The SIMD mask prototype was discarded after the first comparison.
