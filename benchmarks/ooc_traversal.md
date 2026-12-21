# CCNews traversal at 95% recall@10

The [production follow-up](ooc_adaptive.md) benchmarks the promoted
implementation. “Current” and `stock` below refer to the earlier baseline.

**Prefetching code rows gave the largest gain in both precisions.** Together,
dense visited tracking, prefetch and four-way scoring reduced traversal time
by 46.1% for SQ4 and 43.7% for SQ8 relative to the current `rinnd-ooc`
searcher. This closed 92% and 94% of the respective gaps to the prototype.
This experiment ran behind the `bench-traversal` feature. The normal
search defaults and in-memory RINND were unchanged during the experiment.

| Traversal, µs per query | SQ4 mean | SQ4 p95 | SQ8 mean | SQ8 p95 |
|---|---:|---:|---:|---:|
| Current rinnd-ooc | 92.4 | 223.5 | 92.5 | 205.6 |
| Prefetch + four-way, sparse visited set | 52.6 | 110.2 | 54.5 | 108.0 |
| All three | 49.8 | 102.9 | 52.1 | 102.9 |
| Original prototype | 46.3 | 96.1 | 49.4 | 97.2 |

The combined version beat current traversal in all 40 matched blocks for
each precision. The prototype still led by 3.55 µs for SQ4 and 2.69 µs for
SQ8, using differences of median pass means. End-to-end throughput with
warm, mapped FP32 reranking rose from 10,096 to 17,750 QPS for SQ4 and
from 10,188 to 17,380 QPS for SQ8.

## What each change contributed

The current searcher scores each newly visited node immediately. To isolate
the three changes we added a control that collects fresh IDs in the original
order before scoring them one at a time. **Gather only** uses the same
sparse hash set and scalar scorer as current search. All eight combinations
use this collection step, including in the seed leaf. With no other changes,
gathering saved 4.25 µs for SQ4 and cost 0.68 µs for SQ8 by paired medians.

Positive numbers below are **µs saved per query**. Each block has all ten
configurations. “By itself” enables just one change over gather only.
“Added last” measures its benefit when both other changes are already active.
“Average effect” averages the four matched differences for that change
within each block. The table shows medians across 40 blocks, the middle
50% of the block averages and how many were positive.

| SQ | Toggle | By itself | Added last | Average effect | IQR of effect | Wins |
|---|---|---:|---:|---:|---:|---:|
| 4 | Dense | +6.83 | +2.68 | +5.19 | +4.80 to +5.65 | 40/40 |
| 4 | Prefetch | +31.30 | +14.03 | +22.85 | +22.38 to +23.66 | 40/40 |
| 4 | Four-way | +16.39 | +3.23 | +10.09 | +9.78 to +10.96 | 40/40 |
| 8 | Dense | +5.19 | +2.27 | +3.65 | +2.75 to +4.22 | 40/40 |
| 8 | Prefetch | +37.57 | +34.36 | +35.95 | +35.14 to +37.33 | 40/40 |
| 8 | Four-way | +1.80 | +1.19 | +1.26 | +0.60 to +2.01 | 31/40 |

- **Prefetch** helped with every combination on average. It had the largest
  effect even when added last. These CPU hints target the newly visited
  quantized rows, up to 16 lines of 64 bytes each. CCNews uses six lines
  for SQ4 and twelve for SQ8. Graph layout and adjacency access stayed fixed.
- **Four-way scoring** saved 16.39 µs by itself on SQ4 and 3.23 µs on top
  of dense tracking and prefetch. The gains overlap, so adding individual
  savings overstates the speedup. On this Arm host the [integer kernels](../crates/rinnd-core/src/distance/int_dot.rs)
  use shared NEON dot-product work for SQ4. For SQ8 the four-row function
  applies the portable single-row operation to each row. SQ8 had a small,
  less consistent gain. Recheck on x86 before generalizing.
- **Dense tracking** uses the existing epoch-stamped `VisitedSet`. It saved
  another 2.68 µs for SQ4 and 2.27 µs for SQ8 after prefetch and four-way
  scoring. This table costs two bytes per dataset row per search workspace,
  about 0.945 MiB for CCNews and 1.86 GiB at a billion rows. Those figures
  describe the dense array alone. The benchmark reserves it against the
  workspace budget before allocating. All experimental variants have a
  bounded 64-ID buffer (256 bytes).

**Recommendation.** For warm mapped search, prioritize code prefetch and
four-way scoring, particularly for SQ4. Keep sparse tracking available for
large indexes. Select the dense table only when the per-query workspace
budget can comfortably accommodate it alongside the frontier and read
buffers. The sparse combination already gets within 2.8 µs of the fastest
SQ4 variant and 2.4 µs of the fastest SQ8 variant.

## All measurements

Mean, p50, p95 and p99 refer to **traversal only**, in µs. Rerank and total
are mean µs per query. QPS includes exact reranking and the timers. Each
column reports the median of 40 pass statistics, so separate stage medians
can differ slightly from the total. The prototype uses its original
resident graph and warm mapped rows.

| SQ | Engine | Recall | Mean | p50 | p95 | p99 | Rerank | Total | QPS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | Prototype | 95.16% | 46.3 | 38.9 | 96.1 | 140.7 | 6.5 | 52.8 | 18,931 |
| 4 | Current rinnd-ooc | 95.16% | 92.4 | 71.7 | 223.5 | 348.4 | 6.6 | 99.0 | 10,096 |
| 4 | Gather only | 95.16% | 87.9 | 68.2 | 210.5 | 335.1 | 6.5 | 94.5 | 10,576 |
| 4 | Dense | 95.16% | 80.8 | 63.5 | 192.5 | 304.6 | 6.6 | 87.5 | 11,428 |
| 4 | Prefetch | 95.16% | 56.5 | 46.5 | 120.0 | 183.4 | 6.3 | 62.9 | 15,891 |
| 4 | Dense + prefetch | 95.16% | 53.1 | 44.3 | 110.2 | 165.9 | 6.4 | 59.5 | 16,797 |
| 4 | Four-way | 95.16% | 71.7 | 56.0 | 165.8 | 259.6 | 6.5 | 78.3 | 12,772 |
| 4 | Dense + four-way | 95.16% | 63.7 | 50.8 | 145.1 | 226.3 | 6.5 | 70.2 | 14,232 |
| 4 | Prefetch + four-way | 95.16% | 52.6 | 43.7 | 110.2 | 167.0 | 6.4 | 59.0 | 16,929 |
| 4 | All three | 95.16% | 49.8 | 41.7 | 102.9 | 151.5 | 6.4 | 56.3 | 17,750 |
| 8 | Prototype | 95.29% | 49.4 | 42.3 | 97.2 | 136.6 | 5.5 | 54.9 | 18,198 |
| 8 | Current rinnd-ooc | 95.29% | 92.5 | 75.9 | 205.6 | 297.9 | 5.6 | 98.1 | 10,188 |
| 8 | Gather only | 95.29% | 92.9 | 76.5 | 208.6 | 299.1 | 5.6 | 98.5 | 10,147 |
| 8 | Dense | 95.29% | 87.5 | 72.1 | 196.4 | 282.5 | 5.5 | 93.1 | 10,733 |
| 8 | Prefetch | 95.29% | 55.5 | 47.6 | 110.7 | 153.1 | 5.4 | 60.9 | 16,403 |
| 8 | Dense + prefetch | 95.29% | 53.6 | 45.9 | 105.4 | 145.4 | 5.4 | 59.1 | 16,918 |
| 8 | Four-way | 95.29% | 91.0 | 74.5 | 204.8 | 294.2 | 5.6 | 96.7 | 10,340 |
| 8 | Dense + four-way | 95.29% | 87.1 | 71.1 | 195.6 | 280.8 | 5.6 | 92.9 | 10,761 |
| 8 | Prefetch + four-way | 95.29% | 54.5 | 47.0 | 108.0 | 150.5 | 5.4 | 59.9 | 16,677 |
| 8 | All three | 95.29% | 52.1 | 45.0 | 102.9 | 141.7 | 5.4 | 57.5 | 17,380 |

## Controls and validation

- We used the [same CCNews indexes and queries](ooc_ccnews.md#matched-recall-and-timing)
  as the [mmap experiment](ooc_mmap.md). The PyNNDescent graph has 495,328
  normalized 768-dimensional vectors and 4,717,930 diversified edges.
  Calibration used the first 300 queries. Timed passes repeated the other
  700, scored against exhaustive top-ten sets. Both precisions keep 16
  candidates. SQ4 uses epsilon 0.10 and 12 FP32 rows. SQ8 uses epsilon
  0.075 and 10 rows. No retuning was performed.
- Before each sweep the [driver](../crates/rinnd-ooc/examples/ccnews/profile.rs)
  compared all 16 ordered physical candidate IDs and code score bits, then
  all ten original IDs and FP32 distance bits, against the prototype on all
  1,000 queries. Every comparison passed. All 800 timed passes matched the
  prototype's output checksums. SQ4 recovered 6,661 of 7,000 neighbors and
  SQ8 recovered 6,670. Repetition adds timing samples only.
- Four sweeps alternated the order of the precisions. Within each sweep
  ten blocks rotated the ten configurations through a balanced order.
  Every configuration appeared once at each position and followed every
  other configuration once within blocks. Each pass used 64 warmup queries
  from the calibration split. One client issued one request at a time.
- The [experimental traversal](../crates/rinnd-ooc/src/search/traversal.rs)
  specializes each combination at compile time. Dense tracking replaces the
  sparse set. Batches preserve neighbor order, use the existing four-row
  integer kernels for complete groups and score remainders singly. Bounds,
  output ordering, validation and exact reranking are shared with ordinary
  out-of-core search. Traversal time starts before input preparation and ends
  after extracting sorted candidates. It includes unit-length validation in
  `rinnd-ooc`. The prototype has its own preparation and padded graph layout.
- Host and build were Apple Silicon, macOS, 64 GiB RAM, Rust 1.100.1, a
  locked release build and eight preparation threads. The host was shared
  with no CPU pinning. Every timed pass recorded zero OS disk reads.
  These are warm-cache results. Cold page faults, larger-than-memory
  graphs and multiple concurrent queries remain unmeasured here.

## Reproduction

The [summary script](ooc_traversal.py) checks candidate parity records,
output consistency, recall, order balance, disk counters and stage times.
Run it on the [saved measurements](ooc_traversal_results.jsonl) with Python 3.

```sh
python benchmarks/ooc_traversal.py benchmarks/ooc_traversal_results.jsonl
```

To collect new measurements on macOS, create the [CCNews fixture and both
mapped indexes](ooc_ccnews.md#reproduction), then use a new output file.

```sh
cargo build --release --locked -p rinnd-ooc --features bench-traversal --example ccnews
python benchmarks/ooc_traversal.py --collect .data/ooc-ccnews .data/ooc-ccnews/new-traversal.jsonl
cargo test --release --locked -p rinnd-ooc --features bench-traversal --lib --example ccnews
```
