# CCNews partitioning after B1 optimization

The optimized native file path took **3.107 s** on average to partition CCNews,
down from **4.480 s** for the original B1 wheel. PyNNDescent averaged
**3.220 s**. Both native input modes beat PyNNDescent on three of four seeds.
The average lead over PyNNDescent was small relative to the variability in
shard writes. The larger gain over B1 held across all four seeds.

## Wall time and memory

| Implementation and input | Mean time (s) | Range (s) | Input rows/s | Mean peak RSS (MiB) |
|---|---:|---:|---:|---:|
| Optimized file | 3.107 | 3.022–3.182 | 159,409 | 78.5 |
| Optimized memmap | 3.050 | 2.920–3.274 | 162,390 | 1,529.2 |
| Original B1 file | 4.480 | 4.380–4.757 | 110,553 | 76.1 |
| PyNNDescent memmap | 3.220 | 3.138–3.293 | 153,813 | 3,515.7 |

Relative to PyNNDescent, wall time fell by **3.5%** with the file reader
and **5.3%** with the same NumPy memmap input. Relative to B1, the file
reader cut wall time by **30.6%** at an additional 2.4 MiB of observed peak
RSS. Throughput divides the input count by mean wall time. Each cell below
is a single run in seconds. The [raw measurements](ooc_partition_speed_results.jsonl)
include the stage times, shard counts, coverage and output fingerprints.

| Seed | Optimized file | Optimized memmap | Original B1 file | PyNNDescent |
|---|---:|---:|---:|---:|
| 42 | 3.084 | 2.920 | 4.399 | 3.293 |
| 43 | 3.022 | 2.976 | 4.757 | 3.243 |
| 44 | 3.141 | 3.030 | 4.380 | 3.207 |
| 45 | 3.182 | 3.274 | 4.385 | 3.138 |

## Where the time went

| Mean elapsed seconds | Original B1 file | Optimized file | Optimized memmap |
|---|---:|---:|---:|
| Validation and open | 0.851 | 0.854 | 0.807 |
| Training | 0.361 | 0.288 | 0.228 |
| Balancing | 0.703 | 0.208 | 0.141 |
| Assignment and counts | 0.270 | 0.294 | 0.194 |
| **Wall time before shard writing** | **2.210** | **0.899** | **0.850** |
| Shard writing and checkpoints | 2.270 | 2.209 | 2.200 |

The optimized stages overlap. Wall time before shard writing is measured
as total time less shard writing. Adding the first four rows would double
count concurrent work. Balancing time fell by 70% for streamed input.
Writing and checkpointing now take 71% of streamed wall time. The cost
of this stage alone varied by more than the 113 ms mean difference
between the optimized file path and PyNNDescent.

## Correctness and recovery

Every optimized native run reproduced the original B1 SHA-256 fingerprint
for its seed over centroids, offsets, ordered labels, sorted IDs and FP32
payloads. The driver separately checked every membership, ID and vector
against the original input. The largest native shard contained 118,129
rows, below the 130,000 limit. The same three memberships per row were
preserved. Across the four seeds, sampled exact top-30 training neighbors
shared a shard 99.56% of the time for both native builds and 99.54% for
PyNNDescent. Three probes covered 99.46% and 99.56% of held-out top-10
neighbors respectively. These are [partition coverage metrics](ooc_partition.md).
Graph construction and search were outside the timed work.

Additional seed-42 checks are excluded from the means. The 32 MiB workspace
case took 3.047 s at 59.3 MiB peak process RSS. A worker killed during shard
writing resumed from 196,608 verified rows and finished in 2.286 s including
verification. Both outputs matched the uninterrupted 64 MiB run.

## What changed

- File reads use explicit byte offsets. The training sample can be read
  independently while another worker validates all rows and hashes their
  original bytes in order. No partition files are published until the hash
  and validation succeed. Single-worker runs and restarts verify first.
- For spill up to four and at most 65,536 clusters, balancing tracks the
  selected IDs and a conservative bound derived from the gap to the next
  closest cluster. Each offset update consumes some of that bound. Workers
  rescore the row when the remaining gap could admit a membership change.
  Ties and near-ties fall back to rescoring. The histogram only depends on
  the set of selected clusters. Final ordered assignments still evaluate
  all centers.
- On fresh parallel builds, up to 8 MiB of pending labels fit within the
  allocation previously used for balance scores. This can overlap the
  input scan with assignment as well as training. Any remaining labels
  stream directly into the file after validation. On CCNews all 5.67 MiB
  of labels fit in the 6.10 MiB released score budget. The benefit of
  overlapping assignment can be smaller on larger datasets.

The file format, capacity check, shard writer, checksums, file syncs and
checkpoint interval are unchanged. Pilot runs with multiple writers moved
time from copying to waiting on file syncs. Overlapping the next append
with a checkpoint also slowed this workload. Those experiments were
discarded. The remaining write cost includes publishing 4.27 GiB of
replicated data and metadata per run.

## Method and reproduction

The [driver](ooc_partition.py) rotated four cases across seeds 42–45 so that
each case ran once in each position. Each run used a fresh worker, fresh
output directory, warm input and eight requested threads. PyNNDescent
`e8db8ee` used its local builder through phase 2b with Numba warmed before
timing. Both native builds were release wheels. The original B1 wheel
was saved before making these changes. Input setup, imports, checking the
results and deleting temporary output are outside the timer.

The 64 GiB Apple Silicon host held the 495,328 × 768 FP32 CCNews corpus
in cache. Each case used squared L2, 100,000 sampled rows, two e-means
epochs, 16 clusters, three memberships and a 130,000-row cap with 10%
headroom. The native workspace budget was 64 MiB. Peak RSS includes the
Python worker and resident mappings. The input memmap alone spans 1,451 MiB.
OS cache outside the process is excluded. These timings describe local
partitioning on one host. Cold storage, larger-than-memory data and
individual devices can change the comparison.

To repeat with a previously saved B1 wheel, extract the wheel into
`target/ooc-b1-installed` so it contains the `rinnd_ooc` package.
Use the [original fixture](ooc_rerank.md) and install the current wheel in
the active environment. Omit `--baseline` to run just the current native
implementations and PyNNDescent.

```sh
python -m pip install ./crates/rinnd-ooc
PYTHONPATH=../pynndescent python benchmarks/ooc_partition.py .data/ooc-ccnews \
    --seeds 42 43 44 45 --baseline target/ooc-b1-installed --interrupt \
    > benchmarks/ooc_partition_speed_results.jsonl
```
