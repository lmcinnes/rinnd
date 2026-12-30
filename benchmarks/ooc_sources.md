# Local row sources on CCNews

**All five sources produced identical FP32 rows and B1 assignments.**
Each adapter staged 495,328 rows of dimension 768 in source order.
A fresh ID-only partition reproduced the reference router and all 16
membership checksums. The full label file matched byte for byte. The
[adapter guide](../crates/rinnd-ooc/README.md#stage-a-local-row-source)
covers installation, retries and reuse for global and routed preparation.

| Source | Stage time (s) | Output MiB/s | Peak RSS (MiB) |
|---|---:|---:|---:|
| Zarr with zarrs | 1.871 | 775.5 | 83.1 |
| HDF5 | 1.235 | 1,174.9 | 64.8 |
| Arrow IPC file | 1.312 | 1,106.2 | 107.2 |
| Parquet | 2.279 | 636.8 | 156.6 |
| Lance | 1.125 | 1,290.0 | 208.8 |

These are single-run integration measurements on an Apple M2 Max with
64 GiB RAM and local APFS. Each source was written immediately before
its test. The page cache was uncontrolled. Different storage layouts
and codec defaults affect the numbers. Use them as a check on staging
cost for this fixture. Search uses the existing local reader across
all formats.

## Method

A parent process writes one source at a time from the reference
`train.f32`, streaming 2,048-row blocks. The HDF5 and Zarr arrays
use chunks of 1,024 full vectors. Arrow uses fixed-size lists in
2,048-row record batches. Parquet uses one row group per batch with
dictionary encoding off. Lance uses at most 65,536 rows per fragment
file and ordered batch scans of a single version.

Each staging worker starts in a fresh process and imports the optional
dependencies before timing. The measured interval covers source open,
block decoding, validation, digest calculation, writing, synchronization
and publication. Each snapshot has **1,521,647,616 bytes (1.42 GiB)**
of FP32 rows plus metadata. Throughput is output bytes per elapsed
second. Peak RSS is the worker high-water mark through staging, including
imports and native library buffers. Backend allocations can exceed the
requested 2,048-row (6 MiB) output block.

After timing, the worker compares the ordered SHA-256 digest and shape
with the reference B1 manifest. It partitions the staged handle using
the same settings, checks every field of the resulting partition state
and compares `labels.u32` directly. Fixture generation and graph work
are excluded from staging time. The [source tests](../crates/rinnd-ooc/tests/test_sources.py)
exercise full builds, global and routed preparation, and snapshot
recovery on smaller fixtures.

## Reproduce

Use the CCNews `train.f32` and completed ID-only `b4/work/partition`
from the [native build](ooc_native.md). Run from the repository root.
Each temporary input, snapshot and test partition is released before
generating the next format.

```sh
python -m pip install './crates/rinnd-ooc[storage]'
python benchmarks/ooc_sources.py --run > /tmp/ooc-sources.jsonl
python benchmarks/ooc_sources.py --summarize /tmp/ooc-sources.jsonl
```

Run [the driver](ooc_sources.py) without arguments to check the
[archived measurements and backend versions](ooc_sources_results.jsonl)
and reproduce the table.
