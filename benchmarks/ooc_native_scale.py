"""Opt-in larger-than-RAM B1–B4 smoke test. Uses a private temporary directory."""
import argparse
import json
from pathlib import Path
import resource
import shutil
import tempfile
import time

import numpy as np
import rinnd_ooc as ooc


def run(root, gib):
    n, d = 4096 * gib, 65536
    if shutil.disk_usage(root).free < (3 * gib << 30):
        raise ValueError("need free space for the source, index, codes and scratch")
    src = root / "wide.f32"
    # Vary the first 32 columns, letting the filesystem store the all-zero
    # tail sparsely. All four stages process the complete FP32 dimension.
    prefix = np.random.default_rng(2026).standard_normal((n, 32), dtype=np.float32)
    with src.open("xb") as f:
        f.truncate(n * d * 4)
        for i, row in enumerate(prefix):
            f.seek(i * d * 4)
            f.write(row)
    start = time.perf_counter()

    def report(phase, **extra):
        print(json.dumps(dict(phase=phase, seconds=time.perf_counter() - start,
                              peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              **extra)), flush=True)

    report("source", rows=n, dim=d, bytes=src.stat().st_size, allocated=src.stat().st_blocks * 512)
    part, graphs, merged, index = (root / stage for stage in ["part", "graphs", "merged", "index"])
    info = ooc.partition(src, part, dim=d, n_clusters=32, cap_rows=n // 16, spill=1,
                         sample_size=4096, ids_only=True, threads=8)
    report("partition", largest_shard=max(info["cluster_sizes"]))
    ooc.build_shard_graphs(part, graphs, source=src, dim=d, n_neighbors=2, build_width=4,
                           brute_force_threshold=128, threads=8)
    report("shards")
    ooc.merge_shard_graphs(part, graphs, merged, threads=8)
    report("merge")
    info = ooc.prepare_index(src, merged, index, dim=d, quantization="sq8", threads=8,
                             memory_budget_bytes=128 << 20,
                             progress=lambda phase, count, total: report(phase) if count == total else None)
    report("prepared", **info)
    ids = np.fromfile(index / "index/seeds.u64", "<u8")
    selected = ids[::max(1, len(ids) // 12)][:12]
    q = np.zeros((len(selected), d), np.float32)
    q[:, :32] = prefix[selected]
    for mapped in (False, True):
        with ooc.GlobalIndex.open(index, mmap_rows=mapped) as handle:
            found, dist = handle.query(q, k=1, candidate_width=16, rerank_width=16)
            np.testing.assert_array_equal(found[:, 0], selected)
            np.testing.assert_array_equal(dist[:, 0], 0.)
        report("seed_self_queries", mmap_rows=mapped, queries=len(selected))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--gib", required=True, type=int, choices=range(1, 129), metavar="N")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.directory, prefix="scale-") as tmp:
        run(Path(tmp), args.gib)
