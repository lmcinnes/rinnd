"""Full B1 and B2 CCNews builds with matched partitions on macOS/APFS."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import zlib

import numpy as np

from ooc_shard_layouts import DIM, N, SPILL, clone, residency, stage, verify, worker

K = 30


def files(root):
    return sorted(path for path in root.rglob("*") if path.is_file())


def trial(exe, fixture, root, seed, mode, cache):
    print("Starting", seed, mode, cache, file=sys.stderr, flush=True)
    source = root / "train.f32"
    clone(fixture / "train.f32", source)
    before = stage([source], warm=cache == "warm")
    part = root / "partition"
    b1 = worker(exe, "partition", mode, source, part, seed)
    assert sum(b1["cluster_sizes"]) == N * SPILL and b1["resumed_rows"] == 0
    assert b1["n_clusters"] == 16 and b1["workspace_bytes"] <= 64 << 20
    b1.update(
        seed=seed, cache=cache, **before, output_bytes=sum(p.stat().st_size for p in files(part))
    )
    if cache == "cold":
        assert b1["disk_read"] >= source.stat().st_size
        restart = root / "restart"
        for path in files(part):
            clone(path, restart / path.relative_to(part))
        part = restart
        if mode == "ids":
            clone(source, root / "restart.f32")
            source = root / "restart.f32"
    vectors = [source] if mode == "ids" else sorted((part / "shards").glob("*.vecs.bin"))
    inputs = [*vectors, *sorted((part / "shards").glob("*.ids.bin")), part / "manifest.json"]
    before = stage(inputs, False) if cache == "cold" else residency(inputs)
    cache_before = residency(vectors)
    out = root / "graphs"
    b2 = worker(exe, "graphs", mode, source, part, seed, out)
    assert b2["n_neighbors"] == K and b2["build_width"] == 2 * K and not b2["resumed_shards"]
    assert [c["id"] for c in b2["checkpoints"]] == [None] + [s["id"] for s in b2["shards"]]
    assert len(b2["shards"]) == 16
    assert all(r["pages"] == cache_before["pages"] for r in b2["checkpoints"])
    if cache == "cold":
        assert b2["disk_read"] >= source.stat().st_size * (SPILL if mode == "replicated" else 1)
    b2.update(
        **before,
        vector_cache_before=cache_before,
        output_bytes=sum(p.stat().st_size for p in files(out)),
    )
    return {"partition": b1, "graphs": b2, "total_seconds": b1["seconds"] + b2["seconds"]}


def check_graphs(root, trial):
    mode = trial["partition"]["mode"]
    out = root / mode / "graphs"
    state = json.loads((out / "manifest.json").read_text())["state"]
    assert state["settings"]["data_sha256"] == trial["partition"]["data_sha256"]
    train = np.memmap(root / mode / "train.f32", mode="r", dtype="<f4", shape=(N, DIM))
    digest = hashlib.sha256()
    rng = np.random.default_rng(48)
    sampled = hits = 0
    for j, shard in enumerate(state["shards"]):
        ids = np.fromfile(root / mode / f"partition/shards/c{j:05}.ids.bin", "<i8")
        assert len(ids) == shard["rows"] and len(ids) > K
        idx = np.fromfile(out / f"c{j:05}.idx.i64", "<i8").reshape(len(ids), K)
        d = np.fromfile(out / f"c{j:05}.dist.f32", "<f4").reshape(len(ids), K)
        assert (
            zlib.crc32(idx) == shard["indices_crc32"] and zlib.crc32(d) == shard["distances_crc32"]
        )
        digest.update(idx)
        digest.update(d)
        assert (idx >= 0).all() and (idx < N).all() and (ids[:, None] != idx).all()
        assert np.isin(idx, ids, kind="table").all()
        assert (np.diff(np.sort(idx, axis=1), axis=1) > 0).all()
        assert np.isfinite(d).all() and (d >= 0).all() and (np.diff(d, axis=1) >= 0).all()
        # Exact local top-k check, allowing ties at the cutoff.
        positions = rng.choice(len(ids), size=8, replace=False)
        points = train[ids[positions]]
        vecs = train[ids]
        norms = np.einsum("ij,ij->i", vecs, vecs)
        squared = norms[:, None] + norms[positions][None, :] - 2 * (vecs @ points.T)
        squared[positions, np.arange(len(points))] = np.inf
        cutoff = np.partition(squared, K - 1, axis=0)[K - 1]
        delta = points[:, None, :] - train[idx[positions]]
        actual = np.einsum("ijk,ijk->ij", delta, delta)
        np.testing.assert_allclose(actual, d[positions], atol=1e-5, rtol=2e-5)
        hits += int((actual <= cutoff[:, None] + 1e-5).sum())
        sampled += actual.size
    trial.update(graph_sha256=digest.hexdigest(), sample_hits=hits, sample_edges=sampled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--exe", type=Path, default=Path("target/release/examples/shard_layouts"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    parser.add_argument("--cache", choices=["warm", "cold"], nargs="+", default=["warm", "cold"])
    args = parser.parse_args()
    if sys.platform != "darwin" or not __debug__:
        parser.error("requires macOS/APFS and Python with assertions enabled")
    baseline = Path(__file__).with_name("ooc_partition_speed_results.jsonl")
    original = {
        r["seed"]: r
        for r in map(json.loads, baseline.read_text().splitlines())
        if r["engine"] == "baseline"
    }
    for seed in args.seeds:
        for cache in args.cache if seed % 2 == 0 else reversed(args.cache):
            with tempfile.TemporaryDirectory(dir=args.fixture, prefix="b2-") as tmp:
                root = Path(tmp)
                order = ["ids", "replicated"]
                if (seed + int(cache == "cold")) % 2:
                    order.reverse()
                builds = [trial(args.exe, args.fixture, root / m, seed, m, cache) for m in order]
                verify(root, builds, original)
                for item in builds:
                    check_graphs(root, item)
                    print(json.dumps(item, sort_keys=True), flush=True)
                assert builds[0]["graph_sha256"] == builds[1]["graph_sha256"]
                print(
                    "Graph hashes", [x["graph_sha256"] for x in builds], file=sys.stderr, flush=True
                )


if __name__ == "__main__":
    main()
