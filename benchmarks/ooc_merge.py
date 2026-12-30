"""CCNews native B3 vs PyNNDescent phase 4, including a same-candidate control."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

from ooc_shard_layouts import clone, residency, stage, N, DIM, LIBC

K, C, MIB = 30, 16, 1 << 20


def counters():
    # Darwin rusage_info_v2 ends with two byte counters after the UUID
    # and sixteen uint64 fields. Sample in the timed worker only.
    raw = (ct.c_uint64 * 20)()
    if LIBC.proc_pid_rusage(os.getpid(), 2, ct.byref(raw)):
        raise OSError(ct.get_errno(), "proc_pid_rusage")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, raw[-2], raw[-1]


def inputs(root, native):
    if native:
        yield root / "partition/.partition.lock"
        yield root / "graphs/.graphs.lock"
        yield root / "partition/manifest.json"
        yield root / "graphs/manifest.json"
    for j in range(C):
        base = f"c{j:05}"
        yield (root / "partition" if native else root) / f"shards/{base}.ids.bin"
        for ext in ("idx.i64", "dist.f32") if native else ("idx.npy", "dist.npy"):
            yield root / f"graphs/{base}.{ext}"


def pynn(root, out, limit):
    from pynndescent.out_of_core import _Source, _merge_sources

    idx = np.lib.format.open_memmap(out / "merged_idx.npy", mode="w+", dtype="i4", shape=(N, K))
    dist = np.lib.format.open_memmap(out / "merged_dist.npy", mode="w+", dtype="f4", shape=(N, K))
    sources = [
        _Source(
            str(root / f"shards/c{j:05}.ids.bin"),
            str(root / f"graphs/c{j:05}.idx.npy"),
            str(root / f"graphs/c{j:05}.dist.npy"),
        )
        for j in range(C)
    ]
    _merge_sources(sources, N, K, idx, dist, limit)
    del idx, dist
    return dict(range_rows=limit, ranges_written=(N + limit - 1) // limit)


def worker(case, root, out, limit):
    native = case.startswith("native")
    if native:
        from rinnd_ooc import merge_shard_graphs
    else:
        import numba
        from pynndescent.out_of_core import _push_rows, make_heap, deheap_sort

        numba.set_num_threads(8)
        # Compile the exact signatures before measuring. Keep the real input cold.
        ii, dd, _ = make_heap(64, K)
        _push_rows(dd, ii, np.arange(64, dtype="i8"), np.zeros_like(ii), np.ones_like(dd))
        deheap_sort(ii, dd)
    cache = residency(inputs(root, native))
    before = counters()
    t = time.perf_counter()
    if native:

        def stop(done, total):
            if done >= 3 * limit:
                os._exit(73)

        stats = merge_shard_graphs(
            root / "partition",
            root / "graphs",
            out,
            memory_budget_bytes=(8 if case == "native-small" else 64) * MIB,
            threads=8,
            range_rows=limit if case in ("native-stop", "native-frequent") else None,
            progress=stop if case == "native-stop" else None,
        )
    else:
        stats = pynn(root, out, limit)
    seconds = time.perf_counter() - t
    after = counters()
    print(
        json.dumps(
            dict(
                case=case,
                seconds=seconds,
                start_peak_rss=before[0],
                peak_rss=after[0],
                disk_read=after[1] - before[1],
                disk_written=after[2] - before[2],
                **cache,
                **stats,
            )
        )
    )


def prepare(fixture, native, converted):
    from rinnd_ooc import partition, build_shard_graphs

    source = fixture / "train.f32"
    b1 = partition(
        source,
        native / "partition",
        dim=DIM,
        spill=3,
        sample_size=100_000,
        threads=8,
        cap_rows=130_000,
        memory_budget_bytes=64 * MIB,
        ids_only=True,
        seed=42,
    )
    b2 = build_shard_graphs(
        native / "partition",
        native / "graphs",
        source=source,
        dim=DIM,
        n_neighbors=K,
        build_width=60,
        threads=8,
        max_shard_rows=130_000,
    )
    config = json.loads((fixture / "pynn/config.json").read_bytes())
    assert b1["data_sha256"] == config["data_digest"]
    assert (
        config["n_rows"],
        config["n_neighbors"],
        config["n_clusters"],
        config["spill"],
        config["random_state"],
        config["build_width"],
        config["metric"],
    ) == (N, K, C, 3, 42, 60, "sqeuclidean")
    assert b2["rows"] == N and len(b2["shards"]) == C
    (converted / "graphs").mkdir(parents=True)
    digest = hashlib.sha256()
    for j in range(C):
        ids = f"shards/c{j:05}.ids.bin"
        clone(native / "partition" / ids, converted / ids)
        base = f"graphs/c{j:05}"
        idx = np.fromfile(native / (base + ".idx.i64"), "<i8").reshape(-1, K)
        dist = np.fromfile(native / (base + ".dist.f32"), "<f4").reshape(-1, K)
        digest.update(idx)
        digest.update(dist)
        assert (idx >= 0).all() and (idx < N).all()
        np.save(converted / (base + ".idx.npy"), idx.astype("<i4"))
        np.save(converted / (base + ".dist.npy"), dist)
    reference = Path(__file__).with_name("ooc_shard_graphs_results.jsonl")
    assert digest.hexdigest() == json.loads(reference.read_text().splitlines()[0])["graph_sha256"]


def truth(fixture):
    """Blocked exhaustive FP64 squared L2. Use the 1,000 B1 training probes."""
    train = np.memmap(fixture / "train.f32", dtype="<f4", mode="r", shape=(N, DIM))
    probes = np.sort(np.random.default_rng(2026).choice(N, 1000, replace=False))
    queries = train[probes].astype("d")
    best = np.full((len(probes), K + 1), np.inf)
    for start in range(0, N, 8192):
        rows = train[start : start + 8192].astype("d")
        scores = queries @ rows.T
        scores *= -2
        scores += np.einsum("ij,ij->i", rows, rows)
        mask = (probes >= start) & (probes < start + len(rows))
        scores[mask, probes[mask] - start] = np.inf
        scores.partition(K, axis=1)
        both = np.hstack((best, scores[:, : K + 1]))
        both.partition(K, axis=1)
        best = both[:, : K + 1].copy()
    best.sort(axis=1)
    best += np.einsum("ij,ij->i", queries, queries)[:, None]
    return train, probes, queries, best


def arrays(root, native):
    if native:
        return tuple(
            np.memmap(root / path, mode="r", shape=(N, K), dtype=t)
            for path, t in (("indices.i64", "<i8"), ("distances.f32", "<f4"))
        )
    return tuple(np.load(root / f"merged_{kind}.npy", mmap_mode="r") for kind in ("idx", "dist"))


def check(out, native, ground, reference=None):
    idx, dist = arrays(out, native)
    assert idx.shape == dist.shape == (N, K)
    train, probes, queries, best = ground
    if native:
        state = json.loads((out / "manifest.json").read_text())["state"]
        assert state["rows_written"] == N and state["missing_neighbors"] == 0
        assert (
            zlib.crc32(idx) == state["indices_crc32"]
            and zlib.crc32(dist) == state["distances_crc32"]
        )
    if reference is not None:
        ri, rd = reference
    mismatched_sets = 0
    for a in range(0, N, 8192):
        ii = idx[a : a + 8192]
        dd = dist[a : a + 8192]
        assert (
            (ii >= 0).all() and (ii < N).all() and (ii != np.arange(a, a + len(ii))[:, None]).all()
        )
        ordered = np.sort(ii, axis=1)
        assert (np.diff(ordered, axis=1) > 0).all()
        assert np.isfinite(dd).all() and (dd >= 0).all() and (np.diff(dd, axis=1) >= 0).all()
        if reference is not None:
            assert np.array_equal(dd, rd[a : a + len(ii)])
            # When ties at the cutoff are resolved differently, all
            # (distance, ID) pairs strictly below it must still coincide.
            below = dd < dd[:, -1:]
            left = np.where(below, ii, -1)
            right = np.where(below, ri[a : a + len(ii)], -1)
            assert np.array_equal(
                np.take_along_axis(left, np.lexsort((left, dd)), axis=1),
                np.take_along_axis(right, np.lexsort((right, dd)), axis=1),
            )
            mismatched_sets += int(
                (ordered != np.sort(ri[a : a + len(ii)], axis=1)).any(axis=1).sum()
            )
    result = {
        "graph_sha256": hashlib.sha256(idx).hexdigest(),
        "dist_sha256": hashlib.sha256(dist).hexdigest(),
    }
    if reference is not None:
        result["different_top30_sets"] = mismatched_sets
    for k in (10, 30):
        delta = queries[:, None, :] - train[idx[probes, :k]]
        actual = np.einsum("ijk,ijk->ij", delta, delta)
        np.testing.assert_allclose(actual, dist[probes, :k], atol=1e-5, rtol=2e-5)
        hits = (actual <= best[:, k - 1, None] + 1e-12).sum()
        result[f"hits_{k}"] = int(hits)
        result[f"recall_{k}"] = float(hits / (k * len(probes)))
        result[f"ties_{k}"] = int((np.abs(best[:, k - 1] - best[:, k]) <= 1e-12).sum())
    return result


def launch(case, root, out, limit):
    return [sys.executable, __file__, "--worker", case, str(root), str(out), str(limit)]


def main():
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if sys.platform != "darwin" or not __debug__:
        parser.error("requires macOS/APFS and Python with assertions enabled")
    fixture = args.fixture.resolve()
    native = fixture / "b3"
    with tempfile.TemporaryDirectory(dir=fixture) as tmp:
        tmp = Path(tmp)
        converted = tmp / "converted"
        prepare(fixture, native, converted)
        ground = truth(fixture)
        py_reference = arrays(fixture / "pynn", False)
        # Kill the worker after three committed ranges. Leave a partial
        # write in both output files, then resume at a different budget.
        recovery = tmp / "restart"
        code = subprocess.run(launch("native-stop", native, recovery, 32768)).returncode
        assert code == 73, code
        for file in ("indices.i64", "distances.f32"):
            with (recovery / file).open("ab") as f:
                f.write(b"uncommitted tail")
        resumed = json.loads(subprocess.check_output(launch("native-small", native, recovery, 0)))
        assert resumed["resumed_rows"] == 3 * 32768
        recovered = check(recovery, True, ground)
        print(
            json.dumps(
                {**resumed, **recovered, "case": "resume", "cache": "uncontrolled"}, sort_keys=True
            ),
            flush=True,
        )
        reference = arrays(recovery, True)
        print("recovery", resumed["resumed_rows"], recovered, file=sys.stderr, flush=True)
        cases = ["native", "pynn", "pynn-native", "pynn-bounded"]
        known = {}
        matched_range = None
        for trial in range(args.repeats):
            for cache in ("warm", "cold") if trial % 2 == 0 else ("cold", "warm"):
                order = cases[trial % 4 :] + cases[: trial % 4]
                if cache == "cold":
                    order = order[::-1]
                order += ["native-small", "native-frequent"]
                for case in order:
                    is_native = case.startswith("native")
                    root = (
                        native if is_native else (fixture / "pynn" if case == "pynn" else converted)
                    )
                    with tempfile.TemporaryDirectory(dir=tmp) as temp:
                        temp = Path(temp)
                        if cache == "cold":
                            for path in inputs(root, is_native):
                                clone(path, temp / "inputs" / path.relative_to(root))
                            root = temp / "inputs"
                        paths = list(inputs(root, is_native))
                        state = stage(paths, warm=cache == "warm")
                        out = temp / "out"
                        out.mkdir()
                        limit = (
                            matched_range
                            if case in ("pynn-bounded", "native-frequent")
                            else 1 << 20
                        )
                        result = json.loads(subprocess.check_output(launch(case, root, out, limit)))
                        assert result["resident_pages"] == state["resident_pages"]
                        size = sum(p.stat().st_size for p in paths)
                        if cache == "cold":
                            assert result["disk_read"] >= size * 0.99
                        if case == "native":
                            matched_range = result["range_rows"]
                        hashes = tuple(
                            hashlib.sha256(a).hexdigest() for a in arrays(out, is_native)
                        )
                        if case not in known:
                            control = py_reference if case == "pynn" else reference
                            known[case] = check(out, is_native, ground, control)
                        stats = known[case]
                        assert hashes == (stats["graph_sha256"], stats["dist_sha256"])
                        if is_native:
                            assert stats == dict(recovered, different_top30_sets=0)
                            assert result["resumed_rows"] == 0
                        result.update(
                            cache=cache,
                            trial=trial,
                            input_bytes=size,
                            output_bytes=sum(f.stat().st_size for f in out.iterdir()),
                            **stats,
                        )
                        print(json.dumps(result, sort_keys=True), flush=True)
                        print(
                            trial,
                            cache,
                            case,
                            round(result["seconds"], 4),
                            round(result["peak_rss"] / MIB, 1),
                            result["hits_30"],
                            file=sys.stderr,
                            flush=True,
                        )


if __name__ == "__main__":
    main()
