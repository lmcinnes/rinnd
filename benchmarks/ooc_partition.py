"""Compare local CCNews partitioning only, stopping before per-shard NN-Descent."""

import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np


class PartitionDone(Exception):
    pass


class StopBeforeGraph:
    """PyNNDescent e8db8ee calls executor.map first at phase 3."""

    def map(self, task, active):
        raise PartitionDone


def reference(data, output, seed):
    from pynndescent.out_of_core import build_knn_graph

    try:
        build_knn_graph(
            data,
            work_dir=str(output),
            executor=StopBeforeGraph(),
            n_neighbors=30,
            include_self=False,
            metric="sqeuclidean",
            memory_budget_rows=130_000,
            n_clusters=16,
            spill=3,
            build_width=60,
            sample_size=100_000,
            preflight_queries=0,
            random_state=seed,
            n_jobs=8,
        )
    except PartitionDone:
        assert (output / "phase2b.done").exists()
        assert not (output / "phase3.done").exists()
        return
    raise AssertionError("unexpected PyNNDescent phase sequence")


def peak_mib():
    scale = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale / 2**20


def measure(args, shape):
    path, out = args.fixture / "train.f32", args.work
    if args.worker == "pynn":
        import numba

        numba.set_num_threads(8)
        # Compile the actual phase kernels before measuring PyNNDescent.
        with tempfile.TemporaryDirectory(dir=out.parent) as warm:
            reference(np.random.default_rng(5).normal(size=(2048, 32)).astype("f"), Path(warm), 5)
        train = np.memmap(path, mode="r", dtype="<f4", shape=shape)
    else:
        import rinnd.ooc

        if args.worker == "native-mmap":
            train = np.memmap(path, mode="r", dtype="<f4", shape=shape)

    baseline = peak_mib()
    start = time.perf_counter()
    if args.worker == "pynn":
        reference(train, out, args.seed)
        report = {}
    else:
        mapped = args.worker == "native-mmap"
        report = rinnd.ooc.partition(
            train if mapped else path,
            out,
            dim=None if mapped else shape[1],
            metric="sqeuclidean",
            cap_rows=130_000,
            spill=3,
            sample_size=100_000,
            seed=args.seed,
            threads=8,
            memory_budget_bytes=args.mib << 20,
        )
    elapsed = time.perf_counter() - start
    rss = peak_mib()
    if args.worker == "pynn":
        config = json.loads((out / "config.json").read_text())
        report.update(
            data_sha256=config["data_digest"],
            n_clusters=config["n_clusters"],
            cluster_sizes=np.load(out / "cluster_sizes.npy").tolist(),
        )
    report.update(
        engine=args.worker,
        seed=args.seed,
        wall_s=elapsed,
        peak_mib=rss,
        pre_run_peak_mib=baseline,
        output_bytes=sum(f.stat().st_size for f in out.rglob("*") if f.is_file()),
    )
    if args.worker != "pynn":
        report["budget_mib"] = args.mib
    print(json.dumps(report))


def exact_train(train):
    """Exhaustive blocked FP32 squared-L2, excluding the sampled rows themselves."""
    probes = np.sort(np.random.default_rng(2026).choice(len(train), 1000, replace=False))
    queries = np.asarray(train[probes])
    values = np.full((len(probes), 30), np.inf, dtype="f")
    ids = np.full(values.shape, -1, dtype="i")
    for start in range(0, len(train), 8192):
        block = train[start : start + 8192]
        # ||q||^2 is constant within a query.
        scores = queries @ block.T
        scores *= -2
        scores += np.einsum("ij,ij->i", block, block)
        mask = (probes >= start) & (probes < start + len(block))
        scores[mask, probes[mask] - start] = np.inf
        idx = np.argpartition(scores, 29, axis=1)[:, :30]
        both = np.hstack((values, np.take_along_axis(scores, idx, axis=1)))
        order = np.argsort(both, axis=1, kind="stable")[:, :30]
        ids = np.take_along_axis(np.hstack((ids, idx + start)), order, axis=1)
        values = np.take_along_axis(both, order, axis=1)
    assert (ids >= 0).all() and (ids != probes[:, None]).all()
    return probes, ids


def shared(a, b):
    return (a[:, None, :, None] == b[:, :, None, :]).any(axis=(2, 3)).mean()


def check(out, report, train, probes, neighbors, queries, truth):
    n, dim = train.shape
    if report["engine"] == "pynn":
        labels, centers, offsets = [
            np.load(out / (name + ".npy")) for name in ("labels", "centroids", "offsets")
        ]
    else:
        labels = np.fromfile(out / "labels.u32", "<u4").reshape(n, 3)
        centers = np.fromfile(out / "centroids.f32", "<f4").reshape(16, dim)
        offsets = np.fromfile(out / "offsets.f32", "<f4")
    sizes = np.asarray(report["cluster_sizes"])
    assert len(sizes) == report["n_clusters"] == 16 and sizes.sum() == 3 * n
    assert labels.shape == (n, 3) and ((labels >= 0) & (labels < 16)).all()
    assert (np.diff(np.sort(labels, axis=1), axis=1) > 0).all()
    # Verify the complete ordered membership and all replicated FP32 rows
    # outside the timing/RSS window. Reuse this digest after a killed worker.
    import hashlib

    digest = hashlib.sha256()
    for array in (centers, offsets, labels):
        digest.update(array.tobytes())
    for j, size in enumerate(sizes):
        prefix = out / "shards" / f"c{j:05}"
        ids = np.fromfile(prefix.with_suffix(".ids.bin"), "<i8")
        assert len(ids) == size
        np.testing.assert_array_equal(ids, np.flatnonzero((labels == j).any(axis=1)))
        digest.update(ids)
        path = prefix.with_suffix(".vecs.bin")
        assert path.stat().st_size == size * dim * 4
        with path.open("rb") as file:
            for start in range(0, len(ids), 4096):
                block = ids[start : start + 4096]
                data = file.read(len(block) * dim * 4)
                assert data == train[block].tobytes()
                digest.update(data)
    costs = -2 * (queries @ centers.T) + np.einsum("ij,ij->i", centers, centers) + offsets
    routed = np.argsort(costs, axis=1, kind="stable")[:, :3]
    report.update(
        min_rows=int(sizes.min()),
        max_rows=int(sizes.max()),
        cv=sizes.std() / sizes.mean(),
        train_shared_10=shared(labels[probes], labels[neighbors[:, :10]]),
        train_shared_30=shared(labels[probes], labels[neighbors]),
        query_1_10=shared(routed[:, :1], labels[truth]),
        query_3_10=shared(routed, labels[truth]),
        partition_sha256=digest.hexdigest(),
    )


def run(args, shape):
    train = np.memmap(args.fixture / "train.f32", dtype="<f4", mode="r", shape=shape)
    probes, neighbors = exact_train(train)
    queries = np.fromfile(args.fixture / "queries.f32", "<f4").reshape(-1, shape[1])[300:]
    truth = np.fromfile(args.fixture / "truth.i32", "<i4").reshape(-1, 10)[300:]
    env = os.environ.copy()
    for name in (
        "NUMBA_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        env[name] = "8"
    expected = None
    fingerprints = {}
    cases = []
    for i, seed in enumerate(args.seeds):
        engines = ["native", "pynn", "native-mmap"]
        if args.baseline:
            engines.append("baseline")
        shift = i % len(engines)
        engines = engines[shift:] + engines[:shift]
        cases.extend((engine, seed, 64, False) for engine in engines)
    cases.append(("native", args.seeds[0], 32, False))
    if args.interrupt:
        cases.append(("native", args.seeds[0], 64, True))
    for engine, seed, mib, interrupt in cases:
        with tempfile.TemporaryDirectory(dir=args.fixture, prefix="partition-") as tmp:
            out = Path(tmp) / "build"
            case_env = env.copy()
            if engine == "baseline":
                case_env["PYTHONPATH"] = os.pathsep.join(
                    [str(args.baseline.resolve()), env.get("PYTHONPATH", "")]
                )
            cmd = [
                sys.executable,
                __file__,
                str(args.fixture),
                "--worker",
                "native" if engine == "baseline" else engine,
                "--work",
                str(out),
                "--seed",
                str(seed),
                "--mib",
                str(mib),
            ]
            if interrupt:
                marker = out / "manifest.json"
                with subprocess.Popen(cmd, env=case_env) as proc:
                    while proc.poll() is None:
                        if marker.exists():
                            done = json.loads(marker.read_text())["state"]["rows_written"]
                            if shape[0] // 3 <= done < shape[0]:
                                proc.kill()
                                break
                        time.sleep(0.005)
                    assert proc.wait() < 0, "worker did not stop during shard writes"
            report = json.loads(
                subprocess.check_output(cmd, env=case_env, text=True).splitlines()[-1]
            )
            report["engine"] = engine
            check(out, report, train, probes, neighbors, queries, truth)
            expected = expected or report["data_sha256"]
            assert report["data_sha256"] == expected
            if engine != "pynn":
                assert report["workspace_bytes"] <= mib << 20 and report["max_rows"] <= 130_000
                assert (
                    fingerprints.setdefault(seed, report["partition_sha256"])
                    == report["partition_sha256"]
                )
                assert bool(report["resumed_rows"]) == interrupt
            print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--interrupt", action="store_true")
    parser.add_argument(
        "--baseline",
        type=Path,
        help="directory containing a previously installed rinnd package (with rinnd.ooc) for paired file runs",
    )
    parser.add_argument(
        "--worker", choices=["native", "native-mmap", "pynn"], help=argparse.SUPPRESS
    )
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--work", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mib", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.baseline and not (args.baseline / "rinnd" / "ooc").is_dir():
        parser.error("--baseline must contain the rinnd package with rinnd.ooc")
    n, dim, _, _ = map(int, (args.fixture / "shape.txt").read_text().split())
    (measure if args.worker else run)(args, (n, dim))
