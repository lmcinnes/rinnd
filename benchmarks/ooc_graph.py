"""Make a PyNNDescent spill graph and a numeric fixture for the Rust rerank benchmark."""

import argparse
import os
from pathlib import Path

import h5py
import numpy as np


def check_truth(directory, shape):
    """Independent check of the dataset's top-ten IDs against an exhaustive scan."""
    train = np.memmap(directory / "train.f32", dtype="<f4", mode="r", shape=shape)
    queries = np.fromfile(directory / "queries.f32", "<f4").reshape(-1, shape[1])
    truth = np.fromfile(directory / "truth.i32", "<i4").reshape(-1, 10)
    # This optional check is for modest fixtures. Keep the score matrix bounded.
    batch = max(1, min(100, 50_000_000 // len(train)))
    for start in range(0, len(queries), batch):
        scores = queries[start : start + batch] @ train.T
        best = np.argpartition(-scores, 9, axis=1)[:, :10]
        np.testing.assert_array_equal(
            np.sort(best, axis=1), np.sort(truth[start : start + batch], axis=1)
        )
    print(f"Verified the top-ten sets for all {len(queries)} queries")


def export(dataset, directory, jobs, verify):
    from pynndescent.out_of_core import build_knn_graph

    directory.mkdir(parents=True, exist_ok=True)
    with h5py.File(dataset, "r") as f:
        if f.attrs["distance"] not in ("normalized", b"normalized"):
            raise ValueError("expected a normalized VIBE dataset")
        train = f["train"]
        n, dim = train.shape
        test = np.asarray(f["test"], dtype="<f4")
        truth = f["neighbors"][:, :10]
        if (
            test.shape != (len(truth), dim)
            or truth.shape != (len(test), 10)
            or not np.all((truth >= 0) & (truth < n))
        ):
            raise ValueError("invalid queries or ground truth")
        if not np.allclose(np.linalg.norm(test, axis=1), 1, atol=1e-5):
            raise ValueError("expected unit query vectors")

        # Unit vectors have the same ranking under squared L2 and cosine.
        # Rust converts the exported squared distances to direct cosine.
        ids, distances, report = build_knn_graph(
            train, work_dir=str(directory / "pynn"), metric="sqeuclidean",
            n_neighbors=30, include_self=False, memory_budget_rows=130_000,
            spill=3, build_width=60, sample_size=100_000, preflight_queries=0,
            random_state=42, n_jobs=jobs, verbose=True, return_report=True,
        )
        print(report)
        # Stable, disjoint calibration and evaluation queries.
        order = np.random.default_rng(42).permutation(len(test))
        test[order].tofile(directory / "queries.f32")
        truth[order].astype("<i4").tofile(directory / "truth.i32")
        ids.astype("<i4", copy=False).tofile(directory / "graph.i32")
        distances.astype("<f4", copy=False).tofile(directory / "graph.f32")
        with (directory / "train.f32").open("wb") as output:
            for start in range(0, n, 8192):
                block = np.asarray(train[start:start + 8192], dtype="<f4")
                if not np.allclose(np.linalg.norm(block, axis=1), 1, atol=1e-5):
                    raise ValueError("expected unit training vectors")
                block.tofile(output)
            output.flush()
            os.fsync(output.fileno())
        if verify:
            check_truth(directory, (n, dim))
        (directory / "shape.txt").write_text(f"{n} {dim} {len(test)} {ids.shape[1]}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--verify", action="store_true", help="verify top-ten IDs by exhaustive search")
    args = parser.parse_args()
    export(args.dataset, args.directory, args.jobs, args.verify)
