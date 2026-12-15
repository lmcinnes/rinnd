"""Derive L2 workloads from raw VIBE train/test rows, replacing all query labels."""
import argparse
from pathlib import Path

import h5py
import numpy as np


def reference(x, q, k=100, block=32):
    """Exhaustive FP64 Euclidean search. Vector norms are kept as supplied."""
    train = x.astype(np.float64)
    norm = np.einsum("ij,ij->i", train, train)
    for start in range(0, len(q), block):
        batch = q[start:start+block].astype(np.float64)
        squared = batch @ train.T
        squared *= -2
        squared += norm
        squared += np.einsum("ij,ij->i", batch, batch)[:, None]
        ids = np.argpartition(squared, k-1, axis=1)[:, :k].copy()
        values = np.take_along_axis(squared, ids, axis=1)
        order = values.argsort(axis=1)
        ids = np.take_along_axis(ids, order, axis=1)
        d = np.linalg.norm(batch[:, None, :] - train[ids], axis=2)
        if not np.allclose(d**2, np.take_along_axis(values, order, axis=1), atol=1e-8):
            raise ValueError("L2 reference mismatch")
        yield start, ids, d


def make(source, dimension, output):
    with h5py.File(source) as f:
        if not 1 <= dimension <= f["train"].shape[1]:
            raise ValueError("invalid prefix width")
        x = np.ascontiguousarray(f["train"][:, :dimension], dtype=np.float32)
        q = np.ascontiguousarray(f["test"][:, :dimension], dtype=np.float32)
    with h5py.File(output, "x") as f:
        f.attrs["distance"] = "euclidean"
        f.attrs["derived_from"] = source.name
        f["train"] = x
        f["test"] = q
        dst = f.create_dataset("distances", (len(q), 100), dtype="f8")
        rows = f.create_dataset("neighbors", (len(q), 100), dtype="i4")
        for first, ids, distances in reference(x, q):
            rows[first:first+len(ids)] = ids
            dst[first:first+len(ids)] = distances


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dimension", type=int)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    make(args.source, args.dimension, args.output)
