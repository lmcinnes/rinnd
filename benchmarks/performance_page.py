"""Benchmarks for the documentation's performance page: RINND vs PyNNDescent.

For each dataset, both libraries build an index with default parameters on
eight threads (index construction, then ``prepare()``), and are then queried in
batches, also on eight threads: plain float32 indexes over a range of
``epsilon``, and ``sq4`` quantized indexes over a range of candidate widths.
Query throughput is timed over the test queries repeated ten times; recall is
measured against the exact ten nearest neighbors. Results are written as JSON
lines.

Usage::

    NUMBA_NUM_THREADS=8 taskset -c 0-7 \\
        python benchmarks/performance_page.py results.jsonl yahoo-minilm-384-normalized ...

Datasets are VIBE HDF5 files in the current directory.
"""
import json
import sys
import time

import h5py
import numpy as np
import numba
import pynndescent
import rinnd

THREADS = 8
EPSILONS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)
WIDTHS = (20, 30, 40, 60, 80, 120, 160)
METRICS = {"normalized": "euclidean", "euclidean": "euclidean", "cosine": "cosine", "any": "euclidean"}


def recall(neighbors, true_neighbors):
    k = neighbors.shape[1]
    return float(
        np.mean([np.intersect1d(found, true[:k]).size / k for found, true in zip(neighbors, true_neighbors)])
    )


def timed(function):
    start = time.perf_counter()
    result = function()
    return result, time.perf_counter() - start


def build(library, train, metric, quantization):
    if library == "rinnd":
        kwargs = dict(metric=metric, n_jobs=THREADS, random_state=42)
        if metric == "cosine":
            kwargs["normalize"] = True
        if quantization:
            kwargs["quantization"] = quantization
        index, build_seconds = timed(lambda: rinnd.RINND(train, **kwargs))
    else:
        kwargs = dict(metric=metric, n_jobs=THREADS, random_state=42)
        if quantization:
            kwargs["quantization"] = quantization
        index, build_seconds = timed(lambda: pynndescent.NNDescent(train, **kwargs))
    _, prepare_seconds = timed(index.prepare)
    return index, build_seconds, prepare_seconds


def query_curve(library, index, test, true_neighbors, quantization):
    points = []
    repeated = np.tile(test, (10, 1))
    if quantization:
        settings = [dict(epsilon=0.0, candidate_width=width, rerank_width=width) for width in WIDTHS]
    else:
        settings = [dict(epsilon=epsilon) for epsilon in EPSILONS]
    for setting in settings:
        if library == "rinnd" and quantization:
            search = lambda queries: index.query_quantized(queries, k=10, **setting)
        else:
            search = lambda queries: index.query(queries, k=10, **setting)
        neighbors, _ = search(test)  # also warms up (compiles PyNNDescent's search)
        _, seconds = timed(lambda: search(repeated))
        points.append(
            {**setting, "qps": len(repeated) / seconds, "recall": recall(np.asarray(neighbors), true_neighbors)}
        )
    return points


def main():
    output, names = sys.argv[1], sys.argv[2:]
    # compile PyNNDescent's build routines before timing anything
    warm = np.random.default_rng(0).normal(size=(5000, 32)).astype(np.float32)
    for metric in ("euclidean", "cosine"):
        for quantization in (None, "sq4"):
            index = pynndescent.NNDescent(warm, metric=metric, quantization=quantization)
            index.prepare()
            index.query(warm[:10])
    with open(output, "a") as log:
        for name in names:
            with h5py.File(f"{name}.hdf5", "r") as hdf5_file:
                train = hdf5_file["train"][:]
                test = hdf5_file["test"][:]
                true_neighbors = hdf5_file["neighbors"][:]
                metric = METRICS[hdf5_file.attrs["distance"]]
            for quantization in (None, "sq4"):
                for library in ("rinnd", "pynndescent"):
                    index, build_seconds, prepare_seconds = build(library, train, metric, quantization)
                    record = {
                        "dataset": name,
                        "library": library,
                        "quantization": quantization,
                        "metric": metric,
                        "build_seconds": build_seconds,
                        "prepare_seconds": prepare_seconds,
                        "curve": query_curve(library, index, test, true_neighbors, quantization),
                    }
                    if library == "rinnd" and not quantization:
                        graph_index = rinnd.RINND(
                            train, metric=metric, normalize=(metric == "cosine"), n_jobs=THREADS,
                            random_state=42, graph_only=True,
                        )
                        record["graph_build_seconds"] = graph_index.build_stats["total_seconds"]
                        del graph_index
                    del index
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    print(name, library, quantization, f"build {build_seconds:.1f}s prepare {prepare_seconds:.1f}s",
                          [(round(p["qps"]), round(p["recall"], 3)) for p in record["curve"]], flush=True)


if __name__ == "__main__":
    main()
