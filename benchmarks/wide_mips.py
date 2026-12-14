"""Time one fresh wide VIBE MIPS index with the bench-internals extension.

Use a label-free sample of the official learn queries for calibration.
Score all official test queries for every method.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import rinnd

from build_comparison import peak_bytes
from mips_bounds import timing
from progressive_vibe import fingerprint, query_hits, training_reference
from vibe_mips import graph_check, read_split


# Subset of vibe_mips_grid.grid(). Both beam and rerank width vary together.
SETTINGS = (("graph:0.002", 120), ("graph:0.005", 150), ("graph:0.005", 200),
            ("graph:0.01", 200), ("graph:0.005", 400), ("graph:0.01", 400))


def calibration(path, sample, test):
    if sample is None:
        # Reading 32 equally spaced blocks also works over HTTP byte ranges.
        with h5py.File(path) as f:
            learn = f["learn"]
            if len(learn) < 4096:
                raise ValueError("expected at least 4096 learn queries")
            centers = [(2*i+1)*len(learn)//64 for i in range(32)]
            rows = np.concatenate([learn[c-64:c+64] for c in centers])
    else:
        rows = np.load(sample, allow_pickle=False)
    if rows.shape != (4096, test.shape[1]) or rows.dtype != np.float32 or not np.isfinite(rows).all():
        raise ValueError("invalid calibration sample")
    # Compare hashes to avoid another full copy of the sample before measuring RSS.
    if set(map(fingerprint, rows)).intersection(map(fingerprint, test)):
        raise ValueError("duplicate query across calibration and evaluation")
    return rows


def calibration_options(queries):
    # The query_sample binding requires a neighbor matrix. Both uses of
    # those labels are disabled, leaving the ordinary graph and hub tree.
    return dict(query_sample=queries,
                query_neighbors=np.full((len(queries), 1), -1, dtype=np.int32),
                query_sample_options={"edges": 0, "tree_leaf_size": 0})


def log(*args):
    print(time.strftime("%T"), *args, file=sys.stderr, flush=True)


def measure(index, x, q, thresholds, fit, settings):
    rows = []
    for spec, width in settings:
        ids, work, ns = timing(index, q, 100, spec, width)
        if (ids.shape != (len(q), 100) or ids.min() < 0 or ids.max() >= len(x)
                or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)):
            raise ValueError("invalid, short or duplicate result")
        hits = query_hits(x, q, ids, thresholds, "ip")
        rows.append(dict(fit=fit, spec=spec, width=width, hits=hits, ns=ns,
                         work=work.tolist(), query_sha256=fingerprint(ids)))
        log(fit, spec, width, round(np.mean(hits), 4), round(np.mean(ns)/1000, 1))
    return rows


def run(args):
    x, q, distances = read_split(args.dataset)
    thresholds = distances[:, 99]
    fitted = args.arm == "aware"
    learn = calibration(args.dataset, args.learn, q) if fitted else None
    opts = calibration_options(learn) if fitted else {}
    os.environ["RINND_CENTER_SQ8"] = "0"
    os.environ["RINND_MIPS_SQ4_FIT"] = str(int(fitted))
    log(args.dataset.stem, args.seed, args.arm, "building")
    start = time.perf_counter()
    index = rinnd.RINND(x, metric="mips", n_neighbors=30, n_jobs=args.jobs,
                        random_state=args.seed, progressive_build="auto",
                        quantization="sq4" if fitted else args.arm,
                        rerank_precision="float16", **opts)
    index.prepare()
    wall = time.perf_counter() - start
    peak = peak_bytes()
    stats = index.build_stats
    if stats["progressive_bits"] != 8:
        raise ValueError("expected automatic SQ8 construction")
    encode = index.storage_info()["encode_seconds"]
    log("built", round(wall, 3), "encode", round(encode, 3), "GiB", round(peak/2**30, 3))
    sample, truth = training_reference(x, "ip", 30, 4096, 100499, args.truth_cache)
    graph = graph_check(index, sample, truth)
    log("graph", round(graph["graph_recall"] * 100, 4), graph["graph_sha256"][:12])
    settings = list(SETTINGS)
    np.random.default_rng(args.seed).shuffle(settings)
    records = measure(index, x, q, thresholds, args.arm, settings)
    if fitted:
        # Check the integrated fit against a refit from externally computed
        # moments. This also catches silent fallback to the stock encoder.
        a = learn.astype(np.float64)
        mu, var = a.mean(0), a.var(0)
        index._refit_mips_sq4(stable=True, moments=(mu.tolist(), (4*var).tolist()), passes=1)
        spec, width = settings[0]
        ids, _, _ = timing(index, q, 100, spec, width)
        if fingerprint(ids) != records[0]["query_sha256"]:
            raise ValueError("integrated and replayed SQ4 rounding disagree")
        # Isolate rounding by retaining the input-ID clipping sample.
        index._refit_mips_sq4(stable=True)
        records.extend(measure(index, x, q, thresholds, "stable",
                               [(s, w) for s, w in settings if w == 200]))
    if graph_check(index, sample, truth) != graph:
        raise ValueError("construction graph, search graph or tree changed")
    return dict(dataset=args.dataset.stem, shape=x.shape, arm=args.arm, seed=args.seed,
                jobs=args.jobs, wall=wall, peak=peak, encode=encode, stats=stats,
                train_sha256=fingerprint(x), test_sha256=fingerprint(q, thresholds),
                reference_sha256=fingerprint(sample, truth), queries=len(q),
                learn_sha256=fingerprint(learn) if fitted else None, records=records, **graph)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--learn", type=Path, help="optional .npy of the 32 learn blocks")
    p.add_argument("--truth-cache", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--arm", required=True, choices=("sq4", "aware", "sq8"))
    print(json.dumps(run(p.parse_args())))
