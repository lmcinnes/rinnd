"""Replay VIBE's quantized IP query grid on one adapted 30-neighbor graph.

Based on https://github.com/vector-index-bench/vibe/tree/main/vibe/algorithms/rinnd
(config.yml and module.py). Requires the bench-internals extension for replay.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import rinnd

from mips_bounds import timing
from progressive_vibe import fingerprint, query_hits, training_reference
from vibe_mips import graph_check, read_split


def grid():
    widths = (100, 120, 150, 200, 300, 400, 600, 800, 1200)
    for epsilon, choices in [(0, widths[1:3]), (0.002, widths), (0.005, widths[1:]),
                             (0.0075, widths[1:3]), (0.01, widths[2:])]:
        for width in choices:
            yield f"graph:{epsilon}", width


def trials(dataset):
    # Probe the coefficients from the unadapted graph study, around
    # both 0.005 and 0.01. These rules are outside the VIBE grid.
    if dataset == "yi-128-ip":
        spread, norm = 2.1, 0.0115
    elif dataset == "llama-128-ip":
        spread, norm = 3.75, 0.01125
    else:
        return
    for width in (150, 200):
        for fraction in (0.5, 1):
            yield f"spread:{fraction*spread}", width
            yield f"norm:{fraction*norm}", width


def settings_for(dataset, compact):
    if compact:
        return [(rule, w) for rule, w in grid() if w in (150, 200)]
    return list(grid()) + list(trials(dataset))


def run(path, cache, reverse, build, compact):
    x, q, d = read_split(path)
    with h5py.File(path) as f:
        learn = np.ascontiguousarray(f["learn"], dtype=np.float32)
        neighbors = np.ascontiguousarray(f["learn_neighbors"], dtype=np.int32)
    sample, truth = training_reference(x, "ip", 30, 4096, 100499, cache)
    print(time.ctime(), path.stem, "building", file=sys.stderr, flush=True)
    start = time.perf_counter()
    index = rinnd.RINND(x, metric="mips", n_neighbors=30, pruning_degree_multiplier=1.5,
                        diversify_prob=1.0, random_state=42, n_jobs=1, quantization="sq8",
                        rerank_precision="float16", query_sample=learn, query_neighbors=neighbors,
                        progressive_build=build)
    index.prepare()
    wall = time.perf_counter() - start
    graph = graph_check(index, sample, truth)
    print(time.ctime(), "built", round(wall, 3), graph["graph_recall"], file=sys.stderr, flush=True)
    data = dict(dataset=path.stem, seed=42, jobs=1, wall=wall, **graph, compact=compact,
                build=build, centered=os.environ.get("RINND_CENTER_SQ8") == "1",
                build_bits=index.build_stats["progressive_bits"],
                reference_sha256=fingerprint(sample, truth), train_sha256=fingerprint(x),
                test_sha256=fingerprint(q, d[:, 99]), learn_sha256=fingerprint(learn, neighbors),
                records=[])
    settings = settings_for(path.stem, compact)
    np.random.default_rng(20261214).shuffle(settings)
    for bits in ([4, 8] if reverse else [8, 4]):
        index._replay_mips_search(bits, 0)
        for spec, width in settings:
            ids, work, ns = timing(index, q, 100, spec, width)
            if ids.shape != (len(q), 100) or ids.min() < -1 or ids.max() >= len(x):
                raise ValueError("invalid result shape or ID")
            ordered = np.sort(ids, axis=1)
            if np.any((ordered[:, 1:] >= 0) & (np.diff(ordered, axis=1) == 0)):
                raise ValueError("duplicate query result")
            hits = query_hits(x, q, ids, d[:, 99], "ip")
            print(time.strftime("%T"), path.stem, bits, spec, width, round(np.mean(hits), 3),
                  round(np.mean(ns)/1e3, 1), file=sys.stderr, flush=True)
            data["records"].append(dict(bits=bits, spec=spec, width=width, hits=hits,
                                        missing=int((ids < 0).sum()), calls_ns=ns,
                                        work=work.tolist(), query_sha256=fingerprint(ids)))
        settings.reverse()
    if graph != graph_check(index, sample, truth):
        raise ValueError("graph or tree changed")
    return data


def summarize(data):
    expected = set(settings_for(data["dataset"], data.get("compact", False)))
    for bits in (4, 8):
        rows = [r for r in data["records"] if r["bits"] == bits]
        if len(rows) != len(expected) or {(r["spec"], r["width"]) for r in rows} != expected:
            raise ValueError("incomplete or duplicate query grid")
        for row in rows:
            us = np.asarray(row["calls_ns"]) / 1e3
            hits = np.asarray(row["hits"])
            work = np.asarray(row["work"])
            if (us.shape != hits.shape or hits.shape != (1000,) or work.shape != (1000, 3)
                    or np.any(us <= 0) or hits.min() < 0 or hits.max() > 100):
                raise ValueError("invalid measurement")
            yield dict(dataset=data["dataset"], build=data.get("build", "auto"),
                       centered=data.get("centered", False), bits=bits, width=row["width"], spec=row["spec"],
                       vibe=(row["spec"], row["width"]) in set(grid()), recall=hits.mean(),
                       mean_us=us.mean(), p95_us=np.percentile(us, 95), p99_us=np.percentile(us, 99),
                       expanded=work[:, 0].mean(), scored=work[:, 1].mean(), missing=row["missing"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--truth-cache", type=Path)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--build", choices=["auto", "sq8"], default="auto")
    parser.add_argument("--compact", action="store_true", help="VIBE widths 150 and 200 only")
    args = parser.parse_args()
    if args.summary:
        results = []
        for path in args.paths:
            with path.open() as f:
                for item in map(json.loads, f):
                    results.extend(summarize(item))
        writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    else:
        for i, path in enumerate(args.paths):
            print(json.dumps(run(path, args.truth_cache, i % 2, args.build, args.compact)), flush=True)
