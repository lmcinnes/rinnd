"""Paired quantized search experiments on adapted VIBE MIPS graphs.

Use a bench-internals build. Fit on learn only. Reuse the established
200-query tuning and 800-query confirmation partitions across all seeds.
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
from mips_bounds import subset, timing
from progressive_vibe import fingerprint, query_hits, training_reference
from vibe_mips import graph_check, read_split


def model(learn, rank, penalty=4., passes=1, clip=.003, divisor=1.):
    """Mean plus leading covariance factors and a regularized residual diagonal."""
    if (rank not in (1, 2, 4, 8) or rank > min(learn.shape) or penalty < 0
            or divisor <= 0 or not np.isfinite([penalty, divisor]).all()):
        raise ValueError("invalid rank or diagonal penalty")
    a = learn[::max(1, (len(learn)+4095)//4096)].astype(np.float64)
    mu = a.mean(0)
    a -= mu
    variance = np.mean(a*a, axis=0)
    factors = []
    if rank > 1:
        if a.shape[1] <= 512:
            values, vectors = np.linalg.eigh((a.T @ a)/len(a))
            u = vectors[:, 1-rank:] * np.sqrt(np.maximum(0., values[1-rank:]))
        else:
            # Avoid forming a dense covariance matrix on wide inputs.
            # Fit a 24-dimensional subspace with three power iterations.
            omega = np.random.default_rng(7105).normal(size=(a.shape[1], 24))
            q, _ = np.linalg.qr(a @ omega)
            for _ in range(3):
                q, _ = np.linalg.qr(a @ (a.T @ q))
            _, singular, vt = np.linalg.svd(q.T @ a, full_matrices=False)
            u = (vt[:rank-1].T * (singular[:rank-1]/np.sqrt(len(a))))[:, ::-1]
        variance = np.maximum(0., variance - (u*u).sum(1))
        factors = u.T.tolist()
    return dict(stable=True, moments=((mu/divisor).tolist(), (penalty*variance).tolist()),
                passes=passes, clip=clip, factors=factors)


def pilots(learn, x):
    yield "sq4", {}
    yield "stable", dict(stable=True)
    yield "data_mean", model(x, 1)
    for rank in (1, 2, 4, 8):
        for penalty, passes in [(4, 1), (1, 1), (4, 2), (1, 2)]:
            yield f"r{rank}d{penalty}p{passes}", model(learn, rank, penalty, passes)
    yield "sq8", None


def penalties(learn):
    for rank in (1, 4, 8):
        for penalty in (4, 8, 16, 32):
            for clip in (.001, .003, .006):
                yield f"r{rank}d{penalty}c{round(1000*clip)}", model(learn, rank, penalty, clip=clip)


def scales(learn):
    # Relative influence of the mean and principal components. Hold the
    # diagonal fixed while moving the two terms independently.
    for rank in (4, 8):
        for penalty in (1, 2, 4, 8):
            for divisor in (2, 4, 8):
                yield f"r{rank}d{penalty}m{divisor}", model(learn, rank, penalty, divisor=divisor)


def confirm(learn):
    yield "sq4", {}
    yield "mean", model(learn, 1)
    yield "rank4", model(learn, 4, 8, divisor=2.)
    yield "rank8", model(learn, 8, 4, divisor=2.)
    yield "sq8", None


def scan(dataset):
    # Scan around 95% using tuning queries only. Allow both stock epsilon
    # and the existing norm/spread bounds to compete with visit budgets.
    llama = dataset.startswith("llama")
    widths = (120, 135, 150, 175, 200) if llama else (150, 175, 200, 250, 300)
    for eps in (0, .001, .0015, .002, .0025, .003, .004, .005):
        for w in widths:
            yield f"graph:{eps}", w
    for w in widths[::2]:
        for eps in (.0015, .002, .0025, .003, .004):
            yield f"norm:{eps}", w
        for factor in (.5, .75, 1., 1.25, 1.5):
            yield f"spread:{factor}", w
    for batch in (1, 4, 8, 16, 32):
        for limit in ((160, 192, 224, 256, 288, 320, 384) if llama else
                      (256, 320, 384, 448, 512, 640, 768)):
            yield f"visits:{limit}:{batch}", 200 if llama else 300


def refit(idx, kw, batch, reverse):
    # Alternate order for timings. Replay the same query set on each path.
    if kw is None:
        seconds, _ = idx._replay_mips_search(8, 0)
        return seconds, [], {}
    if not batch or not kw:
        seconds, ranges = idx._refit_mips_sq4(**kw)
        return seconds, ranges, {}
    times = {"scalar": [], "batch": []}
    for i in range(4):
        for batched in (False, True) if (i % 2 == 0) ^ reverse else (True, False):
            seconds, ranges = idx._refit_mips_sq4(**kw, batched=batched)
            times["batch" if batched else "scalar"].append(seconds)
    return float(np.median(times["batch"])), ranges, times


def log(*s):
    print(time.strftime("%T"), *s, file=sys.stderr, flush=True)


def measure(index, x, q, kth, spec, width):
    ids, work, ns = timing(index, q, 100, spec, width)
    if (ids.shape != (len(q), 100) or ids.min() < 0 or ids.max() >= len(x)
            or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)):
        raise ValueError("invalid result list")
    hits = query_hits(x, q, ids, kth, "ip")
    return dict(spec=spec, width=width, hits=hits, ns=ns, work=work.tolist(),
                ids=fingerprint(ids))


def run(args):
    x, test, distances = read_split(args.dataset)
    with h5py.File(args.dataset) as f:
        learn = np.asarray(f["learn"], dtype="f")
        labels = np.asarray(f["learn_neighbors"], dtype=np.int32)
    selected = subset(len(test), args.split)
    q, kth = test[selected], distances[selected, 99]
    os.environ["RINND_CENTER_SQ8"] = str(int(args.center))
    os.environ["RINND_MIPS_SQ4_FIT"] = "0"
    start = time.perf_counter()
    idx = rinnd.RINND(x, metric="mips", n_neighbors=args.neighbors, n_jobs=args.jobs,
                      random_state=args.seed, progressive_build="sq8" if args.center else "auto",
                      quantization="sq4", rerank_precision="float16",
                      query_sample=learn, query_neighbors=labels)
    idx.prepare()
    wall, rss = time.perf_counter() - start, peak_bytes()
    sample, truth = training_reference(x, "ip", args.neighbors, 4096, 100499, args.truth_cache)
    graph = graph_check(idx, sample, truth)
    log(args.dataset.stem, args.seed, "build", round(wall, 3), "graph", round(100*graph["graph_recall"], 3))
    result = dict(stage=args.stage, dataset=args.dataset.stem, seed=args.seed, jobs=args.jobs, neighbors=args.neighbors,
                  center=args.center, split=args.split, selected=selected.tolist(), wall=wall,
                  peak=rss, stats=idx.build_stats, **graph, records=[],
                  encoder=idx.storage_info()["encode_seconds"], train=fingerprint(x),
                  test=fingerprint(q, kth), learn=fingerprint(learn, labels),
                  reference=fingerprint(sample, truth))
    settings = [("graph:0.002", w) for w in (120, 150, 175, 200)]
    settings += [("graph:0.005", 150)]
    fits = dict(penalty=penalties(learn), scale=scales(learn), rank=pilots(learn, x),
                batch=confirm(learn), scan=confirm(learn))[args.stage]
    for fit, kw in fits:
        if args.stage == "scan":
            if fit not in ("rank8", "sq8"):
                continue
            if kw:
                kw["batched"] = True
            settings = list(scan(args.dataset.stem))
            np.random.default_rng(args.seed).shuffle(settings)
        seconds, ranges, times = refit(idx, kw, args.stage=="batch", args.seed%2==0)
        records = [measure(idx, x, q, kth, s, w) for s, w in settings]
        if times:
            idx._refit_mips_sq4(**kw, batched=args.seed%2!=0)
            for r in records:
                ids, work, _ = timing(idx, q, 100, r["spec"], r["width"])
                if fingerprint(ids) != r["ids"] or work.tolist() != r["work"]:
                    raise ValueError("batching changed traversal")
        result["records"].append(dict(fit=fit, encode=seconds, times=times, ranges=fingerprint(np.array(ranges)),
                                      settings=records))
        if args.stage == "scan":
            for rule in ("graph", "norm", "spread", "visits"):
                best = min((r for r in records if r["spec"].startswith(rule) and np.mean(r["hits"]) >= 95),
                           key=lambda r: np.mean(r["ns"]), default=None)
                if best:
                    log(fit, best["spec"], best["width"], round(np.mean(best["hits"]), 3),
                        round(np.mean(best["ns"])/1e3, 2))
        else:
            log(fit, round(seconds*1000, 1), *[round(np.mean(r["hits"]), 3) for r in records])
    if graph != graph_check(idx, sample, truth):
        raise ValueError("graph changed")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--truth-cache", type=Path, default=Path("target/precision-policy/truth"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--neighbors", type=int, default=30)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--center", action="store_true")
    p.add_argument("--stage", choices=["rank", "penalty", "scale", "batch", "scan"], default="rank")
    p.add_argument("--split", choices=["tuning", "confirmation", "all"], default="tuning")
    print(json.dumps(run(p.parse_args())))
