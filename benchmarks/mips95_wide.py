"""Exploratory transfer check on the wide VIBE inputs with one fixed graph."""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import rinnd

from build_comparison import peak_bytes
from mips95 import log, model
from progressive_vibe import fingerprint, training_reference
from vibe_mips import graph_check, read_split
from wide_mips import calibration, measure


def run(args):
    x, q, distances = read_split(args.dataset)
    learn = calibration(args.dataset, args.learn, q)
    os.environ["RINND_CENTER_SQ8"] = os.environ["RINND_MIPS_SQ4_FIT"] = "0"
    log(args.dataset.stem, args.seed, "building")
    start = time.perf_counter()
    idx = rinnd.RINND(x, metric="mips", n_neighbors=30, n_jobs=args.jobs,
                      random_state=args.seed, quantization="sq4", rerank_precision="float16")
    idx.prepare()
    wall, peak = time.perf_counter()-start, peak_bytes()
    sample, truth = training_reference(x, "ip", 30, 4096, 100499, args.truth_cache)
    graph = graph_check(idx, sample, truth)
    log("build", round(wall, 3), "graph", round(100*graph["graph_recall"], 3))
    # Round the prior mean-only expansion counts to nearby multiples of 64.
    limit = {2048: 5120, 5120: 576}[x.shape[1]]
    settings = [("graph:0.01", 200), (f"visits:{limit}:4", 200)]
    records = []
    for fit in ("sq4", "mean", "rank8", "sq8"):
        fit_s = 0.
        if fit in ("mean", "rank8"):
            start = time.perf_counter()
            kw = model(learn, 1) if fit == "mean" else model(learn, 8, divisor=2.)
            fit_s = time.perf_counter()-start
            encode_s, _ = idx._refit_mips_sq4(**kw, batched=True)
        elif fit == "sq8":
            encode_s, _ = idx._replay_mips_search(8, 0)
        else:
            encode_s = None
        log(fit, "fit, refit seconds", fit_s, encode_s)
        rows = measure(idx, x, q, distances[:, 99], fit, settings)
        records.append(dict(fit=fit, fit_s=fit_s, encode_s=encode_s, settings=rows))
    if graph != graph_check(idx, sample, truth):
        raise ValueError("graph changed")
    return dict(dataset=args.dataset.stem, seed=args.seed, jobs=args.jobs, wall=wall,
                peak=peak, train=fingerprint(x), test=fingerprint(q, distances[:, 99]),
                reference=fingerprint(sample, truth), learn=fingerprint(learn), **graph, records=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--learn", type=Path)
    p.add_argument("--seed", type=int, default=14011)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--truth-cache", type=Path, default=Path("target/precision-policy/truth"))
    print(json.dumps(run(p.parse_args())))
