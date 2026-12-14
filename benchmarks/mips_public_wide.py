"""Find the 95% operating region on wide VIBE datasets with the public Python API."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import rinnd

from build_comparison import peak_bytes
from mips_bounds import subset
from mips_public import learn_split, log, measure
from progressive_vibe import fingerprint
from vibe_mips import read_split


WIDTHS = (100, 120, 150, 200, 250, 300, 400, 600, 800, 1200, 1600, 2400)
BUDGETS = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)


def screen(search, x, q, kth, budget):
    """Estimate available hits in score-ordered prefixes. No timing claims from this step."""
    counts = []
    width = max(WIDTHS)
    for v, bound in zip(q, kth):
        ids = search(v, k=width, candidate_width=width, rerank_width=0, expansion_budget=budget)
        ids = ids[ids >= 0]
        if np.unique(ids).size != len(ids):
            raise ValueError("duplicate shortlist entries")
        hits = np.zeros(width, dtype=np.int32)
        hits[:len(ids)] = -np.einsum("ij,j->i", x[ids], v, dtype=np.float64) <= bound + 1e-3
        counts.append(np.minimum(np.cumsum(hits)[np.subtract(WIDTHS, 1)], 100))
    recall = np.mean(counts, axis=0)
    log("prefix", budget, *np.round(recall, 2))
    return recall.tolist()


def sweep(search, x, q, kth, max_budget, target):
    log("widths", *WIDTHS)
    summary = {}

    def probe(b):
        if b not in summary:
            summary[b] = screen(search, x, q, kth, b)
        return summary[b][-1]

    for b in BUDGETS:
        if probe(b) >= target or b >= max_budget:
            break
    if probe(b) >= target:
        for numerator in (5, 6, 7):
            probe(numerator*b//8)
        if b < max_budget and probe(b) < target+1:
            probe(5*b//4)
    return summary


def shortlist(summary, target):
    """Choose a bracket and trade finalist count against additional graph visits."""
    grid = set()
    for b in sorted(summary):
        recall = summary[b]
        if recall[-1] >= target:
            i = next(i for i, r in enumerate(recall) if r >= target)
            for j in (i, min(i+1, len(WIDTHS)-1)):
                grid.add((b, WIDTHS[j], 0.))
            if len(grid) >= 6:
                break
    if not grid:
        # Include a practical smaller budget even if no probe reaches the goal.
        for b in (max(summary), min(8192, max(summary))):
            for width in (400, 1200):
                grid.add((b, width, 0.))
    return sorted(grid)


def confirm(tuning):
    viable = sorted((r for r in tuning if r["budget"] and np.mean(r["hits"]) >= 95.25),
                    key=lambda r: np.mean(r["calls"]))
    strongest = max((r for r in tuning if r["budget"]), key=lambda r: np.mean(r["hits"]))
    best = viable[0] if viable else strongest
    picked = [best]
    if best is not strongest:
        picked.append(strongest)
    elif len(viable) >= 2:
        picked.append(viable[1])
    return [(r["budget"], r["width"], 0.) for r in picked] + [(None, 1200, .01)]


def bracket(summary, chosen):
    """Also check the next cheaper expansion step and a narrower radius control."""
    points = list(chosen)
    b = chosen[0][0]
    smaller = [step for step in summary if step < b]
    if smaller:
        step = max(smaller)
        recall = summary[step]
        limit = min(95.25, recall[-1] - .2)
        width = next(w for w, r in zip(WIDTHS, recall) if r >= limit)
        extra = (step, width, 0.)
        if extra not in points:
            points.append(extra)
    return points + [(None, 300, .002)]


def run(args):
    if args.probes < 1 or args.runs < 1 or not 0 < args.target <= 100:
        raise ValueError("require positive runs, probes and a percentage target in (0, 100]")
    x, test, distances = read_split(args.dataset)
    learn, labels = learn_split(args.learn or args.dataset)
    rows = len(learn)
    if labels.shape != (rows, 100) or labels.min() < 0 or labels.max() >= len(x):
        raise ValueError("invalid sample labels")
    log(args.dataset.stem, args.arm, args.neighbors, args.seed, "building", x.shape, learn.shape)
    aware = args.arm == "aware"
    start = time.perf_counter()
    idx = rinnd.RINND(x, metric="mips", quantization="sq4" if aware else "sq8",
                      query_aware_sq4=aware, n_neighbors=args.neighbors, n_jobs=args.jobs,
                      random_state=args.seed, query_sample=learn, query_neighbors=labels,
                      rerank_precision="float16")
    idx.prepare()
    wall, peak = time.perf_counter()-start, peak_bytes()
    del learn, labels
    log("build", round(wall, 3), "peak GiB", round(peak/2**30, 3))
    search = idx.query_one_indices_quantized
    ids = subset(len(test), "tuning")[:args.probes]
    q, kth = test[ids], distances[ids, 99]
    summary = sweep(search, x, q, kth, args.max_budget, args.target)
    tuning = measure(search, q, x, kth, shortlist(summary, args.target), 1, args.seed, 4)
    selected = subset(len(test), "confirmation")
    q, kth = test[selected], distances[selected, 99]
    points = confirm(tuning)
    if not args.compact:
        points = bracket(summary, points)
    log("confirm", points)
    records = measure(search, q, x, kth, points, args.runs, args.seed, 8)
    return dict(dataset=args.dataset.stem, seed=args.seed, jobs=args.jobs, arm=args.arm,
                neighbors=args.neighbors, split="confirmation", selected=selected.tolist(),
                build_s=wall, peak=peak, encode_s=idx.storage_info()["encode_seconds"],
                graph=fingerprint(*idx.search_graph), tree=fingerprint(*idx.export_search_tree()),
                test=fingerprint(q, kth), learn_rows=rows, records=records,
                screen=dict(widths=WIDTHS, selected=ids.tolist(), recall=summary), tuning=tuning)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("arm", choices=["sq8", "aware"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--neighbors", type=int, default=30)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--learn", type=Path)
    p.add_argument("--probes", type=int, default=80)
    p.add_argument("--compact", action="store_true", help="omit the two additional bracket checks")
    p.add_argument("--max-budget", type=int, choices=BUDGETS, default=32768)
    p.add_argument("--target", type=float, default=95.8)
    print(json.dumps(run(p.parse_args())))
