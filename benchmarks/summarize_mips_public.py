"""Check the paired public-extension runs and summarize serial calls offline."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np


def paired_ci(delta):
    # Resample query IDs, keeping all paired seeds together. Conditional on
    # these graphs. No claim of independence between runs of one query.
    per_query = delta.mean(axis=0)
    rng = np.random.default_rng(7105)
    means = [rng.choice(per_query, size=(100, len(per_query))).mean(axis=1) for _ in range(50)]
    return np.percentile(np.concatenate(means), [2.5, 97.5])


def paired(files):
    pairs = defaultdict(dict)
    for path in files:
        build = json.loads(path.read_text())
        key = tuple(build[field] for field in ("dataset", "neighbors", "split", "seed"))
        if build["arm"] in pairs[key]:
            raise ValueError(f"duplicate arm {key}")
        pairs[key][build["arm"]] = build
    for key, arms in sorted(pairs.items()):
        if set(arms) != {"aware", "sq8"}:
            raise ValueError(f"incomplete precision pair {key}")
        a, b = arms["aware"], arms["sq8"]
        for f in ("test", "selected", "jobs", "tree", "graph", "learn_rows"):
            if a.get(f) != b.get(f):
                raise ValueError(f"mismatched {f} for {key}")
        for arm, build in arms.items():
            found = set()
            for r in build["records"]:
                point = r["budget"], r["width"], r["epsilon"]
                if point in found:
                    raise ValueError(f"duplicate point {key} {arm}")
                found.add(point)
                n = dict(tuning=200, confirmation=800, all=1000)[build["split"]]
                calls = np.asarray(r["calls"])
                if (len(r["hits"]) != n or calls.ndim != 2 or calls.shape[1] != n
                        or not 0 <= min(r["hits"]) <= max(r["hits"]) <= 100
                        or calls.min() <= 0 or np.shape(r["cpu"]) != (len(calls), 2)):
                    raise ValueError(f"invalid query record {key} {point}")
                yield key, arm, build, r


def summarize(files):
    groups = defaultdict(list)
    for (name, n, split, seed), arm, b, r in paired(files):
        key = name, n, split, arm, r["budget"], r["width"], r["epsilon"]
        groups[key].append((seed, b, r))
    for (name, n, split, arm, budget, width, eps), group in groups.items():
        hits = np.array([r["hits"] for _, _, r in group])
        calls = np.array([r["calls"] for _, _, r in group])/1e3
        cpu = np.array([r["cpu"] for _, _, r in group])
        use_ci = split != "tuning"
        low, high = paired_ci(hits) if use_ci else ("", "")
        yield dict(dataset=name, n=n, split=split, arm=arm, budget=budget, width=width, epsilon=eps,
                   seeds=len(group), queries=hits.shape[1], passes=calls.shape[1],
                   recall=hits.mean(), min_seed=hits.mean(1).min(), max_seed=hits.mean(1).max(),
                   low=low, high=high, mean_us=calls.mean(), p50_us=np.median(calls),
                   p95_us=np.percentile(calls, 95), qps=1e6/calls.mean(),
                   cpu_ratio=cpu[:, :, 0].sum()/cpu[:, :, 1].sum(),
                   build_jobs=group[0][1]["jobs"], query_threads=1,
                   build_s=np.mean([b["build_s"] for _, b, _ in group]),
                   peak_gib=np.mean([b["peak"] for _, b, _ in group])/2**30)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    for stage in ("sweep", "held", "runner", "wide"):
        paths = sorted(args.directory.glob(f"{stage}-*.json"))
        if not paths:
            continue
        rows = list(summarize(paths))
        with (args.directory/f"{stage}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
