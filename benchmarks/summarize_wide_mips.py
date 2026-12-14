"""Validate and summarize paired wide_mips.py records offline with NumPy."""
import argparse
from collections import defaultdict
import csv
import json
import sys

import numpy as np


def group(builds):
    pairs = defaultdict(dict)
    for b in builds:
        key = b["dataset"], b["seed"]
        if b["arm"] in pairs[key]:
            raise ValueError(f"duplicate build {key}")
        pairs[key][b["arm"]] = b
    refs, samples, grids = {}, {}, {}
    for (data, seed), triplet in sorted(pairs.items()):
        if set(triplet) != {"sq4", "aware", "sq8"}:
            raise ValueError(f"incomplete comparison for {data} {seed}")
        base = triplet["sq4"]
        points = {}
        for arm, b in triplet.items():
            for name in ("shape", "jobs", "train_sha256", "test_sha256", "reference_sha256", "queries"):
                if b[name] != refs.setdefault((data, name), b[name]):
                    raise ValueError(f"unmatched {name}")
            for name in ("graph_sha256", "pruned_sha256", "tree_sha256", "graph_hits"):
                if b[name] != base[name]:
                    raise ValueError(f"changed {name} for seed {seed}")
            hits = np.asarray(b["graph_hits"])
            if (len(hits) != 4096 or hits.min() < 0 or hits.max() > 30
                    or not np.isclose(hits.mean()/30, b["graph_recall"], atol=1e-12, rtol=0)):
                raise ValueError("invalid sampled graph recall")
            if (b["stats"]["progressive_bits"] != 8 or b["queries"] != 1000 or b["peak"] <= 0
                    or not 0 < b["encode"] <= b["wall"]):
                raise ValueError("invalid construction record")
            learn = b["learn_sha256"]
            if (bool(learn) != (arm == "aware")
                    or (learn and samples.setdefault(data, learn) != learn)):
                raise ValueError("unexpected calibration sample")
            for r in b["records"]:
                key = r["fit"], r["spec"], r["width"]
                if key in points or (key[0] != arm and (arm, key[0]) != ("aware", "stable")):
                    raise ValueError("duplicate or misplaced fit")
                if (any(len(r[k]) != b["queries"] for k in ("hits", "ns", "work"))
                        or min(r["ns"]) <= 0 or not 0 <= min(r["hits"]) <= max(r["hits"]) <= 100
                        or np.shape(r["work"]) != (b["queries"], 3)):
                    raise ValueError("invalid query measurements")
                points[key] = r
        settings = {(s, w) for a, s, w in points if a == "sq4"}
        expected = {(a, s, w) for a in ("sq4", "aware", "sq8", "stable")
                    for s, w in settings if w == 200 or a != "stable"}
        if (len(settings) != 6 or sum(w == 200 for s, w in settings) != 2
                or set(points) != expected or settings != grids.setdefault(data, settings)):
            raise ValueError("unmatched search settings")
        yield data, seed, triplet, points


def build_rows(groups):
    for data, seed, triplet, _ in groups:
        for arm in ("sq4", "aware", "sq8"):
            b = triplet[arm]
            yield dict(dataset=data, seed=seed, arm=arm, jobs=b["jobs"],
                       seconds=b["wall"], encoding_s=b["encode"], peak_gib=b["peak"]/2**30,
                       graph_r30_pct=b["graph_recall"]*100, graph_sha256=b["graph_sha256"])


def paired_ci(delta):
    # Resample query IDs, keeping all paired seeds together. Conditional on
    # these graphs. No claim of independence between runs of one query.
    per_query = delta.mean(axis=0)
    rng = np.random.default_rng(7105)
    means = [rng.choice(per_query, size=(100, len(per_query))).mean(axis=1) for _ in range(50)]
    return np.percentile(np.concatenate(means), [2.5, 97.5])


def search_rows(groups):
    grouped = defaultdict(list)
    for data, _, _, points in groups:
        for fit, spec, width in points:
            grouped[data, spec, width, fit].append(points)
    for (data, spec, width, fit), sets in sorted(grouped.items()):
        rows = [p[fit, spec, width] for p in sets]
        hits = np.asarray([r["hits"] for r in rows])
        ns = np.asarray([r["ns"] for r in rows])
        time = ns/1000
        work = np.asarray([r["work"] for r in rows])
        base = [p["sq4", spec, width] for p in sets]
        delta = hits - np.asarray([r["hits"] for r in base])
        low, high = paired_ci(delta) if fit != "sq4" else (0., 0.)
        yield dict(dataset=data, seeds=len(sets), queries=hits.shape[1], fit=fit,
                   epsilon=float(spec.split(":")[1]), width=width, r100_pct=hits.mean(),
                   delta_pp=delta.mean(), min_seed_pp=delta.mean(1).min(),
                   max_seed_pp=delta.mean(1).max(), ci_low_pp=low, ci_high_pp=high,
                   mean_us=time.mean(), p50_us=np.median(time), p95_us=np.percentile(time, 95),
                   mean_time_pct=100*(ns.mean()/np.mean([r["ns"] for r in base])-1),
                   expanded=work[:, :, 0].mean(), scored=work[:, :, 1].mean())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+")
    p.add_argument("--builds", action="store_true")
    args = p.parse_args()
    builds = []
    for path in args.paths:
        with open(path) as f:
            builds.append(json.load(f))
    records = list((build_rows if args.builds else search_rows)(group(builds)))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
