"""Validate comparable single-query measurements and emit one CSV per study."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from summarize_wide_mips import paired_ci


def load_groups(paths):
    groups = defaultdict(dict)
    for path in paths:
        b = json.loads(path.read_text())
        key = b["dataset"], b["neighbors"], b["split"], b["jobs"], b["seed"]
        if b["arm"] in groups[key]:
            raise ValueError(f"duplicate arm for {key}")
        groups[key][b["arm"]] = b
    grids, refs = {}, {}
    for key, arms in sorted(groups.items()):
        if set(arms) != {"sq8", "rank8", "release"}:
            raise ValueError(f"incomplete trial for {key}")
        dataset, n, split, jobs, seed = key
        base = arms["sq8"]
        queries = 800 if split == "confirmation" else 1000
        if len(set(base["selected"])) != queries:
            raise ValueError("wrong query count")
        points = {}
        for a, b in arms.items():
            for field in ("train", "test", "learn", "selected"):
                if refs.setdefault((dataset, split, field), b[field]) != b[field]:
                    raise ValueError(f"unmatched {field}")
            for field in ("tree_sha256", "pruned_sha256"):
                if b[field] != base[field]:
                    raise ValueError(f"unmatched {field} for {key}")
            if b["stats"]["progressive_bits"] or b["peak"] <= 0 or not 0 < b["encoder"] <= b["wall"]:
                raise ValueError("unexpected construction")
            if a != "release":
                for field in ("graph_sha256", "graph_hits", "reference"):
                    if b[field] != base[field]:
                        raise ValueError(f"unmatched {field} for {key}")
                hits = np.array(b["graph_hits"])
                if (len(hits) != 4096 or hits.min() < 0 or hits.max() > n
                        or not np.isclose(hits.mean()/n, b["graph_recall"], atol=1e-12, rtol=0)
                        or refs.setdefault((dataset, n), b["reference"]) != b["reference"]):
                    raise ValueError("invalid graph evidence")
            for r in b["records"]:
                point = a, r["spec"], r["width"]
                if point in points:
                    raise ValueError("duplicate measurement")
                ns = np.asarray(r["ns"])
                if (len(r["hits"]) != queries or not 0 <= min(r["hits"]) <= max(r["hits"]) <= 100
                        or ns.ndim != 2 or ns.shape[1] != queries or len(ns) < 1 or ns.min() <= 0):
                    raise ValueError("invalid query measurements")
                if jobs == 1:
                    cpu = np.asarray(r["cpu_ns"])
                    if cpu.shape != (len(ns), 2) or cpu.min() <= 0:
                        raise ValueError("missing process or calling-thread CPU time")
                if a != "release":
                    work = np.asarray(r["work"])
                    if work.shape != (queries, 3) or work.min() < 0:
                        raise ValueError("invalid work")
                    if r["spec"].startswith("visits:"):
                        limit = int(r["spec"].split(":")[1])
                        if work[:, 0].max() > limit or not np.array_equal(work[:, 2], work[:, 0] == limit):
                            raise ValueError("exceeded expansion budget")
                points[point] = r
        for (a, spec, w), r in points.items():
            if a == "release":
                if any(r[f] != points["sq8", spec, w][f] for f in ("ids", "hits")):
                    raise ValueError("instrumented SQ8 differs from release")
        grid = {(s, w) for a, s, w in points if a == "sq8"}
        expected = {(a, s, w) for a in arms for s, w in grid
                    if a != "release" or s.startswith("graph:")}
        if (len(grid) != 9 or len(expected) != 21 or set(points) != expected
                or grids.setdefault((dataset, n), grid) != grid):
            raise ValueError("unmatched settings")
        yield key, arms, points


def summaries(groups):
    paired = defaultdict(list)
    for (dataset, n, split, jobs, seed), arms, points in groups:
        for point in points:
            paired[(dataset, n, split, jobs) + point].append((seed, arms, points))
    for (dataset, n, split, jobs, arm, spec, width), trials in sorted(paired.items()):
        records = [p[arm, spec, width] for _, _, p in trials]
        builds = [a[arm] for _, a, _ in trials]
        hits = np.asarray([r["hits"] for r in records])
        low, high = paired_ci(hits)
        calls = np.asarray([r["ns"] for r in records])/1e3
        seed_us = calls.mean(axis=(1, 2))
        cpu = np.asarray([r.get("cpu_ns", []) for r in records])
        work = np.asarray([r.get("work", []) for r in records])
        yield dict(dataset=dataset, neighbors=n, split=split, build_jobs=jobs, query_threads=1,
                   seeds=len(trials), queries=hits.shape[1], repeats=calls.shape[1], arm=arm,
                   spec=spec, width=width, recall=hits.mean(), lo=low, hi=high,
                   min_recall=hits.mean(1).min(), max_recall=hits.mean(1).max(),
                   mean_us=calls.mean(), p50_us=np.median(calls), p95_us=np.percentile(calls, 95),
                   p99_us=np.percentile(calls, 99), qps=1e6/calls.mean(),
                   min_us=seed_us.min(), max_us=seed_us.max(),
                   expanded=work[:, :, 0].mean() if work.size else "",
                   scored=work[:, :, 1].mean() if work.size else "",
                   process_thread_cpu=cpu[:, :, 0].sum()/cpu[:, :, 1].sum() if cpu.size else "",
                   build_s=np.mean([b["wall"] for b in builds]),
                   encode_ms=1e3*np.mean([b["encoder"] for b in builds]),
                   peak_gib=np.mean([b["peak"] for b in builds])/2**30,
                   graph_pct=100*np.mean([b["graph_recall"] for b in builds]) if arm != "release" else "")


def fits(paths):
    rows = defaultdict(list)
    seeds = set()
    for path in paths:
        b = json.loads(path.read_text())
        if b["stage"] != "batch" or b["split"] != "confirmation":
            raise ValueError("expected confirmation fits")
        key = b["dataset"], b["seed"]
        if key in seeds or {f["fit"] for f in b["records"]} != {"sq4", "mean", "rank4", "rank8", "sq8"}:
            raise ValueError("duplicate seed or missing fit")
        seeds.add(key)
        if len({f["ranges"] for f in b["records"] if f["times"]}) != 1:
            raise ValueError("fit comparison used different clipping ranges")
        for fit in b["records"]:
            for r in fit["settings"]:
                rows[b["dataset"], fit["fit"], r["spec"], r["width"]].append((b, fit, r))
    for (data, fit, spec, width), sets in sorted(rows.items()):
        hits = np.array([r["hits"] for _, _, r in sets])
        times = [f["times"] for _, f, _ in sets]
        def ms(name):
            return 1e3*np.median([t[name] for t in times]) if times[0] else ""

        yield dict(dataset=data, fit=fit, spec=spec, width=width, seeds=len(sets),
                   recall=hits.mean(), min_recall=hits.mean(1).min(), max_recall=hits.mean(1).max(),
                   scalar_ms=ms("scalar"), batch_ms=ms("batch"))


def transfer(paths):
    for path in paths:
        b = json.loads(path.read_text())
        for fit in b["records"]:
            for r in fit["settings"]:
                us = np.asarray(r["ns"])/1e3
                yield dict(dataset=b["dataset"], seed=b["seed"], fit=fit["fit"],
                           spec=r["spec"], width=r["width"], fit_s=fit["fit_s"],
                           refit_s=fit["encode_s"], graph_pct=b["graph_recall"]*100,
                           recall=np.mean(r["hits"]), mean_us=us.mean(),
                           p95_us=np.percentile(us, 95), expanded=np.mean(np.array(r["work"])[:, 0]))


def write(destination, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("no matching records")
    with destination.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    d = args.directory
    write(d/"fits.csv", fits(sorted(d.glob("batch-*.json"))))
    wide = sorted(d.glob("wide-*.json"))
    if wide:
        write(d/"wide.csv", transfer(wide))
    for stage in ("confirm", "one"):
        paths = sorted(d.glob(f"{stage}-*.json"))
        if paths:
            write(d/f"{stage}.csv", summaries(load_groups(paths)))
