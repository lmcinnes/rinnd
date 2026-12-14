"""Summarize matched VIBE candidate trials, sampled offer counts and Yi replays."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from precision_policy import recall_stats


def write(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def replays(path):
    groups = defaultdict(dict)
    for row in map(json.loads, path.open()):
        for s in row["searches"]:
            for v in s["records"]:
                key = row["arm"], row["seed"]
                group = groups[s["bits"], v["entries"]]
                if key in group or len(v["query_hits"]) != 1000:
                    raise ValueError("invalid replay")
                group[key] = v
    keys = sorted(groups[4, 0])
    seeds = sorted({s for _, s in keys})
    arms = {a for a, _ in keys}
    control = "base" if "base" in arms else "w38r0"
    if len(seeds) < 2 or control not in arms or len(seeds)*len(arms) != len(keys):
        raise ValueError("incomplete replay")
    for (bits, count), group in sorted(groups.items()):
        if keys != sorted(group):
            raise ValueError("unpaired replay")
        hits = np.array([group[k]["query_hits"] for k in keys])
        result = dict(bits=bits, entries=count, graphs=len(keys), recall_pct=hits.mean(),
                      build_sd_pp=hits.mean(axis=1).std(ddof=1),
                      query_rms_sd_pp=np.sqrt(hits.var(axis=0, ddof=1).mean()),
                      mean_us=np.median([np.mean(v["mean_us"]) for v in group.values()]),
                      p50_us=np.median([v["p50_us"] for v in group.values()]),
                      p95_us=np.median([v["p95_us"] for v in group.values()]))

        def arm_hits(arm):
            return np.array([group[arm, seed]["query_hits"] for seed in seeds]) / 100

        for arm in sorted(arms - {control}):
            before, after = arm_hits(control), arm_hits(arm)
            delta = (after - before).mean(axis=1)*100
            result[arm+"_pp"] = delta.mean()
            result[arm+"_sd_pp"] = delta.std(ddof=1)
            if len(seeds) >= 10:
                result[arm+"_lower_pp"] = recall_stats(
                    before, after, family_size=(len(arms)-1)*len(groups))["lower_pp"]
            if 7039 in seeds:
                result[arm+"_7039_pp"] = delta[seeds.index(7039)]
        yield result


def diagnostics(path):
    for r in map(json.loads, path.open()):
        if not r["audit"]:
            raise ValueError("expected audited runs")
        for i, a in enumerate(r["audit"], 1):
            if "new_incidences" in a:
                for kind in ("new", "union"):
                    a[kind+"_effective"] = (a[kind+"_incidences"]**2 / max(1, a[kind+"_squares"]))
            yield dict(dataset=r["dataset"], mode=r["mode"], arm=r["arm"], seed=r["seed"],
                       iteration=i, **a, within_hub=a["comparisons"] - a["hub_pairs"],
                       across_hubs=a["hub_pairs"] - a["pairs"],
                       repeated=a["offers"] - a["distinct_offers"],
                       novel=a["distinct_offers"] - a["already_present"])


def measurement(r):
    s = r["stats"]
    return dict(wall=r.get("delivered_seconds", r["wall"]),
                rss_mib=r.get("delivered_peak_bytes", r["peak_bytes"])/2**20, raw=s["raw_graph_seconds"],
                # Round two starts on a common graph. Later rounds can
                # have different active sets and convergence histories.
                second_candidates=s["candidate_seconds"][1],
                second_joins=s["join_pairs"][1], second_emitted=s["emitted_updates"][1],
                candidates=sum(s["candidate_seconds"]), generation=sum(s["update_generation_seconds"]),
                application=sum(s["update_application_seconds"]), joins=sum(s["join_pairs"]),
                emitted=sum(s["emitted_updates"]), changes=sum(s["updates"]))


def builds(path):
    groups = defaultdict(dict)
    for r in map(json.loads, path.open()):
        by_seed = groups[r["dataset"], r["mode"], r["arm"]]
        if r["seed"] in by_seed or r["audit"]:
            raise ValueError("duplicate or instrumented run in timed results")
        by_seed[r["seed"]] = r
    if not groups or {d[:2] for d in groups if d[2] == "base"} != {d[:2] for d in groups if d[2] != "base"}:
        raise ValueError("missing base or treatment")
    for (dataset, mode, arm), by_seed in sorted(groups.items()):
        if arm == "base":
            continue
        base = groups[dataset, mode, "base"]
        if not base or base.keys() != by_seed.keys():
            raise ValueError("incomplete seed pairs")
        a, b = [[x[s] for s in sorted(base)] for x in (base, by_seed)]
        graph_only = a[0]["graph_only"]
        extra = () if graph_only else ("test_sha256", "search")
        for r in a + b:
            for field in ("reference_sha256", "train_sha256", "extension_sha256", "graph_only",
                          "jobs", "sample_seed", "n", "dim", "sample_size", *extra):
                if r[field] != a[0][field]:
                    raise ValueError(f"unmatched {field}")
        for ref, trial in zip(a, b):
            for field in ("updates", "emitted_updates", "join_pairs"):
                # Degree weighting has a prior even on the initial all-new pass.
                prior = any(s.startswith("degree-") for s in arm.split("+"))
                if (len(ref["stats"][field]) < 2 or len(trial["stats"][field]) < 2
                        or (not prior and ref["stats"][field][0] != trial["stats"][field][0])):
                    raise ValueError(f"unmatched first round or missing second round in {field}")
        out = dict(dataset=dataset, mode=mode, arm=arm, graph_only=graph_only, seeds=len(a))
        for k in measurement(a[0]):
            x, y = [np.array([measurement(r)[k] for r in block]) for block in (a, b)]
            out.update({k+"_base": np.median(x), k: np.median(y),
                        k+"_pct": (np.median(y/x) - 1)*100})
            if k == "wall":
                out["faster"] = int((y < x).sum())
        for kind, width in (("graph", 30), ("query", 100)):
            if kind == "query" and graph_only:
                continue
            x, y = [np.array([r[kind+"_hits"] for r in block])/width for block in (a, b)]
            out[kind+"_base"] = 100*x.mean()
            out[kind] = 100*y.mean()
            out[kind+"_pp"] = 100*(y-x).mean()
            if len(a) > 1:
                stats = recall_stats(x, y, a[0]["n"] if kind == "graph" else None,
                                     family_size=(1 if graph_only else 2)*sum(k[2] != "base" for k in groups))
                for field in ("seed_min_pp", "seed_max_pp", "lower_pp", "passes"):
                    out[kind+"_"+field] = stats[field]
        if not graph_only:
            out["short_base"] = sum(r["short_queries"] for r in a)
            out["short"] = sum(r["short_queries"] for r in b)
        yield out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    functions = {"builds": builds, "audit": diagnostics, "yi": replays}
    parser.add_argument("kind", choices=functions)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output, functions[args.kind](args.input))
