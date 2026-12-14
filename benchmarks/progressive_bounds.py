"""Pair explicit progressive builds with the current auto selector on the same release."""
import argparse
import csv
import json
from statistics import geometric_mean, mean
import sys


def compare(records):
    groups = {}
    for row in records:
        key = row["dataset"], row["graph_only"], row["seed"]
        group = groups.setdefault(key, {})
        if row["mode"] in group:
            raise ValueError(f"duplicate mode in {key}")
        group[row["mode"]] = row
    for (dataset, graph_only, seed), group in sorted(groups.items()):
        if "auto" not in group or "sq8" not in group:
            raise ValueError(f"missing build for {dataset} seed {seed}")
        a = group["auto"]
        fields = ("jobs", "extension_sha256", "n", "dim", "metric", "train_sha256",
                  "sample_size", "sample_seed", "reference_sha256")
        if not graph_only:
            fields += ("test_sha256", "search")
        for mode, b in sorted(group.items()):
            for f in fields:
                if a[f] != b[f]:
                    raise ValueError(f"unmatched {f}")
            if any(b.get(f, 0) for f in ("self_ids", "missing_graph_ids", "duplicate_graph_ids",
                                         "duplicate_query_ids")):
                raise ValueError("invalid neighbors")
            if len(b["graph_hits"]) != b["sample_size"] or abs(mean(b["graph_hits"])/30-b["graph_recall"]) > 1e-10:
                raise ValueError("graph sample mismatch")
            if not graph_only and (not b["query_hits"] or len(b["query_hits"]) != len(a["query_hits"])
                                   or abs(mean(b["query_hits"])/100-b["query_recall"]) > 1e-10):
                raise ValueError("query sample mismatch")
            bits = b["stats"]["progressive_bits"]
            if mode != "auto" and bits != int(mode[-1]):
                raise ValueError(f"unexpected {mode} precision")
            if mode == "sq8" and a["stats"]["progressive_bits"] == 8:
                keys = ["graph_sha256", "graph_hits"]
                if not graph_only:
                    keys += ["tree_sha256", "pruned_sha256", "query_sha256",
                             "query_distances_sha256", "query_hits"]
                if any(a[k] != b[k] for k in keys):
                    raise ValueError("auto and explicit SQ8 disagree on a wide build")
            wall = "delivered_seconds" if graph_only else "wall"
            peak = "delivered_peak_bytes" if graph_only else "peak_bytes"
            out = dict(dataset=dataset, workload="graph" if graph_only else "index", seed=seed,
                       mode=mode, bits=bits, seconds=b[wall], time_pct=100*(b[wall]/a[wall]-1),
                       peak_mib=b[peak]/2**20, extra_mib=(b[peak]-a[peak])/2**20,
                       leaf_seconds=b["stats"]["leaf_initialization_seconds"],
                       graph=100*b["graph_recall"], graph_pp=100*(b["graph_recall"]-a["graph_recall"]))
            if not graph_only:
                out.update(query=100*b["query_recall"], query_pp=100*(b["query_recall"]-a["query_recall"]),
                           missing=b["missing_query_ids"])
            yield out


def aggregate(rows):
    groups = {}
    for r in rows:
        key = r["dataset"], r["workload"], r["mode"]
        groups.setdefault(key, []).append(r)
    for (ds, workload, mode), rs in groups.items():
        out = dict(dataset=ds, workload=workload, mode=mode, seeds=len(rs))
        for key in ("seconds", "time_pct", "peak_mib", "extra_mib", "leaf_seconds",
                    "graph", "graph_pp", "query", "query_pp", "missing"):
            if key in rs[0]:
                if key == "time_pct":
                    value = 100*(geometric_mean(1 + r[key]/100 for r in rs)-1)
                else:
                    value = mean(r[key] for r in rs)
                out[key] = round(value, 4)
        yield out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+")
    parser.add_argument("--aggregate", action="store_true")
    args = parser.parse_args()
    records = []
    for file in args.results:
        with open(file) as f:
            records.extend(map(json.loads, f))
    rows = list(compare(records))
    if args.aggregate:
        rows = list(aggregate(rows))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
