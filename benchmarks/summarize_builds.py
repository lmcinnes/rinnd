"""Validate complete paired build comparisons and emit one CSV row per arm and dataset."""

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def rows_by_arm(path):
    rows = defaultdict(dict)
    binaries = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            arm = row["arm"]
            key = (row["dataset"], row["seed"])
            if key in rows[arm]:
                raise ValueError(f"{arm} {key} repeated")
            if binaries.setdefault(arm, row["extension_sha256"]) != row["extension_sha256"]:
                raise ValueError(f"{arm} used two binaries")
            if len(row["graph_hits"]) != row["sample_size"]:
                raise ValueError(f"{arm} {key} incomplete graph sample")
            for kind, k in [("graph", 30), ("query", 100)]:
                if kind == "query" and row["graph_only"]:
                    continue
                hits = row[kind + "_hits"]
                if not hits or not all(0 <= h <= k for h in hits) or abs(
                    sum(hits) / (k * len(hits)) - row[kind + "_recall"]
                ) > 1e-12:
                    raise ValueError(f"{arm} {key} invalid {kind} recall")
            rows[arm][key] = row
    if not rows:
        raise ValueError(f"{path} empty")
    return dict(rows)


def check_pairs(before, after, exact):
    if before.keys() != after.keys():
        raise ValueError(f"unpaired observations {before.keys() ^ after.keys()}")
    for key, a in before.items():
        b = after[key]
        fields = ["jobs", "n", "dim", "metric", "graph_only", "train_sha256",
                  "sample_seed", "sample_size", "reference_sha256"]
        if not a["graph_only"]:
            fields += ["test_sha256", "search"]
        if exact:
            fields += ["mode", "graph_sha256", "graph_hits"]
            if not a["graph_only"]:
                fields += ["pruned_sha256", "tree_sha256", "query_sha256", "query_hits"]
        for field in fields:
            if a[field] != b[field]:
                raise ValueError(f"{a['arm']} vs {b['arm']} {key} different {field}")
        if exact:
            for field in ["updates", "candidate_active_vertices", "approximate_iterations",
                          "join_pairs", "emitted_updates", "initial_single_pass_rounds",
                          "adaptive_handoff", "approximate_width", "progressive_bits",
                          "rescore_refresh", "handoff_early_sq8", "handoff_stopped",
                          "handoff_promoted_fraction"]:
                # Older releases exposed only the first three diagnostics.
                if field in a["stats"] and a["stats"][field] != b["stats"].get(field):
                    raise ValueError(f"{a['arm']} vs {b['arm']} {key} different {field}")


def summary(rows, controls, exact):
    if set(rows) != controls.keys() or not set(controls.values()) <= rows.keys():
        raise ValueError("specify a control for every arm, including the baseline itself")
    reference = next(iter(rows.values()))
    if len({r["graph_only"] for r in reference.values()}) != 1:
        raise ValueError("graph-only and searchable runs belong in separate reports")
    for arm, observations in rows.items():
        check_pairs(reference, observations, False)
        control = rows[controls[arm]]
        check_pairs(control, observations, arm in exact)
        for dataset in dict.fromkeys(k[0] for k in observations):
            keys = sorted(k for k in observations if k[0] == dataset)
            a, b = ([arm_rows[k] for k in keys] for arm_rows in (control, observations))
            result = dict(dataset=dataset, arm=arm, control=controls[arm], seeds=len(keys),
                          exact_checked=arm in exact, n=b[0]["n"], dim=b[0]["dim"])
            measures = [("wall", "seconds", 1), ("peak_bytes", "MiB", 2**20)]
            if b[0]["graph_only"]:
                measures += [("delivered_seconds", "delivered_seconds", 1),
                             ("delivered_peak_bytes", "delivered_MiB", 2**20)]
            for field, unit, scale in measures:
                result[unit] = statistics.median(r[field] for r in b) / scale
                result[unit + "_change_pct"] = 100 * (
                    statistics.median(r[field] for r in b) / statistics.median(r[field] for r in a) - 1
                )
                result[unit + "_paired_change_pct"] = statistics.median(
                    100 * (y[field] / x[field] - 1) for x, y in zip(a, b)
                )
                result[unit + "_wins"] = sum(y[field] < x[field] for x, y in zip(a, b))
            for field in ["candidate_seconds", "update_generation_seconds", "update_application_seconds"]:
                result[field] = statistics.median(sum(r["stats"][field]) for r in b)
            # Split each build at its own handoff. Different seeds can run
            # different numbers of coded rounds before exact refinement.
            coded, floats = [], []
            for r in b:
                times = r["stats"]["update_generation_seconds"]
                handoff = r["stats"]["approximate_iterations"]
                if not 0 <= handoff <= len(times):
                    raise ValueError(f"{arm} {dataset} invalid approximate iteration count")
                coded.append(sum(times[:handoff]))
                floats.append(sum(times[handoff:]))
            result["coded_generation_seconds"] = statistics.median(coded)
            result["exact_generation_seconds"] = statistics.median(floats)
            for kind in ["graph", "query"]:
                if kind == "query" and b[0]["graph_only"]:
                    continue
                field = kind + "_recall"
                result[field + "_pct"] = statistics.mean(r[field] for r in b) * 100
                result[field + "_pp"] = statistics.mean(y[field] - x[field] for x, y in zip(a, b)) * 100
            for field in ("short_queries", "missing_query_ids", "duplicate_query_ids", "missing_graph_ids",
                          "duplicate_graph_ids", "self_ids"):
                result[field] = sum(r.get(field, 0) for r in b)
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--pairs", nargs="+", required=True, metavar="ARM=CONTROL")
    parser.add_argument("--exact", nargs="*", default=[], help="arms requiring identical results to control")
    args = parser.parse_args()
    controls = dict(pair.split("=") for pair in args.pairs)
    if set(args.exact) - controls.keys():
        parser.error("unknown exact arm")
    records = list(summary(rows_by_arm(args.input), controls, set(args.exact)))
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)


if __name__ == "__main__":
    main()
