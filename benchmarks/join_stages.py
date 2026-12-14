"""Interleave join, leaf and refinement experiments using the standard VIBE worker."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def validate(base, row, equivalent):
    for field in ("train_sha256", "reference_sha256", "mode", "seed", "jobs", "graph_only",
                  "sample_seed", "sample_size", "test_sha256", "search"):
        if base.get(field) != row.get(field):
            raise ValueError(f"unmatched {field}")
    for key in ("self_ids", "missing_graph_ids", "duplicate_graph_ids", "duplicate_query_ids"):
        if row.get(key, 0):
            raise ValueError(f"{key} = {row[key]}")
    # A disconnected baseline may already return -1 padding. The worker
    # charges it as misses. Require the same short queries in both arms
    # and, for lossless comparisons, identical IDs including the padding.
    for key in ("missing_query_ids", "short_query_rows"):
        if base.get(key) != row.get(key):
            raise ValueError(f"{key} changed for {row['arm']}")
    if equivalent:
        fields = ["graph_sha256", "graph_hits"]
        if not row["graph_only"]:
            fields += ["pruned_sha256", "tree_sha256", "query_sha256",
                       "query_distances_sha256", "query_hits"]
        for field in fields:
            if base[field] != row[field]:
                raise ValueError(f"{field} differs for {base['arm']} and {row['arm']}")
        for field in ("join_pairs", "emitted_updates", "updates", "candidate_active_vertices"):
            if base["stats"][field] != row["stats"][field]:
                raise ValueError(f"{field} differs for {base['arm']} and {row['arm']}")


def run(args):
    worker = Path(__file__).with_name("build_comparison.py")
    arms = {}
    for spec in args.arms:
        name, folder, *settings = spec.split(",")
        if name in arms:
            raise ValueError(f"duplicate arm {name}")
        env = {key: value for key, value in os.environ.items() if not key.startswith("RINND_")}
        env.update(PYTHONPATH=str(Path(folder).resolve()), RAYON_NUM_THREADS=str(args.jobs),
                   OPENBLAS_NUM_THREADS=str(args.jobs), VECLIB_MAXIMUM_THREADS=str(args.jobs))
        for setting in settings:
            key, value = setting.split("=", 1)
            env["RINND_" + key] = value
        arms[name] = (folder, env)
    for i, seed in enumerate(args.seeds):
        for j, dataset in enumerate(args.datasets):
            for k, mode in enumerate(args.modes):
                names = list(arms)
                shift = (i + j + k) % len(arms)
                order = names[shift:] + names[:shift]
                first = None
                for name in order:
                    folder, env = arms[name]
                    cmd = [sys.executable, str(worker), str(dataset), "--worker",
                           "--truth-cache", str(args.truth_cache), "--seeds", str(seed),
                           "--arms", f"{name}={folder}={mode}", "--jobs", str(args.jobs),
                           "--check-distances"]
                    if args.graph_only:
                        cmd.append("--graph-only")
                    if args.degree_weighting:
                        cmd.append("--degree-weighting")
                    if args.refinement_audit:
                        cmd.append("--refinement-audit")
                    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
                    if proc.returncode:
                        sys.stderr.write(proc.stderr)
                        proc.check_returncode()
                    r = json.loads(proc.stdout)
                    policy = env.get("RINND_REFINE", "off")
                    if policy != "off":
                        tag = "REFINE_OLD" if policy == "trim" else "REFINE_FLAGS"
                        counts = [int(line.split()[1]) for line in proc.stderr.splitlines()
                                  if line.startswith(tag + " ")]
                        if len(counts) != 1:
                            raise ValueError(f"{policy} unavailable or inapplicable for {mode}")
                        r[tag.lower()] = counts[0]
                    if args.refinement_audit:
                        trace = [line.split() for line in proc.stderr.splitlines()
                                 if line.startswith("REFINEMENT ")]
                        if [int(t[1]) for t in trace] != r["sample_ids"]:
                            raise ValueError("missing or unmatched handoff sample")
                        r["handoff"] = [[int(t[2]), int(t[3]), float(t[4]), int(t[5]), int(t[6])]
                                        for t in trace]
                    r["settings"] = {key: v for key, v in env.items() if key.startswith("RINND_")}
                    if first is None:
                        first = r
                    validate(first, r, not args.allow_changes)
                    print(json.dumps(r), flush=True)
                    stats = r["stats"]
                    split = stats["approximate_iterations"]
                    gen = stats["update_generation_seconds"]
                    print(time.strftime("%T"), r["dataset"].split("-")[0], seed, mode, name,
                          *[round(x, 4) for x in (r.get("delivered_seconds", r["wall"]),
                            stats["leaf_initialization_seconds"], sum(gen[:split]), sum(gen[split:]),
                            stats["rescore_seconds"], 100*r["graph_recall"], 100*r.get("query_recall", 0))],
                          file=sys.stderr, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="+")
    parser.add_argument("--arms", nargs="+", required=True, metavar="NAME,FOLDER[,SETTING=VALUE...]")
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--modes", nargs="+", choices=["sq4", "sq8"], default=["sq4", "sq8"])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--truth-cache", type=Path, required=True)
    parser.add_argument("--graph-only", action="store_true")
    parser.add_argument("--degree-weighting", action="store_true")
    parser.add_argument("--refinement-audit", action="store_true",
                        help="include untimed handoff signals for sampled graph rows")
    parser.add_argument("--allow-changes", action="store_true",
                        help="compare algorithmic changes instead of requiring exact outputs")
    run(parser.parse_args())
