"""Matched candidate-generation experiments with optional sampled pair accounting."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from sq8_schedule import order

FIELDS = ("comparisons", "hub_pairs", "pairs", "offers", "distinct_offers", "already_present")
LISTS = tuple(f"{kind}_{stat}" for kind in ("new", "union")
              for stat in ("covered", "incidences", "squares", "maximum"))
WEIGHTED = ("radius", "sketch", "repeat", "combined")
ROUTES = (*WEIGHTED, "mutual", "external", "support", "redundant", "breadth", "avoid", "prefer")
PRIORS = (*ROUTES, "degree", "newdegree", "front", "square", "sparse", "frozen", "online", "full", "traffic",
          "direction", "near", "margin", "bridge", "stalled", "moving", "taper", "fresh", "quiet")
COVERAGE = ("id", "degree", "hubs", "lists", "present", "possible", "covered", "visits")
MASKS = ("present_bits", "possible_bits", "covered_bits")
PROBES = ("sample_degree", "radius", "repeat", "redundant", "reachable", "alternatives")


def settings(arm):
    if arm in ("base", "uniform"):
        return {}
    if arm.partition("+")[0] in ("rare", "common", "busy", "sparsehub"):
        keep, _, strategy = arm.partition("+")
        rule = settings(strategy)
        if rule.get("RINND_RANK") != "degree" or rule.get("RINND_RANK_ROUNDS") != "99":
            raise ValueError("adaptive allocation requires degree priorities through completion")
        return dict(rule, RINND_KEEP="sparse" if keep == "sparsehub" else keep)
    if arm.startswith("free+"):
        return settings(arm[5:])
    if "+" in arm:
        parts = arm.split("+")
        if len(parts) != 2:
            raise ValueError(arm)
        combined = {**settings(parts[0]), **settings(parts[1])}
        if "RINND_RANK" not in combined or not ("RINND_EXPOSURE" in combined or "RINND_EARLY_CANDIDATES" in combined):
            raise ValueError("combine one heap policy with a filter or width")
        return combined
    method, level, rounds = arm.split("-")
    if method in ROUTES:
        minimum = 1 if method in WEIGHTED else 0
        if not minimum <= int(level) <= 100 or int(rounds) < 1:
            raise ValueError(arm)
        return dict(RINND_RANK=method, RINND_RANK_SCALE="2", RINND_RANK_ROUNDS=rounds,
                    RINND_ROUTE_LEVEL=level)
    if method == "width":
        if not 1 <= int(level) < 30 or int(rounds) < 1:
            raise ValueError(arm)
        return dict(RINND_EARLY_CANDIDATES=level, RINND_EARLY_ROUNDS=rounds)
    if method in ("near", "margin", "bridge"):
        if int(level) not in (1, 2, 4, 8) or int(rounds) < 1:
            raise ValueError(arm)
        return dict(RINND_RANK=method, RINND_RANK_POWER=level, RINND_RANK_SCALE="2", RINND_RANK_ROUNDS=rounds)
    if method in ("old", "olddegree", "history", *PRIORS):
        if not 1 <= int(level) <= 256 or int(rounds) < 1:
            raise ValueError(arm)
        return dict(RINND_RANK=method, RINND_RANK_SCALE=level, RINND_RANK_ROUNDS=rounds)
    if method not in ("disjoint", "forward", "triangle", "shared", "random", "anchor", "adjusted",
                      "reverse", "common", "both", "fast", "blend"):
        raise ValueError(arm)
    if not 0 <= int(level) <= 256 or int(rounds) < 1:
        raise ValueError(arm)
    if method in ("anchor", "adjusted") and int(level) > 100:
        raise ValueError(arm)
    return dict(RINND_EXPOSURE=method, RINND_EXPOSURE_LEVEL=level, RINND_EXPOSURE_ROUNDS=rounds)


def audit(stderr, rounds, weighted=False):
    values = []
    counts = []
    for line in stderr.splitlines():
        if line.startswith("EXPOSURE "):
            values.append(dict(zip(FIELDS, map(int, line.split()[1:]), strict=True)))
        elif line.startswith("LISTS "):
            counts.append(dict(zip(LISTS, map(int, line.split()[1:]), strict=True)))
        else:
            print(line, file=sys.stderr)
    if len(values) != rounds or ((weighted or counts) and len(counts) != rounds):
        raise RuntimeError("missing diagnostics")
    for v, c in zip(values, counts):
        v.update(c)
    return values


def coverage(stderr, sample):
    records = []
    paths = []
    probes = []
    for line in stderr.splitlines():
        if line.startswith("ROUTES "):
            probes.append(tuple(map(int, line.split()[1:])))
        if line.startswith("PARTNERS "):
            paths.append(tuple(map(int, line.split()[1:])))
        if line.startswith("COVERAGE "):
            values = list(map(int, line.split()[1:]))
            fields = COVERAGE if len(values) == len(COVERAGE) else COVERAGE + MASKS
            r = dict(zip(fields, values, strict=True))
            if "covered_bits" in r:
                if (any(not 0 <= r[k] < 1 << 30 or r[k].bit_count() != r[k[:-5]] for k in MASKS)
                        or r["present_bits"] & r["possible_bits"] or r["covered_bits"] & ~r["possible_bits"]):
                    raise ValueError("inconsistent reference masks")
            if not (0 <= r["covered"] <= r["possible"] <= 30 - r["present"] <= 30
                    and 0 <= r["lists"] <= r["hubs"] and r["visits"] >= r["covered"]):
                raise ValueError("invalid first-join coverage")
            records.append(r)
    if not records or [r["id"] for r in records] != sample:
        raise ValueError("unmatched coverage sample")
    if probes:
        for r, (q, *values) in zip(records, probes, strict=True):
            r.update(zip(PROBES, values, strict=True))
            if (q != r["id"] or not 0 <= r["alternatives"] <= r["reachable"] <= r["possible"]
                    or not 0 <= r["sample_degree"] <= r["degree"] or r["redundant"] < 0
                    or any(not r["sample_degree"] <= r[k] <= 255 for k in ("radius", "repeat"))):
                raise ValueError("inconsistent route estimates")
    if paths:
        for r, (q, visits, distinct, old, code, exact) in zip(records, paths, strict=True):
            bits = code | exact
            if (q != r["id"] or not 0 <= old <= visits or not 0 <= distinct <= visits or not 0 <= bits < 1 << 30
                    or r["covered_bits"] & ~bits or bits.bit_count() > distinct):
                raise ValueError("inconsistent partner trace")
            r.update(partners=visits, distinct=distinct, met_bits=bits, as_old=old,
                     code_bits=code, exact_bits=exact)
    return records


def budget_records(stderr, stats):
    rows, other = [], []
    for line in stderr.splitlines():
        if line.startswith("BUDGET "):
            rows.append(dict(zip(("before", "used", "overlap", "nanoseconds"),
                                 map(int, line.split()[1:]), strict=True)))
        else:
            other.append(line)
    for row, logical in zip(rows, stats["join_pairs"], strict=True):
        if not 0 <= logical - row["used"] <= row["overlap"] or row["used"] > row["before"]:
            raise ValueError("inconsistent non-self comparisons")
    return rows, "\n".join(other)


def budget_settings(reference, percent):
    limits = [row["used"] for row in reference["pairs"]]
    # Protect all-new leaf work. Carry round slack forward, never borrow.
    limits[1:] = [n * percent // 100 for n in limits[1:]]
    return dict(RINND_PAIR_CAPS=",".join(map(str, limits)), RINND_CODE_ITERS=str(reference["code"]),
                RINND_REFRESH=str(reference["refresh"]))


def run(args):
    if args.control != "base" and ("base" not in args.arms or args.control in args.arms
                                   or args.control.startswith("free+")):
        raise ValueError("a custom control replaces base and cannot also be a treatment")
    if args.wide and (args.graph_only or args.modes != ["sq8"]):
        raise ValueError("--wide needs --modes sq8 and a searchable index")
    for group in [args.seeds, args.datasets, args.arms, args.modes]:
        if len(set(group)) != len(group):
            raise ValueError("duplicate run")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RINND_")}
    env.update(PYTHONPATH=str(args.extension.resolve()), RAYON_NUM_THREADS=str(args.jobs),
               OPENBLAS_NUM_THREADS=str(args.jobs), VECLIB_MAXIMUM_THREADS=str(args.jobs))
    if args.audit:
        env["RINND_EXPOSURE_AUDIT"] = "1"
    if args.wide:
        env["RINND_BUILD_WIDTH"] = "40"
    script = Path(__file__).with_name("build_comparison.py")
    for d, dataset in enumerate(args.datasets):
        for i, seed in enumerate(args.seeds):
            for mode in order(args.modes, i, d):
                # Use the stable mode index so reversing the mode order
                # cannot also undo the reversal of the treatment order.
                arms = list(order(args.arms, i, d + args.modes.index(mode)))
                if args.budget:
                    arms.insert(0, "calibration")
                for pos, arm in enumerate(arms):
                    overrides = settings(args.control if arm in ("base", "calibration") else arm)
                    capped = args.budget and arm not in ("base", "calibration") and not arm.startswith("free+")
                    if "RINND_KEEP" in overrides and not capped:
                        raise ValueError("hub allocation needs a comparison budget")
                    if arm == "calibration":
                        overrides["RINND_PAIR_CAPS"] = "measure"
                    elif capped:
                        overrides.update(budget_settings(reference, args.budget))
                    cmd = [sys.executable, str(script), str(dataset), "--worker", "--seeds", str(seed),
                           "--arms", f"{arm}={args.extension}={mode}", "--jobs", str(args.jobs),
                           "--truth-cache", str(args.truth_cache)]
                    if args.graph_only:
                        cmd.append("--graph-only")
                    if args.coverage and arm != "calibration":
                        cmd.append("--coverage")
                    if args.wide:
                        cmd.extend(["--initial-single-pass-rounds", "2"])
                    p = subprocess.run(cmd, env={**env, **overrides}, text=True, capture_output=True)
                    if p.returncode:
                        print(p.stderr, file=sys.stderr)
                        p.check_returncode()
                    r = json.loads(p.stdout)
                    s = r["stats"]
                    if args.wide and (s["initial_single_pass_rounds"] != 2 or s["approximate_width"] != 40):
                        raise RuntimeError("width or sampling override ignored")
                    if (s["progressive_bits"] != int(mode[-1]) or len(r["graph_hits"]) != 4096
                            or r["graph_only"] != args.graph_only
                            or any(r[k] for k in ("duplicate_graph_ids", "missing_graph_ids", "self_ids"))
                            or (not args.graph_only and (len(r["query_hits"]) != 1000
                                or r["search"] != "sq4" or r["duplicate_query_ids"]))):
                        raise RuntimeError("invalid build or measurement")
                    r["position"] = pos - int(bool(args.budget))
                    r["control"] = args.control
                    stderr = p.stderr
                    if arm == "calibration":
                        counts, stderr = budget_records(stderr, s)
                        reference = dict(pairs=counts, code=s["approximate_iterations"],
                                         refresh=s["rescore_refresh"], graph=r["graph_sha256"])
                        continue
                    if args.budget:
                        r["calibration"] = reference
                        if arm == "base" and r["graph_sha256"] != reference["graph"]:
                            raise RuntimeError("calibration graph mismatch")
                    if capped:
                        r["budget_pct"] = args.budget
                        r["pairs"], stderr = budget_records(stderr, s)
                        if s["approximate_iterations"] != reference["code"] or s["rescore_refresh"] != reference["refresh"]:
                            raise RuntimeError("unmatched precision schedule")
                        credit = 0
                        limits = map(int, overrides["RINND_PAIR_CAPS"].split(","))
                        for cap, row in zip(limits, r["pairs"], strict=True):
                            credit += cap - row["used"]
                            if credit < 0:
                                raise RuntimeError("exceeded comparison budget")
                        if (arm == "uniform" and args.control == "base" and args.budget == 100
                                and r["graph_sha256"] != reference["graph"]):
                            raise RuntimeError("replay changed the baseline graph")
                    if args.coverage:
                        r["coverage"] = coverage(stderr, r.pop("sample_ids"))
                        stderr = "\n".join(s for s in stderr.splitlines()
                                           if not s.startswith(("COVERAGE ", "PARTNERS ", "ROUTES ")))
                    r["audit"] = audit(stderr, len(s["updates"]) if args.audit else 0,
                                       "RINND_RANK" in overrides)
                    print(json.dumps(r), flush=True)
                    detail = (f"delivered {r['delivered_seconds']:.3f}s" if args.graph_only
                              else f"Q {100*r['query_recall']:.3f}")
                    print(time.strftime("%H:%M:%S"), dataset.stem.split("-")[0], seed, mode, arm,
                          f"{r['wall']:.3f}s {r['peak_bytes']/2**20:.0f}MiB "
                          f"G {100*r['graph_recall']:.3f} {detail} "
                          f"P {sum(s['join_pairs'])/1e6:.1f} U {sum(s['emitted_updates'])/1e6:.1f}",
                          file=sys.stderr, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets", type=Path, nargs="+")
    p.add_argument("--extension", type=Path, required=True)
    p.add_argument("--truth-cache", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, required=True)
    p.add_argument("--arms", nargs="+", required=True, help="base or strategy-level-rounds")
    p.add_argument("--modes", nargs="+", choices=("sq4", "sq8"), default=["sq4", "sq8"])
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--control", default="base", help="strategy used for the base arm and budget calibration")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--coverage", action="store_true", help="trace first-join coverage and all sampled partners, invalidates timings")
    p.add_argument("--graph-only", action="store_true")
    p.add_argument("--wide", action="store_true", help="use 40 slots and two single-pass rounds for all SQ8 arms")
    p.add_argument("--budget", type=int, choices=range(1, 101), metavar="PERCENT",
                   help="replay this fraction of baseline comparisons after round one. "
                        "base and free+ arms remain unmodified. uniform replays ordinary priorities")
    run(p.parse_args())
