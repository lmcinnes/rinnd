"""Run paired SQ8 width and sampling experiments using a bench-internals build."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

FACTORIAL = ("w38r0", "w40r0", "w38r2", "w40r2")
# Two extra points check the slope on the other side of 40 slots / two rounds.
SCHEDULES = (*FACTORIAL, "w42r2", "w40r3")


def settings(arm):
    match = re.fullmatch(r"w([1-9][0-9]*)r(0|[1-9][0-9]*)", arm)
    if not match or int(match[1]) < 30:
        raise ValueError(f"expected wWIDTHrROUNDS with width >= 30, got {arm!r}")
    return int(match[1]), int(match[2])


def order(arms, seed_number, dataset_number):
    # Reverse each consecutive pair of seed orders. Each contrast has the
    # same number of runs in either order for any even number of seeds.
    offset = (dataset_number + seed_number // 2) % len(arms)
    rotated = arms[offset:] + arms[:offset]
    return rotated[::-1] if seed_number % 2 else rotated


def validate(r, tile=None):
    width, rounds = settings(r["arm"])
    s = r["stats"]
    if (r["mode"] != "sq8" or s["progressive_bits"] != 8 or s["approximate_width"] != width
            or s["initial_single_pass_rounds"] != rounds or s["adaptive_handoff"]
            or s["intermediate_iterations"] or not s["approximate_iterations"]
            or s["approximate_iterations"] < rounds or (tile is not None and s["join_tile_rows"] != tile)):
        raise ValueError(f"SQ8 schedule mismatch for {r['dataset']} {r['arm']} {r['seed']}")
    if (r["graph_only"] or r["search"] != "sq4" or r["sample_size"] != 4096
            or len(r["query_hits"]) != 1000 or len(r["short_query_rows"]) != r["short_queries"]
            or any(r[k] for k in ("duplicate_graph_ids", "missing_graph_ids", "self_ids", "duplicate_query_ids"))
            or sum(r["query_hits"]) > 100000 - r["missing_query_ids"]):
        raise ValueError("invalid graph or query measurements")


def run(args):
    for values in (args.arms, args.datasets, args.seeds):
        if len(set(values)) != len(values):
            raise ValueError("duplicate arms, datasets or seeds")
    configs = {name: settings(name) for name in args.arms}
    env = {k: v for k, v in os.environ.items() if not k.startswith("RINND_")}
    env.update(PYTHONPATH=str(args.extension.resolve()), RAYON_NUM_THREADS=str(args.jobs),
               OPENBLAS_NUM_THREADS=str(args.jobs), VECLIB_MAXIMUM_THREADS=str(args.jobs))
    if args.tile is not None:
        env["RINND_SQ8_TILE"] = str(args.tile)
    script = Path(__file__).with_name("build_comparison.py")
    for d, dataset in enumerate(args.datasets):
        for i, seed in enumerate(args.seeds):
            for pos, arm in enumerate(order(args.arms, i, d)):
                width, rounds = configs[arm]
                print(time.ctime(), dataset.stem, seed, arm, file=sys.stderr, flush=True)
                cmd = [sys.executable, str(script), str(dataset), "--worker", "--seeds", str(seed),
                       "--arms", f"{arm}={args.extension}=sq8", "--jobs", str(args.jobs),
                       "--truth-cache", str(args.truth_cache)]
                # Leave the actual control's defaults untouched.
                child = env.copy()
                if width != 38:
                    child["RINND_BUILD_WIDTH"] = str(width)
                if rounds:
                    cmd.extend(["--initial-single-pass-rounds", str(rounds)])
                r = json.loads(subprocess.check_output(cmd, env=child, text=True))
                validate(r, args.tile)
                r["position"] = pos
                print(json.dumps(r), flush=True)
                print(f"{r['wall']:.3f}s {r['peak_bytes']/2**20:.1f} MiB "
                      f"graph {r['graph_recall']:.5f} query {r['query_recall']:.5f} "
                      f"short {r['short_queries']}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="+")
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--truth-cache", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=SCHEDULES)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--tile", type=int, choices=(0, 1, 2, 4))
    run(parser.parse_args())
