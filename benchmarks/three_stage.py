"""Compare SQ4, SQ8 and SQ4 -> SQ8 -> FP32 using a bench-internals extension."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def settings(arm):
    """Use SQ4 rounds, SQ8 cap and SQ8 heap width, optionally a final refresh."""
    if arm in ("sq4", "sq8"):
        return arm, {}
    if arm == "sq8-40-sp":
        # Match the wider heap and initial sampling of 2-99-40-sp while
        # removing the SQ4 stage entirely.
        return "sq8", dict(RINND_BUILD_WIDTH=40, RINND_EARLY_ROUNDS=2, RINND_EARLY_SINGLE_PASS=1)
    single_pass = arm.endswith("-sp")
    parts = arm.removesuffix("-sp").split("-")
    if len(parts) not in (3, 4) or any(not p.isdecimal() for p in parts):
        raise ValueError(f"expected sq4, sq8 or ROUNDS4-ROUNDS8-WIDTH8[-REFRESH][-sp], got {arm}")
    first, middle, width, *refresh = map(int, parts)
    if first not in (1, 2) or middle < 1 or not 30 <= width <= 40:
        raise ValueError(f"invalid schedule {arm}")
    config = dict(RINND_CODE_ITERS=first, RINND_SQ8_ROUNDS=middle,
                  RINND_SQ8_WIDTH=width, RINND_REFRESH=refresh[0] if refresh else 0)
    if single_pass:
        config.update(RINND_EARLY_SINGLE_PASS=1, RINND_EARLY_ROUNDS=first)
    return "sq4", config


def validate(stats, config):
    middle = stats["intermediate_iterations"]
    coded = stats["approximate_iterations"]
    if "RINND_SQ8_ROUNDS" not in config:
        if "RINND_BUILD_WIDTH" in config and stats["approximate_width"] != config["RINND_BUILD_WIDTH"]:
            raise RuntimeError("unexpected SQ8 control width")
        if middle or stats["intermediate_width"]:
            raise RuntimeError("unexpected SQ8 stage in control")
        return
    if not (0 < middle <= config["RINND_SQ8_ROUNDS"]
            and coded - middle == config["RINND_CODE_ITERS"]
            and stats["intermediate_width"] == config["RINND_SQ8_WIDTH"]
            and stats["rescore_refresh"] == config["RINND_REFRESH"]
            and coded < len(stats["updates"])):
        raise RuntimeError("unexpected precision schedule")


def run(args):
    if len(set(args.arms)) != len(args.arms) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("duplicate arm or seed")
    arms = {name: settings(name) for name in args.arms}
    script = Path(__file__).with_name("build_comparison.py")
    env = {k: v for k, v in os.environ.items() if not k.startswith("RINND_")}
    env.update(PYTHONPATH=str(args.extension.resolve()), RAYON_NUM_THREADS=str(args.jobs),
               OPENBLAS_NUM_THREADS=str(args.jobs), VECLIB_MAXIMUM_THREADS=str(args.jobs))
    for dataset in args.datasets:
        for i, seed in enumerate(args.seeds):
            shift = i % len(arms)
            for arm in args.arms[shift:] + args.arms[:shift]:
                mode, config = arms[arm]
                print(time.ctime(), dataset.stem, seed, arm, file=sys.stderr, flush=True)
                cmd = [sys.executable, str(script), str(dataset), "--worker", "--seeds", str(seed),
                       "--arms", f"{arm}={args.extension}={mode}", "--jobs", str(args.jobs),
                       "--truth-cache", str(args.truth_cache)]
                raw = subprocess.check_output(cmd, env={**env, **{k: str(v) for k, v in config.items()}},
                                              text=True)
                r = json.loads(raw)
                validate(r["stats"], config)
                print(f"{r['wall']:.3f}s {r['peak_bytes'] / 2**20:.1f} MiB "
                      f"graph {r['graph_recall']:.5f} query {r['query_recall']:.5f}",
                      file=sys.stderr, flush=True)
                print(raw.strip(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="+")
    parser.add_argument("--extension", type=Path, required=True)
    parser.add_argument("--truth-cache", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    run(parser.parse_args())
