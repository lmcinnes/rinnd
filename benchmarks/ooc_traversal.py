"""Collect or validate the CCNews traversal experiment. See ooc_traversal.md."""

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from statistics import mean, median, quantiles
import subprocess
import sys


# Bits in the factorial design are dense, prefetch, and four-way scoring.
ARMS = ("gather", "dense", "prefetch", "dense_prefetch",
        "four", "dense_four", "prefetch_four", "all")
READERS = ("prototype", "stock", *ARMS)
SWEEPS = range(1, 5)


def collect(fixture, path):
    exe = Path("target/release/examples/ccnews")
    env = dict(os.environ, RAYON_NUM_THREADS="8")
    with path.open("x") as output:
        for sweep in SWEEPS:
            for bits in ((4, 8) if sweep % 2 else (8, 4)):
                print(f"Sweep {sweep}, SQ{bits}", file=sys.stderr, flush=True)
                subprocess.run(
                    [exe, fixture, "traversal", str(bits), str(sweep)],
                    env=env, stdout=output, check=True,
                )


def validate(rows):
    passes, profiles, parity = {}, {}, {}
    blocks = defaultdict(list)
    fixtures = 0
    for r in rows:
        if r["stage"] == "fixture":
            assert (r["n"], r["dim"], r["edges"]) == (495328, 768, 4717930)
            fixtures += 1
            continue
        bits, sweep = r["bits"], r["sweep"]
        if r["stage"] == "parity":
            assert (r["workers"], r["width"], r["queries"]) == (9, 16, 1000)
            assert (bits, sweep) not in parity
            parity[bits, sweep] = r["candidates_crc"]
            continue
        key = bits, sweep, r["rep"], r["engine"]
        dest = {"pass": passes, "profile": profiles}[r["stage"]]
        assert key not in dest and r["queries"] == 700
        assert r["cache"] == "profile" and r["depth"] == 0
        if r["stage"] == "pass":
            blocks[bits, sweep, r["rep"]].append(r["engine"])
        dest[key] = r

    assert fixtures == len(parity) == 2 * len(SWEEPS)
    assert passes.keys() == profiles.keys()
    assert len(passes) == 2 * len(SWEEPS) * len(READERS)**2
    groups = defaultdict(list)
    for bits in (4, 8):
        assert len({parity[bits, s] for s in SWEEPS}) == 1
        ref = passes[bits, 1, 0, "prototype"]
        assert ref["hits"] == (6661 if bits == 4 else 6670)
        assert ref["cw"] == 16 and ref["rw"] == (12 if bits == 4 else 10)
        assert abs(ref["eps"] - (0.1 if bits == 4 else 0.075)) < 1e-7
        for sweep in SWEEPS:
            positions, pairs = Counter(), Counter()
            for rep in range(len(READERS)):
                order = blocks[bits, sweep, rep]
                assert sorted(order) == sorted(READERS)
                positions.update(enumerate(order))
                pairs.update(zip(order, order[1:]))
                for engine in READERS:
                    key = bits, sweep, rep, engine
                    r, p = passes[key], profiles[key]
                    assert r["disk_bytes"] == 0, key
                    for k in ("cw", "rw", "eps", "hits", "ids_crc", "sets_crc", "scores_crc"):
                        assert r[k] == ref[k], (key, k)
                    assert r["recall"] == r["hits"] / 7000 >= 0.95
                    walk, rank = p["traversal"], p["rerank"]
                    assert 0 < walk["mean_us"] + rank["mean_us"] <= r["mean_us"] + 1e-6
                    groups[bits, engine].append(dict(
                        walk, rerank_us=rank["mean_us"], qps=r["qps"],
                        total_us=r["mean_us"], recall=r["recall"],
                    ))
            assert max(positions.values()) == max(pairs.values()) == 1
    return groups


def summarize(groups):
    print("Traversal in µs. QPS includes FP32 scoring and stage timers.\n")
    print("| SQ | Engine | Recall | Mean | p50 | p95 | p99 | Rerank | Total | QPS |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for bits in (4, 8):
        for name in READERS:
            g = groups[bits, name]
            fields = ("mean_us", "p50_us", "p95_us", "p99_us", "rerank_us", "total_us")
            values = " | ".join(f"{median(row[k] for row in g):.1f}" for k in fields)
            qps = median(r["qps"] for r in g)
            print(f"| {bits} | {name} | {g[0]['recall']:.2%} | {values} | {qps:,.0f} |")

    print("\nPaired traversal savings in µs. Positive values are faster.\n")
    print("| SQ | Toggle | By itself | Added last | Average effect | IQR of effect | Wins |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for bits in (4, 8):
        means = [[r["mean_us"] for r in groups[bits, name]] for name in ARMS]
        for flag in (1, 2, 4):
            # Four matched comparisons per toggle in each ten-pass block.
            savings = [
                [v[m] - v[m | flag] for m in range(8) if not m & flag]
                for v in zip(*means)
            ]
            effects = [mean(d) for d in savings]
            lo, mid, hi = quantiles(effects, n=4, method="inclusive")
            print(
                f"| {bits} | {ARMS[flag]} | {median(d[0] for d in savings):+.2f} | "
                f"{median(d[-1] for d in savings):+.2f} | {mid:+.2f} | "
                f"{lo:+.2f} to {hi:+.2f} | {sum(v > 0 for v in effects)}/{len(effects)} |"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, help="measurements file")
    parser.add_argument("--collect", type=Path, metavar="FIXTURE", help="run a new benchmark")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.jsonl)
    summarize(validate([json.loads(line) for line in args.jsonl.read_text().splitlines()]))
