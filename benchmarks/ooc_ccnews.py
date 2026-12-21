"""Collect or validate isolated CCNews search runs on macOS. See ooc_ccnews.md."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

# Reverse the order in the second sweep. One child at a time.
ORDER = "ooc4 direct8 prototype4 ram8 native4 ooc8 direct4 prototype8 ram4 native8".split()
# Expected 16 KiB reads from the original prototype's held-out candidate sets.
DISK = {4: 146292736, 8: 122585088}
CASES = {
    "ram": [("warm", 0), ("cpu_sweep", 0)],
    "native": [("warm", 0), ("cpu_sweep", 0)],
    "prototype": [("cold_rows", 1), ("cold_rows", 4), ("warm", 0)],
    "ooc": [("first", 4), ("warm", 4), ("warm", 1)],
    "direct": [("first", 4), ("cold_rows", 4), ("cold_rows", 1)],
}


def collect(fixture, path):
    exe = Path("target/release/examples/ccnews")
    env = dict(os.environ, RAYON_NUM_THREADS="8")
    with path.open("x") as output:
        for sweep, order in enumerate([ORDER, ORDER[::-1]], start=1):
            for name in order:
                print(f"Sweep {sweep}, {name}", file=sys.stderr, flush=True)
                subprocess.run(
                    [exe, fixture, name[:-1], name[-1], str(sweep)],
                    env=env, stdout=output, check=True,
                )
        for bits in ("4", "8"):
            print(f"Interleaved SQ{bits}", file=sys.stderr, flush=True)
            subprocess.run(
                [exe, fixture, "paired", bits, "3"], env=env, stdout=output, check=True
            )


def validate(rows, paired=False):
    cases = defaultdict(list)
    for r in rows:
        if r["stage"] == "pass" and (r["sweep"] == 3) == paired:
            cases[r["engine"], r["bits"], r["cache"], r["depth"]].append(r)
    for bits in (4, 8):
        # All three shared-graph paths, including the paired control, must
        # reproduce the isolated prototype's ordered IDs and exact scores.
        reference = next(
            r for r in rows if r["stage"] == "pass" and r["sweep"] == 1
            and r["engine"] == "prototype" and r["bits"] == bits and r["cache"] == "warm"
        )
        for engine, modes in CASES.items():
            for cache, depth in modes:
                if paired and (
                    engine in ("ram", "native") or cache == "first"
                    or (cache == "cold_rows" and depth == 1)
                ):
                    continue
                key = engine, bits, cache, depth
                group = cases[key]
                reps = 12 if paired else (1 if cache in ("first", "cpu_sweep") else 6)
                sweeps = [3] if paired else [1, 2]
                assert sorted((r["sweep"], r["rep"]) for r in group) == [
                    (s, i) for s in sweeps for i in range(reps)
                ], key
                for r in group:
                    assert r["queries"] == 700 and r["cw"] == 16
                    assert r["rw"] == (12 if bits == 4 else 10)
                    assert r["hits"] >= 6650, (key, r["hits"])
                    if engine != "native":
                        assert r["eps"] == reference["eps"]
                        assert r["hits"] == reference["hits"]
                        assert r["sets_crc"] == reference["sets_crc"]
                        assert r["ids_crc"] == reference["ids_crc"]
                        assert r["scores_crc"] == reference["scores_crc"]
                    if cache == "first":
                        assert r["disk_bytes"] > DISK[bits] and r["pageins"] > 0
                    elif cache == "cold_rows":
                        assert r["disk_bytes"] == DISK[bits], r
                    else:
                        assert r["disk_bytes"] == 0, r
        if paired:
            continue
        for engine in ("ooc", "direct"):
            for sweep in (1, 2):
                cache = {
                    r["when"]: r for r in rows
                    if r["stage"] == "cache" and r["engine"] == engine
                    and r["bits"] == bits and r["sweep"] == sweep
                }
                start = cache["before_open"]
                assert start["fp32_resident"] == start["search_resident"] == 0
                end = cache["after_repeats"]
                assert end["search_resident"] > 0
                assert (end["fp32_resident"] == 0) == (engine == "direct")
    return cases


def summarize(cases, paired=False):
    print("| Engine | SQ | Cache | Depth | Passes | Recall | Mean µs | p50 | p95 | p99 | QPS | Pooled QPS | RSS MiB | Heap MiB | Disk KiB/q |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (engine, bits, cache, depth), group in sorted(cases.items()):
        def mid(k):
            return median(r[k] for r in group)

        pooled = len(group) / sum(1 / r["qps"] for r in group)
        # Paired runs contain more than one index. The CPU cache sweep owns
        # a large scratch buffer, so none of these are serving RSS samples.
        memory = ("— | —" if paired or cache == "cpu_sweep"
                  else f"{mid('rss')/2**20:,.1f} | {mid('heap')/2**20:,.1f}")
        print(
            f"| {engine} | {bits} | {cache} | {depth} | {len(group)} | {mid('recall'):.2%} | "
            f"{mid('mean_us'):.1f} | {mid('p50_us'):.1f} | {mid('p95_us'):.1f} | "
            f"{mid('p99_us'):.1f} | {mid('qps'):,.0f} | {pooled:,.0f} | "
            f"{memory} | "
            f"{mid('disk_bytes')/700/1024:.1f} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, help="results file")
    parser.add_argument("--collect", type=Path, metavar="FIXTURE", help="run a new benchmark")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.jsonl)
    rows = [json.loads(line) for line in args.jsonl.read_text().splitlines()]
    print("## Isolated measurements\n")
    summarize(validate(rows))
    print("\n## Interleaved timing control\n")
    summarize(validate(rows, paired=True), paired=True)
