"""Validate and summarize the CCNews mmap comparison. See ooc_mmap.md."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

ENGINES = [("prototype", 0), ("mmap", 0), ("buffered", 1), ("buffered", 4)]
COLD_ROWS = [("prototype", 0), ("mmap", 0), ("buffered", 4)]
START = [("start_mmap", 4), ("start_buffered", 8), ("start_buffered", 4), ("start_mmap", 8)]


def collect(fixture, path):
    exe = Path("target/release/examples/ccnews")
    env = dict(os.environ, RAYON_NUM_THREADS="8")
    with path.open("x") as output:
        for sweep in range(1, 5):
            jobs = ([("profile", 4), ("profile", 8)] if sweep <= 2 else []) + START
            if sweep % 2 == 0:
                jobs.reverse()
            for engine, bits in jobs:
                print(f"Sweep {sweep}, {engine} SQ{bits}", file=sys.stderr, flush=True)
                subprocess.run(
                    [exe, fixture, engine, str(bits), str(sweep)],
                    env=env, stdout=output, check=True,
                )
        for bits in ("4", "8"):
            print(f"Cold FP32 rows, SQ{bits}", file=sys.stderr, flush=True)
            subprocess.run(
                [exe, fixture, "cold_rows", bits, "1"], env=env, stdout=output, check=True
            )


def validate(rows):
    passes, profiles, cache = {}, {}, {}
    for r in rows:
        if r["stage"] == "fixture":
            assert r["n"] == 495328 and r["edges"] == 4717930
            continue
        key = r["bits"], r["engine"], r["sweep"]
        if r["stage"] == "cache":
            assert (*key, r["when"]) not in cache
            cache[(*key, r["when"])] = r
            continue
        key = (*key, r["depth"], r["cache"], r["rep"])
        dest = {"pass": passes, "profile": profiles}[r["stage"]]
        assert key not in dest and r["queries"] == 700
        dest[key] = r

    groups = defaultdict(list)
    for bits in (4, 8):
        ref = passes[bits, "prototype", 1, 0, "warm", 0]
        assert ref["hits"] == (6661 if bits == 4 else 6670)
        for engine, depth in ENGINES:
            # Mode, number of sweeps, passes in each sweep.
            modes = [("warm", 2, 12), ("profile", 2, 12)]
            if (engine, depth) in COLD_ROWS:
                modes.append(("cold_rows", 3, 1))
                for sweep in range(1, 4):
                    state = cache.pop((bits, engine, sweep, "before_rows"))
                    assert state["fp32_resident"] == 0
                    assert state["search_resident"] >= (300 if bits == 4 else 481) * 2**20
            if (engine, depth) in (("mmap", 0), ("buffered", 4)):
                modes += [("first", 4, 1), ("repeat", 4, 1)]
                for sweep in range(1, 5):
                    for when in ("before_open", "first", "repeat"):
                        state = cache.pop((bits, engine, sweep, when))
                        for k in ("search_resident", "fp32_resident"):
                            assert (state[k] == 0) == (when == "before_open"), state
            for mode, sweeps, reps in modes:
                for sweep in range(1, sweeps + 1):
                    for rep in range(reps):
                        key = bits, engine, sweep, depth, mode, rep
                        r = passes.pop(key)
                        for field in ("cw", "rw", "eps", "hits", "ids_crc", "sets_crc", "scores_crc"):
                            assert r[field] == ref[field], (key, field)
                        assert r["cw"] == 16 and r["rw"] == (12 if bits == 4 else 10)
                        assert r["recall"] == r["hits"] / 7000 >= 0.95
                        if mode == "cold_rows":
                            assert r["disk_bytes"] > 0
                        elif mode == "first":
                            assert r["disk_bytes"] > 0 and r["pageins"] > 0
                        else:
                            assert r["disk_bytes"] == 0, r
                        if mode != "warm":
                            phases = profiles.pop(key)
                            for stage in ("traversal", "rerank"):
                                r[stage] = phases[stage]
                            measured = r["traversal"]["mean_us"] + r["rerank"]["mean_us"]
                            assert 0 < measured <= r["mean_us"] + 1e-6, key
                        groups[bits, engine, depth, mode].append(r)
    assert not (passes or profiles or cache)
    return groups


def mid(rows, key, phase=None):
    return median((r[phase] if phase else r)[key] for r in rows)


def summarize(groups):
    print("Warm passes, times in µs. Stage means come from separate profiled passes.\n")
    print("| SQ | Reader | Depth | Recall | Mean | p50 | p95 | p99 | QPS | Pooled QPS | Walk | Rerank |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for bits in (4, 8):
        for name, depth in ENGINES:
            g = groups[bits, name, depth, "warm"]
            p = groups[bits, name, depth, "profile"]
            pooled = len(g) / sum(1 / r["qps"] for r in g)
            print(
                f"| {bits} | {name} | {depth} | {g[0]['recall']:.2%} | "
                f"{mid(g,'mean_us'):.1f} | {mid(g,'p50_us'):.1f} | {mid(g,'p95_us'):.1f} | "
                f"{mid(g,'p99_us'):.1f} | {mid(g,'qps'):,.0f} | {pooled:,.0f} | "
                f"{mid(p,'mean_us','traversal'):.1f} | {mid(p,'mean_us','rerank'):.1f} |"
            )
    print("\nWarm graph, initially cold FP32 rows, times in µs.\n")
    print("| SQ | Reader | Mean | p95 | QPS | Walk | Rerank | OS read MiB |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for bits in (4, 8):
        for name, depth in COLD_ROWS:
            g = groups[bits, name, depth, "cold_rows"]
            print(
                f"| {bits} | {name} | {mid(g,'mean_us'):.1f} | "
                f"{mid(g,'p95_us'):.1f} | {mid(g,'qps'):,.0f} | "
                f"{mid(g,'mean_us','traversal'):.1f} | {mid(g,'mean_us','rerank'):.1f} | "
                f"{mid(g,'disk_bytes')/2**20:.1f} |"
            )
    print("\nIsolated starts, times in ms. RSS is from the subsequent warm repeat.\n")
    print("| SQ | Reader | Mean | p95 | QPS | Walk | Rerank | OS read MiB | Warm RSS MiB |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for bits in (4, 8):
        for name, depth in [("mmap", 0), ("buffered", 4)]:
            g = groups[bits, name, depth, "first"]
            warm = groups[bits, name, depth, "repeat"]
            print(
                f"| {bits} | {name} | {mid(g,'mean_us')/1000:.3f} | "
                f"{mid(g,'p95_us')/1000:.3f} | {mid(g,'qps'):,.0f} | "
                f"{mid(g,'mean_us','traversal')/1000:.3f} | {mid(g,'mean_us','rerank')/1000:.3f} | "
                f"{mid(g,'disk_bytes')/2**20:.1f} | {mid(warm,'rss')/2**20:.1f} |"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path, help="results file")
    parser.add_argument("--collect", type=Path, metavar="FIXTURE", help="run a new benchmark")
    args = parser.parse_args()
    if args.collect:
        collect(args.collect, args.jsonl)
    summarize(validate([json.loads(line) for line in args.jsonl.read_text().splitlines()]))
