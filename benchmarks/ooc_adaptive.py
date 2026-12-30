"""Run or validate the production CCNews traversal comparison on macOS."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess

from ooc_mmap import collect, mid, validate

HERE = Path(__file__).resolve().parent
# Original coalesced 16 KiB read totals for all 700 held-out queries.
BYPASS_BYTES = {4: 146292736, 8: 122585088}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_output(records):
    """Require byte-identical result checksums across all builds and budgets."""
    for bits in (4, 8):
        answers = {
            (r["hits"], r["ids_crc"], r["sets_crc"], r["scores_crc"])
            for r in records if r["stage"] == "pass" and r["bits"] == bits
        }
        assert len(answers) == 1, (bits, answers)


def tracking_groups(rows):
    passes, profiles = {}, {}
    for r in rows:
        key = r["bits"], r["engine"], r["cache"], r["rep"]
        dest = {"pass": passes, "profile": profiles}[r["stage"]]
        assert key not in dest and r["queries"] == 700
        assert r["depth"] == (4 if r["cache"] == "bypass" else 0)
        dest[key] = r
    groups = defaultdict(list)
    for bits in (4, 8):
        for name in ("dense", "sparse"):
            for mode in ("warm", "profile", "bypass"):
                for rep in range(12):
                    key = bits, name, mode, rep
                    r = passes.pop(key)
                    assert r["disk_bytes"] == (BYPASS_BYTES[bits] if mode == "bypass" else 0), key
                    assert r["cw"] == 16 and r["rw"] == (12 if bits == 4 else 10)
                    assert abs(r["eps"] - (0.1 if bits == 4 else 0.075)) < 1e-7
                    assert r["recall"] == r["hits"] / 7000 >= 0.95
                    if mode != "warm":
                        p = profiles.pop(key)
                        r["traversal"], r["rerank"] = p["traversal"], p["rerank"]
                        elapsed = r["traversal"]["mean_us"] + r["rerank"]["mean_us"]
                        assert 0 < elapsed <= r["mean_us"] + 1e-6
                    groups[bits, name, mode].append(r)
    assert not passes and not profiles
    return groups


def summarize(before, after, tracking):
    for cache, label in [
        ("warm", "Warm"),
        ("cold_rows", "Initially cold FP32 rows"),
        ("first", "Fully cold start"),
    ]:
        print(f"\n{label}, times in µs per query\n")
        print("| SQ | Reader | Old mean | New mean | New p95 | Old QPS | New QPS | Change | Walk | Rerank |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for bits in (4, 8):
            readers = [("mmap", 0), ("buffered", 4)]
            if cache != "first":
                readers.insert(0, ("prototype", 0))
            if cache == "warm":
                readers.append(("buffered", 1))
            for engine, depth in readers:
                key = bits, engine, depth, cache
                old, new = before[key], after[key]
                profiled = after[bits, engine, depth, "profile"] if cache == "warm" else new
                name = f"Depth {depth}" if depth else engine
                qps = mid(new, "qps")
                old_qps = mid(old, "qps")
                print(
                    f"| {bits} | {name} | {mid(old, 'mean_us'):,.1f} | {mid(new, 'mean_us'):,.1f} | "
                    f"{mid(new, 'p95_us'):,.1f} | {old_qps:,.0f} | {qps:,.0f} | "
                    f"{qps / old_qps - 1:+.1%} | {mid(profiled, 'mean_us', 'traversal'):,.1f} | "
                    f"{mid(profiled, 'mean_us', 'rerank'):,.1f} |"
                )
    print("\nTracking by budget, times in µs per query\n")
    print("| SQ | Tracking | Reader | Mean | p95 | QPS | Pooled QPS | Walk | Rerank |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for bits in (4, 8):
        for mode, label in [("warm", "Warm mmap"), ("bypass", "Uncached depth 4")]:
            for name in ("dense", "sparse"):
                g = tracking[bits, name, mode]
                p = tracking[bits, name, "profile"] if mode == "warm" else g
                pooled = len(g) / sum(1 / r["qps"] for r in g)
                print(
                    f"| {bits} | {name} | {label} | {mid(g, 'mean_us'):.1f} | "
                    f"{mid(g, 'p95_us'):.1f} | {mid(g, 'qps'):,.0f} | {pooled:,.0f} | "
                    f"{mid(p, 'mean_us', 'traversal'):.1f} | {mid(p, 'mean_us', 'rerank'):.1f} |"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, metavar="FIXTURE", help="run new measurements")
    parser.add_argument("--results-dir", type=Path, default=HERE)
    parser.add_argument("--before", type=Path, default=HERE / "ooc_adaptive_before.jsonl")
    args = parser.parse_args()
    after = args.results_dir / "ooc_adaptive_results.jsonl"
    tracking = args.results_dir / "ooc_adaptive_tracking.jsonl"
    if args.collect:
        args.results_dir.mkdir(parents=True, exist_ok=True)
        collect(args.collect, after)
        with tracking.open("x") as output:
            for sweep, bits in enumerate(("4", "8"), start=1):
                subprocess.run(
                    ["target/release/examples/ccnews", args.collect, "tracking", bits, str(sweep)],
                    env=dict(os.environ, RAYON_NUM_THREADS="8"), stdout=output, check=True,
                )
    old, new, control = read(args.before), read(after), read(tracking)
    check_output(old + new + control)
    summarize(validate(old), validate(new), tracking_groups(control))


if __name__ == "__main__":
    main()
