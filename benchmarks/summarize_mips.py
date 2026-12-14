"""Summarize matched VIBE MIPS replays, keeping build and search precision separate."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np


def compare(builds):
    groups = defaultdict(list)
    seeds = defaultdict(set)
    settings = {}
    for build in builds:
        name, bits, seed = (build[k] for k in ("dataset", "bits", "seed"))
        if seed in seeds[name, bits]:
            raise ValueError(f"duplicate build for {name}, SQ{bits}, seed {seed}")
        seeds[name, bits].add(seed)
        if not np.isclose(np.mean(build["graph_hits"]) / 30, build["graph_recall"]):
            raise ValueError("invalid graph recall")
        seen = set()
        for search in build["searches"]:
            sb = search["bits"]
            records = {(r["k"], r["entries"]): r for r in search["records"]}
            if len(records) != len(search["records"]) or sb in seen:
                raise ValueError("duplicate search")
            seen.add(sb)
            config = (build["reference_sha256"], build["jobs"], sorted(records))
            if settings.setdefault(name, config) != config:
                raise ValueError(f"unmatched sample or settings for {name}")
            for (k, count), r in records.items():
                if (r["width"] != 2*k or r["epsilon"] != 0.01 or len(r["query_hits"]) != 1000
                        or not np.isclose(np.mean(r["query_hits"]) / k, r["recall"])):
                    raise ValueError("invalid query or settings")
                if count:
                    base = records[k, 0]
                    groups[name, bits, sb, k, count].append((build, base, r))
        if seen != {4, 8}:
            raise ValueError("expected both search precisions")
    for name in settings:
        if seeds[name, 4] != seeds[name, 8]:
            raise ValueError(f"unpaired construction seeds for {name}")

    for key, group in sorted(groups.items()):
        name, bits, sb, k, count = key
        builds, bases, candidates = zip(*group)
        a, b = (np.array([r["query_hits"] for r in arm]) * (100 / k)
                for arm in (bases, candidates))
        base_us, candidate_us = (np.array([np.mean(r["mean_us"]) for r in arm])
                                 for arm in (bases, candidates))
        delta = (b - a).mean(axis=1)
        ratio = candidate_us / base_us - 1
        yield dict(
            dataset=name, build_bits=bits, search_bits=sb, k=k, entries=count, seeds=len(group),
            build_s=np.median([r["wall"] for r in builds]),
            graph_pct=100 * np.mean([r["graph_recall"] for r in builds]),
            entry_ms=1000 * np.median([np.mean(r["entry_seconds"]) for r in candidates]),
            baseline_pct=a.mean(), recall_pct=b.mean(), delta_pp=delta.mean(),
            min_pp=delta.min(), max_pp=delta.max(),
            baseline_us=np.median(base_us), mean_us=np.median(candidate_us),
            latency_change_pct=100 * np.median(ratio), slower_seeds=np.count_nonzero(ratio > 0),
            baseline_p95_us=np.median([r["p95_us"] for r in bases]),
            p95_us=np.median([r["p95_us"] for r in candidates]),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    rows = list(compare(json.loads(line) for p in args.results for line in p.read_text().splitlines()))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
