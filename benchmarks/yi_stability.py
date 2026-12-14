"""Replay matched Yi SQ8 builds from schedule or exposure studies across search settings."""
import argparse
import json
import os
from pathlib import Path
import sys

import rinnd
from candidate_exposure import settings as exposure
from sq8_schedule import settings as schedule
from vibe_mips import read_split, sweep, fingerprint


def run(args):
    data, queries, distances = read_split(args.dataset)
    args.k = [100]
    if 0 not in args.entries or args.runs < 1:
        raise ValueError("need at least one pass and the zero-entry reference")
    seen = set()
    for row in map(json.loads, args.reference.open()):
        if (row["dataset"] != args.dataset.stem or row["arm"] not in args.arms
                or row["mode"] != "sq8"):
            continue
        seen.add(row["arm"])
        for name in list(os.environ):
            if name.startswith("RINND_"):
                del os.environ[name]
        if row["arm"].startswith("w"):
            width, rounds = schedule(row["arm"])
            os.environ["RINND_BUILD_WIDTH"] = str(width)
        else:
            os.environ.update(exposure(row["arm"]))
            rounds = 0
        index = rinnd.RINND(data, metric="mips", n_neighbors=30, n_jobs=row["jobs"],
                            random_state=row["seed"], progressive_build="sq8",
                            initial_single_pass_rounds=rounds, quantization="sq4")

        def check():
            if (fingerprint(*index.search_graph) != row["pruned_sha256"]
                    or fingerprint(*index.export_search_tree()) != row["tree_sha256"]):
                raise RuntimeError("graph or tree changed")

        check()
        i = row["seed"] // 2
        searches = [sweep(index, data, queries, distances, bits, args, bool((i + bits // 4) % 2))
                    for bits in ((4, 8) if i % 2 else (8, 4))]
        check()
        base = next(r for s in searches if s["bits"] == 4 for r in s["records"] if not r["entries"])
        if base["query_sha256"] != row["query_sha256"] or base["query_hits"] != row["query_hits"]:
            raise RuntimeError("reference queries changed")
        print(row["arm"], row["seed"], file=sys.stderr, flush=True)
        print(json.dumps(dict(arm=row["arm"], seed=row["seed"], searches=searches,
                              pruned_sha256=row["pruned_sha256"], tree_sha256=row["tree_sha256"])),
              flush=True)
        del index
    if seen != set(args.arms):
        raise ValueError("missing reference arm")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--arms", nargs="+", default=["w38r0", "w40r2", "w40r3"])
    p.add_argument("--entries", nargs="+", type=int, default=[0, 64, 256, 1024, 4096])
    p.add_argument("--runs", type=int, default=2)
    run(p.parse_args())
