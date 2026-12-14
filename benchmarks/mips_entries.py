"""Paired VIBE MIPS builds. Cross construction schedule with extra entry points."""
import argparse
import json
from pathlib import Path
import time

import h5py
import numpy as np
import rinnd

from progressive_vibe import fingerprint, query_hits, training_reference


def schedule(mode, fast):
    if not fast:
        return {"initial_single_pass_rounds": 0}
    if mode == "sq4":
        return {"initial_single_pass_rounds": 2}
    return {"adaptive_handoff": True}


def queries(index, data, test, threshold, width, runs):
    def one(q):
        return index.query_one_indices_quantized(
            q, k=100, epsilon=.01, candidate_width=width, rerank_width=width
        )

    for q in test[:64]:
        one(q)
    micros = []
    for _ in range(runs):
        started = time.perf_counter()
        answers = [one(q) for q in test]
        micros.append((time.perf_counter() - started) * 1e6 / len(test))
    found = np.stack(answers)
    hits = query_hits(data, test, found, threshold, "ip")
    return dict(width=width, micros=micros, query_hits=hits,
                recall100=np.mean(hits) / 100, query_sha256=fingerprint(found))


def run(args):
    with h5py.File(args.dataset) as f:
        if f.attrs["distance"] not in ("ip", b"ip"):
            raise ValueError("expected a VIBE inner product dataset")
        data = np.asarray(f["train"], dtype=np.float32)
        test = np.asarray(f["test"], dtype=np.float32)
        threshold = f["distances"][:, 99]
    sample, truth = training_reference(data, "ip", 30, 4096, args.sample_seed, args.truth_cache)
    for i, seed in enumerate(args.seeds):
        for j, mode in enumerate(("sq4", "sq8")[::(-1 if i % 2 else 1)]):
            # The full crossing builds ordinary SQ4 and fast SQ8 first.
            # Repeat the two endpoint arms in opposite order to check timing.
            checks = {}
            for side in range(2):
                fast = (mode == "sq8") ^ bool(side) ^ args.reverse_pair
                reverse = bool((i // 2 + side + j) % 2)
                counts = (args.entries, 0) if reverse else (0, args.entries)
                if args.reverse_pair:
                    counts = (args.entries if fast else 0,)
                for count in counts:
                    started = time.perf_counter()
                    index = rinnd.RINND(
                        data, metric="mips", n_neighbors=30, random_state=seed,
                        n_jobs=args.jobs, progressive_build=mode, quantization="sq4",
                        mips_entry_points=count, **schedule(mode, fast),
                    )
                    wall = time.perf_counter() - started
                    stats = index.build_stats
                    if (stats["initial_single_pass_rounds"] != (2 if fast else 0)
                            or stats["adaptive_handoff"] != (fast and mode == "sq8")):
                        raise RuntimeError("unexpected construction policy")
                    ids, distances = index._construction_graph
                    hits = (truth[:, :, None] == ids[sample, None, :]).any(axis=2).sum(axis=1)
                    hashes = (fingerprint(ids, distances), fingerprint(*index.search_graph),
                              fingerprint(*index.export_search_tree()))
                    del ids, distances
                    if checks.setdefault(fast, hashes) != hashes:
                        raise RuntimeError("entry selection changed a graph or the hub tree")
                    widths = args.widths if count else [args.widths[0]]
                    searches = [queries(index, data, test, threshold, w, args.runs) for w in widths]
                    result = dict(
                        dataset=args.dataset.name, n=len(data), seed=seed, mode=mode, fast=fast,
                        jobs=args.jobs, entries=count, wall=wall, stats=stats, hashes=hashes,
                        graph_recall=hits.mean() / 30, graph_hits=hits.tolist(),
                        sample_seed=args.sample_seed, sample_sha256=fingerprint(sample),
                        encode_seconds=index.storage_info()["encode_seconds"], searches=searches,
                    )
                    print(json.dumps(result), flush=True)
                    del index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--entries", type=int, required=True)
    parser.add_argument("--reverse-pair", action="store_true",
                        help="repeat ordinary vs fast with extra entries, reversing construction order")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--sample-seed", type=int, default=100499)
    parser.add_argument("--truth-cache", type=Path)
    parser.add_argument("--widths", type=int, nargs="+", default=[200])
    args = parser.parse_args()
    if args.entries <= 0 or args.runs <= 0 or min(args.widths) < 100:
        parser.error("entries and runs must be positive and beam widths at least 100")
    run(args)

