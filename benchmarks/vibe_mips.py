"""Cross construction and search precision on matched VIBE inner-product graphs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import rinnd

from progressive_vibe import fingerprint, query_hits, training_reference


def read_split(path):
    with h5py.File(path) as f:
        if f.attrs["distance"] not in ("ip", b"ip"):
            raise ValueError("expected a VIBE inner product dataset")
        train = f["train"]
        offset = train.id.get_offset()
        if offset is not None and train.dtype == np.float32:
            data = np.memmap(path, mode="r", dtype=train.dtype, shape=train.shape, offset=offset)
        else:
            data = np.asarray(train, dtype=np.float32)
        queries = np.asarray(f["test"], dtype=np.float32)
        distances = f["distances"][:]
    return data, queries, distances


def measure(index, queries, k):
    search = index.query_one_indices_quantized
    kwargs = dict(k=k, candidate_width=2*k, rerank_width=2*k, epsilon=0.01)
    for q in queries[:64]:
        search(q, **kwargs)
    calls, found = [], []
    for q in queries:
        started = time.perf_counter_ns()
        ids = search(q, **kwargs)
        calls.append(time.perf_counter_ns() - started)
        found.append(ids)
    return np.stack(found), calls


def sweep(index, data, queries, distances, bits, args, reverse):
    """Reverse the order each pass. Keep scoring and hashing outside all timers."""
    calls = defaultdict(list)
    selection = defaultdict(list)
    answers = {}
    encoding = 0.0
    for run in range(args.runs):
        order = args.entries[::-1] if (run % 2) ^ reverse else args.entries
        for count in order:
            encode, select = index._replay_mips_search(bits, count)
            encoding += encode
            selection[count].append(select if count else 0.0)
            for k in args.k:
                key = (count, k)
                found, ns = measure(index, queries, k)
                if not np.array_equal(answers.setdefault(key, found), found):
                    raise RuntimeError("query IDs changed between replays")
                calls[key].append(ns)
    records = []
    for (count, k), found in answers.items():
        if (found.shape != (len(queries), k) or found.min() < 0 or found.max() >= len(data)
                or np.any(np.diff(np.sort(found, axis=1), axis=1) == 0)):
            raise RuntimeError("expected k distinct valid IDs per query")
        hits = query_hits(data, queries, found, distances[:, k - 1], "ip")
        us = np.asarray(calls[count, k]) / 1000
        records.append(dict(
            entries=count, entry_seconds=selection[count], k=k, width=2*k, epsilon=0.01,
            query_hits=hits, recall=np.mean(hits) / k, query_sha256=fingerprint(found),
            mean_us=us.mean(axis=1).tolist(), p50_us=np.median(us), p95_us=np.percentile(us, 95),
        ))
    return dict(bits=bits, reencode_seconds=encoding, records=records)


def graph_check(index, sample, truth):
    ids, distances = index._construction_graph
    hits = (truth[:, :, None] == ids[sample, None, :]).any(axis=2).sum(axis=1)
    raw = fingerprint(ids, distances)
    del ids, distances
    return dict(graph_recall=hits.mean() / truth.shape[1], graph_hits=hits.tolist(),
                graph_sha256=raw, pruned_sha256=fingerprint(*index.search_graph),
                tree_sha256=fingerprint(*index.export_search_tree()))


def run(args):
    data, test, distances = read_split(args.dataset)
    adaptation = {}
    if args.learn:
        with h5py.File(args.dataset) as f:
            adaptation = dict(query_sample=np.asarray(f["learn"], dtype=np.float32),
                              query_neighbors=np.asarray(f["learn_neighbors"], dtype=np.int32))
    sample, truth = training_reference(data, "ip", 30, args.sample, args.sample_seed, args.truth_cache)
    reference = fingerprint(sample, truth, test, distances, *adaptation.values())
    for i, seed in enumerate(args.seeds):
        for bits in ((8, 4) if i % 2 else (4, 8)):
            print(time.ctime(), args.dataset.stem, seed, bits, "building", file=sys.stderr, flush=True)
            started = time.perf_counter()
            index = rinnd.RINND(
                data, metric="mips", n_neighbors=30, random_state=seed, n_jobs=args.jobs,
                progressive_build=f"sq{bits}", quantization=f"sq{bits}", mips_entry_points=0,
                **adaptation,
            )
            wall = time.perf_counter() - started
            if index.build_stats["progressive_bits"] != bits:
                raise RuntimeError("unexpected construction precision")
            print(time.ctime(), "built in", wall, file=sys.stderr, flush=True)
            graph = graph_check(index, sample, truth)
            storage = index.storage_info()
            searches = [sweep(index, data, test, distances, b, args, bool((i + (b == 8)) % 2))
                        for b in (bits, 8 if bits == 4 else 4)]
            if graph != graph_check(index, sample, truth):
                raise RuntimeError("search replay changed graph or tree")
            result = dict(
                dataset=args.dataset.stem + ("-adapted" if adaptation else ""),
                n=len(data), dim=data.shape[1], seed=seed, bits=bits,
                jobs=args.jobs, wall=wall, stats=index.build_stats, storage=storage, **graph,
                sample_seed=args.sample_seed, reference_sha256=reference, searches=searches,
            )
            print(json.dumps(result), flush=True)
            del index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--entries", type=int, nargs="+", default=[0, 256, 1024])
    parser.add_argument("--k", type=int, nargs="+", default=[100, 10])
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--sample", type=int, default=4096)
    parser.add_argument("--sample-seed", type=int, default=100499)
    parser.add_argument("--truth-cache", type=Path)
    parser.add_argument("--learn", action="store_true", help="use the VIBE query sample and labels")
    args = parser.parse_args()
    if (min(args.entries) < 0 or 0 not in args.entries or len(set(args.entries)) != len(args.entries)
            or min(args.k) < 1 or max(args.k) > 100 or args.runs < 1):
        parser.error("supply distinct nonnegative counts including zero, k in 1..100, positive runs")
    run(args)
