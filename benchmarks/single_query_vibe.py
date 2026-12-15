"""Measure serial single-vector queries, including the Python/NumPy boundary.

Compare two release extensions on identical indexes. The workspaces and
prepared graphs are kept alive through the sweep. No query runs in a batch
during timing. The batch API provides a separate, untimed correctness check.
"""

import argparse
import importlib.util
import json
from statistics import median
from time import perf_counter_ns

import h5py
import numpy as np

import rinnd
from progressive_vibe import fingerprint, query_recall


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("baseline.rinnd", path)
    if spec is None or spec.loader is None:
        raise ValueError("expected a compiled extension")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(args):
    with h5py.File(args.dataset) as f:
        train, queries = (np.asarray(f[key], dtype=np.float32) for key in ("train", "test"))
        thresholds = f["distances"][:, args.k - 1]
        sample = {}
        if args.learn:
            sample = dict(query_sample=np.asarray(f["learn"], dtype=np.float32),
                          query_neighbors=np.asarray(f["learn_neighbors"], dtype=np.int32))
        metric = f.attrs["distance"]
        if isinstance(metric, bytes):
            metric = metric.decode()
    if args.sample_queries and args.sample_queries < len(queries):
        sample_ids = np.random.default_rng(args.seed).choice(len(queries), args.sample_queries, replace=False)
        queries = queries[sample_ids]
        thresholds = thresholds[sample_ids]
    if metric in ("normalized", "cosine"):
        options = dict(metric="cosine", normalize=True, cosine_distance_mode="direct")
    elif metric in ("euclidean", "ip"):
        options = dict(metric="mips" if metric == "ip" else metric)
    else:
        raise ValueError(metric)

    modules = {}
    if args.baseline_extension:
        modules["baseline"] = load_baseline(args.baseline_extension)
    modules["current"] = rinnd
    indexes = {}
    for name, module in modules.items():
        indexes[name] = module.RINND(
            train, random_state=args.seed, n_jobs=args.jobs, n_neighbors=30,
            quantization="sq4", progressive_build=args.build, **options, **sample,
        )
    # Check original-ID connectivity and tree contents before comparing queries.
    fingerprints = {
        (fingerprint(*index.search_graph), fingerprint(*index.export_search_tree()))
        for index in indexes.values()
    }
    if len(fingerprints) != 1:
        raise RuntimeError("different search graph or tree")
    graph_hash, tree_hash = fingerprints.pop()
    for epsilon in args.eps:
        for cw, rw in args.widths:
            kwargs = dict(k=args.k, candidate_width=cw, rerank_width=rw, epsilon=epsilon)
            reference = None
            for name, index in indexes.items():
                ids, dist = index.query_quantized(queries, **kwargs)
                answer = fingerprint(ids, dist)
                if reference is not None and answer != reference:
                    raise RuntimeError(f"batch answer differs for {kwargs}")
                reference = answer
                if name == "current":
                    pairs = [index.query_one_quantized(q, **kwargs) for q in queries]
                    if fingerprint(*(np.stack(a) for a in zip(*pairs))) != reference:
                        raise RuntimeError(f"single-vector distances differ for {kwargs}")
                for q in queries[:64]:
                    index.query_one_indices_quantized(q, **kwargs)
            recall = query_recall(train, queries, ids, thresholds, metric)
            elapsed = {key: [] for key in indexes}
            latencies = {key: [] for key in indexes}
            for run_id in range(args.runs):
                names = list(indexes)
                if run_id % 2:
                    names.reverse()
                for name in names:
                    search = indexes[name].query_one_indices_quantized
                    found = []
                    times = []
                    start = perf_counter_ns()
                    for query in queries:
                        before = perf_counter_ns()
                        row = search(query, **kwargs)
                        times.append(perf_counter_ns() - before)
                        found.append(row)
                    elapsed[name].append((perf_counter_ns() - start) * 1e-9)
                    latencies[name].extend(times)
                    if not np.array_equal(np.stack(found), ids):
                        raise RuntimeError(f"IDs differ for {name}, {kwargs}")
            for name in indexes:
                p50, p95, p99 = np.percentile(latencies[name], [50, 95, 99]) / 1000
                print(json.dumps(dict(
                    dataset=args.dataset, seed=args.seed, build=args.build, learn=args.learn, implementation=name,
                    queries=len(queries), graph_sha256=graph_hash, tree_sha256=tree_hash,
                    answer_sha256=reference, recall=recall, seconds=elapsed[name],
                    median_qps=len(queries) / median(elapsed[name]),
                    p50_us=p50, p95_us=p95, p99_us=p99, **kwargs,
                )), flush=True)


def widths(text):
    cw, rw = text.split("/")
    return int(cw), int(rw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--baseline-extension")
    parser.add_argument("--learn", action="store_true", help="use supplied query adaptation data")
    parser.add_argument("--build", choices=["sq4", "sq8"], default="sq4")
    parser.add_argument("--jobs", type=int, default=8, help="construction threads only")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-queries", type=int, default=0,
                        help="sample this many queries using --seed for a quick screen (0 uses all)")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--k", type=int, default=100)
    parser.add_argument("--widths", type=widths, nargs="+", default=[(150, 150), (200, 150), (200, 200)])
    parser.add_argument("--eps", type=float, nargs="+", default=[0.01])
    args = parser.parse_args()
    if args.sample_queries < 0:
        parser.error("--sample-queries must be nonnegative")
    if min(args.runs, args.k) < 1:
        parser.error("runs and k must be positive")
    run(args)
