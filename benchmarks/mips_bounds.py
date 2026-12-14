"""Compare MIPS stopping rules on fixed graphs with the bench-internals extension.

Example rules are graph:0.01, norm:0.01, spread:1 and graph:0.01:0.05.
The third value enables an additional progress test. The multiplier of
spread is in units of the mean gap from the worst retained score.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import rinnd

from build_comparison import peak_bytes
from progressive_vibe import fingerprint, query_hits, training_reference
from vibe_mips import graph_check, read_split


def parse(spec):
    name, factor, *rest = spec.split(":")
    rate = float(rest[0]) if rest else 0.0
    factor = float(factor)
    if (name not in ("graph", "norm", "spread") or len(rest) > 1
            or not all(np.isfinite(v) and v >= 0 for v in (factor, rate))):
        raise ValueError(f"bad stopping rule {spec}")
    return name, factor, rate


def subset(n, split):
    ids = np.random.default_rng(20260930).permutation(n)
    if split == "tuning":
        return ids[:n//5]
    if split == "confirmation":
        return ids[n//5:]
    return np.arange(n)


def timing(index, q, k, spec, width=None):
    if spec.startswith("visits:"):
        _, limit, batch = spec.split(":")
        index._mips_visits(int(limit), int(batch))
        factor = 0.
    else:
        rule, factor, rate = parse(spec)
        index._mips_bound(rule, rate)
    query = index.query_one_indices_quantized
    width = 2*k if width is None else max(k, width)
    kw = dict(k=k, candidate_width=width, rerank_width=width, epsilon=factor)
    for x in q[:min(32, len(q))]:
        query(x, **kw)
    ids, counts, ns = [], [], []
    for x in q:
        start = time.perf_counter_ns()
        found = query(x, **kw)
        ns.append(time.perf_counter_ns() - start)
        ids.append(found)
        counts.append(index._mips_bound())
    return np.stack(ids), np.asarray(counts), ns


def measure(index, x, queries, thresholds, k, rules, args, reverse):
    records = {}
    calls = defaultdict(list)
    for run in range(args.runs):
        order = rules[::-1] if bool(run % 2) ^ reverse else rules
        for spec in order:
            ids, counts, ns = timing(index, queries, k, spec)
            if ids.shape != (len(queries), k) or ids.min() < -1 or ids.max() >= len(x):
                raise ValueError("invalid results")
            ordered = np.sort(ids, axis=1)
            if np.any((ordered[:, 1:] >= 0) & (np.diff(ordered, axis=1) == 0)):
                raise ValueError("duplicate result")
            if spec not in records:
                records[spec] = ids, counts
            else:
                prev, work = records[spec]
                if not np.array_equal(ids, prev) or not np.array_equal(counts, work):
                    raise ValueError("non-deterministic result or work")
            calls[spec].append(ns)
    out = []
    zero = None
    for spec, (ids, counts) in records.items():
        if parse(spec)[1:] == (0, 0):
            if zero is not None and not np.array_equal(zero, ids):
                raise ValueError("zero expansion does not match")
            zero = ids
        hits = query_hits(x, queries, ids, thresholds[:, k-1], "ip")
        us = np.asarray(calls[spec])/1000
        expanded, neighbors, stopped = counts.T
        # A seed set can fill the whole beam with tied scores.
        if np.any(expanded < 0) or np.any(neighbors > len(x)) or np.any(neighbors[expanded == 0]):
            raise ValueError("invalid traversal counts")
        summary = dict(k=k, spec=spec, recall=100*np.mean(hits)/k, mean_us=us.mean(),
                       p95_us=np.percentile(us, 95), p99_us=np.percentile(us, 99),
                       expanded=expanded.mean(), neighbors=neighbors.mean(), stops=stopped.mean(),
                       missing=int((ids < 0).sum()))
        print(time.strftime("%T"), k, spec, *[round(summary[f], 3)
              for f in ("recall", "mean_us", "p95_us", "p99_us", "expanded", "stops")],
              file=sys.stderr, flush=True)
        out.append(dict(**summary, query_sha256=fingerprint(ids), hits=hits,
                        work=counts.tolist(), calls_ns=calls[spec]))
    return out


def run(args):
    x, all_queries, all_distances = read_split(args.dataset)
    selected = subset(len(all_queries), args.split)
    queries = np.ascontiguousarray(all_queries[selected])
    thresholds = all_distances[selected]
    print(time.strftime("%T"), args.dataset.stem, args.seed, args.build, "building", file=sys.stderr, flush=True)
    started = time.perf_counter()
    index = rinnd.RINND(x, metric="mips", n_neighbors=30, random_state=args.seed,
                        n_jobs=args.jobs, progressive_build=args.build, quantization="sq4")
    wall = time.perf_counter() - started
    peak = peak_bytes()
    if index.build_stats["progressive_bits"] != int(args.build[-1]):
        raise ValueError("wrong build precision")
    sample, truth = training_reference(x, "ip", 30, 4096, 100499, args.truth_cache)
    graph = graph_check(index, sample, truth)
    print(f"built {wall:.3f}s graph {100*graph['graph_recall']:.4f}%", file=sys.stderr, flush=True)
    result = dict(dataset=args.dataset.stem, build=args.build, seed=args.seed, wall=wall, peak=peak,
                  **graph, split=args.split, selected=selected.tolist(), jobs=args.jobs,
                  train_sha256=fingerprint(x), reference_sha256=fingerprint(sample, truth),
                  test_sha256=fingerprint(all_queries, all_distances[:, 99]),
                  threshold_sha256=fingerprint(thresholds), records=[])
    for b, bits in enumerate(args.bits):
        for entries in args.entries:
            index._replay_mips_search(bits, entries)
            print(time.strftime("%T"), "search", bits, "entries", entries, file=sys.stderr, flush=True)
            for k in args.k:
                rows = measure(index, x, queries, thresholds, k, args.rules, args,
                               args.reverse ^ bool(b % 2))
                for row in rows:
                    row.update(bits=bits, entries=entries)
                result["records"].extend(rows)
    if graph != graph_check(index, sample, truth):
        raise ValueError("construction graph, search graph or tree changed")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--truth-cache", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--build", choices=["sq4", "sq8"], default="sq8")
    p.add_argument("--bits", type=int, choices=[4, 8], nargs="+", default=[4, 8])
    p.add_argument("--k", type=int, choices=[10, 100], nargs="+", default=[100])
    p.add_argument("--entries", type=int, nargs="+", default=[0])
    p.add_argument("--split", choices=["tuning", "confirmation", "all"], default="tuning")
    p.add_argument("--runs", type=int, default=2)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--rules", nargs="+", required=True)
    args = p.parse_args()
    if args.runs < 1 or any(len(v) != len(set(v)) for v in (args.rules, args.bits, args.k, args.entries)):
        p.error("require positive runs and distinct values")
    for spec in args.rules:
        parse(spec)
    run(args)
