"""Compare progressive graph construction modes on VIBE HDF5 files.

Build a fresh graph or searchable index per mode and seed. Search precision
and test queries stay fixed across builds. See benchmarks/README.md for examples.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
import time

import h5py
import numpy as np

import rinnd


def graph_truth(data, cosine, k, count, seed=7021):
    """Exact train-to-train IDs for a fixed random sample, excluding self."""
    sample = np.random.default_rng(seed).choice(len(data), count, replace=False)
    x = data.astype(np.float64)
    norm2 = np.einsum("ij,ij->i", x, x)
    if cosine:
        if np.any(norm2 == 0):
            raise ValueError("graph truth requires nonzero cosine vectors")
        x /= np.sqrt(norm2[:, None])
    truth = []
    for start in range(0, count, 64):
        ids = sample[start : start + 64]
        scores = x[ids] @ x.T
        if not cosine:
            scores *= 2
            scores -= norm2
        scores[np.arange(len(ids)), ids] = -np.inf
        truth.append(np.argpartition(scores, -k, axis=1)[:, -k:].copy())
    return sample, np.vstack(truth)


def augment_mips(data):
    """Match mips_augment's sequential float32 norm accumulation."""
    norm2 = np.cumsum(data * data, axis=1, dtype=np.float32)[:, -1]
    return np.column_stack((data, np.sqrt(norm2.max() - norm2)))


def query_recall(data, queries, found, kth, metric):
    """Score original rows using the kth ground-truth distance and VIBE tolerance."""
    hits = 0
    for query, ids, threshold in zip(queries, found, kth):
        q = query.astype(np.float64)
        x = data[np.unique(ids[ids >= 0])].astype(np.float64)
        if metric == "euclidean":
            d = np.linalg.norm(x - q, axis=1)
        else:
            d = -np.einsum("ij,j->i", x, q)
            if metric != "ip":
                d = 1 + d / (np.linalg.norm(q) * np.linalg.norm(x, axis=1))
        hits += np.count_nonzero(d <= threshold + 1e-3)
    return hits / found.size


def fingerprint(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).view(np.uint8))
    return digest.hexdigest()


def measure(module, args, data, options, mode, seed, truth, queries, kth, metric, sampling):
    if sampling == "single-pass":
        options = dict(options, single_pass_candidates=True)
    elif sampling == "capped":
        options = dict(options, candidate_cap_multiplier=args.cap_multiplier)
    start = time.perf_counter()
    index = module.RINND(
        data, n_neighbors=args.neighbors, random_state=seed, n_jobs=args.jobs,
        progressive_build={"exact": False, "sq8": True}.get(mode, mode),
        graph_only=args.graph_only,
        quantization=None if args.graph_only else "sq4", **options,
    )
    wall = time.perf_counter() - start
    stats = index.build_stats
    result = dict(
        dataset=args.dataset, n=len(data), dim=data.shape[1], seed=seed, mode=mode,
        jobs=args.jobs, k=args.neighbors, learn=args.learn, wall=wall,
        sampling=sampling, cap_multiplier=options.get("candidate_cap_multiplier", 0),
        graph_metric="augmented_l2" if metric in ("ip", "augmented_l2") else metric,
        candidates=sum(stats["candidate_seconds"]),
        graph_only=args.graph_only, bits=stats.get("progressive_bits"),
        width=stats.get("approximate_width"), progressive_bytes=stats.get("progressive_bytes"),
        approx_iters=stats["approximate_iterations"],
        iters=len(stats["updates"]), graph_phases=stats["raw_graph_seconds"],
        generation=sum(stats["update_generation_seconds"]),
        application=sum(stats["update_application_seconds"]),
        leaf_init=stats["leaf_initialization_seconds"],
        changes=stats["updates"], emitted=stats.get("emitted_updates"),
        join_pairs=stats.get("join_pairs"),
    )
    if metric != "ip" and (truth is not None or args.baseline_extension):
        ids, distances = index.neighbor_graph
        if args.baseline_extension:
            result["graph_sha256"] = fingerprint(ids, distances)
        if truth is not None:
            sample, expected = truth
            # Count each true neighbor at most once, even if a returned
            # graph contains missing entries or duplicates. The sample is
            # shared across seeds and policies for paired comparisons.
            hits = (expected[:, :, None] == ids[sample, None, :]).any(axis=2).sum(axis=1)
            result.update(
                graph_sample=len(sample), sample_seed=args.sample_seed,
                sample_sha256=fingerprint(sample), graph_recall=hits.mean() / args.neighbors,
            )
            if args.graph_hits:
                result["graph_hits"] = hits.tolist()
        del ids, distances
    if args.graph_only:
        return [result]
    if args.baseline_extension:
        result["search_graph_sha256"] = fingerprint(*index.search_graph)
    results = []
    for epsilon in args.eps:
        def search(q):
            return index.query_one_indices_quantized(
                q, k=100, epsilon=epsilon, candidate_width=args.cw, rerank_width=args.rw
            )

        for q in queries[:64]:
            search(q)
        qps = []
        for _ in range(args.runs):
            start = time.perf_counter()
            answers = [search(q) for q in queries]
            qps.append(len(queries) / (time.perf_counter() - start))
        found = np.stack(answers)
        if found.shape != (len(queries), 100):
            raise RuntimeError(f"expected 100 IDs for each query, got shape {found.shape}")
        recall = query_recall(data, queries, found, kth, metric)
        results.append(dict(
            result, epsilon=epsilon, cw=args.cw, rw=args.rw, query_sha256=fingerprint(found),
            recall100=recall, qps=qps, median_qps=np.median(qps),
        ))
    return results


def paired_graph_deltas(records):
    """Paired row-sampling uncertainty, conditional on the selected build seeds."""
    by_mode = {}
    for r in records:
        if "graph_hits" in r:
            # Several search epsilons can share a single graph.
            by_mode.setdefault(r["mode"], {}).setdefault(r["sampling"], {})[r["seed"]] = r
    for mode, arms in by_mode.items():
        reference = arms.get("default")
        if not reference:
            continue
        for name, runs in arms.items():
            if name == "default":
                continue
            if runs.keys() != reference.keys():
                raise ValueError("expected matched graph build seeds")
            diffs = []
            for seed, current in runs.items():
                baseline = reference[seed]
                for key in ("dataset", "k", "graph_metric", "sample_sha256"):
                    if current[key] != baseline[key]:
                        raise ValueError(f"unmatched {key} in graph comparison")
                diffs.append(
                    (np.array(current["graph_hits"]) - baseline["graph_hits"]) / current["k"]
                )
            # Rows, not edges or repeated measurements of one row, are the
            # sampling units. Use a finite-population correction for sampling
            # without replacement from the full training set.
            rows = np.mean(diffs, axis=0)
            delta = rows.mean()
            interval = None
            if len(rows) > 1:
                se = rows.std(ddof=1) * np.sqrt((1 - len(rows) / current["n"]) / len(rows))
                interval = [delta - 1.96 * se, delta + 1.96 * se]
            yield dict(
                dataset=current["dataset"], mode=mode, sampling=name, sample=len(rows),
                graph_recall_delta=delta, row_sampling_ci95=interval,
                seed_deltas={seed: values.mean() for seed, values in zip(runs, diffs)},
            )


def run(args):
    modules = [("current", rinnd, sampling) for sampling in args.sampling]
    if args.baseline_extension:
        spec = importlib.util.spec_from_file_location("baseline.rinnd", args.baseline_extension)
        if spec is None:
            raise ValueError("--baseline-extension must name the compiled Python extension")
        baseline = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
        modules.insert(0, ("baseline", baseline, "default"))
    queries = kth = None
    with h5py.File(args.dataset) as f:
        metric = f.attrs["distance"]
        if isinstance(metric, bytes):
            metric = metric.decode()
        data = np.asarray(f["train"], dtype=np.float32)
        if not 0 < args.neighbors < len(data):
            raise ValueError("--neighbors must be positive and smaller than the training set")
        if not args.graph_only:
            queries = np.asarray(f["test"], dtype=np.float32)
            kth = f["distances"][:, 99]
        options = {}
        if metric == "ip":
            if args.graph_only:
                # Build the same internal graph separately. Its metric differs
                # from MIPS because both endpoints have an extra coordinate.
                data = augment_mips(data)
                metric = "augmented_l2"
                options["metric"] = "euclidean"
            else:
                if args.graph_hits:
                    raise ValueError("use --graph-only to measure the augmented training graph for MIPS")
                options["metric"] = "mips"
        elif metric in ("cosine", "normalized"):
            options.update(metric="cosine", normalize=True, cosine_distance_mode="direct")
        elif metric != "euclidean":
            raise ValueError(f"unsupported distance {metric}")
        if args.learn:
            options.update(
                query_sample=np.asarray(f["learn"], dtype=np.float32),
                query_neighbors=np.asarray(f["learn_neighbors"], dtype=np.int32),
            )

    # MIPS indexes use augmented L2 rows internally and expose no IP graph.
    truth = None
    if metric != "ip" and args.sample:
        truth = graph_truth(
            data, metric in ("cosine", "normalized"), args.neighbors,
            min(args.sample, len(data)), args.sample_seed,
        )
    graph_records = []
    for i, seed in enumerate(args.seeds):
        modes = args.modes if i % 2 == 0 else args.modes[::-1]
        for mode in modes:
            reference = None
            # Rotate the first strategy across seeds within each precision.
            shift = i % len(modules)
            for name, module, sampling in modules[shift:] + modules[:shift]:
                measurements = measure(
                    module, args, data, options, mode, seed, truth, queries, kth, metric, sampling
                )
                if args.graph_hits:
                    graph_records.append(measurements[0])
                for record in measurements:
                    print(json.dumps(dict(record, implementation=name)), flush=True)
                if args.baseline_extension and reference is not None:
                    for a, b in zip(reference, measurements):
                        for key in ("changes", "graph_sha256", "search_graph_sha256",
                                    "query_sha256", "graph_recall", "recall100"):
                            if a.get(key) != b.get(key):
                                raise RuntimeError(f"mismatch in {key} for {mode}, seed {seed}")
                reference = measurements
    for delta in paired_graph_deltas(graph_records):
        print(json.dumps(delta), file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument(
        "--baseline-extension", help="path to a second rinnd extension for paired, exact checks"
    )
    parser.add_argument("--modes", nargs="+", choices=["auto", "exact", "sq8", "sq4"], default=["sq8", "sq4"])
    parser.add_argument(
        "--sampling", nargs="+", choices=["default", "single-pass", "capped"], default=["default"],
        help="candidate strategies to compare on each seed",
    )
    parser.add_argument("--cap-multiplier", type=float, default=1.5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 73, 101])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--neighbors", type=int, default=30)
    parser.add_argument("--sample", type=int, default=1024)
    parser.add_argument("--sample-seed", type=int, default=7021)
    parser.add_argument("--graph-hits", action="store_true", help="include per-row hit counts for paired analysis")
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--learn", action="store_true")
    workload.add_argument("--graph-only", action="store_true")
    parser.add_argument("--eps", type=float, nargs="+", default=[0.01])
    parser.add_argument("--cw", type=int, default=200)
    parser.add_argument("--rw", type=int, default=200)
    parser.add_argument("--runs", type=int, default=3)
    config = parser.parse_args()
    if config.runs <= 0 or config.sample < 0:
        parser.error("--runs must be positive and --sample must be nonnegative")
    if config.graph_hits and not config.sample:
        parser.error("--graph-hits requires a nonzero --sample")
    if config.baseline_extension and config.sampling != ["default"]:
        parser.error("--baseline-extension checks exact equivalence and requires default sampling")
    if not np.isfinite(config.cap_multiplier) or config.cap_multiplier <= 0:
        parser.error("--cap-multiplier must be positive and finite")
    run(config)
