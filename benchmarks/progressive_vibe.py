"""Compare progressive graph construction modes on VIBE HDF5 files.

Build a fresh graph or searchable index per mode and seed. Search precision
and test queries stay fixed across builds. See benchmarks/README.md and
benchmarks/adaptive-handoff.md for examples.
"""

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import NamedTuple

import h5py
import numpy as np

import rinnd


class Handoff(NamedTuple):
    """Cap the code phase at two rounds. None leaves exact refinement uncapped."""
    single_pass_rounds: int
    refresh: int
    exact_rounds: int | None


HANDOFFS = {
    "pilot": Handoff(2, 0, 1),
    "retry": Handoff(0, 0, 1),
    "refresh": Handoff(2, 3, 1),
    "two-float": Handoff(2, 0, 2),
    "refresh-two": Handoff(2, 3, 2),
    "converge": Handoff(2, 0, None),
    "codes": Handoff(2, 0, 0),
}


@contextmanager
def handoff_options(name, options):
    """The Rust benchmark driver reads these overrides at construction time."""
    if name.startswith("tile-"):
        keys = ("RINND_SQ4_TILE", "RINND_SQ8_TILE")
        if any(k in os.environ for k in keys):
            raise ValueError("unset RINND_SQ4_TILE and RINND_SQ8_TILE before comparing tiles")
        try:
            os.environ.update(dict.fromkeys(keys, name.removeprefix("tile-")))
            yield options
        finally:
            for key in keys:
                os.environ.pop(key, None)
        return
    if name not in HANDOFFS:
        yield options
        return
    plan = HANDOFFS[name]
    overrides = {"RINND_CODE_ITERS": "2", "RINND_REFRESH": str(plan.refresh)}
    if any(key in os.environ for key in overrides):
        raise ValueError("unset RINND_CODE_ITERS and RINND_REFRESH before comparing handoffs")
    os.environ.update(overrides)
    try:
        yield dict(options, initial_single_pass_rounds=plan.single_pass_rounds,
                   n_iters=None if plan.exact_rounds is None else 2 + plan.exact_rounds)
    finally:
        for key in overrides:
            del os.environ[key]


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


def blocked_mips_truth(data, k, count, seed, block=8192):
    """Exhaustive augmented L2 for wide MIPS rows, keeping one FP64 block in RAM."""
    sample = np.random.default_rng(seed).choice(len(data), count, replace=False)
    z = np.empty(len(data), dtype=np.float32)
    for start in range(0, len(data), block):
        x = data[start:start + block]
        z[start:start + block] = np.cumsum(x * x, axis=1, dtype=np.float32)[:, -1]
    z = np.sqrt(z.max() - z)
    queries = np.column_stack((data[sample], z[sample])).astype(np.float64)
    best = np.full((count, k), -np.inf)
    ids = np.full((count, k), -1)
    for start in range(0, len(data), block):
        x = data[start:start + block]
        rows = np.empty((len(x), data.shape[1] + 1), dtype=np.float64)
        rows[:, :-1], rows[:, -1] = x, z[start:start + block]
        norm2 = np.einsum("ij,ij->i", rows, rows)
        for i in range(0, count, 512):
            sl = slice(i, i + 512)
            scores = queries[sl] @ rows.T
            scores *= 2
            scores -= norm2
            local = sample[sl] - start
            inside = (local >= 0) & (local < len(rows))
            scores[inside, local[inside]] = -np.inf
            scores = np.hstack((best[sl], scores))
            top = np.argpartition(scores, -k, axis=1)[:, -k:]
            best[sl] = np.take_along_axis(scores, top, axis=1)
            old = np.take_along_axis(ids[sl], np.minimum(top, k - 1), axis=1)
            ids[sl] = np.where(top < k, old, start + top - k)
    return sample, ids


def query_hits(data, queries, found, kth, metric):
    """Score original rows using the kth ground-truth distance and VIBE tolerance."""
    hits = []
    for query, ids, threshold in zip(queries, found, kth):
        q = query.astype(np.float64)
        x = data[np.unique(ids[ids >= 0])].astype(np.float64)
        if metric == "euclidean":
            d = np.linalg.norm(x - q, axis=1)
        else:
            d = -np.einsum("ij,j->i", x, q)
            if metric != "ip":
                d = 1 + d / (np.linalg.norm(q) * np.linalg.norm(x, axis=1))
        hits.append(np.count_nonzero(d <= threshold + 1e-3))
    return hits


def query_recall(data, queries, found, kth, metric):
    return sum(query_hits(data, queries, found, kth, metric)) / found.size


def fingerprint(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).view(np.uint8))
    return digest.hexdigest()


def training_reference(data, metric, k, count, seed, cache=None):
    """Key cached samples by the full training matrix as well as graph settings."""
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        key = f"v1-{metric}-{len(data)}-{data.shape[1]}-{data.dtype}-{k}-{count}-{seed}"
        path = cache / f"{key}-{fingerprint(data)}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as stored:
                return stored["sample"], stored["neighbors"]
    if metric == "ip" and data.nbytes > 2**30:
        sample, neighbors = blocked_mips_truth(data, k, count, seed)
    else:
        sample, neighbors = graph_truth(
            augment_mips(data) if metric == "ip" else data,
            metric in ("cosine", "normalized"), k, count, seed,
        )
    if cache is not None:
        # Avoid publishing a partial reference if interrupted during the write.
        with tempfile.TemporaryDirectory(dir=cache) as temp:
            pending = Path(temp) / "reference.npz"
            np.savez(pending, sample=sample, neighbors=neighbors)
            pending.replace(path)
    return sample, neighbors


def resolve_handoff(sampling, mode):
    """Pair the proposed short-vector schedule with the default for each precision."""
    if sampling == "proposed":
        return {"sq4": "early", "sq8": "adaptive"}[mode]
    return sampling


def measure(module, args, data, options, mode, seed, truth, queries, kth, metric, sampling):
    sampling = resolve_handoff(sampling, mode)
    check_tiles = sampling.startswith("tile-")
    compare_outputs = check_tiles or args.baseline_extension
    if sampling == "ordinary":
        options = dict(options, initial_single_pass_rounds=0)
    elif sampling == "adaptive":
        options = dict(options, adaptive_handoff=True)
    elif sampling == "single-pass":
        options = dict(options, single_pass_candidates=True)
    elif sampling == "early":
        options = dict(options, initial_single_pass_rounds=args.early_rounds)
    elif sampling == "capped":
        options = dict(options, candidate_cap_multiplier=args.cap_multiplier)
    precision = {"exact": False, "sq8": True}.get(mode, mode)
    if mode == "auto" and metric == "augmented_l2" and data.shape[1] < 512:
        # The manual lift bypasses the MIPS wrapper's precision selection.
        precision = False
    start = time.perf_counter()
    index = module.RINND(
        data, n_neighbors=args.neighbors, random_state=seed, n_jobs=args.jobs,
        progressive_build=precision,
        graph_only=args.graph_only,
        quantization=None if args.graph_only else "sq4", **options,
    )
    wall = time.perf_counter() - start
    stats = index.build_stats
    result = dict(
        dataset=args.dataset, n=len(data), dim=data.shape[1], seed=seed, mode=mode,
        jobs=args.jobs, k=args.neighbors, learn=args.learn, wall=wall,
        sampling=sampling, initial_single_pass_rounds=stats.get(
            "initial_single_pass_rounds",
            2 if stats.get("adaptive_handoff") else options.get("initial_single_pass_rounds", 0),
        ),
        cap_multiplier=options.get("candidate_cap_multiplier", 0),
        graph_metric="augmented_l2" if metric in ("ip", "augmented_l2") else metric,
        candidates=sum(stats["candidate_seconds"]),
        graph_only=args.graph_only, bits=stats.get("progressive_bits"),
        width=stats.get("approximate_width"), progressive_bytes=stats.get("progressive_bytes"),
        approx_iters=stats["approximate_iterations"],
        iters=len(stats["updates"]), graph_phases=stats["raw_graph_seconds"],
        generation=sum(stats["update_generation_seconds"]),
        application=sum(stats["update_application_seconds"]),
        leaf_init=stats["leaf_initialization_seconds"],
        rescore_refresh=stats.get("rescore_refresh"),
        rescore=stats["rescore_seconds"], generation_per_iter=stats["update_generation_seconds"],
        changes=stats["updates"], emitted=stats.get("emitted_updates"),
        join_pairs=stats.get("join_pairs"),
    )
    if sampling == "adaptive" or stats.get("adaptive_handoff"):
        if not stats["adaptive_handoff"]:
            raise RuntimeError("adaptive policy requires a short progressive build")
        result.update({key: stats[key] for key in (
            "handoff_probe_seconds", "handoff_promoted_fraction",
            "handoff_early_sq8", "handoff_stopped",
        )})
    if "join_tile_rows" in stats:
        result.update(join_tile_rows=stats["join_tile_rows"], join_tile_kernel=stats["join_tile_kernel"])
    if check_tiles:
        requested = sampling.removeprefix("tile-")
        rows = stats["join_tile_rows"]
        if not result["bits"] or (requested == "auto" and rows == 0) or (
            requested != "auto" and int(requested) != rows
        ):
            raise RuntimeError(f"{sampling} unavailable for this CPU or build")
    if sampling in HANDOFFS:
        plan = HANDOFFS[sampling]
        result.update(refresh=plan.refresh, exact_limit=plan.exact_rounds)
        if result["approx_iters"] != 2 or (
            plan.exact_rounds is not None and result["iters"] > 2 + plan.exact_rounds
        ):
            raise RuntimeError(f"unexpected iteration schedule for {sampling}")
    if truth is not None or check_tiles or (metric != "ip" and args.baseline_extension):
        ids, distances = index._construction_graph if metric == "ip" else index.neighbor_graph
        if compare_outputs:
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
    if compare_outputs:
        result["search_graph_sha256"] = fingerprint(*index.search_graph)
        result["search_tree_sha256"] = fingerprint(*index.export_search_tree())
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
        if compare_outputs:
            # Outside timed search, check distances as well as IDs. The
            # timed single-query calls return IDs only.
            batch_ids, distances = index.query_quantized(
                queries, k=100, epsilon=epsilon,
                candidate_width=args.cw, rerank_width=args.rw,
            )
            if not np.array_equal(batch_ids, found):
                raise RuntimeError("single-query and batch IDs differ")
            result["query_distances_sha256"] = fingerprint(distances)
        per_query = query_hits(data, queries, found, kth, metric)
        recall = sum(per_query) / found.size
        if args.graph_hits:
            result["query_hits"] = per_query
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
        # With early sampling held fixed, isolate the precision schedule.
        control = "early" if set(arms) == {"early", "adaptive"} else "default"
        if "ordinary" in arms:
            control = "ordinary"
        reference = arms.get(control)
        if not reference:
            continue
        for name, runs in arms.items():
            if name == control:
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
                dataset=current["dataset"], mode=mode, control=control, sampling=name, sample=len(rows),
                graph_recall_delta=delta, row_sampling_ci95=interval,
                seed_deltas={seed: values.mean() for seed, values in zip(runs, diffs)},
            )


def run(args):
    if args.handoff or args.tile_rows:
        if not hasattr(rinnd.RINND, "_construction_graph"):
            raise ValueError("this comparison requires a rinnd extension built with --features bench-internals")
        overrides = {"RINND_CODE_ITERS", "RINND_REFRESH", "RINND_BUILD_WIDTH",
                     "RINND_EARLY_CANDIDATES", "RINND_EARLY_SINGLE_PASS",
                     "RINND_EARLY_ROUNDS", "RINND_ADVANCE_CAP_SEED"}
        conflicts = sorted(overrides.intersection(os.environ))
        if conflicts:
            raise ValueError(f"unset conflicting handoff settings {conflicts}")
        args.sampling = args.handoff or [f"tile-{r}" for r in args.tile_rows]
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
                if args.graph_hits and any(
                    not hasattr(module.RINND, "_construction_graph") for _, module, _ in modules
                ):
                    raise ValueError("use --graph-only or build with bench-internals to sample the MIPS graph")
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

    # Measure the augmented L2 construction graph and the original IP queries
    # on the very same searchable index in benchmark builds.
    truth = None
    if args.sample and (metric != "ip" or args.graph_hits):
        truth = training_reference(
            data, metric, args.neighbors, min(args.sample, len(data)), args.sample_seed,
            args.truth_cache,
        )
    graph_records = []
    for i, seed in enumerate(args.seeds):
        modes = args.modes if i % 2 == 0 else args.modes[::-1]
        for mode in modes:
            reference = None
            # Rotate the first strategy across seeds within each precision.
            arms = modules
            if args.baseline_modes and mode not in args.baseline_modes:
                arms = [arm for arm in arms if arm[0] != "baseline"]
            shift = (i + int(args.current_first)) % len(arms)
            for name, module, sampling in arms[shift:] + arms[:shift]:
                with handoff_options(sampling, options) as settings:
                    measurements = measure(
                        module, args, data, settings, mode, seed, truth, queries, kth, metric, sampling
                    )
                if args.graph_hits:
                    graph_records.append(measurements[0])
                for record in measurements:
                    print(json.dumps(dict(record, implementation=name)), flush=True)
                if (args.baseline_extension or args.tile_rows) and reference is not None:
                    for a, b in zip(reference, measurements):
                        for key in ("changes", "emitted", "join_pairs", "graph_sha256",
                                    "search_graph_sha256", "search_tree_sha256", "graph_hits",
                                    "query_sha256", "query_distances_sha256", "graph_recall", "recall100"):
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
    parser.add_argument("--baseline-modes", nargs="+", choices=["auto", "exact", "sq8", "sq4"],
                        help="only repeat these modes on the baseline extension")
    parser.add_argument("--current-first", action="store_true",
                        help="rotate the first paired run to start on the new extension")
    parser.add_argument("--modes", nargs="+", choices=["auto", "exact", "sq8", "sq4"], default=["sq8", "sq4"])
    strategies = parser.add_mutually_exclusive_group()
    strategies.add_argument("--handoff", nargs="+", choices=["default", "ordinary", "early", "adaptive", "proposed", *HANDOFFS],
                            help="short-vector schedules (bench-internals). Proposed uses early sampling "
                                 "for SQ4 and adaptive handoff for SQ8. Ordinary forces retries.")
    strategies.add_argument("--tile-rows", nargs="+", choices=["0", "1", "2", "4", "auto"],
                            help="compare tile heights with exact output checks (bench-internals)")
    strategies.add_argument(
        "--sampling", nargs="+", choices=["default", "single-pass", "early", "capped"], default=["default"],
        help="candidate strategies to compare on each seed",
    )
    parser.add_argument("--early-rounds", type=int, default=2)
    parser.add_argument("--cap-multiplier", type=float, default=1.5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 73, 101])
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--neighbors", type=int, default=30)
    parser.add_argument("--sample", type=int, default=1024)
    parser.add_argument("--sample-seed", type=int, default=7021)
    parser.add_argument("--truth-cache", type=Path, help="reuse exact training references across runs")
    parser.add_argument("--graph-hits", action="store_true", help="include per-row hit counts for paired analysis")
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--learn", action="store_true")
    workload.add_argument("--graph-only", action="store_true")
    parser.add_argument("--eps", type=float, nargs="+", default=[0.01])
    parser.add_argument("--cw", type=int, default=200)
    parser.add_argument("--rw", type=int, default=200)
    parser.add_argument("--runs", type=int, default=3)
    config = parser.parse_args()
    if (config.handoff or config.tile_rows) and (
        config.baseline_extension or set(config.modes) - {"sq4", "sq8"}
    ):
        parser.error("--handoff and --tile-rows support --modes sq4 sq8 on the current extension only")
    if config.tile_rows and ("0" not in config.tile_rows or len(set(config.tile_rows)) < 2):
        parser.error("--tile-rows requires 0 and at least one other height")
    if config.handoff and "proposed" in config.handoff:
        if config.early_rounds != 2 or set(config.handoff) - {"default", "proposed"}:
            parser.error("proposed requires two early rounds and can only be paired with default")
    if config.early_rounds < 1:
        parser.error("--early-rounds must be positive")
    if config.baseline_modes and (
        not config.baseline_extension or not set(config.baseline_modes).issubset(config.modes)
    ):
        parser.error("--baseline-modes requires --baseline-extension and a subset of --modes")
    if config.runs <= 0 or config.sample < 0:
        parser.error("--runs must be positive and --sample must be nonnegative")
    if config.graph_hits and not config.sample:
        parser.error("--graph-hits requires a nonzero --sample")
    if config.baseline_extension and config.sampling != ["default"]:
        parser.error("--baseline-extension checks exact equivalence and requires default sampling")
    if not np.isfinite(config.cap_multiplier) or config.cap_multiplier <= 0:
        parser.error("--cap-multiplier must be positive and finite")
    run(config)
