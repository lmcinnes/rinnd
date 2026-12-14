"""Interleave Python extension builds. One fresh process per constructor and RSS reading."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time


def peak_bytes():
    # Darwin reports bytes, Linux KiB. Both are process high-water marks.
    if sys.platform != "darwin" and not sys.platform.startswith("linux"):
        raise RuntimeError("unsupported ru_maxrss units")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def worker(args, seed, arm):
    import h5py
    import numpy as np
    import rinnd
    from progressive_vibe import augment_mips, fingerprint, query_hits, training_reference

    name, folder, mode = arm.split("=")
    binary = Path(rinnd.__file__).resolve()
    if binary.parent != Path(folder).resolve():
        raise RuntimeError(f"unexpected extension {binary}")
    with h5py.File(args.dataset) as f:
        metric = f.attrs["distance"]
        if isinstance(metric, bytes):
            metric = metric.decode()
        train = f["train"]
        data = np.empty(train.shape, dtype=np.float32)
        train.read_direct(data)
    config = {
        "ip": dict(metric="mips"),
        "normalized": dict(metric="cosine", normalize=True, cosine_distance_mode="direct"),
        "cosine": dict(metric="cosine", normalize=True, cosine_distance_mode="direct"),
        "euclidean": dict(metric="euclidean"),
    }[metric]
    if mode not in ("sq4", "sq8", "auto", "exact"):
        raise ValueError(mode)
    options = dict(n_neighbors=30, random_state=seed, n_jobs=args.jobs,
                   progressive_build={"sq8": True, "exact": False}.get(mode, mode))
    if args.degree_weighting:
        options["degree_weighting"] = True
    if args.initial_single_pass_rounds is not None:
        options["initial_single_pass_rounds"] = args.initial_single_pass_rounds
    if args.graph_only and metric == "ip":
        data = augment_mips(data)
        # Manual augmentation hides MIPS from the Euclidean builder.
        if mode == "auto" and data.shape[1] < 512:
            options["progressive_build"] = False
        config = dict(metric="euclidean")
        metric = "augmented_l2"

    def construct():
        return rinnd.RINND(data, **config, **options, graph_only=args.graph_only,
                           quantization=None if args.graph_only else args.search)

    if args.coverage or args.refinement_audit:
        # Separate instrumented run. Provide the very same sampled IDs used
        # to score the final graph, in little-endian rows of 1 + 30 u32.
        sample, truth = training_reference(data, metric, 30, args.sample, args.sample_seed, args.truth_cache)
        with tempfile.NamedTemporaryFile() as reference:
            reference.write(np.column_stack((sample, truth)).astype("<u4").tobytes())
            reference.flush()
            variable = "RINND_RANK_REFERENCE" if args.coverage else "RINND_REFINE_REFERENCE"
            os.environ[variable] = reference.name
            start_rss = peak_bytes()
            started = time.perf_counter()
            try:
                index = construct()
            finally:
                del os.environ[variable]
    else:
        start_rss = peak_bytes()
        started = time.perf_counter()
        index = construct()
    seconds = time.perf_counter() - started
    rss = peak_bytes()
    delivery = {}
    if args.graph_only:
        ids, distances = index.neighbor_graph
        delivery = dict(delivered_seconds=time.perf_counter() - started, delivered_peak_bytes=peak_bytes())
    stats = index.build_stats
    if mode in ("sq4", "sq8") and (not stats["approximate_iterations"]
            or stats.get("progressive_bits", int(mode[-1])) != int(mode[-1])):
        raise RuntimeError("progressive mode unavailable")

    # Keep reference calculations and queries outside both measurements.
    if not (args.coverage or args.refinement_audit):
        sample, truth = training_reference(data, metric, 30, args.sample, args.sample_seed, args.truth_cache)
    result = dict(dataset=args.dataset.stem, n=len(data), dim=data.shape[1], metric=metric,
                  jobs=args.jobs, arm=name, seed=seed, mode=mode, wall=seconds,
                  peak_bytes=rss, before_bytes=start_rss, stats=stats, graph_only=args.graph_only,
                  extension_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  train_sha256=fingerprint(data), reference_sha256=fingerprint(sample, truth),
                  sample_seed=args.sample_seed, sample_size=len(sample), **delivery)
    if args.coverage or args.refinement_audit:
        result["sample_ids"] = sample.tolist()
    if not args.graph_only:
        with h5py.File(args.dataset) as f:
            test = np.asarray(f["test"], dtype=np.float32)
            kth = f["distances"][:, 99]
        kwargs = dict(k=100, epsilon=.01, candidate_width=200, rerank_width=200)
        for q in test[:64]:
            index.query_one_indices_quantized(q, **kwargs)
        started = time.perf_counter()
        found = [index.query_one_indices_quantized(q, **kwargs) for q in test]
        us = (time.perf_counter() - started) * 1e6 / len(test)
        found = np.stack(found)
        if found.shape != (len(test), 100) or found.min() < -1 or found.max() >= len(data):
            raise RuntimeError("invalid query result shape or index")
        # A disconnected search can return -1 padding. Charge missing and
        # repeated IDs as misses, and report them separately from recall.
        ordered = np.sort(found, axis=1)
        duplicates = (np.diff(ordered, axis=1) == 0) & (ordered[:, 1:] >= 0)
        result.update(missing_query_ids=int((found < 0).sum()),
                      duplicate_query_ids=int(duplicates.sum()),
                      short_queries=int(np.any(found < 0, axis=1).sum()),
                      short_query_rows=np.flatnonzero(np.any(found < 0, axis=1)).tolist())
        hits = query_hits(data, test, found, kth, metric)
        if args.check_distances:
            batch_ids, distances = index.query_quantized(test, **kwargs)
            if not np.array_equal(batch_ids, found):
                raise RuntimeError("single-query and batch IDs differ")
            result["query_distances_sha256"] = fingerprint(distances)
        result.update(search=args.search, query_hits=hits, query_recall=np.mean(hits) / 100,
                      query_sha256=fingerprint(found), test_sha256=fingerprint(test, kth),
                      query_us=us, pruned_sha256=fingerprint(*index.search_graph),
                      tree_sha256=fingerprint(*index.export_search_tree()))
    if metric == "ip" and hasattr(type(index), "_construction_graph"):
        # Bench builds can score the exact graph that was searched. Match
        # the Euclidean distance units of the fallback for fingerprinting.
        ids, distances = index._construction_graph
        np.sqrt(distances, out=distances)
    elif metric == "ip":
        # Neither stock extension exports an augmented MIPS graph. Replay
        # the ordinary schedule as graph-only Euclidean, outside both timers.
        # IDs match squared Euclidean, public distances include the sqrt.
        del index
        if stats.get("progressive_bits") is not None:
            options.setdefault("initial_single_pass_rounds", 0)
            if mode == "auto":
                options["progressive_build"] = stats["progressive_bits"] == 8
        index = rinnd.RINND(augment_mips(data), metric="euclidean", graph_only=True, **options)
        replay = index.build_stats
        for key in ("updates", "candidate_active_vertices", "approximate_iterations",
                    "initial_single_pass_rounds", "adaptive_handoff", "emitted_updates", "join_pairs"):
            if stats.get(key) != replay.get(key):
                raise RuntimeError(f"augmented graph replay mismatch in {key}")
        ids, distances = index.neighbor_graph
    elif not args.graph_only:
        ids, distances = index.neighbor_graph
    rows = ids[sample]
    if rows.shape != truth.shape or rows.min() < -1 or rows.max() >= len(data):
        raise RuntimeError("invalid graph shape or index")
    ordered = np.sort(rows, axis=1)
    result.update(missing_graph_ids=int((rows < 0).sum()), self_ids=int((rows == sample[:, None]).sum()),
                  duplicate_graph_ids=int(((np.diff(ordered, axis=1) == 0) & (ordered[:, 1:] >= 0)).sum()))
    matched = (truth[:, :, None] == rows[:, None, :]).any(axis=2)
    hits = matched.sum(axis=1)
    if args.coverage:
        result["final_bits"] = (matched @ (1 << np.arange(30))).tolist()
    result.update(graph_hits=hits.tolist(), graph_recall=hits.mean() / 30,
                  graph_sha256=fingerprint(ids, distances))
    print(json.dumps(result))


def run(args):
    if args.worker:
        worker(args, args.seeds[0], args.arms[0])
        return
    names = [arm.split("=")[0] for arm in args.arms]
    if len(set(names)) != len(names) or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("duplicate arm or seed")
    for i, seed in enumerate(args.seeds):
        shift = i % len(args.arms)
        for arm in args.arms[shift:] + args.arms[:shift]:
            name, folder, mode = arm.split("=")
            env = dict(os.environ, PYTHONPATH=str(Path(folder).resolve()),
                       RAYON_NUM_THREADS=str(args.jobs), OPENBLAS_NUM_THREADS=str(args.jobs),
                       VECLIB_MAXIMUM_THREADS=str(args.jobs))
            cmd = [sys.executable, __file__, str(args.dataset), "--worker", "--seeds", str(seed),
                   "--arms", arm, "--jobs", str(args.jobs), "--search", args.search,
                   "--sample", str(args.sample), "--sample-seed", str(args.sample_seed),
                   "--truth-cache", str(args.truth_cache)]
            if args.initial_single_pass_rounds is not None:
                cmd.extend(["--initial-single-pass-rounds", str(args.initial_single_pass_rounds)])
            if args.graph_only:
                cmd.append("--graph-only")
            if args.degree_weighting:
                cmd.append("--degree-weighting")
            if args.check_distances:
                cmd.append("--check-distances")
            print(time.ctime(), args.dataset.stem, seed, name, mode, file=sys.stderr, flush=True)
            raw = subprocess.check_output(cmd, env=env, text=True)
            r = json.loads(raw)
            detail = (f"delivered {r['delivered_seconds']:.3f}s "
                      f"{r['delivered_peak_bytes'] / 2**20:.1f} MiB" if args.graph_only
                      else f"query {r['query_recall']:.5f}")
            print(f"{r['wall']:.3f}s {r['peak_bytes'] / 2**20:.1f} MiB "
                  f"graph {r['graph_recall']:.5f} {detail}", file=sys.stderr, flush=True)
            print(raw.strip(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--arms", nargs="+", required=True, metavar="NAME=EXTENSION_DIR=MODE")
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--sample", type=int, default=4096)
    parser.add_argument("--sample-seed", type=int, default=100499)
    parser.add_argument("--truth-cache", type=Path, required=True)
    parser.add_argument("--search", choices=("sq4", "sq8"), default="sq4")
    parser.add_argument("--initial-single-pass-rounds", type=int)
    parser.add_argument("--graph-only", action="store_true")
    parser.add_argument("--degree-weighting", action="store_true")
    parser.add_argument("--check-distances", action="store_true",
                        help="also verify batch IDs and hash reranked distances outside timed search")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--coverage", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--refinement-audit", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.coverage and not args.worker:
        parser.error("use candidate_exposure.py --coverage for instrumented measurements")
    if args.refinement_audit and (args.coverage or not args.worker):
        parser.error("use join_stages.py --refinement-audit without --coverage")
    run(args)
