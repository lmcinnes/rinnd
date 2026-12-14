"""Check a patched VIBE checkout and run its actual CPU query loop against a release wheel."""
import argparse
from collections import defaultdict
import contextlib
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import rinnd

from build_comparison import peak_bytes
from mips_public import learn_split, log
from progressive_vibe import fingerprint
from vibe_mips import read_split


def definitions(root, dim):
    sys.path.insert(0, str(root.resolve()))
    from vibe.definitions import get_definitions
    from vibe.results import build_result_filepath

    if hasattr(rinnd.RINND, "_mips_visits"):
        raise ValueError("expected a release build without bench-internals")
    pars = dict(count=100, dimension=dim, base_dir=str(root/"vibe/algorithms"))
    defs = [d for d in get_definitions(distance_metric="ip", **pars) if d.algorithm == "rinnd-sq"]
    expected = {(n, a) for n in (20, 30, 50) for a in ("sq8", "sq4-aware")}
    if len(defs) != 6 or {(d.arguments[1], d.arguments[4]) for d in defs} != expected:
        raise ValueError("incorrect index definitions")
    seen = set()
    for d in defs:
        if d.gpu or not d.ood or not 1 <= len(d.query_argument_groups) <= 28:
            raise ValueError("unexpected device, learn policy or grid size")
        if d.query_argument_groups != defs[0].query_argument_groups:
            raise ValueError("expected one shared query matrix")
        for args in d.query_argument_groups:
            path = build_result_filepath("check", 100, d, args, False)
            if path in seen:
                raise ValueError("settings collide in VIBE result storage")
            seen.add(path)
    return defs


def smoke(root):
    defs = definitions(root, 16)
    from vibe.definitions import instantiate_algorithm

    rng = np.random.default_rng(9201)
    x = rng.normal(size=(481, 16)).astype("f")
    q = rng.normal(size=(80, 16)).astype("f")
    labels = np.argsort(-(q @ x.T), axis=1)[:, :100].astype("i")
    for d in defs:
        adapter = instantiate_algorithm(d)
        adapter.fit_ood(x, q, labels)
        if adapter._index_kwargs()["n_jobs"] != 1:
            raise ValueError("the adapter must use one worker")
        # Finish by going back to an epsilon setting.
        names = set()
        for args in d.query_argument_groups + d.query_argument_groups[:1]:
            adapter.set_query_arguments(*args)
            e, w, *budget = args[0]
            kw = dict(k=100, candidate_width=w, rerank_width=w, epsilon=e)
            if budget:
                kw["expansion_budget"], = budget
            ids = adapter.query(q[0], 100)
            ref = adapter.index.query_one_indices_quantized(q[0], **kw)
            np.testing.assert_array_equal(ids, ref)
            names.add(str(adapter))
        if len(names) != len(d.query_argument_groups):
            raise ValueError("indistinguishable configurations")
        other = instantiate_algorithm(d)
        other.fit(x)
        other.set_query_arguments(*d.query_argument_groups[-1])
        assert len(other.query(q[0], 100)) == 100
    log("VIBE smoke passed", len(defs), "builds x", len(defs[0].query_argument_groups), "queries")


def check_coverage(root, directory):
    """Require at least one measured 95% point per dataset and precision in the YAML."""
    defs = definitions(root, 128)
    queries = {(d.arguments[1], d.arguments[4], tuple(group[0]))
               for d in defs for group in d.query_argument_groups}
    for stage in ("runner", "held", "wide"):
        best = {}
        with (directory/f"{stage}.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                arm = "sq4-aware" if row["arm"] == "aware" else row["arm"]
                key = row["dataset"], arm
                best.setdefault(key, None)
                args = (float(row["epsilon"]), int(row["width"]))
                if row["budget"]:
                    args += (int(row["budget"]),)
                if (int(row["n"]), arm, args) not in queries:
                    if stage == "runner":
                        raise ValueError(f"runner setting removed from grid: {key} {args}")
                    continue
                if float(row["min_seed"]) < 95:
                    continue
                choice = float(row["mean_us"]), row["n"], args, float(row["recall"])
                if best[key] is None or choice < best[key]:
                    best[key] = choice
        if len(best) != 4 or not all(best.values()):
            raise ValueError(f"incomplete 95% coverage for {stage}: {best}")
        for key, (us, n, args, recall) in sorted(best.items()):
            log(stage, *key, n, args, round(recall, 3), round(us, 2))


def benchmark(args):
    x, q, distances = read_split(args.dataset)
    learn, labels = learn_split(args.dataset)
    defs = definitions(args.vibe, x.shape[1])
    from vibe.definitions import instantiate_algorithm
    from vibe.runner import run_individual_query

    d, = [d for d in defs if d.arguments[1] == args.neighbors and d.arguments[4] == args.arm]
    adapter = instantiate_algorithm(d)
    grid = list(d.query_argument_groups)
    if args.points is not None:
        requested = json.loads(args.points.read_text())
        grid = [g for g in grid if g[0] in requested]
        if len(grid) != len(requested):
            raise ValueError("requested setting missing from the VIBE definition")
    start = time.perf_counter()
    adapter.fit_ood(x, learn, labels)
    wall, peak = time.perf_counter()-start, peak_bytes()
    log(args.dataset.stem, args.arm, args.neighbors, "built in", round(wall, 2))
    records = defaultdict(list)
    rng = np.random.default_rng(42)
    for _ in range(args.runs):
        rng.shuffle(grid)
        for group in grid:
            adapter.set_query_arguments(*group)
            process, thread = time.process_time_ns(), time.thread_time_ns()
            attrs, results = run_individual_query(adapter, x, q, "ip", 100, 1, False)
            cpu = [time.process_time_ns()-process, time.thread_time_ns()-thread]
            ids = np.asarray([[i for i, _ in row] for _, row in results], dtype=np.int32)
            if (ids.shape != (len(q), 100) or ids.min() < 0 or ids.max() >= len(x)
                    or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()):
                raise ValueError("invalid neighbors")
            scores = np.asarray([[v for _, v in row] for _, row in results])
            hits = (scores <= distances[:, 99, None] + 1e-3).sum(1)
            calls = [round(t*1e9) for t, _ in results]
            records[tuple(group[0])].append(dict(name=attrs["name"], ids=fingerprint(ids), cpu=cpu,
                                                  calls=calls, hits=hits.tolist(), qps=attrs["best_qps"]))
    points = []
    for opts, repeats in records.items():
        e, w, *budget = opts
        if len({r["ids"] for r in repeats}) != 1:
            raise ValueError("VIBE replay changed IDs")
        r = repeats[0]
        times = [v["calls"] for v in repeats]
        log(opts, round(np.mean(r["hits"]), 3), round(np.mean(times)/1000, 2))
        points.append(dict(epsilon=e, width=w, budget=budget[0] if budget else None, name=r["name"],
                           calls=times, hits=r["hits"], ids=r["ids"], cpu=[v["cpu"] for v in repeats],
                           qps=[v["qps"] for v in repeats]))
    return dict(dataset=args.dataset.stem, neighbors=args.neighbors, jobs=1, seed=42, split="all",
                arm="aware" if args.arm == "sq4-aware" else args.arm, build_s=wall, peak=peak,
                learn_rows=len(learn), graph=fingerprint(*adapter.index.search_graph),
                tree=fingerprint(*adapter.index.export_search_tree()), records=points)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("vibe", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--arm", choices=("sq4-aware", "sq8"), default="sq4-aware")
    p.add_argument("--neighbors", type=int, default=30)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--points", type=Path, help="optional JSON array of settings from config.yml")
    p.add_argument("--results", type=Path, help="verify grid coverage of summarized results")
    args = p.parse_args()
    if args.results:
        check_coverage(args.vibe, args.results)
    elif args.dataset is None:
        smoke(args.vibe)
    else:
        with contextlib.redirect_stdout(sys.stderr):
            result = benchmark(args)
        print(json.dumps(result))
