"""Measure one fresh adapted VIBE build and its serial queries. See mips95.md."""
import argparse
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np
import rinnd

from build_comparison import peak_bytes
from mips95 import log, model
from mips_bounds import subset, timing
from progressive_vibe import fingerprint, query_hits, training_reference
from vibe_mips import graph_check, read_split


def settings(llama, n, control):
    if llama:
        yield "graph:0.002", 150
        yield "graph:0.0025", 135 if n == 20 else 120
        yield "graph:0.002", 135
        budgets = (288, 304, 320) if n == 20 else (256, 264, 288)
        w = 200
    else:
        yield "graph:0.005", 150
        yield "graph:0.0025", 200
        yield "graph:0.002", 250
        budgets = (320, 352, 384)
        w = 300
    if not control:
        for limit in budgets:
            yield f"visits:{limit}:4", w
        for batch in (1, 8):
            yield f"visits:{budgets[1]}:{batch}", w
        yield f"visits:{budgets[1]}:4", 150 if llama else 200


def serial(index, queries, spec, w):
    visits = spec.startswith("visits:")
    if visits:
        _, limit, batch = spec.split(":")
        index._mips_visits(int(limit), int(batch))
    elif hasattr(index, "_mips_bound"):
        index._mips_bound("graph")
    query = index.query_one_indices_quantized
    kw = dict(k=100, candidate_width=w, rerank_width=w,
              epsilon=0. if visits else float(spec.split(":")[1]))
    for x in queries[:32]:
        query(x, **kw)
    ids, calls = [], []
    for x in queries:
        t = time.perf_counter_ns()
        found = query(x, **kw)
        calls.append(time.perf_counter_ns()-t)
        ids.append(found)
    return np.stack(ids), calls


def run(args):
    x, test, distances = read_split(args.dataset)
    with h5py.File(args.dataset) as f:
        learn = np.asarray(f["learn"], dtype="f")
        labels = np.asarray(f["learn_neighbors"], dtype=np.int32)
    selected = subset(len(test), args.split)
    q, kth = test[selected], distances[selected, 99]
    control = args.arm == "release"
    if control == hasattr(rinnd.RINND, "_mips_bound"):
        raise ValueError("wrong extension for arm")
    rank8 = args.arm == "rank8"
    os.environ["RINND_CENTER_SQ8"] = os.environ["RINND_MIPS_SQ4_FIT"] = "0"
    start = time.perf_counter()
    idx = rinnd.RINND(x, metric="mips", n_neighbors=args.neighbors, n_jobs=args.jobs,
                      random_state=args.seed, quantization="sq4" if rank8 else "sq8",
                      progressive_build="auto", rerank_precision="float16",
                      query_sample=learn, query_neighbors=labels,
                      query_sample_options={"sq4_rank": 8} if rank8 else None)
    idx.prepare()
    wall, rss = time.perf_counter() - start, peak_bytes()
    log(args.dataset.stem, args.neighbors, args.seed, args.arm, "build", round(wall, 3))
    configs = list(settings(args.dataset.stem.startswith("llama"), args.neighbors, control))
    runs = {(s, w): dict(spec=s, width=w, ns=[]) for s, w in configs}
    rng = np.random.default_rng(args.seed)
    for _ in range(args.runs):
        rng.shuffle(configs)
        for s, w in configs:
            if args.jobs == 1:
                process_start, thread_start = time.process_time_ns(), time.thread_time_ns()
            ids, ns = serial(idx, q, s, w)
            record = runs[s, w]
            if args.jobs == 1:
                thread = time.thread_time_ns() - thread_start
                process = time.process_time_ns() - process_start
                record.setdefault("cpu_ns", []).append([process, thread])
            if record["ns"]:
                if record["ids"] != fingerprint(ids):
                    raise ValueError("repetition changed IDs")
            else:
                if (ids.shape != (len(q), 100) or ids.min() < 0 or ids.max() >= len(x)
                        or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0)):
                    raise ValueError("invalid result list")
                record.update(ids=fingerprint(ids), hits=query_hits(x, q, ids, kth, "ip"))
            record["ns"].append(ns)
    scales = []
    if not control:
        for (s, w), r in runs.items():
            ids, work, _ = timing(idx, q, 100, s, w)
            if fingerprint(ids) != r["ids"]:
                raise ValueError("untimed replay changed IDs")
            r["work"] = work.tolist()
        tuning = subset(len(test), "tuning")
        for s, w in (list(runs)[0], list(runs)[4]):
            for factor in (.5, 1., 2.):
                ids, work, _ = timing(idx, factor*test[tuning], 100, s, w)
                hits = query_hits(x, test[tuning], ids, distances[tuning, 99], "ip")
                scales.append(dict(spec=s, width=w, scale=factor, hits=hits,
                                   ids=fingerprint(ids), work=work.tolist()))
    if rank8:
        idx._refit_mips_sq4(**model(learn, 8, divisor=2.), batched=True)
        for (s, w), r in runs.items():
            ids, work, _ = timing(idx, q, 100, s, w)
            if fingerprint(ids) != r["ids"] or work.tolist() != r["work"]:
                raise ValueError("native fit disagrees with NumPy replay")
    if control:
        graph = dict(pruned_sha256=fingerprint(*idx.search_graph),
                     tree_sha256=fingerprint(*idx.export_search_tree()))
    else:
        sample, truth = training_reference(x, "ip", args.neighbors, 4096, 100499, args.truth_cache)
        graph = graph_check(idx, sample, truth)
        graph["reference"] = fingerprint(sample, truth)
    for (s, w), r in runs.items():
        log(s, w, round(np.mean(r["hits"]), 3), round(np.mean(r["ns"])/1000, 2))
    return dict(dataset=args.dataset.stem, seed=args.seed, jobs=args.jobs,
                neighbors=args.neighbors, arm=args.arm, split=args.split, selected=selected.tolist(),
                wall=wall, peak=rss, stats=idx.build_stats, **graph, records=list(runs.values()),
                encoder=idx.storage_info()["encode_seconds"], train=fingerprint(x),
                test=fingerprint(q, kth), learn=fingerprint(learn, labels), scales=scales)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("arm", choices=["release", "sq8", "rank8"])
    p.add_argument("--truth-cache", type=Path, default=Path("target/precision-policy/truth"))
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--neighbors", type=int, default=30)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--split", choices=["confirmation", "all"], default="confirmation")
    print(json.dumps(run(p.parse_args())))
