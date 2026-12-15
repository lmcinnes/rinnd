"""Tune and validate independent expansion and FP16 reranking settings using release RINND."""
import argparse
import itertools
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import rinnd

from build_comparison import peak_bytes
from progressive_vibe import fingerprint, query_hits


def subset(n, split):
    ids = np.random.default_rng(20260930).permutation(n)
    if split == "tuning":
        return ids[:n//5]
    if split == "confirmation":
        return ids[n//5:]
    return np.arange(n)


def log(*items):
    print(time.strftime("%T"), *items, file=sys.stderr, flush=True)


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


def learn_split(path):
    with h5py.File(path) as f:
        def rows(k):
            ds = f[k]
            if ds.id.get_offset() is not None:
                return np.memmap(path, dtype=ds.dtype, mode="r", shape=ds.shape, offset=ds.id.get_offset())
            return ds[:]
        return rows("learn"), np.ascontiguousarray(rows("learn_neighbors"), dtype=np.int32)


def sweep():
    # Independent axes. Retain a few release radius settings for context.
    for b, w in itertools.product((224, 240, 256, 264, 272, 288, 304, 320, 336, 352, 368, 384, 416),
                                  (105, 110, 120, 135, 150, 165, 180, 200, 225, 250, 300, 400)):
        yield b, w, 0.
    for e, w in ((.002, 150), (.0025, 120), (.0025, 135), (.0025, 200), (.005, 150)):
        yield None, w, e


def measure(search, q, x, kth, settings, runs, seed, warmup):
    rng = np.random.default_rng(seed)
    records = {key: dict(budget=b, width=w, epsilon=e, calls=[], cpu=[])
               for key in settings for b, w, e in (key,)}
    if len(records) != len(settings):
        raise ValueError("duplicate setting")
    for _ in range(runs):
        rng.shuffle(settings)
        for key in settings:
            b, w, e = key
            r = records[key]
            opts = dict(k=100, candidate_width=w, rerank_width=w, epsilon=e)
            if b is not None:
                opts["expansion_budget"] = b
            for v in q[:warmup]:
                search(v, **opts)
            start, thread = time.process_time_ns(), time.thread_time_ns()
            found, calls = [], []
            for v in q:
                t = time.perf_counter_ns()
                ids = search(v, **opts)
                calls.append(time.perf_counter_ns() - t)
                found.append(ids)
            r["cpu"].append([time.process_time_ns()-start, time.thread_time_ns()-thread])
            ids = np.stack(found)
            if r["calls"]:
                if fingerprint(ids) != r["ids"]:
                    raise ValueError("replay changed result IDs")
            else:
                if (ids.shape != (len(q), 100) or ids.min() < 0 or ids.max() >= len(x)
                        or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()):
                    raise ValueError("invalid neighbors")
                r.update(ids=fingerprint(ids), hits=query_hits(x, q, ids, kth, "ip"))
            r["calls"].append(calls)
            if runs == 1 and len(settings) < 60:
                log(key, round(np.mean(r["hits"]), 3), round(np.mean(calls)/1e3, 1))
    return list(records.values())


def run(args):
    x, test, distances = read_split(args.dataset)
    learn, labels = learn_split(args.learn or args.dataset)
    selected = subset(len(test), args.split)
    q, kth = test[selected], distances[selected, 99]
    aware = args.arm == "aware"
    bits = "sq4" if aware else args.arm
    log(args.dataset.stem, args.arm, args.neighbors, args.seed, "building", x.shape, learn.shape)
    start = time.perf_counter()
    idx = rinnd.RINND(x, metric="mips", quantization=bits, query_aware_sq4=aware,
                      n_neighbors=args.neighbors, n_jobs=args.jobs, random_state=args.seed,
                      query_sample=learn, query_neighbors=labels, rerank_precision="float16")
    idx.prepare()
    wall, peak = time.perf_counter()-start, peak_bytes()
    log("build", round(wall, 3), "peak GiB", round(peak/2**30, 3))
    settings = (list(sweep()) if args.points is None else
                [tuple(p) for p in json.loads(args.points.read_text())])
    records = measure(idx.query_one_indices_quantized, q, x, kth, settings, args.runs,
                      args.seed, args.warmup)
    stable = [r for r in records if np.mean(r["hits"]) >= 95]
    if stable:
        for r in sorted(stable, key=lambda r: np.mean(r["calls"]))[:4]:
            log("qualifies", r["budget"], r["width"], r["epsilon"],
                round(np.mean(r["hits"]), 3), round(np.mean(r["calls"])/1e3, 2))
    return dict(dataset=args.dataset.stem, seed=args.seed, jobs=args.jobs, arm=args.arm,
                neighbors=args.neighbors, split=args.split, selected=selected.tolist(),
                build_s=wall, peak=peak, encode_s=idx.storage_info()["encode_seconds"],
                graph=fingerprint(*idx.search_graph), tree=fingerprint(*idx.export_search_tree()),
                test=fingerprint(q, kth), learn_rows=len(learn), records=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("arm", choices=["sq8", "sq4", "aware"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--neighbors", type=int, default=30)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--warmup", type=int, default=16)
    p.add_argument("--learn", type=Path)
    p.add_argument("--points", type=Path, help="JSON list of [budget or null, width, epsilon] triples")
    p.add_argument("--split", choices=["tuning", "confirmation", "all"], default="tuning")
    print(json.dumps(run(p.parse_args())))
