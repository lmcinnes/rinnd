"""Summarize fixed-index MIPS sweeps, keeping build and traversal precision separate."""
import argparse
from collections import defaultdict
import csv
import json
import sys

import numpy as np


def summarize(builds, control):
    groups = defaultdict(list)
    seen = set()
    for build in builds:
        ref = tuple(build[key] for key in ("dataset", "build", "split"))
        ids = tuple(build["selected"])
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate query")
        records = {}
        for r in build["records"]:
            key = (r["bits"], r["entries"], r["k"], r["spec"])
            ident = (*ref, build["seed"], *key)
            if ident in seen:
                raise ValueError("duplicate build or rule")
            seen.add(ident)
            records[key] = r
        for (bits, entries, k, spec), r in records.items():
            base = records.get((bits, entries, k, control))
            if base is None:
                raise ValueError("missing control")
            if len(r["hits"]) != len(ids) or len(r["work"]) != len(ids):
                raise ValueError("missing query")
            if min(r["hits"]) < 0 or max(r["hits"]) > k:
                raise ValueError("invalid hit count")
            if abs(100*np.mean(r["hits"])/k-r["recall"]) > 1e-9:
                raise ValueError("recall mismatch")
            if not r["calls_ns"] or any(len(t) != len(ids) for t in r["calls_ns"]):
                raise ValueError("missing query timing")
            signature = (ids, build["train_sha256"], build["threshold_sha256"], build["reference_sha256"])
            groups[(*ref, bits, entries, k, spec)].append((signature, base, r))
    for key, values in groups.items():
        dataset, build, split, bits, entries, k, spec = key
        if len({sig for sig, _, _ in values}) != 1:
            raise ValueError("unmatched query or graph reference")
        base = [b for _, b, _ in values]
        rows = [r for _, _, r in values]
        delta = 100*(np.array([r["hits"] for r in rows])-np.array([r["hits"] for r in base]))/k
        # Query IDs are shared across seeds. This SE describes variability
        # across queries conditional on the measured indexes.
        avg = delta.mean(axis=0)
        times = np.array([r["calls_ns"] for r in rows])/1000
        ref_times = np.array([r["calls_ns"] for r in base])/1000
        work = np.array([r["work"] for r in rows])
        if times.shape != ref_times.shape or min(times.shape) < 1:
            raise ValueError("unmatched timing repetitions")
        out = dict(dataset=dataset, build=build, split=split, bits=bits, entries=entries,
                   k=k, spec=spec, seeds=len(values), queries=len(avg), runs=times.shape[1],
                   recall=np.mean([r["recall"] for r in rows]), delta_pp=avg.mean(),
                   row_se_pp=avg.std(ddof=1)/np.sqrt(len(avg)), min_delta_pp=delta.mean(axis=1).min(),
                   expanded=work[:, :, 0].mean(), neighbors=work[:, :, 1].mean(),
                   stop_pct=100*work[:, :, 2].mean(), missing=sum(r["missing"] for r in rows))
        for label, fn in [("mean", np.mean), ("p95", lambda t: np.percentile(t, 95)),
                          ("p99", lambda t: np.percentile(t, 99))]:
            out[label+"_us"] = fn(times)
            out[label+"_pct"] = 100*(out[label+"_us"]/fn(ref_times)-1)
        yield {k: round(float(v), 5) if isinstance(v, np.floating) else v for k, v in out.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+")
    p.add_argument("--control", default="graph:0.01")
    args = p.parse_args()
    builds = []
    for path in args.files:
        with open(path) as f:
            builds.extend(map(json.loads, f))
    table = list(summarize(builds, args.control))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
