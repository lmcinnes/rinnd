"""Compare --handoff default proposed on the five short-vector VIBE datasets.

Pass the JSONL files from progressive_vibe.py. Each record must include
--graph-hits. Output is one CSV row per dataset and construction precision.
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t as student_t

from benchmark_recall import paired_gate


DATASETS = {
    "yi-128-ip", "llama-128-ip", "glove-200-cosine",
    "yahoo-minilm-384-normalized", "yandex-200-cosine",
}
SCHEDULES = {"sq4": "early", "sq8": "adaptive"}
FAMILY = len(DATASETS) * len(SCHEDULES) * 2  # graph and query
MARGIN = 0.001


def recall_stats(a, b, population=None, *, family_size=FAMILY):
    """Paired recall fractions, one row per seed and one column per sampled ID."""
    if a.shape != b.shape or a.ndim != 2 or min(a.shape) < 2:
        raise ValueError("expected at least two matched seeds and two shared rows")
    gate = paired_gate(a.mean(axis=1), b.mean(axis=1), family_size=family_size, margin=MARGIN)
    delta = b - a
    seeds, rows = delta.shape
    # Shared rows are one sample no matter how often we rebuild. For
    # queries we also report uncertainty treating the test set as a sample.
    fpc = 1 - rows / population if population is not None else 1.0
    row_var = delta.mean(axis=0).var(ddof=1) * fpc / rows
    seed_var = delta.mean(axis=1).var(ddof=1) / seeds
    # Conservative approximation. Summing the two components includes the
    # seed-by-row interaction twice. Use the smaller degrees of freedom.
    critical = student_t.ppf(1 - 0.05 / family_size, min(seeds, rows) - 1)
    lower = delta.mean() - critical * np.sqrt(row_var + seed_var)
    return dict(
        baseline=a.mean(), proposed=b.mean(), delta_pp=100 * delta.mean(),
        seed_min_pp=100 * delta.mean(axis=1).min(), seed_max_pp=100 * delta.mean(axis=1).max(),
        seed_lower_pp=100 * gate["lower_bound"] if "lower_bound" in gate else None,
        seed_status=gate["status"], row_se_pp=100 * np.sqrt(row_var), lower_pp=100 * lower,
        passes=gate["status"] == "non_inferior" and lower >= -MARGIN,
    )


def summarize(dataset, mode, arms):
    baseline = arms["default"]
    proposed = arms[SCHEDULES[mode]]
    if not baseline or baseline.keys() != proposed.keys():
        raise ValueError(f"unpaired seeds for {dataset} {mode}")
    seeds = sorted(baseline)
    a, b = [[arm[s] for s in seeds] for arm in (baseline, proposed)]
    for x in a + b:
        for field in ("sample_sha256", "graph_metric", "n", "dim", "graph_sample",
                      "k", "width", "bits", "jobs", "cw", "rw", "epsilon", "learn"):
            if x[field] != a[0][field]:
                raise ValueError(f"unmatched {field} for {dataset} {mode}")
        # Earlier extensions predate reporting the selected kernel. Keep
        # complete old runs readable, but reject mixed dispatch settings.
        for field in ("join_tile_rows", "join_tile_kernel"):
            if x.get(field) != a[0].get(field):
                raise ValueError(f"unmatched {field} for {dataset} {mode}")
        expected = 0 if x["sampling"] == "default" else 2
        if x["initial_single_pass_rounds"] != expected or x["bits"] != int(mode[-1]):
            raise ValueError("unexpected sampling or precision")
    out = dict(dataset=dataset, mode=mode, seeds=len(seeds), policy=SCHEDULES[mode],
               k=a[0]["k"], graph_sample=a[0]["graph_sample"], jobs=a[0]["jobs"],
               cw=a[0]["cw"], rw=a[0]["rw"], epsilon=a[0]["epsilon"], learn=a[0]["learn"])
    for name, hits, scale, size, population in [
        ("graph", "graph_hits", a[0]["k"], a[0]["graph_sample"], a[0]["n"]),
        ("query", "query_hits", 100, 1000, None),
    ]:
        values = []
        for side in (a, b):
            arr = np.array([r[hits] for r in side], dtype=float) / scale
            key = "graph_recall" if name == "graph" else "recall100"
            if (arr.shape != (len(seeds), size) or not np.all((0 <= arr) & (arr <= 1))
                    or not np.allclose(arr.mean(axis=1), [r[key] for r in side], rtol=0, atol=1e-12)):
                raise ValueError(f"invalid {hits}")
            values.append(arr)
        stats = recall_stats(*values, population=population)
        out.update({f"{name}_{k}": v for k, v in stats.items()})
    for label, side in (("baseline", a), ("proposed", b)):
        for key in ("wall", "graph_phases", "generation", "application", "candidates", "rescore"):
            out[f"{label}_{key}"] = np.median([r[key] for r in side])
        for key in ("join_pairs", "emitted", "changes"):
            out[f"{label}_{key}"] = np.median([sum(r[key]) for r in side])
        out[f"{label}_float_pairs"] = np.median([
            sum(r["join_pairs"][r["approx_iters"]:]) for r in side
        ])
    out["faster_seeds"] = sum(y["wall"] < x["wall"] for x, y in zip(a, b))
    # A slow block may have very different absolute times on a shared machine.
    out["paired_wall_saved_pct"] = np.median([
        100 * (1 - y["wall"] / x["wall"]) for x, y in zip(a, b)
    ])
    for key in ("wall", "graph_phases", "join_pairs"):
        out[f"{key}_saved_pct"] = 100 * (1 - out[f"proposed_{key}"] / out[f"baseline_{key}"])
    return out


def compare(records):
    groups = defaultdict(lambda: defaultdict(dict))
    settings = set()
    for r in records:
        key = Path(r["dataset"]).stem, r["mode"]
        if key[0] not in DATASETS or key[1] not in SCHEDULES:
            raise ValueError(f"unexpected dataset or precision {key}")
        if r["sampling"] not in ("default", SCHEDULES[key[1]]):
            raise ValueError(f"unexpected arm for {key}")
        arm = groups[key][r["sampling"]]
        if r["seed"] in arm:
            raise ValueError(f"duplicate seed for {key}")
        arm[r["seed"]] = r
        settings.add(tuple(r[k] for k in ("jobs", "k", "cw", "rw", "epsilon", "learn")))
    if len(settings) != 1 or set(groups) != {(d, m) for d in DATASETS for m in SCHEDULES}:
        raise ValueError("expected all five datasets and both precisions at one operating point")
    if len({frozenset(arms["default"]) for arms in groups.values()}) != 1:
        raise ValueError("expected a shared seed set across datasets")
    return [summarize(*key, arms) for key, arms in sorted(groups.items())]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    rows = compare(json.loads(line) for p in args.files for line in p.read_text().splitlines())
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
