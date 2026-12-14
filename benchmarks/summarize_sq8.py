"""Check the full SQ8 factorial and summarize paired width and sampling effects."""
import argparse
import csv
from pathlib import Path
import statistics as st

import numpy as np
from scipy.stats import t as student_t

from precision_policy import recall_stats
from sq8_schedule import FACTORIAL, SCHEDULES, settings, validate
from summarize_builds import check_pairs, rows_by_arm, summary

DATASETS = {"yi-128-ip", "llama-128-ip", "glove-200-cosine",
            "yahoo-minilm-384-normalized", "ccnews-nomic-768-normalized"}
CONTROL, WIDTH, ROUNDS, BOTH = FACTORIAL
# All five alternatives vs the default, on both endpoints and all datasets.
FAMILY = (len(SCHEDULES) - 1) * len(DATASETS) * 2


def checked(path, factorial=False):
    rows = rows_by_arm(path)
    reference = next(iter(rows.values()))
    datasets = {d for d, _ in reference}
    seeds = {seed for _, seed in reference}
    if datasets != DATASETS or len(reference) != len(seeds) * len(datasets):
        raise ValueError("expected a rectangular panel of five datasets and shared seeds")
    if factorial and (set(rows) != set(SCHEDULES) or len(seeds) != 10):
        raise ValueError("expected six schedules and ten seeds")
    modes = set()
    for arm, records in rows.items():
        check_pairs(reference, records, False)
        for r in records.values():
            validate(r)
            stats = r["stats"]
            modes.add((r["extension_sha256"], r["jobs"], r["sample_seed"], stats["join_tile_rows"],
                       stats["join_tile_kernel"]))
            if not 0 < stats["approximate_iterations"] <= len(stats["updates"]):
                raise ValueError("invalid iteration count")
    if len(modes) != 1:
        raise ValueError("mixed binaries, jobs, sample seeds or kernels")
    for key in reference:
        if sorted(g[key]["position"] for g in rows.values()) != list(range(len(rows))):
            raise ValueError("missing or repeated run position")
    if factorial:
        for d in DATASETS:
            for arm in SCHEDULES:
                for other in SCHEDULES:
                    if arm != other and sum(rows[arm][d, s]["position"] < rows[other][d, s]["position"]
                                            for s in seeds) != len(seeds) // 2:
                        raise ValueError("unbalanced order")
    return rows


def measurements(r):
    s = r["stats"]
    w, n = settings(r["arm"])
    coded = s["approximate_iterations"]
    return dict(dataset=r["dataset"], seed=r["seed"], arm=r["arm"], position=r["position"],
                width=w, single_pass_rounds=n, tile=s["join_tile_rows"], seconds=r["wall"],
                peak_MiB=r["peak_bytes"] / 2**20, graph_pct=100*r["graph_recall"],
                query_pct=100*r["query_recall"], short_queries=r["short_queries"],
                missing_query_ids=r["missing_query_ids"], query_us=r["query_us"],
                raw_graph_s=s["raw_graph_seconds"], code_rounds=coded,
                fp32_rounds=len(s["updates"]) - coded, pairs=sum(s["join_pairs"]),
                coded_pairs=sum(s["join_pairs"][:coded]), fp32_pairs=sum(s["join_pairs"][coded:]),
                emitted=sum(s["emitted_updates"]), changes=sum(s["updates"]),
                candidate_s=sum(s["candidate_seconds"]), generation_s=sum(s["update_generation_seconds"]),
                application_s=sum(s["update_application_seconds"]))


def paired_time(a, b):
    """Pointwise 95% interval for geometric mean of within-seed wall ratios."""
    x = np.log(np.array(b) / np.array(a))
    error = student_t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return tuple(100 * np.expm1(x.mean() + z * error) for z in (0, -1, 1))


def comparisons(rows):
    for item in summary(rows, {arm: CONTROL for arm in rows}, set()):
        dataset, arm = item["dataset"], item["arm"]
        keys = sorted(k for k in rows[arm] if k[0] == dataset)
        a, b = ([rows[name][k] for k in keys] for name in (CONTROL, arm))
        x, y = ([measurements(r) for r in group] for group in (a, b))
        for field in ("pairs", "coded_pairs", "fp32_pairs", "emitted", "changes", "raw_graph_s",
                      "code_rounds", "fp32_rounds", "query_us"):
            item[field] = st.median(r[field] for r in y)
            denom = st.median(r[field] for r in x)
            item[field + "_change_pct"] = 100 * (item[field] / denom - 1) if denom else None
        time = paired_time([r["wall"] for r in a], [r["wall"] for r in b])
        item["paired_geo_pct"], item["low95_pct"], item["high95_pct"] = time
        for kind, k in [("graph", 30), ("query", 100)]:
            before, after = (np.array([r[kind + "_hits"] for r in side]) / k for side in (a, b))
            stats = recall_stats(before, after, item["n"] if kind == "graph" else None,
                                 family_size=FAMILY)
            delta = [100 * (v[kind + "_recall"] - u[kind + "_recall"]) for u, v in zip(a, b)]
            item[kind + "_wins"] = sum(x > 0 for x in delta)
            item[kind + "_median_pp"] = st.median(delta)
            item[kind + "_without_best_pp"] = st.mean(sorted(delta)[:-1])
            for field in ("seed_min_pp", "seed_max_pp", "seed_lower_pp", "row_se_pp",
                          "lower_pp", "passes"):
                item[kind + "_" + field] = stats[field] if arm != CONTROL else None
        yield item


def effects(rows):
    """Paired contrasts and difference-in-differences, using log ratios for work."""
    for dataset in sorted(DATASETS):
        keys = sorted(k for k in rows[CONTROL] if k[0] == dataset)
        data = {arm: [measurements(rows[arm][k]) for k in keys] for arm in rows}
        for label, weights in [
            ("width at 0 rounds", [-1, 1, 0, 0]), ("width at 2 rounds", [0, 0, -1, 1]),
            ("rounds at 38 slots", [-1, 0, 1, 0]), ("rounds at 40 slots", [0, -1, 0, 1]),
            ("interaction", [1, -1, -1, 1]),
            ("40 to 42 at 2 rounds", [0, 0, 0, -1, 1, 0]),
            ("2 to 3 at 40 slots", [0, 0, 0, -1, 0, 1]),
        ]:
            record = dict(dataset=dataset, contrast=label)
            for field in ("seconds", "peak_MiB", "pairs", "emitted", "graph_pct", "query_pct"):
                x = np.array([[r[field] for r in data[a]] for a in SCHEDULES[:len(weights)]])
                if field.endswith("_pct"):
                    record[field[:-4] + "_pp"] = (weights @ x).mean()
                else:
                    record[field + "_change_pct"] = 100 * np.expm1((weights @ np.log(x)).mean())
            yield record


def check_kernel(main, subset):
    if (CONTROL not in subset or not ({BOTH, "w40r3"} & subset.keys())
            or not subset.keys() <= main.keys()):
        raise ValueError("expected matched baseline and combined schedule")
    for arm, group in subset.items():
        if not group.keys() <= main[arm].keys():
            raise ValueError("unpaired kernel runs")
        base = {k: main[arm][k] for k in group}
        check_pairs(base, group, True)
        for key, r in group.items():
            if r["extension_sha256"] != base[key]["extension_sha256"]:
                raise ValueError("kernel check changed binary")


def write(path, values):
    values = list(values)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def report(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    main = checked(args.main, factorial=True)
    write(root/"summary.csv", comparisons(main))
    write(root/"effects.csv", effects(main))
    write(root/"seeds.csv", (measurements(r) for g in main.values() for r in g.values()))
    if args.screen:
        screen = checked(args.screen)
        if set(next(iter(screen.values()))) & set(main[CONTROL]):
            raise ValueError("screen and main share build seeds")
        write(root/"screen.csv", (measurements(r) for g in screen.values() for r in g.values()))
    if args.kernel:
        results = []
        seen = set()
        for path in args.kernel:
            rows = checked(path)
            check_kernel(main, rows)
            for arm, group in rows.items():
                for key, row in group.items():
                    identity = (arm, key, row["stats"]["join_tile_rows"])
                    if identity in seen:
                        raise ValueError("repeated kernel run")
                    seen.add(identity)
            results.extend(measurements(r) for g in rows.values() for r in g.values())
        write(root/"kernels.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--screen", type=Path)
    parser.add_argument("--kernel", type=Path, nargs="+")
    report(parser.parse_args())
