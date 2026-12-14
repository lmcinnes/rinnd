"""Summarize matched VIBE candidate trials, sampled offer counts and Yi replays."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from precision_policy import recall_stats
from candidate_exposure import PRIORS, PROBES, budget_settings


def write(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def replays(path):
    groups = defaultdict(dict)
    for row in map(json.loads, path.open()):
        for s in row["searches"]:
            for v in s["records"]:
                key = row["arm"], row["seed"]
                group = groups[s["bits"], v["entries"]]
                if key in group or len(v["query_hits"]) != 1000:
                    raise ValueError("invalid replay")
                group[key] = v
    keys = sorted(groups[4, 0])
    seeds = sorted({s for _, s in keys})
    arms = {a for a, _ in keys}
    control = "base" if "base" in arms else "w38r0"
    if len(seeds) < 2 or control not in arms or len(seeds)*len(arms) != len(keys):
        raise ValueError("incomplete replay")
    for (bits, count), group in sorted(groups.items()):
        if keys != sorted(group):
            raise ValueError("unpaired replay")
        hits = np.array([group[k]["query_hits"] for k in keys])
        result = dict(bits=bits, entries=count, graphs=len(keys), recall_pct=hits.mean(),
                      build_sd_pp=hits.mean(axis=1).std(ddof=1),
                      query_rms_sd_pp=np.sqrt(hits.var(axis=0, ddof=1).mean()),
                      mean_us=np.median([np.mean(v["mean_us"]) for v in group.values()]),
                      p50_us=np.median([v["p50_us"] for v in group.values()]),
                      p95_us=np.median([v["p95_us"] for v in group.values()]))

        def arm_hits(arm):
            return np.array([group[arm, seed]["query_hits"] for seed in seeds]) / 100

        for arm in sorted(arms - {control}):
            before, after = arm_hits(control), arm_hits(arm)
            delta = (after - before).mean(axis=1)*100
            result[arm+"_pp"] = delta.mean()
            result[arm+"_sd_pp"] = delta.std(ddof=1)
            if len(seeds) >= 10:
                result[arm+"_lower_pp"] = recall_stats(
                    before, after, family_size=(len(arms)-1)*len(groups))["lower_pp"]
            if 7039 in seeds:
                result[arm+"_7039_pp"] = delta[seeds.index(7039)]
        yield result


def diagnostics(path):
    for r in map(json.loads, path.open()):
        if not r["audit"]:
            raise ValueError("expected audited runs")
        for i, a in enumerate(r["audit"], 1):
            if "new_incidences" in a:
                for kind in ("new", "union"):
                    a[kind+"_effective"] = (a[kind+"_incidences"]**2 / max(1, a[kind+"_squares"]))
            yield dict(dataset=r["dataset"], mode=r["mode"], arm=r["arm"], seed=r["seed"],
                       iteration=i, **a, within_hub=a["comparisons"] - a["hub_pairs"],
                       across_hubs=a["hub_pairs"] - a["pairs"],
                       repeated=a["offers"] - a["distinct_offers"],
                       novel=a["distinct_offers"] - a["already_present"])


def coverage_groups(path):
    groups = defaultdict(dict)
    for r in map(json.loads, path.open()):
        group = groups[r["dataset"], r["mode"], r["seed"]]
        if r["arm"] in group or len(r["coverage"]) != r["sample_size"]:
            raise ValueError("duplicate run or incomplete coverage")
        group[r["arm"]] = r
    for (d, mode, seed), group in sorted(groups.items()):
        if "base" not in group or len(group) < 2:
            raise ValueError("coverage needs a base and a treatment")
        base = group["base"]
        fields = ("id", "degree", "hubs", "present", "possible")
        if any("sample_degree" in r["coverage"][0] for r in group.values()):
            fields += PROBES
        for arm, r in group.items():
            if r.get("control", "base") != base.get("control", "base"):
                raise ValueError("unmatched control")
            for field in ("train_sha256", "reference_sha256", "extension_sha256", "graph_only", "jobs"):
                if r[field] != base[field]:
                    raise ValueError(f"unmatched {field}")
            for a, b in zip(base["coverage"], r["coverage"], strict=True):
                if any(k not in a or a[k] != b.get(k) for k in fields):
                    raise ValueError("first-join inputs changed")
        yield d, mode, seed, group


def route_auc(rows, score, match):
    """Rank a multiple-route edge against a single-route edge, ties worth half."""
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in rows:
        counts = groups[tuple(r[k] for k in match)][r[score]]
        counts[0] += r["reachable"] - r["alternatives"]
        counts[1] += r["alternatives"]
    pairs = wins = ties = 0
    for group in groups.values():
        negatives = positives = 0
        for value in sorted(group):
            single, multiple = group[value]
            ties += multiple * single
            wins += multiple * negatives
            negatives += single
            positives += multiple
        pairs += negatives * positives
    return dict(pairs=pairs, wins=wins, ties=ties,
                auc=(wins + 0.5 * ties) / pairs if pairs else None)


def alternatives(path):
    """Only the unsampled hubs label first-round opportunities. No heap decisions enter."""
    for d, mode, seed, group in coverage_groups(path):
        rows = group["base"]["coverage"]
        for match in [(), ("sample_degree",), ("sample_degree", "degree")]:
            for score in ["sample_degree", "degree", "radius", "repeat", "redundant"]:
                if score in match:
                    continue
                yield dict(dataset=d, mode=mode, seed=seed, match="+".join(match) or "none", score=score,
                           reachable=sum(r["reachable"] for r in rows),
                           alternatives=sum(r["alternatives"] for r in rows),
                           **route_auc(rows, score, match))


def recovery(path):
    """Compare final hits on truth edges that changed first-join coverage."""
    for d, mode, seed, group in coverage_groups(path):
        base = group["base"]
        for arm, r in group.items():
            if arm == "base":
                continue
            counts = defaultdict(lambda: np.zeros(5, dtype=np.int64))
            pairs = zip(base["coverage"], r["coverage"], base["final_bits"], r["final_bits"],
                        base["graph_hits"], r["graph_hits"], strict=True)
            for a, b, x, y, nx, ny in pairs:
                if (not 0 <= x < 1 << 30 or not 0 <= y < 1 << 30
                        or a["present_bits"] != b["present_bits"] or a["possible_bits"] != b["possible_bits"]
                        or x.bit_count() != nx or y.bit_count() != ny):
                    raise ValueError("unmatched reference masks")
                initial, possible = a["present_bits"], a["possible_bits"]
                before, after = a["covered_bits"], b["covered_bits"]
                masks = dict(present=initial, unreachable=((1 << 30)-1) & ~(initial | possible),
                             neither=possible & ~(before | after), both=before & after,
                             lost=before & ~after, gained=after & ~before)
                if sum(m.bit_count() for m in masks.values()) != 30:
                    raise ValueError("invalid coverage partition")
                for key, mask in masks.items():
                    counts[key] += [mask.bit_count(), (x & mask).bit_count(), (y & mask).bit_count(),
                                    (x & ~y & mask).bit_count(), (y & ~x & mask).bit_count()]
            for key, (total, before, after, lost, gained) in counts.items():
                yield dict(dataset=d, mode=mode, seed=seed, arm=arm, initial=key, edges=total,
                           final_base=before, final=after, lost=lost, gained=gained, net=after - before)


def first_join(path):
    """Decompose graph gains by the initial in-degree of the target row."""
    for d, mode, seed, group in coverage_groups(path):
        base = group["base"]
        for arm, r in group.items():
            rows = r["coverage"]
            degree = np.array([v["degree"] for v in rows])
            k = r["stats"]["approximate_width"]
            for tag, mask in [("all", degree >= 0), ("low", degree < k / 2),
                              ("middle", (degree >= k / 2) & (degree < 2*k)), ("high", degree >= 2*k)]:
                if not mask.any():
                    continue
                counts = {f: int(np.array([v[f] for v in rows])[mask].sum())
                          for f in ("hubs", "lists", "present", "possible", "covered", "visits")}
                final = np.array(r["graph_hits"])[mask]
                prior = np.array(base["graph_hits"])[mask]
                yield dict(dataset=d, mode=mode, seed=seed, arm=arm, band=tag, rows=int(mask.sum()),
                           **counts, repeats=counts["visits"] - counts["covered"],
                           covered_pct=100*counts["covered"]/max(1, counts["possible"]),
                           graph_pct=100*final.mean()/30, graph_pp=100*(final-prior).mean()/30)


def partners(path):
    """Count encounters from the perspective of each sampled endpoint."""
    for d, mode, seed, group in coverage_groups(path):
        for arm, r in group.items():
            if arm != "base" and "calibration" in r:
                budget_metrics(group["base"], r)
            k = r["stats"]["approximate_width"]
            counts = defaultdict(lambda: defaultdict(int))
            base = group["base"]
            trace = zip(r["coverage"], r["final_bits"], r["graph_hits"],
                        base["coverage"], base["final_bits"], strict=True)
            for a, bits, hits, prior, before in trace:
                met = a["met_bits"]
                initial = a["present_bits"]
                if bits & ~(initial | met) or bits.bit_count() != hits:
                    raise ValueError("final edge unaccounted for")
                if initial != prior["present_bits"] or a["possible_bits"] != prior["possible_bits"]:
                    raise ValueError("initial edges changed")
                shared = initial | (met & prior["met_bits"])
                unseen = ((1 << 30) - 1) & ~(initial | a["possible_bits"])
                band = "low" if a["degree"] < k / 2 else "high" if a["degree"] >= 2*k else "middle"
                for name in ("all", band):
                    c = counts[name]
                    c["rows"] += 1
                    c["encounters"] += a["partners"]
                    c["as_old"] += a["as_old"]
                    c["distinct"] += a["distinct"]
                    c["repeats"] += a["partners"] - a["distinct"]
                    c["discovered"] += (met & ~initial).bit_count()
                    c["possible_later"] += unseen.bit_count()
                    c["met_later"] += (met & unseen).bit_count()
                    c["final_later"] += (bits & unseen).bit_count()
                    c["final"] += hits
                    c["exclusive_gain"] += (bits & ~shared).bit_count()
                    c["exclusive_loss"] += (before & ~shared).bit_count()
                    c["shared_net"] += (bits & shared).bit_count() - (before & shared).bit_count()
                    if "exact_bits" in a:
                        gained = bits & ~before & shared
                        lost = before & ~bits & shared
                        fp_gain = gained & a["exact_bits"] & ~prior["exact_bits"]
                        fp_loss = lost & prior["exact_bits"] & ~a["exact_bits"]
                        both_codes = prior["code_bits"] & a["code_bits"]
                        c["fp_gain"] += fp_gain.bit_count()
                        c["fp_loss"] += fp_loss.bit_count()
                        c["fp_after_codes_net"] += ((fp_gain & both_codes).bit_count()
                                                    - (fp_loss & both_codes).bit_count())
                        c["rechecked"] += (a["code_bits"] & a["exact_bits"]).bit_count()
            for band, c in counts.items():
                yield dict(dataset=d, mode=mode, seed=seed, arm=arm, band=band, **c,
                           graph_pct=100*c["final"]/(30*c["rows"]))


def measurement(r):
    s = r["stats"]
    return dict(wall=r.get("delivered_seconds", r["wall"]),
                rss_mib=r.get("delivered_peak_bytes", r["peak_bytes"])/2**20, raw=s["raw_graph_seconds"],
                # Round two starts on a common graph only for policies
                # that do not change the first join.
                second_candidates=s["candidate_seconds"][1],
                second_joins=s["join_pairs"][1], second_emitted=s["emitted_updates"][1],
                candidates=sum(s["candidate_seconds"]), generation=sum(s["update_generation_seconds"]),
                application=sum(s["update_application_seconds"]), joins=sum(s["join_pairs"]),
                emitted=sum(s["emitted_updates"]), changes=sum(s["updates"]))


def budget_metrics(ref, trial):
    calibration = ref["calibration"]
    if calibration != trial.get("calibration") or ref["graph_sha256"] != calibration["graph"]:
        raise ValueError("unmatched calibration")
    base = calibration["pairs"]
    for row, logical in zip(base, ref["stats"]["join_pairs"], strict=True):
        if row["used"] != row["before"] or logical != row["used"] + row["overlap"]:
            raise ValueError("baseline comparison accounting mismatch")
    if trial["arm"].startswith("free+"):
        return {}
    percent = trial["budget_pct"]
    limits = budget_settings(calibration, percent)["RINND_PAIR_CAPS"]
    stats = trial["stats"]
    if stats["approximate_iterations"] != calibration["code"] or stats["rescore_refresh"] != calibration["refresh"]:
        raise ValueError("precision schedule changed")
    spent = allowed = 0
    for limit, row, logical in zip(limits.split(","), trial["pairs"], stats["join_pairs"], strict=True):
        spent += row["used"]
        allowed += int(limit)
        if (spent > allowed or not 0 <= logical - row["used"] <= row["overlap"]
                or not 0 <= row["used"] <= row["before"]):
            raise ValueError("comparison budget mismatch")
    total = sum(row["used"] for row in base)
    return dict(budget_pct=percent, comparisons_base=total, comparisons=spent,
                comparisons_pct=100*(spent/total-1), utilization_pct=100*spent/allowed,
                allocator_ms=sum(row["nanoseconds"] for row in trial["pairs"])/1e6)


def builds(path):
    groups = defaultdict(dict)
    for r in map(json.loads, path.open()):
        by_seed = groups[r["dataset"], r["mode"], r["arm"]]
        if r["seed"] in by_seed or r["audit"] or "coverage" in r:
            raise ValueError("duplicate or instrumented run in timed results")
        by_seed[r["seed"]] = r
    if not groups or {d[:2] for d in groups if d[2] == "base"} != {d[:2] for d in groups if d[2] != "base"}:
        raise ValueError("missing base or treatment")
    for (dataset, mode, arm), by_seed in sorted(groups.items()):
        if arm == "base":
            continue
        base = groups[dataset, mode, "base"]
        if not base or base.keys() != by_seed.keys():
            raise ValueError("incomplete seed pairs")
        a, b = [[x[s] for s in sorted(base)] for x in (base, by_seed)]
        graph_only = a[0]["graph_only"]
        extra = () if graph_only else ("test_sha256", "search")
        for r in a + b:
            for field in ("reference_sha256", "train_sha256", "extension_sha256", "graph_only",
                          "jobs", "sample_seed", "n", "dim", "sample_size", *extra):
                if r[field] != a[0][field]:
                    raise ValueError(f"unmatched {field}")
        control = a[0].get("control", "base")
        if any(r.get("control", "base") != control for r in a+b):
            raise ValueError("unmatched control")
        for ref, trial in zip(a, b):
            for field in ("updates", "emitted_updates", "join_pairs"):
                # Degree weighting has a prior even on the initial all-new pass.
                prior = any(s.split("-")[0] in (*PRIORS, "width") for s in (arm+"+"+control).split("+"))
                if (len(ref["stats"][field]) < 2 or len(trial["stats"][field]) < 2
                        or (not prior and ref["stats"][field][0] != trial["stats"][field][0])):
                    raise ValueError(f"unmatched first round or missing second round in {field}")
        out = dict(dataset=dataset, mode=mode, control=control, arm=arm, graph_only=graph_only, seeds=len(a))
        if any("calibration" in r for r in a+b):
            metrics = [budget_metrics(x, y) for x, y in zip(a, b)]
            for k in ("budget_pct", "comparisons_base", "comparisons", "comparisons_pct",
                      "utilization_pct", "allocator_ms"):
                out[k] = np.median([m[k] for m in metrics]) if metrics[0] else None
            if len({m.get("budget_pct") for m in metrics}) != 1:
                raise ValueError("mixed budgets")
        for k in measurement(a[0]):
            x, y = [np.array([measurement(r)[k] for r in block]) for block in (a, b)]
            out.update({k+"_base": np.median(x), k: np.median(y),
                        k+"_pct": (np.median(y/x) - 1)*100})
            if k == "wall":
                out["faster"] = int((y < x).sum())
        for kind, width in (("graph", 30), ("query", 100)):
            if kind == "query" and graph_only:
                continue
            x, y = [np.array([r[kind+"_hits"] for r in block])/width for block in (a, b)]
            out[kind+"_base"] = 100*x.mean()
            out[kind] = 100*y.mean()
            out[kind+"_pp"] = 100*(y-x).mean()
            if len(a) > 1:
                stats = recall_stats(x, y, a[0]["n"] if kind == "graph" else None,
                                     family_size=(1 if graph_only else 2)*sum(k[2] != "base" for k in groups))
                for field in ("seed_min_pp", "seed_max_pp", "lower_pp", "passes"):
                    out[kind+"_"+field] = stats[field]
        if not graph_only:
            out["short_base"] = sum(r["short_queries"] for r in a)
            out["short"] = sum(r["short_queries"] for r in b)
        yield out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    functions = {"builds": builds, "audit": diagnostics, "yi": replays,
                 "coverage": first_join, "recovery": recovery, "partners": partners,
                 "alternatives": alternatives}
    parser.add_argument("kind", choices=functions)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output, functions[args.kind](args.input))
