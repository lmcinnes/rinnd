"""Write per-run time, memory, work and paired changes for join_stages.py."""
import argparse
import csv
import json
import sys
from statistics import mean


def metrics(r):
    stats = r["stats"]
    code = stats["approximate_iterations"]
    gen = stats["update_generation_seconds"]
    pairs = stats["join_pairs"]
    return dict(wall=r.get("delivered_seconds", r["wall"]),
                peak_mib=r.get("delivered_peak_bytes", r["peak_bytes"]) / 2**20,
                leaf=stats["leaf_initialization_seconds"],
                generation=sum(gen), codes=sum(gen[:code]), fp32=sum(gen[code:]),
                rescore=stats["rescore_seconds"], candidates=sum(stats["candidate_seconds"]),
                application=sum(stats["update_application_seconds"]),
                pairs=sum(pairs), exact_pairs=sum(pairs[code:]),
                records=sum(stats["emitted_updates"]), rounds=len(gen),
                graph=100*r["graph_recall"],
                **({} if r["graph_only"] else {"query": 100*r["query_recall"]}))


def compare(rows, control):
    if any("handoff" in row for row in rows):
        raise ValueError("instrumented runs are only for --audit")
    columns = ("dataset", "graph_only", "jobs", "seed", "mode", "arm")
    paired = {tuple(row[c] for c in columns): row for row in rows}
    if len(paired) != len(rows):
        raise ValueError("duplicate measurement")
    groups = {key[:-1] for key in paired}
    arms = {key[-1] for key in paired}
    if control not in arms or len(groups) * len(arms) != len(paired):
        raise ValueError("missing control or incomplete arm group")
    for key, row in paired.items():
        base = paired[key[:-1] + (control,)]
        m = metrics(row)
        b = metrics(base)
        out = dict(zip(columns, key))
        out.update(m)
        out["control"] = control
        out["same_graph"] = row["graph_sha256"] == base["graph_sha256"]
        gains = [x - y for x, y in zip(row["graph_hits"], base["graph_hits"], strict=True)]
        out["rows_improved"] = sum(g > 0 for g in gains)
        out["rows_worse"] = sum(g < 0 for g in gains)
        for field in ("graph", "query"):
            if field in m:
                out[field + "_pp"] = m[field] - b[field]
        for field in ("wall", "peak_mib", "leaf", "generation", "codes", "fp32",
                      "rescore", "pairs", "exact_pairs"):
            out[field + "_pct"] = (100*(m[field]/b[field]-1) if b[field] else None)
        yield out


def audit(row):
    """How much of the eventual gain lies in the top half by each signal?"""
    sample = row["handoff"]
    gains = [hits - start[3] for hits, start in zip(row["graph_hits"], sample, strict=True)]
    if len(sample) != row["sample_size"] or len(set(row["sample_ids"])) != len(sample):
        raise ValueError("invalid handoff sample")
    out = dict(dataset=row["dataset"], mode=row["mode"], seed=row["seed"],
               handoff_pct=100*mean(s[3] for s in sample)/30,
               outgoing_two_hop_pct=100*mean(s[4] for s in sample)/30,
               graph_pct=100*row["graph_recall"],
               improved_pct=100*mean(g > 0 for g in gains))
    # Excess gains cannot be explained by two outgoing hops in the
    # initial graph. Smaller gains could also have used other routes.
    excess = sum(max(0, g - s[4]) for g, s in zip(gains, sample))
    out["beyond_two_hop_share"] = 100*excess/sum(gains) if sum(gains) else None
    out["six_or_more_new_pct"] = 100*mean(s[0] >= 6 for s in sample)
    quiet = sum(g for g, s in zip(gains, sample) if s[0] == 0)
    out["no_new_gain_share"] = 100*quiet/sum(gains) if sum(gains) else None
    # Ties use the original random sample order. The final gain is an
    # oracle for concentration, unavailable at the time of handoff.
    for name, values in (("live", [s[0] for s in sample]),
                         ("promotions", [s[1] for s in sample]),
                         ("small_gap", [-s[2] for s in sample]),
                         ("oracle", gains)):
        order = sorted(range(len(sample)), key=values.__getitem__, reverse=True)
        top = sum(gains[i] for i in order[:len(order)//2])
        out[name + "_share"] = 100*top/sum(gains) if sum(gains) else None
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filename")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--control")
    mode.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    with open(args.filename) as data:
        records = list(map(json.loads, data))
    results = list(map(audit, records)) if args.audit else list(compare(records, args.control))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
