"""Check and summarize one or more complete ooc_rerank --ccnews --depths sweeps."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(paths):
    groups = defaultdict(list)
    references = {}
    fixed = ("cw", "epsilon", "hit_histogram", "nq", "pages", "reads", "blocks_4k")
    expected = {
        (bits, rw, depth, rep)
        for bits, rw in [(4, 12), (8, 10), (8, 12)]
        for depth in [1, 2, 4, 8]
        for rep in range(8)
    }
    fixture = None
    for path in paths:
        pending = set(expected)
        with path.open() as source:
            header = json.loads(next(source))
            if header["stage"] != "fixture" or (fixture and header != fixture):
                raise ValueError(f"{path} has a different fixture")
            fixture = header
            for line in source:
                row = json.loads(line)
                key = row["bits"], row["rw"]
                values = [row[k] for k in fixed]
                if references.setdefault(key, values) != values:
                    raise ValueError(f"recall or I/O footprint changed for {key}")
                if row["mode"] == "ram":
                    continue
                depth = row["depth"]
                entry = (*key, depth, row["rep"])
                if row["mode"] != "uncached" or entry not in pending:
                    raise ValueError(f"unexpected or duplicate pass {entry}")
                pending.remove(entry)
                peaks = row["peak_reads_histogram"]
                if len(peaks) != depth + 1 or sum(peaks) != row["nq"] or peaks[0]:
                    raise ValueError(f"invalid concurrency histogram for {entry}")
                if row["os_read_bytes"] < 0.99 * row["requested_bytes"]:
                    raise ValueError(f"insufficient disk reads for {entry}")
                groups[(*key, depth)].append(row)
        if pending:
            raise ValueError(f"{path} is missing {len(pending)} passes")

    print("| SQ | Rows | Depth | Mean ms | p50 ms | p95 ms | p99 ms | QPS | Speedup | Pooled QPS |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (bits, width, depth), runs in sorted(groups.items()):
        serial = median(r["qps"] for r in groups[bits, width, 1])
        qps = median(r["qps"] for r in runs)
        pooled = 1e6 * sum(r["nq"] for r in runs) / sum(r["nq"] * r["mean_us"] for r in runs)
        times = (
            median(r[k] for r in runs) / 1000
            for k in ("mean_us", "p50_us", "p95_us", "p99_us")
        )
        latency = " | ".join(f"{t:.3f}" for t in times)
        print(
            f"| SQ{bits} | {width} | {depth} | {latency} | {qps:,.0f} "
            f"| {qps / serial:.2f}× | {pooled:,.0f} |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    summarize(parser.parse_args().paths)
