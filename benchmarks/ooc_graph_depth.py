"""CCNews graph read depth experiment using the 64 MiB APFS cache harness."""
import argparse
import csv
import json
from pathlib import Path
import random
from statistics import median

from ooc_cache_budget import MIB, PAGED_SEARCH, PQ_WIDTHS, ROOT, reference, run

BUDGET = 64
WIDTHS = ("pq64", "pq96")
CASES = [(key, depth) for key in WIDTHS for depth in (1, 2, 4, 8)] + [("disk", None)]
REFILL_CASES = [(key, depth) for key in WIDTHS for depth in (1, 2, "refill")] + [("disk", None)]
PREFIX = Path(__file__).with_suffix("")


def sweep(path, repeats, refill=False):
    manifests = [json.loads((ROOT / ("chain" + key[2:]) / "index/manifest.json").read_text())
                 for key in WIDTHS]
    a, b = manifests
    assert a["data_digest"] == b["data_digest"]
    for name, component in a["files"].items():
        if name not in ("centroids.f32", "codes.u8"):
            assert component == b["files"][name]
    refs = {k: reference(k, PAGED_SEARCH) for k in (*WIDTHS, "disk")}
    rng = random.Random(42)
    with path.open("x") as out:
        for key, ref in refs.items():
            print(json.dumps(dict(phase="validation", name=key, hits=ref["hits"],
                                  ordered_id_checksum=ref["ordered_id_checksum"])), file=out)
        for trial in range(repeats):
            order = (REFILL_CASES if refill else CASES).copy()
            rng.shuffle(order)
            for key, depth in order:
                engine = "paged-" + key if depth else key
                r = run(engine, BUDGET, trial, PAGED_SEARCH, graph_depth=depth)
                assert r.get("graph_depth") == (2 if depth == "refill" else depth)
                if refill and depth:
                    assert r["graph_policy"] == {1: "serial", 2: "batch", "refill": "refill"}[depth]
                assert r["hits"] == refs[key]["hits"]
                assert r["ordered_id_checksum"] == refs[key]["ordered_id_checksum"]
                assert r["before"]["resident_pages"] == r["after"]["resident_pages"] == 0
                r.update(phase="budget", name=key)
                print(json.dumps(r), file=out, flush=True)
                g = r["budget"].get("graph", {})
                print(trial, key, depth, r["hits"], round(r["qps"], 2),
                      round(r["p95_us"]), round(r.get("mean_traversal_us", 0)),
                      round(r.get("mean_rerank_us", 0)), round(r["search_read_bytes"]/(r["queries"]*1024)),
                      g.get("misses"), g.get("prefetched"), g.get("peak_reads"), flush=True)


def summarize(path, repeats, refill=False):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    refs = {r["name"]: r for r in records if r["phase"] == "validation"}
    timed = [r for r in records if r["phase"] == "budget"]
    cases = REFILL_CASES if refill else CASES
    assert len(refs) == 3 and len(timed) == repeats * len(cases)
    serial = {(r["name"], r["trial"]): r for r in timed if r.get("graph_depth") == 1}
    summary = []
    for name, mode in cases:
        depth = 2 if mode == "refill" else mode
        policy = {1: "serial", 2: "batch", "refill": "refill"}.get(mode)
        runs = [r for r in timed if r["name"] == name and r.get("graph_depth") == depth
                and (not refill or r.get("graph_policy") == policy)]
        assert sorted(r["trial"] for r in runs) == list(range(repeats))
        for r in runs:
            assert r["ordered_id_checksum"] == refs[name]["ordered_id_checksum"]
            assert r["hits"] == refs[name]["hits"] and r["recall"] == r["hits"]/7000 >= .95
            assert r["queries"] == 700 and r["reps"] == r["threads"] == 1
            assert r["before"]["resident_pages"] == r["after"]["resident_pages"] == 0
            b = r["budget"]
            g, p, page = b.get("graph", {}), b["payload"], b["page_bytes"]
            assert b["codes"] is None and page == 16384 and r["limit_mib"] == BUDGET
            reserved = b["fixed_bytes"] + page*(p["capacity_pages"] + g.get("capacity_pages", 0))
            assert reserved == r["reserved_bytes"] == b["limit_bytes"] == BUDGET*MIB
            if depth:
                baseline = serial[name, r["trial"]]
                assert r["pq_bytes"] == PAGED_SEARCH[name] and r["epsilon"] == 0
                assert (r["candidate_width"], r["rerank"]) == PQ_WIDTHS[name]
                assert r["candidate_checksum"] == baseline["candidate_checksum"]
                assert p == baseline["budget"]["payload"]
                bg = baseline["budget"]["graph"]
                assert g["requests"] == bg["requests"]
                assert g["resident_pages"] == g["capacity_pages"] == bg["capacity_pages"]
                assert g["peak_reads"] == depth
                assert 0 <= g["prefetch_hits"] <= g["requests"] - g["misses"]
                if mode == "refill":
                    assert 0 < g["joined"] <= g["prefetch_hits"]
                    assert 0 < g["refills"] <= g["misses"] + g["prefetched"]
                else:
                    assert 0 <= g["prefetched"] <= g["misses"]*(depth-1)
                assert (g["prefetched"] > 0) == (depth > 1)
                assert g["bytes"] <= (g["misses"] + g["prefetched"])*page
                assert r["mean_traversal_us"] + r["mean_rerank_us"] <= r["mean_us"]
            else:
                assert not g and r["list"] == 38 and r["beam"] == 4 and r["nodes"] == 0
            # Short reads at the end of a file are billed in filesystem blocks.
            app_bytes = p["bytes"] + g.get("bytes", 0)
            assert abs(app_bytes - r["search_read_bytes"]) <= max(65536, .01*app_bytes)

        def med(key):
            return median(r[key] for r in runs)

        def pages(key):
            return median(r["budget"]["graph"][key] for r in runs)/700 if depth else None

        summary.append(dict(engine=name, graph_depth=depth, trials=repeats, cache_mib=BUDGET,
                            hits=med("hits"), recall=med("recall"), qps=med("qps"),
                            min_qps=min(r["qps"] for r in runs), max_qps=max(r["qps"] for r in runs),
                            mean_ms=med("mean_us")/1000, p50_ms=med("p50_us")/1000,
                            p95_ms=med("p95_us")/1000, p99_ms=med("p99_us")/1000,
                            traversal_ms=med("mean_traversal_us")/1000 if depth else None,
                            rerank_ms=med("mean_rerank_us")/1000 if depth else None,
                            read_kib_per_query=med("search_read_bytes")/(700*1024),
                            graph_cache_mib=g["capacity_pages"]*page/MIB if depth else None,
                            demand_reads_per_query=pages("misses"),
                            speculative_reads_per_query=pages("prefetched"),
                            first_uses_per_query=pages("prefetch_hits"),
                            graph_kib_per_query=pages("bytes")/1024 if depth else None,
                            payload_kib_per_query=median(r["budget"]["payload"]["bytes"] for r in runs)/(700*1024),
                            peak_rss_mib=med("peak_rss_bytes")/MIB))
        if refill:
            summary[-1].update(policy=policy, joined_per_query=pages("joined"),
                               refills_per_query=pages("refills"))
    prefix = PREFIX.with_name("ooc_graph_refill") if refill else PREFIX
    with prefix.with_name(prefix.name + "_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    raw = prefix.with_name(prefix.name + "_results.jsonl")
    if path.resolve() != raw.resolve():
        raw.write_bytes(path.read_bytes())
    print(f"Validated {len(timed)} trials at {BUDGET} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--refill", action="store_true",
                        help="compare serial, batched depth 2 and continuous depth 2")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    path = args.output or ROOT / ("graph-refill.jsonl" if args.refill else "graph-depth.jsonl")
    if args.summarize:
        summarize(path, args.repeats, args.refill)
    else:
        sweep(path, args.repeats, args.refill)
