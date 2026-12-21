"""Measure CCNews under hard index payload limits on macOS/APFS."""
import argparse
import json
import mmap
import random
from pathlib import Path
import tempfile

from ooc_diskann import EXE, ROOT, FIXTURE, files, measure, warm
from ooc_shard_layouts import clone, residency, stage

MIB = 1 << 20
BUDGETS = (2048, 1024, 512, 448, 416, 384, 352, 320, 256, 240, 224, 192, 128, 64)
SEARCH = {"sq4": 4, "sq8": 8, "disk": 38}
PQ_SEARCH = {"sq4": 4, "pq32": 32, "pq64": 64, "pq96": 96, "disk": 38}
PQ_WIDTHS = {"pq32": (512, 512), "pq64": (160, 112), "pq96": (128, 44)}
PQ_BUDGETS = (192, 128, 64)
PAGED_SEARCH = {**{key: PQ_SEARCH[key] for key in PQ_WIDTHS},
                **{"paged-" + key: PQ_SEARCH[key] for key in PQ_WIDTHS}, "disk": 38}


def run(engine, mib, trial=0, search=SEARCH, *, graph_depth=None):
    disk = engine == "disk"
    paged = engine.startswith("paged-")
    source = ROOT / "disk64" if disk else ROOT / f"chain{search[engine]}/index"
    payload = "index_disk.index" if disk else "rows.f32"
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        root = Path(tmp)
        folder = root / "graph" if disk else root / "index"
        for f in files(source):
            clone(f, folder / f.name)
        fixed = [p for p in files(folder) if p.name != payload]
        if paged:
            fixed.remove(folder / "neighbors.u64")
        elif not disk and residency(fixed)["pages"] * mmap.PAGESIZE > mib * MIB:
            fixed.remove(folder / "codes.u8")
        limited = sorted(set(files(folder)) - set(fixed))
        hot = warm(fixed)
        cold = stage(limited, False)
        command = [EXE, "budget", FIXTURE, engine, folder if disk else root,
                   source, mib, search[engine], *PQ_WIDTHS.get(engine.removeprefix("paged-"), ())]
        if graph_depth is not None:
            assert paged
            command.append(graph_depth)
        stats = measure(command, root / "run.log")
        r = json.loads((root / "run.log").read_text())
        b = r["budget"]
        assert hot["pages"] * mmap.PAGESIZE == b["fixed_bytes"]
        reserved = b["fixed_bytes"] + sum(v["capacity_pages"] * b["page_bytes"]
                                            for v in (b["payload"], b["codes"], b.get("graph")) if v)
        assert reserved <= mib*MIB
        after = residency(limited)
        r.update(stats, name=engine, trial=trial, limit_mib=mib, reserved_bytes=reserved,
                 before=cold, after=after)
        return r


def report(r):
    b = r["budget"]
    traversal = b.get("graph") or b["codes"] or {}
    print(r["trial"], r["name"], r["limit_mib"], r["hits"], round(r["qps"], 1),
          round(r["p95_us"]), round(r["search_read_bytes"]/MIB, 2),
          traversal.get("misses", 0), b["payload"]["misses"], r["after"]["resident_pages"],
          round(r["peak_rss_bytes"]/MIB), flush=True)


def reference(engine, search=SEARCH):
    if engine == "disk":
        args = ["disk", FIXTURE, "warm", 1, 1, ROOT/"disk64/index", 0, "mmap", search[engine], 4]
    else:
        size = search[engine]
        args = ["rinnd", FIXTURE, "warm", 1, 1, ROOT/f"chain{size}", size, "mmap", "lazy",
                *PQ_WIDTHS.get(engine, ())]
    log = ROOT / f"unlimited-{engine}.json"
    measure([EXE, *args], log)
    result = json.loads(log.read_text())
    assert result["recall"] >= .95, "recheck search setting on rebuilt graph"
    return result


def sweep(repeats, path, pq=False, paged=False):
    search = PAGED_SEARCH if paged else PQ_SEARCH if pq else SEARCH
    if pq or paged:
        base = json.loads((ROOT/("chain32" if paged else "chain4")/"index/manifest.json").read_text())
        for key in PQ_WIDTHS:
            other = json.loads((ROOT/f"chain{search[key]}/index/manifest.json").read_text())
            assert base["data_digest"] == other["data_digest"]
            for name, component in base["files"].items():
                if name not in ("affine.f32", "centroids.f32", "codes.u8"):
                    assert other["files"][name] == component, (key, name)
    # Paged and mapped readers must match the very same native reference.
    refs = {key: reference(key, search) for key in search if not key.startswith("paged-")}
    rng = random.Random(42)
    with path.open("x") as out:
        for engine, ref in refs.items():
            print(json.dumps(dict(name=engine, phase="validation", hits=ref["hits"],
                                  ordered_id_checksum=ref["ordered_id_checksum"])), file=out)
        for trial in range(repeats):
            levels = list(PQ_BUDGETS if pq or paged else BUDGETS)
            if trial % 3 == 1:
                levels.reverse()
            if trial % 3 == 2:
                rng.shuffle(levels)
            for mib in levels:
                order = list(search)
                rng.shuffle(order)
                for engine in order:
                    r = run(engine, mib, trial, search)
                    for key in ("ordered_id_checksum", "hits"):
                        assert r[key] == refs[engine.removeprefix("paged-")][key], (key, r)
                    assert r["after"]["resident_pages"] == 0, r
                    r.update(phase="budget", mode="limited", reader="lru-depth4")
                    print(json.dumps(r), file=out, flush=True)
                    report(r)


def summarize(path, repeats, pq=False, paged=False):
    """Validate the budgets and publish the complete records plus medians."""
    import csv
    from statistics import median
    records = [json.loads(line) for line in path.read_text().splitlines()]
    refs = {r["name"]: r for r in records if r["phase"] == "validation"}
    rows = [r for r in records if r["phase"] == "budget"]
    search = PAGED_SEARCH if paged else PQ_SEARCH if pq else SEARCH
    budgets = PQ_BUDGETS if pq or paged else BUDGETS
    assert set(refs) == {name.removeprefix("paged-") for name in search}
    assert len(rows) == repeats * len(budgets) * len(search)
    paired = {(r["name"], r["trial"], r["limit_mib"]): r for r in rows}
    summary = []
    for mib in budgets:
        for engine, param in search.items():
            base = engine.removeprefix("paged-")
            is_paged = base != engine
            trials = [r for r in rows if r["limit_mib"] == mib and r["name"] == engine]
            assert sorted(t["trial"] for t in trials) == list(range(repeats))
            for r in trials:
                b = r["budget"]
                assert r["before"]["resident_pages"] == r["after"]["resident_pages"] == 0
                assert r["queries"] == 700 and r["reps"] == 1 and r["threads"] == 1
                assert r.get("bits", r.get("pq_bytes", r.get("list"))) == param and r["recall"] >= .95
                if base in PQ_WIDTHS:
                    assert (r["candidate_width"], r["rerank"]) == PQ_WIDTHS[base]
                    assert r["epsilon"] == 0
                assert r["ordered_id_checksum"] == refs[base]["ordered_id_checksum"]
                assert r["hits"] == refs[base]["hits"]
                codes = b["codes"] or {"misses": 0, "bytes": 0, "capacity_pages": 0}
                payload = b["payload"]
                graph = b.get("graph", {})
                assert bool(graph) == is_paged
                if is_paged:
                    mapped = paired[base, r["trial"], mib]["budget"]
                    assert mapped["payload"] == payload, "FP32 requests or cache changed"
                    assert b["codes"] is None and graph["page_bytes"] == b["page_bytes"]
                    assert graph["resident_pages"] == graph["capacity_pages"]
                    assert 0 <= graph["misses"] <= graph["requests"]
                    assert 0 <= graph["bytes"] <= graph["misses"] * b["page_bytes"]
                    if mapped["codes"] is None:
                        assert graph["misses"] == 0, "prewarmed adjacency should fit"
                    assert r["reserved_bytes"] == mib*MIB
                assert b["fixed_bytes"] + b["page_bytes"] * (
                    payload["capacity_pages"] + codes["capacity_pages"]
                    + graph.get("capacity_pages", 0)) == r["reserved_bytes"]
                assert r["reserved_bytes"] <= mib*MIB == b["limit_bytes"]
                r["code_misses"] = codes["misses"]
                r["payload_misses"] = payload["misses"]
                r["graph_misses"] = graph.get("misses", 0)
                r["graph_requests"] = graph.get("requests", 0)
                r["graph_cache_bytes"] = graph.get("capacity_pages", 0)*b["page_bytes"]
                r["miss_bytes"] = codes["bytes"] + payload["bytes"] + graph.get("bytes", 0)
                r["payload_bytes"] = payload["bytes"]
                # Process counters can include other page-ins and round the last page.
                assert abs(r["miss_bytes"] - r["search_read_bytes"]) <= max(
                    65536, .01*r["miss_bytes"]), r

            def med(key):
                return median(t[key] for t in trials)

            summary.append(dict(
                cache_mib=mib, engine=engine, trials=repeats, hits=med("hits"),
                recall=med("recall"), qps=med("qps"),
                min_qps=min(t["qps"] for t in trials), max_qps=max(t["qps"] for t in trials),
                mean_ms=med("mean_us")/1000, p50_ms=med("p50_us")/1000,
                p95_ms=med("p95_us")/1000, p99_ms=med("p99_us")/1000,
                read_mib=med("search_read_bytes")/MIB,
                read_kib_per_query=med("search_read_bytes")/(1024*700),
                code_misses_per_query=med("code_misses")/700,
                payload_misses_per_query=med("payload_misses")/700,
                index_mib=med("reserved_bytes")/MIB, peak_rss_mib=med("peak_rss_bytes")/MIB))
            if pq or paged:
                other = (med("search_read_bytes") - med("payload_bytes"))/(1024*700)
                summary[-1].update(
                    candidate_width=trials[0].get("candidate_width", ""),
                    rerank_width=trials[0].get("rerank", ""),
                    code_kib_per_query=0 if is_paged else other,
                    payload_kib_per_query=med("payload_bytes")/(1024*700))
                if paged:
                    summary[-1].update(
                        graph_cache_mib=med("graph_cache_bytes")/MIB if is_paged else "",
                        graph_requests_per_query=med("graph_requests")/700 if is_paged else "",
                        graph_misses_per_query=med("graph_misses")/700,
                        graph_kib_per_query=other if is_paged else 0)
    prefix = Path(__file__).with_suffix("")
    if paged:
        prefix = prefix.with_name("ooc_paged")
    elif pq:
        prefix = prefix.with_name("ooc_pq")
    with prefix.with_name(prefix.name + "_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    raw = prefix.with_name(prefix.name + "_results.jsonl")
    if path.resolve() != raw.resolve():
        raw.write_bytes(path.read_bytes())
    print(f"Validated {len(rows)} trials across {len(budgets)} budgets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--pq", action="store_true", help="compare product codes at 192, 128 and 64 MiB")
    modes.add_argument("--paged", action="store_true", help="compare paged and resident 64-bit CSR against DiskANN")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    path = args.output or ROOT/("paged-budgets.jsonl" if args.paged else "pq-budgets.jsonl" if args.pq else "budgets.jsonl")
    if args.summarize:
        summarize(path, args.repeats, args.pq, args.paged)
    else:
        sweep(args.repeats, path, args.pq, args.paged)
