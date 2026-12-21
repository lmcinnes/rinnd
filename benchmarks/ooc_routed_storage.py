"""Production routed storage on CCNews. Run on macOS/APFS with the release wheel."""
import argparse
from collections import defaultdict
import json
import mmap
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

from ooc_cold_search import groups, records
from ooc_merge import counters
from ooc_routed import DIM, N, clone, data, emit, hits, options
from ooc_shared_order import root
from ooc_shard_layouts import residency, stage

HERE = Path(__file__).parent
VARIANTS = ("legacy", "compact", "shared")
STATES = ("warm", "warm_service", "cold", "cold_service")


def directory(fixture, bits, variant):
    if variant == "legacy":
        return root(fixture, bits, "neighbor_chain")
    return fixture / "routed-storage" / variant / f"sq{bits}"


def prepare(fixture):
    import rinnd_ooc as ooc
    work = fixture / "b4/work"
    for bits in (4, 8):
        for variant in ("compact", "shared"):
            dest = directory(fixture, bits, variant)
            if dest.exists():
                raise FileExistsError(dest)
            t = time.perf_counter()
            info = ooc.prepare_partitions(
                work / "partition", work / "graphs", dest, source=fixture / "train.f32",
                dim=DIM, threads=8, unit_cosine=True, quantization=f"sq{bits}",
                row_order="neighbor_chain", shared_row_order="neighbor_chain",
                code_store="shared" if variant == "shared" else "per_shard")
            emit(stage="build", bits=bits, variant=variant, seconds=time.perf_counter()-t, info=info)


def references():
    experiments = records(HERE / "ooc_cold_search_results.jsonl")
    return {(r["bits"], variant): r for r in experiments
            if r["stage"] == "calibrate" and r["probes"] == 2
            for variant, historical in zip(VARIANTS, ("baseline", "compact", "both"))
            if r["variant"] == historical}


def validate(fixture):
    """Check persisted layouts and frozen two-probe operating points before timing."""
    import rinnd_ooc as ooc
    q, truth = data(fixture)
    for (bits, variant), ref in references().items():
        path = directory(fixture, bits, variant)
        parts = groups(path)
        sizes = {k: sum(f.stat().st_size for f in paths) for k, paths in parts.items()}
        assert all(sizes[k] == v for k, v in ref["sizes"].items() if k != "metadata")
        with ooc.PartitionedIndex.open(path, verify=True, cache_shards=16) as index:
            meta = index.info
            assert meta["rows"] == N and meta["dim"] == DIM
            assert meta["unit_cosine"] and meta["quantization"] == f"sq{bits}"
            assert meta["shared_row_order"] == meta["row_order"] == "neighbor_chain"
            assert meta["compact_graph"] == (variant != "legacy")
            assert meta["code_store"] == ("shared" if variant == "shared" else "per_shard")
            assert meta["search_bytes"] == sum(sizes[k] for k in ("graph", "codes", "tree", "ids"))
            assert meta["row_bytes"] == sizes["rows"]
            assert index.prewarm_report["status"] == "verified"
            assert index.cached_shards == 0
            kw = options(bits, 2, ref["eps"])
            assert hits(index.query(q[:300], **kw)[0], truth[:300]) == ref["cal"]
            ids, scores, counts = index.query(q[300:], return_stats=True, **kw)
            assert all(ref[k] == v for k, v in counts.items())
            assert hits(ids, truth[300:]) == ref["test"] >= 6650
            assert (zlib.crc32(ids), zlib.crc32(scores)) == (ref["ids"], ref["scores"])
            emit(stage="verify", bits=bits, variant=variant, sizes=sizes, info=meta,
                 **{k: ref[k] for k in ("eps", "test", "cal", "ids", "scores")}, **counts)


def repetitions(state):
    return 5 if state.startswith("warm") else 3


def run(fixture, checks):
    refs = {(r["bits"], r["variant"]): r for r in checks if r["stage"] == "verify"}
    assert refs.keys() == references().keys()
    for sweep in range(max(map(repetitions, STATES))):
        for state in STATES:
            if sweep >= repetitions(state):
                continue
            for bits in ((4, 8) if sweep % 2 == 0 else (8, 4)):
                shift = sweep % len(VARIANTS)
                order = VARIANTS[shift:] + VARIANTS[:shift]
                for variant in (order if bits == 4 else reversed(order)):
                    src = directory(fixture, bits, variant)
                    with tempfile.TemporaryDirectory(dir=fixture) as folder:
                        dst = Path(folder)
                        for files in groups(src).values():
                            for f in files:
                                clone(f, dst / f.relative_to(src))
                        for files in groups(dst).values():
                            stage(files, state.startswith("warm"))
                        argv = [str(dst), state, sweep, refs[bits, variant]]
                        subprocess.run([sys.executable, __file__, "--fixture", fixture,
                                        "--worker", json.dumps(argv)], check=True)


def worker(fixture, directory, state, sweep, ref):
    import rinnd_ooc as ooc
    q, truth = data(fixture)
    bits = ref["bits"]
    kwargs = options(bits, 2, ref["eps"])
    parts = groups(Path(directory))
    page = mmap.PAGESIZE
    needed = sum((p.stat().st_size + page - 1) // page * page
                 for k in ("graph", "codes") for p in parts[k])
    service = state.endswith("service")
    warm = state.startswith("warm")
    before = counters()[1]
    t = time.perf_counter_ns()
    with ooc.PartitionedIndex.open(directory, cache_shards=16, read_depth=4,
                                   service_cache_bytes=needed if service else None) as index:
        opened = time.perf_counter_ns()
        after_open = counters()[1]
        assert index.cached_shards == 0
        if warm:
            index.query(q[:300], **kwargs)
        start = counters()[1]
        elapsed, results = [], []
        for i in range(300, 1000):
            query = q[i:i+1]
            begin = time.perf_counter_ns()
            value = index.query(query, **kwargs)
            elapsed.append(time.perf_counter_ns() - begin)
            results.append(value)
        peak, end, _ = counters()
        resident = {name: residency(files)["resident_pages"] for name, files in parts.items()}
        report = index.prewarm_report
        expected = ("already_warm" if warm else "prewarmed") if service else "lazy"
        assert report["status"] == expected and report["required_cache_bytes"] == needed
        ids, scores = [np.concatenate(values) for values in zip(*results)]
        assert (zlib.crc32(ids), zlib.crc32(scores)) == (ref["ids"], ref["scores"])
        assert hits(ids, truth[300:]) == ref["test"] >= 6650
        emit(stage="pass", bits=bits, variant=ref["variant"], state=state, sweep=sweep,
             eps=ref["eps"], hits=ref["test"], ids=ref["ids"], scores=ref["scores"],
             report=report, open_us=(opened-t)/1e3, first_us=elapsed[0]/1e3,
             mean_us=np.mean(elapsed)/1e3, p50_us=np.median(elapsed)/1e3,
             p95_us=np.percentile(elapsed, 95)/1e3, p99_us=np.percentile(elapsed, 99)/1e3,
             qps=700e9/sum(elapsed), open_bytes=after_open-before, query_bytes=end-start,
             rss=peak, handles=index.cached_shards, page_bytes=page, resident=resident)


def summarize(items):
    checks = {(r["bits"], r["variant"]): r for r in items if r["stage"] == "verify"}
    refs = references()
    assert checks.keys() == refs.keys()
    for key, check in checks.items():
        assert all(check[k] == refs[key][k] for k in
                   ("cal", "test", "eps", "ids", "scores", "shortlisted", "reranked"))
    by_case = defaultdict(list)
    for r in items:
        if r["stage"] != "pass":
            continue
        bits, variant, state = r["bits"], r["variant"], r["state"]
        ref = checks[bits, variant]
        assert r["hits"] == ref["test"] >= 6650 and 0 < r["handles"] <= 16
        assert all(r[k] == ref[k] for k in ("ids", "scores", "eps"))
        assert (r["query_bytes"] == 0) == state.startswith("warm")
        report = r["report"]
        assert (report["read_bytes"] > 0) == (state == "cold_service")
        assert report["status"] == {"warm_service": "already_warm",
                                    "cold_service": "prewarmed"}.get(state, "lazy")
        by_case[bits, state, variant].append(r)
    assert set(by_case) == {(b, s, v) for b, v in refs for s in STATES}
    print("bits,state,variant,epsilon,recall,runs,graph_mib,codes_mib,required_mib,"
          "prewarm_mib,open_ms,first_ms,open_to_first_ms,mean_us,p50_us,p95_us,p99_us,"
          "qps,paid_ms,query_mib,total_mib,rss_mib,min_mean_us,max_mean_us")
    for (b, state, v), runs in sorted(by_case.items()):
        check = checks[b, v]
        assert sorted(r["sweep"] for r in runs) == list(range(repetitions(state)))

        def mid(k, scale=1):
            return round(median(r[k] for r in runs)/scale, 3)

        def combined(key, multiplier=1):
            return round(median(r["open_us"] + multiplier*r[key] for r in runs)/1e3, 3)

        def report(k):
            return round(median(r["report"][k] for r in runs)/2**20, 3)

        print(b, state, v, check["eps"], round(check["test"]/7000, 6), len(runs),
              *(round(check["sizes"][k]/2**20, 3) for k in ("graph", "codes")),
              report("required_cache_bytes"), report("read_bytes"),
              mid("open_us", 1e3), mid("first_us", 1e3), combined("first_us"),
              *(round(mid(k), 1) for k in ("mean_us", "p50_us", "p95_us", "p99_us")),
              round(mid("qps")), combined("mean_us", 700), mid("query_bytes", 2**20),
              round(median(r["open_bytes"] + r["query_bytes"] for r in runs)/2**20, 3),
              mid("rss", 2**20), *(round(f(r["mean_us"] for r in runs), 1)
                                   for f in (min, max)), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=Path(".data/ooc-ccnews"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--run", type=Path)
    mode.add_argument("--worker", help=argparse.SUPPRESS)
    mode.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions for the benchmark")
    if args.worker:
        worker(args.fixture, *json.loads(args.worker))
    elif args.prepare:
        prepare(args.fixture)
    elif args.verify:
        validate(args.fixture)
    elif args.run:
        run(args.fixture, records(args.run))
    else:
        summarize(records(args.summarize or HERE / "ooc_routed_storage_results.jsonl"))
