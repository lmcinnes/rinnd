"""Partition-routed vs global CCNews search. Use the local rinnd_ooc wheel."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

from ooc_merge import counters
from ooc_shard_layouts import DIM, N, clone, stage


def emit(**fields):
    print(json.dumps(fields, separators=(",", ":")), flush=True)


def data(fixture):
    q = np.fromfile(fixture / "queries.f32", "<f4").reshape(1000, DIM)
    truth = np.fromfile(fixture / "truth.i32", "<i4").reshape(1000, 10)
    return q, truth


def path(fixture, bits, probes, store="per_shard"):
    if probes:
        return fixture / ("c1-shared" if store == "shared" else "c1") / f"sq{bits}"
    return fixture / f"order-b4/neighbor_chain-sq{bits}"


def prepare(fixture, shared=False):
    import rinnd_ooc as ooc
    work = fixture / "b4/work"
    for bits in (4, 8):
        store = "shared" if shared else "per_shard"
        dest = path(fixture, bits, 1, store)
        if dest.exists():
            raise FileExistsError(dest)
        t = time.perf_counter()
        info = ooc.prepare_partitions(
            work / "partition", work / "graphs", dest,
            source=fixture / "train.f32", dim=DIM, unit_cosine=True, threads=8,
            quantization=f"sq{bits}", row_order="neighbor_chain", row_store=store)
        emit(stage="build", bits=bits, info=info, seconds=time.perf_counter()-t)


def opened(root, probes, cache=16, **opts):
    import rinnd_ooc as ooc
    if probes:
        return ooc.PartitionedIndex.open(root, cache_shards=cache, **opts)
    return ooc.GlobalIndex.open(root, **opts)


def hits(ids, truth):
    return int((ids[:, :, None] == truth[:, None, :]).any(2).sum())


def options(bits, probes, eps, width=16):
    kw = dict(k=10, candidate_width=width, rerank_width=12 if bits == 4 else 10, epsilon=eps)
    if probes:
        kw["probes"] = probes
    return kw


def calibrate(fixture):
    queries, truth = data(fixture)
    labels = np.fromfile(fixture / "b4/work/partition/labels.u32", "<u4").reshape(N, 3)
    with opened(path(fixture, 4, 1), 1, mmap_rows=True) as index:
        train = np.memmap(fixture / "train.f32", "<f4", "r", shape=(N, DIM))
        sample = np.arange(0, N, 499)
        np.testing.assert_array_equal(index.route(train[sample], probes=3), labels[sample])
        route = index.route(queries, probes=16)
        assert index.cached_shards == 0
        for p in (1, 2, 3, 4, 6, 8, 16):
            mask = (labels[truth][:, :, :, None] == route[:, None, None, :p]).any((2, 3))
            emit(stage="coverage", probes=p, cal=int(mask[:300].sum()), test=int(mask[300:].sum()))
    for b in (4, 8):
        # Two probes missed 95% on the evaluation split in the initial sweep.
        # Keep both that observation and the follow-up 96% calibration target.
        for p, target in ((0, 2850), (1, 2850), (2, 2850), (3, 2850), (2, 2880)):
            with opened(path(fixture, b, p), p, verify=True, mmap_rows=True) as index:
                info = index.info
                assert info["unit_cosine"] and info["quantization"] == f"sq{b}"
                assert info["row_order"] == "neighbor_chain" and info["rows"] == N
                grid = []
                for step in range(0, 251, 5):
                    eps = step / 1000
                    kw = options(b, p, eps)
                    ids, _ = index.query(queries[:300], **kw)
                    cal = hits(ids, truth[:300])
                    grid.append([eps, cal])
                    if cal >= target:
                        break
                ids, scores = index.query(queries[300:], **kw)
                assert (ids >= 0).all() and (np.diff(scores) >= 0).all()
                assert (np.diff(np.sort(ids, axis=1)) > 0).all()
                emit(stage="calibrate", bits=b, probes=p, target=target, grid=grid, eps=eps,
                     cal=cal, test=hits(ids, truth[300:]), ids=zlib.crc32(ids), scores=zlib.crc32(scores),
                     search_bytes=info["search_bytes" if p else "mapped_bytes"], row_bytes=info["row_bytes"])

def verify_shared(fixture):
    """Freeze C1 settings, recheck all file CRCs and compare exact outputs."""
    q, truth = data(fixture)
    archive = Path(__file__).with_name("ooc_routed_results.jsonl")
    refs = operating_points(list(map(json.loads, archive.read_text().splitlines())))
    for b in (4, 8):
        old, new = (path(fixture, b, 2, s) for s in ("per_shard", "shared"))
        original = json.loads((old / "manifest.json").read_text())["state"]
        shared = json.loads((new / "manifest.json").read_text())["state"]
        for key in ("graphs_sha256", "router_crc32"):
            assert original["identity"][key] == shared["identity"][key]
        for j in range(16):
            assert original["shards"][j]["ids_crc32"] == shared["shards"][j]["ids_crc32"]
            manifest = f"c{j:05}/index/manifest.json"
            local = json.loads((old / manifest).read_text())
            local["files"].pop("rows.f32")
            assert local == json.loads((new / manifest).read_text())
        expected = {}
        for store in ("global", "per_shard", "shared"):
            routed = store != "global"
            with opened(path(fixture, b, routed, store), routed, verify=True, mmap_rows=True) as index:
                info = index.info
                if routed:
                    assert info["row_store"] == store
                for p in ((2, 3) if routed else (0,)):
                    ref = refs[b, p]
                    assert info["search_bytes" if routed else "mapped_bytes"] == ref["search_bytes"]
                    if store != "shared":
                        assert info["row_bytes"] == ref["row_bytes"]
                    kw = options(b, p, ref["eps"])
                    ids, scores = index.query(q, **kw)
                    assert hits(ids[:300], truth[:300]) == ref["cal"]
                    assert hits(ids[300:], truth[300:]) == ref["test"]
                    assert (zlib.crc32(ids[300:]), zlib.crc32(scores[300:])) == (ref["ids"], ref["scores"])
                    counts = {}
                    if routed:
                        for result, wanted in zip((ids, scores), expected.setdefault(p, (ids, scores))):
                            np.testing.assert_array_equal(result, wanted)
                        i, s, counts = index.query(q[300:], return_stats=True, **kw)
                        np.testing.assert_array_equal(i, ids[300:])
                        np.testing.assert_array_equal(s, scores[300:])
                    emit(**{**ref, "stage": "verify", "store": store,
                            "row_bytes": info["row_bytes"], **counts})


def measure(fixture, root, ref, cache, state, reader, sweep, *, sample_rows=None):
    q, truth = data(fixture)
    bits, probes = ref["bits"], ref["probes"]
    kw = options(bits, probes, ref["eps"])
    # Import the extension before measuring open time. Both engines use
    # the public Python API, with workspace construction inside query().
    import rinnd_ooc  # noqa: F401
    before = counters()
    start = time.perf_counter_ns()
    with opened(root, probes, cache, mmap_rows=reader == "mmap") as index:
        opened_us = (time.perf_counter_ns() - start) / 1e3
        if state == "warm":
            index.query(q[:300], **kw)
        start_reads = counters()[1]
        replies, elapsed = [], []
        for i in range(300, len(q)):
            row = q[i:i+1]
            start = time.perf_counter_ns()
            answer = index.query(row, **kw)
            elapsed.append(time.perf_counter_ns() - start)
            replies.append(answer)
        peak, after, _ = counters()
        pages = {}
        if sample_rows is not None:
            from ooc_shard_layouts import residency
            pages["row_residency"] = residency(sample_rows)
        ids, scores = [np.concatenate(v) for v in zip(*replies)]
        assert (zlib.crc32(ids), zlib.crc32(scores)) == (ref["ids"], ref["scores"])
        assert hits(ids, truth[300:]) == ref["test"] >= 6650
        batch_qps = None
        if state == "warm":
            start = time.perf_counter()
            batched = index.query(q[300:], **kw)
            batch_qps = 700 / (time.perf_counter() - start)
            for actual, expected in zip(batched, (ids, scores)):
                np.testing.assert_array_equal(actual, expected)
        emit(stage="pass", bits=bits, probes=probes, cache=cache, state=state, reader=reader,
             **pages,
             **({"store": ref["store"]} if "store" in ref else {}),
             sweep=sweep, eps=ref["eps"], hits=ref["test"], ids=ref["ids"], scores=ref["scores"],
             open_us=opened_us, first_us=elapsed[0]/1e3, mean_us=np.mean(elapsed)/1e3,
             p95_us=np.percentile(elapsed, 95)/1e3, qps=700e9/sum(elapsed),
             batch_qps=batch_qps, rss=peak, opened_bytes=start_reads-before[1],
             query_bytes=after-start_reads, handles=index.cached_shards if probes else 1)


def operating_points(records):
    refs = {(r["bits"], r["probes"]): r for r in records
            if r["stage"] == "calibrate" and r["probes"] != 1
            and r["target"] == (2880 if r["probes"] == 2 else 2850)}
    assert set(refs) == {(b, p) for b in (4, 8) for p in (0, 2, 3)}
    for ref in refs.values():
        assert ref["grid"][-1] == [ref["eps"], ref["cal"]]
        assert ref["test"] >= 6650 and ref["cal"] >= ref["target"]
        assert all(count < ref["target"] for _, count in ref["grid"][:-1])
    return refs


def references(records, shared):
    if not shared:
        return {(b, p, "per_shard" if p else "global"): ref
                for (b, p), ref in operating_points(records).items()}
    refs = {(r["bits"], r["probes"], r["store"]): r for r in records if r["stage"] == "verify"}
    baseline = operating_points([{**r, "stage": "calibrate"} for r in refs.values()
                                 if r["store"] != "shared"])
    for (b, p), ref in baseline.items():
        if not p:
            continue
        new = refs[b, p, "shared"]
        for key in ("eps", "ids", "scores", "cal", "test", "search_bytes", "shortlisted"):
            assert ref[key] == new[key]
        assert ref["reranked"] == ref["shortlisted"] > new["reranked"] >= 7000
        assert new["row_bytes"] == refs[b, 0, "global"]["row_bytes"]
    return refs


def conditions(shared):
    modes = [("warm", "mmap"), ("warm", "depth4"), ("cold_rows", "depth4"), ("cold", "depth4")]
    cases = [(0, 0, "global"), (2, 16, "per_shard"), (3, 16, "per_shard"), (2, 1, "per_shard")]
    if shared:
        modes.append(("cold", "mmap"))
        cases = [cases[0]] + [(p, c, store) for p, c, _ in cases[1:]
                              for store in ("per_shard", "shared")]
    return modes, cases


def run(fixture, records, repeats, shared):
    refs = references(records, shared)
    modes, cases = conditions(shared)
    for sweep in range(repeats):
        for state, reader in modes:
            for b in ((4, 8) if sweep % 2 == 0 else (8, 4)):
                offset = (2 if shared else 1) * sweep % len(cases)
                ordered = cases[offset:] + cases[:offset]
                if shared and (sweep + b // 4) % 2:
                    ordered.reverse()
                for probes, cache, store in ordered:
                    src = path(fixture, b, probes, store)
                    payload = src if probes else src / "index"
                    with tempfile.TemporaryDirectory(dir=fixture) as tmp:
                        dst = Path(tmp)
                        rows, search = [], []
                        for file in payload.rglob("*"):
                            if not file.is_file() or file.name.startswith("."):
                                continue
                            target = dst / file.relative_to(src)
                            clone(file, target)
                            (rows if file.name == "rows.f32" else search).append(target)
                        stage(rows, state == "warm")
                        stage(search, state != "cold")
                        args = [str(dst), refs[b, probes, store], cache, state, reader, sweep]
                        subprocess.run([sys.executable, __file__, "--fixture", fixture,
                                        "--worker", json.dumps(args)], check=True)


def summarize(records, repeats, shared):
    refs = references(records, shared)
    modes, cases = conditions(shared)
    for r in records:
        if shared and r["stage"] == "pages":
            ref = refs[r["bits"], r["probes"], "shared"]
            assert all(r[key] == ref[key] for key in ("shortlisted", "reranked"))
            assert min(r["per_shard"], r["shared"], r["page_bytes"]) > 0
    combined = defaultdict(list)
    for r in records:
        if r["stage"] != "pass":
            continue
        key = tuple(r[k] for k in ("bits", "state", "reader", "probes", "cache"))
        store = r.get("store", "per_shard" if r["probes"] else "global")
        if shared:
            key += (store,)
        ref = refs[r["bits"], r["probes"], store]
        for field in ("eps", "ids", "scores"):
            assert r[field] == ref[field]
        assert r["hits"] == ref["test"] >= 6650
        assert r["handles"] <= max(1, r["cache"])
        assert (r["query_bytes"] == 0) == (r["state"] == "warm")
        combined[key].append(r)
    assert set(combined) == {
        (b, state, reader, probes, cache) + ((store,) if shared else ())
        for b in (4, 8)
        for state, reader in modes
        for probes, cache, store in cases
    }
    extra = "store,shortlisted,reranked,index_gib," if shared else ""
    print(f"bits,state,reader,probes,cache_shards,{extra}epsilon,recall,open_ms,mean_us,p95_us,"
          "single_qps,batch_qps,peak_rss_mib,query_reads_mib")
    for key, runs in sorted(combined.items()):
        assert sorted(r["sweep"] for r in runs) == list(range(repeats))

        def mid(field):
            return median(r[field] for r in runs)

        if shared:
            ref = refs[key[0], key[3], key[5]]
            key += (ref.get("shortlisted", ""), ref.get("reranked", ""),
                    round((ref["search_bytes"] + ref["row_bytes"]) / 2**30, 3))
        print(*key, mid("eps"), round(mid("hits")/7000, 6), round(mid("open_us")/1000, 3),
              round(mid("mean_us"), 1), round(mid("p95_us"), 1), round(mid("qps")),
              round(mid("batch_qps")) if runs[0]["batch_qps"] else "",
              round(mid("rss")/2**20, 2), round(mid("query_bytes")/2**20, 2), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=Path(".data/ooc-ccnews"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--shared", action="store_true",
                        help="Compare the shared row store to C1 and global at fixed C1 settings")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--calibrate", action="store_true")
    mode.add_argument("--run", type=Path)
    mode.add_argument("--worker", help=argparse.SUPPRESS)
    mode.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    if not __debug__ or args.repeats < 1:
        parser.error("enable assertions and use at least one sweep")
    if args.worker:
        measure(args.fixture, *json.loads(args.worker))
    elif args.prepare:
        prepare(args.fixture, args.shared)
    elif args.calibrate:
        if args.shared:
            verify_shared(args.fixture)
        else:
            calibrate(args.fixture)
    elif args.run:
        run(args.fixture, list(map(json.loads, args.run.read_text().splitlines())), args.repeats, args.shared)
    else:
        name = "ooc_shared_results.jsonl" if args.shared else "ooc_routed_results.jsonl"
        archive = args.summarize or Path(__file__).with_name(name)
        summarize(list(map(json.loads, archive.read_text().splitlines())), args.repeats, args.shared)
