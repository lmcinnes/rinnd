"""Compare original and neighbor-chain FP32 order at the frozen C1 operating points."""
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

from ooc_routed import DIM, N, clone, data, emit, hits, measure, opened, options, path, references, stage

ORDERS = ("original", "neighbor_chain")
MODES = (("warm", "depth4"), ("warm", "mmap"), ("cold_rows", "depth4"),
         ("cold", "depth4"), ("cold", "mmap"))


def root(fixture, bits, order):
    if order == "original":
        return path(fixture, bits, 2, "shared")
    return fixture / f"c1-shared-chain/sq{bits}"


def prepare(fixture):
    import rinnd.ooc as ooc
    work = fixture / "b4/work"
    for b in (4, 8):
        dest = root(fixture, b, "neighbor_chain")
        if dest.exists():
            raise FileExistsError(dest)
        start = time.perf_counter()
        info = ooc.prepare_partitions(
            work / "partition", work / "graphs", dest, source=fixture / "train.f32",
            dim=DIM, quantization=f"sq{b}", threads=8, unit_cosine=True,
            row_order="neighbor_chain", shared_row_order="neighbor_chain")
        emit(stage="build", bits=b, seconds=time.perf_counter() - start, info=info)


def pages(candidates, slots):
    stride = DIM * 4
    assert stride <= mmap.PAGESIZE
    touched = set()
    per_query = []
    for union in candidates:
        current = set()
        for gid in union:
            offset = int(slots[gid]) * stride
            current.update((offset // mmap.PAGESIZE, (offset + stride - 1) // mmap.PAGESIZE))
        per_query.append(len(current))
        touched.update(current)
    return dict(page_bytes=mmap.PAGESIZE, distinct_pages=len(touched),
                page_touches=sum(per_query), p95_pages=float(np.percentile(per_query, 95)))


def verify(fixture):
    from ooc_shared_pages import reconstruct
    q, truth = data(fixture)
    archive = Path(__file__).with_name("ooc_shared_results.jsonl")
    refs = references(list(map(json.loads, archive.read_text().splitlines())), shared=True)
    previous = None
    for b in (4, 8):
        original, chain = (root(fixture, b, s) for s in ORDERS)
        left, right = [json.loads((p / "manifest.json").read_text())["state"]
                       for p in (original, chain)]
        assert left["shards"] == right["shards"]
        for cfg in (left["identity"], right["identity"]):
            del cfg["format"]
            if cfg.get("layout") is not None:
                del cfg["layout"]["row_store"]
        assert left["identity"] == right["identity"]
        slots = np.fromfile(chain / "shared/physical.u64", "<u8")
        sequence = np.arange(N)
        np.testing.assert_array_equal(np.sort(slots), sequence)
        assert np.any(slots != sequence)
        if previous is not None:
            np.testing.assert_array_equal(previous, slots)
        previous = slots
        old, new = [np.memmap(p / "shared/rows.f32", "<u4", "r", shape=(N, DIM))
                    for p in (original, chain)]
        for start in range(0, N, 4096):
            end = min(start + 4096, N)
            np.testing.assert_array_equal(old[start:end], new[slots[start:end]])
        del old, new
        unions = {p: reconstruct(fixture, q[300:], refs, b, p)[0] for p in (2, 3)}
        expected = {}
        for order, store, mapping in zip(ORDERS, (original, chain), (sequence, slots)):
            with opened(store, 2, cache=16, verify=True, mmap_rows=True) as index:
                info = index.info
                assert info["shared_row_order"] == order and info["row_store"] == "shared"
                assert info["row_order"] == "neighbor_chain" and info["quantization"] == f"sq{b}"
                for p in (2, 3):
                    ref = refs[b, p, "shared"]
                    extra = 8 * N if order == "neighbor_chain" else 0
                    assert info["search_bytes"] == ref["search_bytes"] + extra
                    assert info["row_bytes"] == ref["row_bytes"]
                    kw = options(b, p, ref["eps"])
                    actual = index.query(q, **kw)
                    for a, wanted in zip(actual, expected.setdefault(p, actual)):
                        np.testing.assert_array_equal(a, wanted)
                    i, d, counts = index.query(q[300:], return_stats=True, **kw)
                    assert counts == {key: ref[key] for key in ("shortlisted", "reranked")}
                    assert hits(actual[0][:300], truth[:300]) == ref["cal"]
                    assert hits(i, truth[300:]) == ref["test"] >= 6650
                    assert (zlib.crc32(i), zlib.crc32(d)) == (ref["ids"], ref["scores"])
                    for result, wanted in zip((i, d), actual):
                        np.testing.assert_array_equal(result, wanted[300:])
                    emit(stage="verify", bits=b, probes=p, store=order, map_bytes=extra,
                         **{k: ref[k] for k in ("eps", "cal", "test", "ids", "scores")},
                         **counts, **pages(unions[p], mapping))


def checked(records):
    refs = {(r["bits"], r["probes"], r["store"]): r for r in records if r["stage"] == "verify"}
    for b in (4, 8):
        for p in (2, 3):
            old, new = (refs[b, p, order] for order in ORDERS)
            for field in ("eps", "cal", "test", "ids", "scores", "shortlisted", "reranked", "page_bytes"):
                assert old[field] == new[field]
            assert old["map_bytes"] == 0 and new["map_bytes"] == N * 8
            assert old["test"] >= 6650
            for ref in (old, new):
                assert 0 < ref["distinct_pages"] <= ref["page_touches"] <= ref["reranked"] * 2
    assert len(refs) == 8
    return refs


def run(fixture, records, repeats):
    refs = checked(records)
    for sweep in range(repeats):
        for state, reader in MODES:
            for b in ((4, 8) if sweep % 2 == 0 else (8, 4)):
                for p in ((2, 3) if sweep % 2 == 0 else (3, 2)):
                    orders = ORDERS if (sweep + b // 4 + p) % 2 == 0 else ORDERS[::-1]
                    for order in orders:
                        src = root(fixture, b, order)
                        with tempfile.TemporaryDirectory(dir=fixture) as tmp:
                            dst = Path(tmp)
                            rows, search = [], []
                            for file in src.rglob("*"):
                                if not file.is_file() or file.name.startswith("."):
                                    continue
                                target = dst / file.relative_to(src)
                                clone(file, target)
                                (rows if file.name == "rows.f32" else search).append(target)
                            assert rows == [dst / "shared/rows.f32"]
                            stage(search, state != "cold")
                            stage(rows, state == "warm")
                            args = [str(dst), refs[b, p, order], 16, state, reader, sweep]
                            subprocess.run([sys.executable, __file__, "--fixture", fixture,
                                            "--worker", json.dumps(args)], check=True)


def summarize(records, repeats):
    refs = checked(records)
    combined = defaultdict(list)
    for r in records:
        if r["stage"] != "pass":
            continue
        key = tuple(r[k] for k in ("bits", "probes", "store"))
        ref = refs[key]
        assert r["hits"] == ref["test"]
        assert all(r[key] == ref[key] for key in ("eps", "ids", "scores"))
        assert r["cache"] == 16 and r["handles"] <= 16
        assert (r["state"] == "warm") == (r["query_bytes"] == 0)
        res = r["row_residency"]
        assert res["page_bytes"] == ref["page_bytes"]
        assert ref["distinct_pages"] <= res["resident_pages"] <= res["pages"]
        combined[key + (r["state"], r["reader"])].append(r)
    assert set(combined) == {key + mode for key in refs for mode in MODES}
    print("bits,probes,shared_row_order,state,reader,epsilon,recall,mean_us,p95_us,qps,"
          "query_reads_mib,page_bytes,distinct_fp32_pages,mean_pages_per_query,"
          "p95_pages_per_query,fp32_pages_resident_after,peak_rss_mib")
    for key, runs in sorted(combined.items()):
        assert sorted(r["sweep"] for r in runs) == list(range(repeats))
        ref = refs[key[:3]]

        def mid(field):
            return median(r[field] for r in runs)

        print(*key, ref["eps"], round(ref["test"]/7000, 6),
              round(mid("mean_us"), 1), round(mid("p95_us"), 1), round(mid("qps")),
              round(mid("query_bytes")/2**20, 3), ref["page_bytes"], ref["distinct_pages"],
              round(ref["page_touches"]/700, 3), ref["p95_pages"],
              median(r["row_residency"]["resident_pages"] for r in runs),
              round(mid("rss")/2**20, 2), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=Path(".data/ooc-ccnews"))
    parser.add_argument("--repeats", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--run", type=Path)
    mode.add_argument("--worker", help=argparse.SUPPRESS)
    mode.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    if not __debug__ or args.repeats < 1:
        parser.error("enable assertions and use at least one sweep")
    if args.worker:
        params = json.loads(args.worker)
        measure(args.fixture, *params, sample_rows=[Path(params[0]) / "shared/rows.f32"])
    elif args.prepare:
        prepare(args.fixture)
    elif args.verify:
        verify(args.fixture)
    else:
        file = args.run or args.summarize or Path(__file__).with_name("ooc_shared_order_results.jsonl")
        records = list(map(json.loads, file.read_text().splitlines()))
        if args.run:
            run(args.fixture, records, args.repeats)
        else:
            summarize(records, args.repeats)
