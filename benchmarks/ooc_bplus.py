"""Factorial CCNews routing and physical order experiment (macOS/APFS)."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import struct
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

from ooc_shard_layouts import DIM, N, clone, stage

EXE = Path("target/release/examples/ccnews")
ROUTES = ("band", "uniform", "cover", "full")
ORDERS = ("original", "chain", "tree")
BITS = (4, 8)
TREE = ("planes.f32", "children.i32", "bias.f32", "seeds.u64")
MODES = [("warm", 0), ("warm", 4), ("cold_rows", 4)]
COMMON_ONLY = [("cold_rows", 0), ("first", 4), ("first", 0)]


def emit(**row):
    print(json.dumps(row, separators=(",", ":")), flush=True)


def spec(path):
    crc = 0
    with path.open("rb") as f:
        while chunk := f.read(4 << 20):
            crc = zlib.crc32(chunk, crc)
    return {"bytes": path.stat().st_size, "crc32": crc}


def check_source(b4, work):
    merge = json.loads((b4 / "work/global/manifest.json").read_bytes())["state"]
    assert merge["rows_written"] == N and merge["missing_neighbors"] == 0
    assert spec(b4 / "work/global/indices.i64")["crc32"] == merge["indices_crc32"]
    shared = {}
    for bits in BITS:
        base = b4 / f"native-sq{bits}/index"
        raw = (base / "manifest.json").read_bytes()
        assert struct.pack("<I", zlib.crc32(raw)) == (base / "manifest.crc32").read_bytes()
        m = json.loads(raw)
        assert m["rows"] == N and m["dim"] == DIM and m["neighbors"] == 30
        assert m["data_digest"] == merge["identity"]["data_sha256"] and m["unit_cosine"]
        assert m["source_graph"] == "native" and m["quantization"] == f"sq{bits}"
        for name, props in m["files"].items():
            assert spec(base / name) == props
            if name not in ("affine.f32", "codes.u8"):
                assert shared.setdefault(name, props) == props
            if name in TREE:
                assert spec(work / "band" / name) == props
    emit(stage="source", digest=m["data_digest"], rows=N, edges=m["edges"],
         indices_crc=merge["indices_crc32"], common=shared)


def layout_files(base, dest, order):
    # Permute the existing CSR without sorting remapped neighbours or re-pruning.
    dest.mkdir()
    assert np.array_equal(np.sort(order), np.arange(N))
    inverse = np.empty(N, dtype="<i8")
    inverse[order] = np.arange(N)
    order.astype("<i4").tofile(dest / "original.i32")
    ptr = np.fromfile(base / "indptr.u64", "<i8")
    edges = np.fromfile(base / "neighbors.u64", "<i8")
    degree = np.diff(ptr)[order]
    new = np.r_[0, np.cumsum(degree)]
    gather = np.arange(len(edges)) + np.repeat(ptr[order] - new[:-1], degree)
    remapped = inverse[edges[gather]]
    assert np.array_equal(order[remapped], edges[gather])
    assert new[-1] == len(edges)
    remapped.tofile(dest / "neighbors.u64")
    new.tofile(dest / "indptr.u64")
    return inverse


def permute_rows(source, dest, order):
    # Keep every row byte-identical, including SQ4 calibration and code padding.
    rows = np.memmap(source, dtype="u1", mode="r", shape=(N, source.stat().st_size // N))
    with dest.open("xb") as out:
        for i in range(0, N, 4096):
            rows[order[i:i + 4096]].tofile(out)
        out.truncate(source.stat().st_size)
    mapped = np.memmap(dest, dtype="u1", mode="r", shape=rows.shape)
    for i in range(0, N, 4096):
        assert np.array_equal(mapped[i:i + 4096], rows[order[i:i + 4096]])


def case_path(work, route, order, bits):
    return work / f"{route}-{order}-sq{bits}"


def prepare(b4, work):
    check_source(b4, work)
    base = b4 / "native-sq4/index"
    for name in ORDERS:
        start = time.perf_counter()
        physical = work / f"order-{name}"
        if name == "original":
            inverse = np.arange(N)
        else:
            order = np.fromfile(work / ("chain.u64" if name == "chain" else "full/seeds.u64"), "<i8")
            inverse = layout_files(base, physical, order)
            permute_rows(base / "rows.f32", physical / "rows.f32", order)
        for bits in BITS:
            src = b4 / f"native-sq{bits}/index"
            graph = {f: src / f for f in ("indptr.u64", "neighbors.u64", "affine.f32",
                                           "rows.f32", "codes.u8")}
            if name != "original":
                for f in ("indptr.u64", "neighbors.u64", "rows.f32", "original.i32"):
                    graph[f] = physical / f
                graph["codes.u8"] = physical / f"codes{bits}.u8"
                permute_rows(src / "codes.u8", graph["codes.u8"], order)
            desc = {f: spec(path) for f, path in graph.items()}
            for route in ROUTES:
                label = f"{route}-{name}"
                dst = case_path(work, route, name, bits) / "index"
                dst.mkdir(parents=True)
                for f, path in graph.items():
                    clone(path, dst / f)
                for f in TREE[:-1]:
                    clone(work / route / f, dst / f)
                seeds = np.fromfile(work / route / "seeds.u64", "<i8")
                assert np.all((seeds >= 0) & (seeds < N)) and len(np.unique(seeds)) == len(seeds)
                inverse[seeds].tofile(dst / "seeds.u64")
                m = json.loads((src / "manifest.json").read_bytes())
                m.update(source_graph=label, routing_rows=len(seeds),
                         tree_nodes=(dst / "bias.f32").stat().st_size // 4,
                         files=dict(desc, **{f: spec(dst / f) for f in TREE}))
                raw = json.dumps(m).encode()
                (dst / "manifest.json").write_bytes(raw)
                (dst / "manifest.crc32").write_bytes(struct.pack("<I", zlib.crc32(raw)))
        emit(stage="permutation", order=name, seconds_including_checks=time.perf_counter() - start)


def calibrate(fixture, work):
    import rinnd_ooc as ooc
    q = np.fromfile(fixture / "queries.f32", "<f4").reshape(-1, DIM)[:300]
    truth = np.fromfile(fixture / "truth.i32", "<i4").reshape(-1, 10)[:300]
    for bits in BITS:
        for route in ROUTES:
            path = case_path(work, route, "original", bits)
            with ooc.GlobalIndex.open(path, mmap_rows=True, verify=True) as index:
                for step in range(100 if bits == 4 else 75, 241, 5):
                    eps = step / 1000
                    ids, _ = index.query(q, candidate_width=16, rerank_width=12 if bits == 4 else 10,
                                         epsilon=eps)
                    hits = int((ids[:, :, None] == truth[:, None, :]).any(2).sum())
                    emit(stage="calibration", bits=bits, route=route, eps=eps, hits=hits)
                    if hits >= 2850:
                        break
                else:
                    raise ValueError("calibration failed")


def locality(fixture, work, page_bytes=16384):
    """Count FP32 pages for the same ten exact IDs in each physical order."""
    ids = np.fromfile(fixture / "truth.i32", "<i4").reshape(-1, 10)[300:]
    assert ids.shape == (700, 10) and np.all((ids >= 0) & (ids < N))
    width = DIM * 4
    assert width <= page_bytes
    for order in ORDERS:
        inverse = np.arange(N)
        if order != "original":
            original = np.fromfile(work / f"order-{order}/original.i32", "<i4")
            inverse[original] = np.arange(N)
        start = inverse[ids] * width
        pages = np.hstack((start // page_bytes, (start + width - 1) // page_bytes))
        emit(stage="locality", order=order, page_bytes=page_bytes,
             pages_per_query=sum(len(np.unique(p)) for p in pages) / len(ids),
             distinct_pages=len(np.unique(pages)))


def run_case(fixture, root, bits, eps, cache, depth=0, sweep=0):
    cmd = [EXE, fixture, "ablation", str(bits), str(sweep), root, cache, str(depth), str(eps)]
    return list(map(json.loads, subprocess.check_output(cmd, text=True).splitlines()))


def settings(work):
    eps = {}
    for row in read(work / "fixtures.jsonl"):
        if row["stage"] == "calibration":
            eps[row["bits"], row["route"]] = row["eps"]
    assert len(eps) == len(ROUTES) * len(BITS)
    return eps


def audit(fixture, work):
    eps = settings(work)
    for bits in BITS:
        common = max(eps[bits, r] for r in ROUTES)
        for route in ROUTES:
            for setting in dict.fromkeys((eps[bits, route], common)):
                for order in ORDERS:
                    path = case_path(work, route, order, bits)
                    result, = run_case(fixture, path, bits, setting, "audit")
                    emit(**result, eps=setting)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def one(fixture, work, route, order, bits, eps, cache, depth, sweep, policy):
    path = case_path(work, route, order, bits)
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        # APFS clones share immutable data blocks, with independent cache state.
        root = Path(tmp)
        files = root / "index"
        for p in (path / "index").iterdir():
            clone(p, files / p.name)
        rows = stage([files / "rows.f32"], cache == "warm")
        search = stage([p for p in files.iterdir() if p.name != "rows.f32"], cache != "first")
        output = run_case(fixture, root, bits, eps, cache, depth, sweep)
        assert len(output) == (6 if cache == "warm" else 2)
        for r in output:
            assert r["engine"] == f"{route}-{order}" and r["bits"] == bits
            assert r["queries"] == 700 and r["depth"] == depth
            if r["stage"] == "pass":
                assert r["hits"] >= 6650 and abs(r["eps"] - eps) < 1e-7
                assert (r["disk_bytes"] == 0) == (cache == "warm")
                if not r["rep"] and r["cache"] != "profile":
                    r.update(rows_cache=rows, search_cache=search)
            emit(policy=policy, **r)


def measure(fixture, work, policy, modes, repeats):
    eps = settings(work)
    checked = {(a["bits"], a["engine"], a["eps"]): a for a in read(work / "audit.jsonl")}
    # The primary comparison uses one epsilon per precision so changes to
    # traversal depth cannot be mistaken for changes from the two factors.
    cases = []
    for bits in BITS:
        common = max(eps[bits, r] for r in ROUTES)
        for route in ROUTES:
            setting = common if policy == "common" else eps[bits, route]
            hits = [checked[bits, f"{route}-{order}", setting]["hits"] for order in ORDERS]
            if policy == "calibrated" and (setting == common or min(hits) < 6650):
                continue
            assert min(hits) >= 6650
            for order in ORDERS:
                cases.append((route, order, bits, setting))

    for sweep in range(repeats):
        # Interleave precisions and treatments. Run each second sweep in
        # reverse order and change the permutation for the next pair.
        for cache, depth in modes:
            i = (MODES + COMMON_ONLY).index((cache, depth))
            rng = np.random.default_rng(2026 + 100 * (sweep // 2) + i)
            indices = rng.permutation(len(cases))
            print(policy, sweep + 1, cache, depth, file=sys.stderr, flush=True)
            for j in indices[::-1] if sweep % 2 else indices:
                one(fixture, work, *cases[j], cache, depth, sweep + 1, policy)


def collect(fixture, b4, output, repeats):
    from contextlib import redirect_stdout

    with tempfile.TemporaryDirectory(dir=b4) as tmp:
        work = Path(tmp)
        with (work / "plan.jsonl").open("x") as f:
            subprocess.run([EXE, fixture, "layout", "4", "0", b4, work], stdout=f, check=True)
        with (work / "fixtures.jsonl").open("x") as f, redirect_stdout(f):
            prepare(b4, work)
            calibrate(fixture, work)
            locality(fixture, work)
        with (work / "audit.jsonl").open("x") as f, redirect_stdout(f):
            audit(fixture, work)
        with output.open("x") as f, redirect_stdout(f):
            for name in ("plan", "fixtures", "audit"):
                for row in read(work / (name + ".jsonl")):
                    emit(**row)
            # Keep the slowest block (fully cold mmap) last, as in the archive.
            measure(fixture, work, "common", MODES + COMMON_ONLY[:-1], repeats)
            measure(fixture, work, "calibrated", MODES, repeats)
            measure(fixture, work, "common", COMMON_ONLY[-1:], repeats)


def summarize(records, repeats):
    """Validate coverage, cache conditions and equality across rerankers and sweeps."""
    calibration, audits, signatures, profiles = {}, {}, {}, {}
    groups = defaultdict(list)
    for r in records:
        phase = r["stage"]
        if phase == "calibration":
            key = r["bits"], r["route"]
            step = 100 if r["bits"] == 4 else 75
            if key in calibration:
                previous = calibration[key]
                assert previous["hits"] < 2850
                step = round(previous["eps"] * 1000) + 5
            assert r["eps"] == step / 1000
            calibration[key] = r
        if phase == "audit":
            key = r["bits"], r["engine"], r["eps"]
            assert key not in audits
            audits[key] = r
        if phase not in ("pass", "profile"):
            continue
        bits, engine = r["bits"], r["engine"]
        key = r["policy"], bits, engine, r["cache"], r["depth"]
        unique = key + (r["sweep"], r["rep"])
        assert r["queries"] == 700
        if phase == "profile":
            assert unique not in profiles
            profiles[unique] = r
            continue
        assert r["cw"] == 16 and r["rw"] == (12 if bits == 4 else 10)
        assert r["hits"] >= 6650 and r["recall"] == r["hits"] / 7000
        setting = round(r["eps"], 3)
        assert r["hits"] == audits[bits, engine, setting]["hits"]
        sig = r["ids_crc"], r["sets_crc"], r["scores_crc"]
        assert signatures.setdefault((bits, engine, setting), sig) == sig
        warm = r["cache"] in ("warm", "profile")
        assert (r["disk_bytes"] == 0) == warm
        if not r["rep"] and r["cache"] != "profile":
            for name, hot in [("rows_cache", warm), ("search_cache", r["cache"] != "first")]:
                counts = r[name]
                assert counts["resident_pages"] == (counts["pages"] if hot else 0)
        groups[key].append(r)

    expected = set()
    for bits in BITS:
        common = max(calibration[bits, route]["eps"] for route in ROUTES)
        for route in ROUTES:
            assert calibration[bits, route]["hits"] >= 2850
            local = calibration[bits, route]["eps"]
            qualified = min(audits[bits, f"{route}-{o}", local]["hits"] for o in ORDERS) >= 6650
            for order in ORDERS:
                engine = f"{route}-{order}"
                for policy, eps in [("common", common), ("calibrated", local)]:
                    if policy == "calibrated" and (not qualified or eps == common):
                        continue
                    modes = MODES + [("profile", 0), ("profile", 4)]
                    if policy == "common":
                        modes += COMMON_ONLY
                    for cache, depth in modes:
                        key = policy, bits, engine, cache, depth
                        expected.add(key)
                        runs = groups[key]
                        assert all(abs(r["eps"] - eps) < 1e-7 for r in runs)
                        assert sorted((r["sweep"], r["rep"]) for r in runs) == [
                            (s, i) for s in range(1, repeats + 1)
                            for i in range(4 if cache == "warm" else 1)
                        ], key
                        for r in runs:
                            if cache != "warm":
                                profile = profiles.pop(key + (r["sweep"], r["rep"]))
                                r["walk"] = profile["traversal"]["mean_us"]
                                r["rerank"] = profile["rerank"]["mean_us"]
                                assert 0 < r["walk"] + r["rerank"] <= r["mean_us"] + 1e-5
    assert set(groups) == expected and not profiles
    print("policy,bits,engine,cache,depth,eps,recall,visits,mean_us,p95_us,p99_us,qps,"
          "walk_us,rerank_us,read_mib,peak_rss_mib,first50_us,last50_us")
    for key in sorted(groups):
        policy, bits, engine, cache, depth = key
        if cache == "profile":
            continue
        runs = groups[key]
        timed = groups[policy, bits, engine, "profile", depth] if cache == "warm" else runs
        eps = round(runs[0]["eps"], 3)
        visits = audits[bits, engine, eps]["visits"] / 700

        def mid(field, data=runs):
            return median(r[field] for r in data)

        print(",".join(map(str, key)), eps, f"{runs[0]['recall']:.6f}", f"{visits:.1f}",
              f"{mid('mean_us'):.1f}", f"{mid('p95_us'):.1f}", f"{mid('p99_us'):.1f}",
              round(mid("qps")),
              f"{mid('walk', timed):.1f}", f"{mid('rerank', timed):.1f}",
              f"{mid('disk_bytes') / 2**20:.1f}", f"{mid('peak_rss') / 2**20:.1f}",
              f"{mid('first50_us'):.1f}", f"{mid('last50_us'):.1f}", sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, metavar="FIXTURE")
    parser.add_argument("--b4", type=Path, help="defaults to FIXTURE/b4")
    parser.add_argument("--results", type=Path,
                        default=Path(__file__).with_name("ooc_bplus_results.jsonl"))
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if not __debug__ or args.repeats < 1:
        parser.error("enable assertions and specify at least one sweep")
    if args.collect:
        if args.results.exists():
            parser.error("choose a fresh --results path")
        collect(args.collect, args.b4 or args.collect / "b4", args.results, args.repeats)
    summarize(read(args.results), args.repeats)
