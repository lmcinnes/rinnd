"""Cold graph and code experiments for CCNews. Requires the bench-cold wheel on APFS."""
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

from ooc_merge import counters
from ooc_routed import DIM, N, clone, data, emit, hits, options, path
from ooc_shared_order import checked, root
from ooc_shard_layouts import residency, stage

VARIANTS = ("baseline", "compact", "shared", "both")
GROUPS = ("graph", "codes", "tree", "ids", "rows", "metadata")
HERE = Path(__file__).parent


def records(file):
    return list(map(json.loads, file.read_text().splitlines()))


def extras(fixture, b):
    return fixture / "cold-search" / f"sq{b}"


def wide_path(fixture, b):
    return fixture / "cold-baseline" / f"sq{b}"


def baseline(fixture, b):
    """Use the constructed wide index, or a retained v3 source that is already wide."""
    wide = wide_path(fixture, b)
    return wide if wide.exists() else root(fixture, b, "neighbor_chain")


def widen(src, dest):
    """Translate a compact v4 shared-chain index to v3 with 64-bit neighbors."""
    def publish(file, state):
        def encode(obj):
            return json.dumps(obj, separators=(",", ":")).encode()
        file.write_bytes(encode(dict(state=state, crc32=zlib.crc32(encode(state)))))

    manifest = json.loads((src / "manifest.json").read_bytes())["state"]
    config = manifest["identity"]
    assert config["format"] == "rinnd-routed-v4-le"
    assert config.pop("layout") == dict(row_store="shared_neighbor_chain", code_store="per_shard")
    config["format"] = "rinnd-routed-v3-le"
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)
        for p in src.rglob("*"):
            if p.is_file() and not p.name.startswith(".") and p.name != "neighbors.u32":
                clone(p, out / p.relative_to(src))
        for j, entry in enumerate(manifest["shards"]):
            if entry["rows"] < 2:
                continue
            shard = Path(f"c{j:05}")
            d = out / shard / "index"
            edges = np.fromfile(src / shard / "index/neighbors.u32", "<u4").astype("<u8")
            edges.tofile(d / "neighbors.u64")
            local = json.loads((d / "manifest.json").read_bytes())
            del local["files"]["neighbors.u32"]
            local["files"]["neighbors.u64"] = dict(bytes=edges.nbytes, crc32=zlib.crc32(edges))
            raw = json.dumps(local).encode()
            (d / "manifest.json").write_bytes(raw)
            entry["payload_crc32"] = zlib.crc32(raw)
            entry["mapped_bytes"] += edges.nbytes // 2
            (d / "manifest.crc32").write_bytes(entry["payload_crc32"].to_bytes(4, "little"))
            publish(out / shard / "entry.json", entry)
        publish(out / "config.json", config)
        publish(out / "manifest.json", manifest)
        out.rename(dest)


def prepare(fixture):
    """Construct private sidecars, without changing either serving generation."""
    import rinnd.ooc as ooc
    for b in (4, 8):
        src = root(fixture, b, "neighbor_chain")
        with ooc.PartitionedIndex.open(src, verify=True) as index:
            compact = index.info["compact_graph"]
        if compact:
            widen(src, wide_path(fixture, b))
            emit(stage="baseline", bits=b, files=checksums(wide_path(fixture, b)))
        src = baseline(fixture, b)
        global_index = path(fixture, b, 0)
        g = global_index / "index"
        with ooc.PartitionedIndex.open(src, verify=True) as routed, \
                ooc.GlobalIndex.open(global_index, verify=True) as global_:
            for meta in (routed.info, global_.info):
                assert meta["rows"] == N and meta["dim"] == DIM and meta["unit_cosine"]
                assert meta["quantization"] == f"sq{b}" and meta["row_order"] == "neighbor_chain"
            assert routed.info["shared_row_order"] == "neighbor_chain"
            assert not routed.info["compact_graph"]
            sizes = routed.info["cluster_sizes"]
        # The affine table comes from the B4 encoder fitted in logical ID order.
        # Use the routed FP32 placement for codes. No B4 graph is used for search.
        slots = np.fromfile(src / "shared/physical.u64", "<u8")
        logical = np.fromfile(g / "original.u64", "<u8")
        np.testing.assert_array_equal(np.sort(slots), np.arange(N))
        np.testing.assert_array_equal(np.sort(logical), np.arange(N))
        index = slots[logical]
        old = np.memmap(g / "rows.f32", "<u4", "r", shape=(N, DIM))
        rows = np.memmap(src / "shared/rows.f32", "<u4", "r", shape=(N, DIM))
        stride = DIM * b // 8
        codes = np.memmap(g / "codes.u8", "u1", "r", shape=(N, stride))
        dst = extras(fixture, b)
        dst.parent.mkdir(exist_ok=True)
        if dst.exists():
            raise FileExistsError(dst)
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            out = Path(tmp)
            (out / "shared").mkdir()
            clone(g / "affine.f32", out / "shared/affine.f32")
            target = np.memmap(out / "shared/codes.u8", "u1", "w+", shape=(N, stride))
            for start in range(0, N, 4096):
                block = slice(start, min(start + 4096, N))
                np.testing.assert_array_equal(rows[index[block]], old[block])
                target[index[block]] = codes[block]
            target.flush()
            for start in range(0, N, 4096):
                block = slice(start, min(start + 4096, N))
                np.testing.assert_array_equal(target[index[block]], codes[block])
            del target
            for j, n in enumerate(sizes):
                shard = Path(f"c{j:05}")
                d = src / shard / "index"
                output = out / shard / "index"
                output.mkdir(parents=True)
                ids = np.fromfile(d.parent / "ids.i64", "<i8")
                order = np.fromfile(d / "original.u64", "<u8")
                assert len(ids) == n and (ids >= 0).all() and (ids < N).all()
                np.testing.assert_array_equal(np.sort(order), np.arange(n))
                edges = np.fromfile(d / "neighbors.u64", "<u8")
                assert edges.max() < n < 2**32
                for file, values in (("slots.u32", slots[ids[order]]), ("neighbors.u32", edges)):
                    values.astype("<u4").tofile(output / file)
                    np.testing.assert_array_equal(values, np.fromfile(output / file, "<u4"))
            out.rename(dst)
        emit(stage="prepare", bits=b, files=checksums(dst))


def checksums(directory):
    return {str(p.relative_to(directory)): zlib.crc32(np.memmap(p, "u1", "r"))
            for p in sorted(directory.rglob("*")) if p.is_file()}


def group(name):
    if name in ("neighbors.u32", "neighbors.u64", "indptr.u64"):
        return "graph"
    if name in ("codes.u8", "affine.f32", "slots.u32", "norms.f32"):
        return "codes"
    if name in ("planes.f32", "seeds.u64", "bias.f32", "children.i32", "centroids.f32", "offsets.f32"):
        return "tree"
    if name in ("original.u64", "ids.i64", "physical.u64"):
        return "ids"
    if name == "rows.f32":
        return "rows"
    return "metadata"


def groups(directory):
    result = {name: [] for name in GROUPS}
    for p in sorted(directory.rglob("*")):
        if p.is_file() and not p.name.startswith("."):
            result[group(p.name)].append(p)
    return result


def flags(variant):
    return variant in ("compact", "both"), variant in ("shared", "both")


def copy_layout(fixture, b, variant, dst):
    compact, shared = flags(variant)
    # Omit replaced files entirely from the timed inode set. Unchanged
    # manifests describe the source snapshot, not a new serving format.
    overlay = control_path(fixture, b) if variant == "control" else extras(fixture, b)
    for sidecar, src in enumerate((baseline(fixture, b), overlay)):
        for p in src.rglob("*"):
            if not p.is_file() or p.name.startswith("."):
                continue
            if p.name.startswith("neighbors.") and bool(sidecar) != compact:
                continue
            if group(p.name) == "codes" and bool(sidecar) != (shared or variant == "control"):
                continue
            clone(p, dst / p.relative_to(src))


def open_layout(dst, variant, mapped):
    import rinnd.ooc as ooc
    compact, shared = flags(variant)
    layout = "replicated" if variant == "control" else ("shared" if shared else "local")
    return ooc.PartitionedIndex._open_experiment(
        dst, compact=compact, code_layout=layout, mmap_rows=mapped)


def calibrate(fixture):
    q, truth = data(fixture)
    calibration = []
    refs = checked(records(HERE / "ooc_shared_order_results.jsonl"))
    for b in (4, 8):
        for variant in ("baseline", "shared", "compact", "both"):
            _, shared = flags(variant)
            with tempfile.TemporaryDirectory(dir=fixture) as tmp:
                dst = Path(tmp)
                copy_layout(fixture, b, variant, dst)
                sizes = {name: sum(f.stat().st_size for f in files)
                         for name, files in groups(dst).items()}
                with open_layout(dst, variant, True) as index:
                    for p in (2, 3):
                        ref = refs[b, p, "neighbor_chain"]
                        target = 2880 if p == 2 else 2850
                        grid = []
                        for step in range(0, 251, 5):
                            eps = step / 1000
                            kw = options(b, p, eps)
                            ids, _ = index.query(q[:300], **kw)
                            cal = hits(ids, truth[:300])
                            grid.append([eps, cal])
                            if cal >= target:
                                break
                        assert cal >= target
                        ids, scores, counts = index.query(q[300:], return_stats=True, **kw)
                        test = hits(ids, truth[300:])
                        assert (np.diff(np.sort(ids, axis=1)) > 0).all() and (ids >= 0).all()
                        assert (np.diff(scores, axis=1) >= 0).all()
                        if not shared:
                            assert (eps, cal, test, zlib.crc32(ids), zlib.crc32(scores)) == (
                                ref["eps"], ref["cal"], ref["test"], ref["ids"], ref["scores"])
                        observation = dict(
                            stage="calibrate", bits=b, variant=variant, probes=p,
                            eps=eps, grid=grid, target=target, cal=cal, test=test, sizes=sizes,
                            ids=zlib.crc32(ids), scores=zlib.crc32(scores), **counts)
                        emit(**observation)
                        calibration.append(observation)
    return calibration


def control_path(fixture, b):
    return fixture / "cold-control" / f"sq{b}"


def prepare_control(fixture):
    """One common quantizer but still one code per membership in local order."""
    for b in (4, 8):
        src = extras(fixture, b)
        stride = DIM * b // 8
        table = np.memmap(src / "shared/codes.u8", "u1", "r", shape=(N, stride))
        dest = control_path(fixture, b)
        dest.parent.mkdir(exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            out = Path(tmp)
            for f in sorted(src.glob("c*/index/slots.u32")):
                d = out / f.parent.relative_to(src)
                clone(src / "shared/affine.f32", d / "affine.f32")
                slots = np.fromfile(f, "<u4")
                with (d / "codes.u8").open("wb") as file:
                    for start in range(0, len(slots), 4096):
                        table[slots[start:start+4096]].tofile(file)
            out.rename(dest)
        emit(stage="control", bits=b, files=checksums(dest))


def check_control(fixture, calibration):
    q, truth = data(fixture)
    for b in (4, 8):
        ref = next(r for r in calibration if r["bits"] == b and r["variant"] == "shared"
                   and r["probes"] == 2)
        with tempfile.TemporaryDirectory(dir=fixture) as tmp:
            dst = Path(tmp)
            copy_layout(fixture, b, "control", dst)
            sizes = {name: sum(f.stat().st_size for f in files)
                     for name, files in groups(dst).items()}
            with open_layout(dst, "control", True) as index:
                kw = options(b, 2, ref["eps"])
                assert hits(index.query(q[:300], **kw)[0], truth[:300]) == ref["cal"]
                i, s, counts = index.query(q[300:], return_stats=True, **kw)
                assert hits(i, truth[300:]) == ref["test"]
                assert (zlib.crc32(i), zlib.crc32(s)) == (ref["ids"], ref["scores"])
                assert all(ref[k] == v for k, v in counts.items())
                emit(**{**ref, "variant": "control", "sizes": sizes})


def validated(items):
    assert sorted((r["stage"], r["bits"]) for r in items
                  if r["stage"] in ("prepare", "control")) == [
        ("control", 4), ("control", 8), ("prepare", 4), ("prepare", 8)]
    calibration = [r for r in items if r["stage"] == "calibrate"]
    assert sorted((r["bits"], r["variant"], r["probes"]) for r in calibration) == sorted(
        (b, v, p) for b in (4, 8) for v in (*VARIANTS, "control")
        for p in ((2,) if v == "control" else (2, 3)))
    refs = {(r["bits"], r["variant"]): r for r in calibration if r["probes"] == 2}
    for b in (4, 8):
        for variant in (*VARIANTS, "control"):
            ref = refs[b, variant]
            assert ref["test"] >= 6650 and ref["cal"] >= ref["target"] == 2880
            assert ref["grid"][-1] == [ref["eps"], ref["cal"]]
            assert all(count < ref["target"] for _, count in ref["grid"][:-1])
            same = refs[b, "baseline" if variant in ("baseline", "compact") else "shared"]
            assert all(ref[k] == same[k] for k in
                       ("eps", "grid", "cal", "test", "ids", "scores", "shortlisted", "reranked"))
        assert refs[b, "baseline"]["sizes"] == refs[b, "control"]["sizes"]
    return refs


def cases():
    # Isolate each component by starting just that family of files cold.
    for state in ("warm", "warm_mmap", "graph", "codes", "cold"):
        variants = list(VARIANTS)
        if state != "graph":
            variants.append("control")
        yield state, variants
    yield "tree", ["baseline", "both"]
    for name in ("graph", "codes", "both"):
        yield "preload_" + name, ["both", "baseline"]


def cold_groups(state):
    if state in ("warm", "warm_mmap"):
        return set()
    return {state} if state in GROUPS else set(GROUPS)


def sweep_count(state, repeats):
    # Small warm deltas are more sensitive to scheduler noise.
    return repeats if cold_groups(state) else 3 * repeats


def run(fixture, items, repeats, first_sweep=0):
    refs = validated(items)
    for r in items:
        if r["stage"] in ("baseline", "prepare", "control"):
            directory = dict(baseline=wide_path, prepare=extras, control=control_path)[r["stage"]]
            assert checksums(directory(fixture, r["bits"])) == r["files"]
    for sweep in range(first_sweep, sweep_count("warm", repeats)):
        for state, variants in cases():
            if sweep >= sweep_count(state, repeats):
                continue
            for b in ((4, 8) if sweep % 2 == 0 else (8, 4)):
                offset = sweep % len(variants)
                order = variants[offset:] + variants[:offset]
                if (sweep + b // 4) % 2:
                    order.reverse()
                for variant in order:
                    ref = refs[b, variant]
                    with tempfile.TemporaryDirectory(dir=fixture) as tmp:
                        dst = Path(tmp)
                        copy_layout(fixture, b, variant, dst)
                        parts = groups(dst)
                        cold = cold_groups(state)
                        for name, files in parts.items():
                            if name not in cold:
                                stage(files, True)
                        for name in cold:
                            stage(parts[name], False)
                        args = [str(dst), ref, state, sweep]
                        subprocess.run([sys.executable, __file__, "--fixture", fixture,
                                        "--worker", json.dumps(args)], check=True)


def preload(parts, state):
    if not state.startswith("preload_"):
        return
    selected = state.removeprefix("preload_")
    buf = bytearray(1 << 20)
    for name in ("graph", "codes"):
        if selected in (name, "both"):
            for f in parts[name]:
                with f.open("rb", buffering=0) as file:
                    while file.readinto(buf):
                        pass


def worker(fixture, directory, ref, state, sweep):
    import rinnd.ooc  # noqa: F401
    q, truth = data(fixture)
    b, variant = ref["bits"], ref["variant"]
    kw = options(b, ref["probes"], ref["eps"])
    parts = groups(Path(directory))
    before = counters()[1]
    start = time.perf_counter_ns()
    preload(parts, state)
    ready = time.perf_counter_ns()
    preloaded = counters()[1]
    with open_layout(directory, variant, state == "warm_mmap") as index:
        opened = time.perf_counter_ns()
        if state in ("warm", "warm_mmap"):
            index.query(q[:300], **kw)
        begin = counters()[1]
        elapsed, results = [], []
        for i in range(300, 1000):
            query = q[i:i+1]
            t = time.perf_counter_ns()
            result = index.query(query, **kw)
            elapsed.append(time.perf_counter_ns() - t)
            results.append(result)
        peak, end, _ = counters()
        resident = {name: residency(files)["resident_pages"] for name, files in parts.items()}
        ids, scores = [np.concatenate(values) for values in zip(*results)]
        assert hits(ids, truth[300:]) == ref["test"] >= 6650
        assert (zlib.crc32(ids), zlib.crc32(scores)) == (ref["ids"], ref["scores"])
        emit(stage="pass", bits=b, variant=variant, state=state, sweep=sweep,
             eps=ref["eps"], hits=ref["test"], ids=ref["ids"], scores=ref["scores"],
             mean_us=np.mean(elapsed)/1e3, p50_us=np.median(elapsed)/1e3,
             p95_us=np.percentile(elapsed, 95)/1e3, p99_us=np.percentile(elapsed, 99)/1e3,
             first_us=elapsed[0]/1e3, qps=700e9/sum(elapsed),
             preload_us=(ready-start)/1e3, open_us=(opened-ready)/1e3,
             preload_bytes=preloaded-before, open_bytes=begin-preloaded, query_bytes=end-begin,
             page_size=mmap.PAGESIZE, resident=resident,
             handles=index.cached_shards, rss=peak)


def summarize(items, repeats):
    refs = validated(items)
    by_case = defaultdict(list)
    for r in items:
        if r["stage"] != "pass":
            continue
        b, variant, state = r["bits"], r["variant"], r["state"]
        ref = refs[b, variant]
        assert r["hits"] == ref["test"] and 0 < r["handles"] <= 16
        assert all(r[k] == ref[k] for k in ("eps", "ids", "scores"))
        assert (r["query_bytes"] == 0) == (state in ("warm", "warm_mmap"))
        assert (r["preload_bytes"] > 0) == state.startswith("preload_")
        assert all(r["resident"][name] > 0 for name in GROUPS)
        by_case[b, state, variant].append(r)
    assert set(by_case) == {(b, state, variant) for b in (4, 8)
                            for state, variants in cases() for variant in variants}
    print("bits,state,variant,epsilon,recall,graph_mib,codes_mib,preload_ms,open_ms,"
          "first_ms,mean_us,p50_us,p95_us,p99_us,qps,paid_ms,query_reads_mib,total_reads_mib,"
          "rss_mib,page_bytes," + ",".join(g + "_new_pages" for g in GROUPS)
          + ",runs,min_mean_us,max_mean_us,open_to_first_ms")
    for key, runs in sorted(by_case.items()):
        b, state, variant = key
        ref = refs[b, variant]
        assert sorted(r["sweep"] for r in runs) == list(range(sweep_count(state, repeats)))

        def mid(k):
            return median(r[k] for r in runs)

        def paid(r):
            return (r["preload_us"] + r["open_us"] + r["mean_us"] * 700) / 1000

        def volume(r):
            return (r["preload_bytes"] + r["open_bytes"] + r["query_bytes"]) / 2**20

        def pages(name):
            if name in cold_groups(state):
                return median(r["resident"][name] for r in runs)
            return 0

        print(*key, ref["eps"], round(ref["test"]/7000, 6),
              *(round(ref["sizes"][name]/2**20, 3) for name in ("graph", "codes")),
              *(round(mid(k)/1000, 3) for k in ("preload_us", "open_us", "first_us")),
              *(round(mid(k), 1) for k in ("mean_us", "p50_us", "p95_us", "p99_us")),
              round(mid("qps")), round(median(map(paid, runs)), 2),
              round(mid("query_bytes")/2**20, 3), round(median(map(volume, runs)), 3),
              round(mid("rss")/2**20, 2), mid("page_size"), *(pages(g) for g in GROUPS),
              len(runs), *(round(f(r["mean_us"] for r in runs), 1) for f in (min, max)),
              round(median((r["preload_us"] + r["open_us"] + r["first_us"]) / 1000
                           for r in runs), 3), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=Path(".data/ooc-ccnews"))
    parser.add_argument("--repeats", type=int, default=3,
                        help="sweeps per cold case (warm cases run three times as many)")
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
        worker(args.fixture, *json.loads(args.worker))
    elif args.prepare:
        prepare(args.fixture)
        prepare_control(args.fixture)
    elif args.calibrate:
        check_control(args.fixture, calibrate(args.fixture))
    elif args.run:
        run(args.fixture, records(args.run), args.repeats)
    else:
        archive = args.summarize or HERE / "ooc_cold_search_results.jsonl"
        summarize(records(archive), args.repeats)
