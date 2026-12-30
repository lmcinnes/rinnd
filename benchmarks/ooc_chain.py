"""B4 production row order comparison and cold-start diagnostics on macOS/APFS."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np

from ooc_merge import counters
from ooc_shard_layouts import N, DIM, clone, stage

EXE = Path("target/release/examples/ccnews")
ORDERS = ("original", "neighbor_chain")
BITS = (4, 8)


def emit(**data):
    print(json.dumps(data, separators=(",", ":")), flush=True)


def index_path(root, bits, order):
    return root / f"{order}-sq{bits}"


def build(fixture, root, merged, bits, order):
    import rinnd_ooc as ooc

    out = index_path(root, bits, order)
    if out.exists():
        raise FileExistsError(out)
    checkpoints = []

    def progress(phase, done, total):
        if done == total:
            checkpoints.append([phase, time.perf_counter() - start])

    _, r, w = counters()
    start = time.perf_counter()
    info = ooc.prepare_index(
        fixture / "train.f32",
        merged,
        out,
        dim=DIM,
        row_order=order,
        unit_cosine=True,
        quantization=f"sq{bits}",
        threads=8,
        memory_budget_bytes=512 << 20,
        progress=progress,
    )
    seconds = time.perf_counter() - start
    peak, read, written = counters()
    assert info["row_order"] == order and info["rows"] == N and info["unit_cosine"]
    emit(
        stage="build",
        bits=bits,
        order=order,
        seconds=seconds,
        peak_rss=peak,
        read_bytes=read - r,
        write_bytes=written - w,
        checkpoints=checkpoints,
        info=info,
    )
    with ooc.GlobalIndex.open(out, verify=True) as index:
        assert index.info == info


def check(fixture, root):
    """The benchmark oracle can materialize permutations. B4 uses scratch files."""
    import rinnd_ooc as ooc

    q = np.fromfile(fixture / "queries.f32", "<f4").reshape(1000, DIM)
    truth = np.fromfile(fixture / "truth.i32", "<i4").reshape(1000, 10)
    for bits in BITS:
        a, b = [index_path(root, bits, name) / "index" for name in ORDERS]
        ma, mb = [json.loads((p / "manifest.json").read_bytes()) for p in (a, b)]
        assert ma["data_digest"] == mb["data_digest"]
        assert ma["routing_rows"] == mb["routing_rows"] == 49635
        for f in ("affine.f32", "children.i32", "planes.f32", "bias.f32"):
            assert ma["files"][f] == mb["files"][f]
        order = np.fromfile(b / "original.u64", "<i8")
        assert np.array_equal(np.sort(order), np.arange(N))
        assert np.array_equal(
            order[np.fromfile(b / "seeds.u64", "<u8")], np.fromfile(a / "seeds.u64", "<u8")
        )
        ptr, moved = [np.fromfile(p / "indptr.u64", "<i8") for p in (a, b)]
        edges, other = [np.fromfile(p / "neighbors.u64", "<i8") for p in (a, b)]
        assert np.array_equal(np.diff(moved), np.diff(ptr)[order])
        gather = np.arange(len(edges)) + np.repeat(ptr[order] - moved[:-1], np.diff(moved))
        assert np.array_equal(order[other], edges[gather])
        for f, stride in [("rows.f32", 4 * DIM), ("codes.u8", ma["code_stride"])]:
            x, y = [np.memmap(p / f, "u1", "r", shape=(N, stride)) for p in (a, b)]
            for i in range(0, N, 4096):
                assert np.array_equal(x[order[i : i + 4096]], y[i : i + 4096])
        for name in ORDERS:
            with ooc.GlobalIndex.open(
                index_path(root, bits, name), mmap_rows=True, verify=True
            ) as index:
                for step in range(100 if bits == 4 else 75, 201, 5):
                    eps = step / 1000

                    def hits(s):
                        ids, _ = index.query(
                            q[s],
                            candidate_width=16,
                            epsilon=eps,
                            rerank_width=12 if bits == 4 else 10,
                        )
                        return int((ids[:, :, None] == truth[s, None, :]).any(2).sum())

                    cal = hits(slice(300))
                    emit(stage="calibration", order=name, bits=bits, eps=eps, hits=cal)
                    if cal >= 2850:
                        test = hits(slice(300, None))
                        assert test >= 6650
                        emit(
                            stage="audit",
                            order=name,
                            bits=bits,
                            eps=eps,
                            hits=test,
                            edges=len(edges),
                            seeds=ma["routing_rows"],
                        )
                        break
                else:
                    raise ValueError("recall calibration failed")


MODES = [(mode, depth) for mode in ("warm", "cold_rows", "first") for depth in (0, 4)]
MODES += [(mode, 4) for mode in ("reverse", "small", "csr", "codes")]
WARM = {
    "warm": {"small", "csr", "codes", "rows"},
    "cold_rows": {"small", "csr", "codes"},
    "small": {"small"},
    "csr": {"small", "csr"},
    "codes": {"small", "codes"},
    "first": set(),
    "reverse": set(),
}


def trial(fixture, root, audit, mode, depth, sweep):
    bits, order = audit["bits"], audit["order"]
    src = index_path(root, bits, order) / "index"
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp)
        files = defaultdict(list)
        for p in src.iterdir():
            dest = staged / "index" / p.name
            clone(p, dest)
            group = {
                "indptr.u64": "csr",
                "neighbors.u64": "csr",
                "codes.u8": "codes",
                "rows.f32": "rows",
            }.get(p.name, "small")
            files[group].append(dest)
        start = time.perf_counter()
        residency = {g: stage(paths, g in WARM[mode]) for g, paths in files.items()}
        staging_s = time.perf_counter() - start
        cache = mode if mode in ("warm", "cold_rows", "reverse") else "first"
        args = [
            EXE,
            fixture,
            "native_order",
            str(bits),
            str(sweep),
            staged,
            cache,
            str(depth),
            str(audit["eps"]),
        ]
        out = list(map(json.loads, subprocess.check_output(args, text=True).splitlines()))
        opened, *runs, tail, profile = out
        assert opened.pop("stage") == "open" and tail.pop("stage") == "tail"
        assert profile["stage"] == "profile"
        assert len(runs) == (5 if mode == "warm" else 1)
        for i, r in enumerate(runs):
            assert r["engine"] == order and r["bits"] == bits and r["hits"] == audit["hits"]
            assert r["stage"] == "pass" and (r["disk_bytes"] == 0) == (mode == "warm")
            if i == 0:
                r.update(residency=residency, staging_s=staging_s, **opened)
            if r["cache"] != "warm":
                r.update(traversal=profile["traversal"], rerank=profile["rerank"], **tail)
            emit(mode=mode, **r)


def measure(fixture, root, audits, repeats):
    for b in BITS:
        assert len({audits[b, o]["eps"] for o in ORDERS}) == 1
    for sweep in range(repeats):
        for i, (mode, depth) in enumerate(MODES):
            print(sweep + 1, mode, depth, file=sys.stderr, flush=True)
            # Keep each pair adjacent. Reverse both orders on alternating sweeps.
            for b in BITS if (sweep + i) % 2 == 0 else BITS[::-1]:
                reverse = (sweep + i + b // 4 + sweep // 2) % 2
                for order in ORDERS[::-1] if reverse else ORDERS:
                    trial(fixture, root, audits[b, order], mode, depth, sweep + 1)


def audit_map(records):
    return {(r["bits"], r["order"]): r for r in records if r["stage"] == "audit"}


def probe(fixture, root, audits):
    """Independent, untimed cache population measurements with the same queries."""
    import rinnd_ooc as ooc
    from ooc_shard_layouts import residency

    queries = np.fromfile(fixture / "queries.f32", "<f4").reshape(1000, DIM)[300:]
    for (bits, order), r in audits.items():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            directory = Path(tmp) / "index"
            for path in (index_path(root, bits, order) / "index").iterdir():
                clone(path, directory / path.name)
            stage(list(directory.iterdir()), False)
            with ooc.GlobalIndex.open(Path(tmp), read_depth=4) as index:
                start = 0
                for stop in [0, 10, 25, 35, 50, 100, 200, 700]:
                    if stop:
                        index.query(
                            queries[start:stop],
                            candidate_width=16,
                            rerank_width=12 if bits == 4 else 10,
                            epsilon=r["eps"],
                        )
                    emit(
                        stage="probe",
                        bits=bits,
                        order=order,
                        queries=stop,
                        codes=residency([directory / "codes.u8"]),
                        csr=residency([directory / "neighbors.u64", directory / "indptr.u64"]),
                        rows=residency([directory / "rows.f32"]),
                    )
                    start = stop


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def recovery(fixture, root, merged):
    """Exercise the disk-backed permutation with a small owned workspace."""
    import rinnd_ooc as ooc

    class Pause(Exception):
        pass

    def interrupt(stage, *_):
        if stage == "order":
            raise Pause

    with tempfile.TemporaryDirectory(dir=root) as tmp:
        dest = Path(tmp) / "recovery"
        inputs = (fixture / "train.f32", merged, dest)
        options = dict(
            dim=DIM,
            unit_cosine=True,
            quantization="sq4",
            row_order="neighbor_chain",
            memory_budget_bytes=12 << 20,
        )
        try:
            ooc.prepare_index(*inputs, **options, progress=interrupt)
        except Pause:
            assert not (dest / "index").exists()
        else:
            raise AssertionError("expected order checkpoint")
        stages = []
        info = ooc.prepare_index(
            *inputs, **options, progress=lambda stage, *_: stages.append(stage)
        )
        assert stages[0] == "routing"
        with ooc.GlobalIndex.open(dest, verify=True) as index:
            assert index.info == info
        reference = index_path(root, 4, "neighbor_chain")
        ref, actual = [
            json.loads((path / "index/manifest.json").read_bytes())["files"]
            for path in (reference, dest)
        ]
        checked = [
            "original.u64",
            "indptr.u64",
            "neighbors.u64",
            "codes.u8",
            "affine.f32",
            "rows.f32",
        ]
        assert all(ref[name] == actual[name] for name in checked)
        emit(
            stage="recovery",
            budget=options["memory_budget_bytes"],
            routing_rows=info["routing_rows"],
            resumed=stages[0],
            matched_crcs=checked,
        )


def collect(fixture, root, merged, results, repeats):
    from contextlib import redirect_stdout

    root.mkdir()
    with results.open("x") as f, redirect_stdout(f):
        for b in BITS:
            for order in ORDERS if b == 4 else ORDERS[::-1]:
                build(fixture, root, merged, b, order)
        check(fixture, root)
        audits = audit_map(read(results))
        measure(fixture, root, audits, repeats)
        probe(fixture, root, audits)
        recovery(fixture, root, merged)


def summarize(records, repeats):
    audits = audit_map(records)
    groups, signatures = defaultdict(list), {}
    probes = set()
    for r in records:
        if r["stage"] == "probe":
            probes.add((r["bits"], r["order"], r["queries"]))
        if r["stage"] != "pass":
            continue
        b, order, mode, depth = r["bits"], r["engine"], r["mode"], r["depth"]
        audit = audits[b, order]
        assert r["hits"] == audit["hits"] >= 6650 and r["queries"] == 700
        assert abs(r["eps"] - audit["eps"]) < 1e-7 and r["recall"] == r["hits"] / 7000
        assert r["cw"] == 16 and r["rw"] == (12 if b == 4 else 10)
        sig = tuple(r[k] for k in ("ids_crc", "scores_crc", "sets_crc"))
        assert sig == signatures.setdefault((b, order, mode == "reverse"), sig)
        assert (r["disk_bytes"] == 0) == (mode == "warm")
        if r["cache"] != "warm":
            assert sum(w[3] for w in r["windows"]) == 36
            assert 0 < r["traversal"]["mean_us"] + r["rerank"]["mean_us"] <= r["mean_us"]
        if r["cache"] == "profile":
            assert mode == "warm"
            mode = "profile"
        elif not r["rep"]:
            assert set(r["residency"]) == WARM["warm"]
            for g, state in r["residency"].items():
                assert state["resident_pages"] == (state["pages"] if g in WARM[mode] else 0)
        groups[b, order, mode, depth].append(r)
    required = {
        (b, o, m, d)
        for b in BITS
        for o in ORDERS
        for m, d in MODES + [("profile", 0), ("profile", 4)]
    }
    assert set(groups) == required
    assert probes == {
        (b, o, i) for b in BITS for o in ORDERS for i in [0, 10, 25, 35, 50, 100, 200, 700]
    }
    print(
        "bits,order,cache,depth,epsilon,recall,mean_us,p95_us,p99_us,qps,traversal_us,"
        "rerank_us,read_mib,peak_rss_mib,first50_us,last50_us,stage_ms,open_ms,"
        "walk_1_10,walk_11_25,walk_26_35,walk_36_50,walk_51_100,walk_101_200,walk_201_700"
    )
    for (b, o, mode, d), runs in sorted(groups.items()):
        assert sorted((r["sweep"], r["rep"]) for r in runs) == [
            (s, i) for s in range(1, repeats + 1) for i in range(4 if mode == "warm" else 1)
        ]
        if mode == "profile":
            continue
        timed = groups[b, o, "profile", d] if mode == "warm" else runs

        def mid(k):
            return median(r[k] for r in runs if k in r)

        print(
            b,
            o,
            mode,
            d,
            round(mid("eps"), 3),
            f"{mid('recall'):.6f}",
            *(f"{mid(k):.1f}" for k in ("mean_us", "p95_us", "p99_us")),
            round(mid("qps")),
            *(round(median(r[k]["mean_us"] for r in timed), 1) for k in ("traversal", "rerank")),
            *(round(mid(k) / 2**20, 1) for k in ("disk_bytes", "peak_rss")),
            round(mid("first50_us"), 1),
            round(mid("last50_us"), 1),
            round(mid("staging_s") * 1e3, 1),
            round(mid("open_us") / 1e3, 1),
            *(round(median(r["windows"][i][1] for r in timed), 1) for i in range(7)),
            sep=",",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, metavar="FIXTURE")
    parser.add_argument("--merged", type=Path, help="defaults to FIXTURE/b4/work/global")
    parser.add_argument("--root", type=Path, help="fresh directory for the four indexes")
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).with_name("ooc_chain_results.jsonl")
    )
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if not __debug__ or args.repeats < 1:
        parser.error("enable assertions and run at least one sweep")
    if args.collect:
        if not args.root or args.results.exists():
            parser.error("choose a fresh --root and --results path")
        collect(
            args.collect,
            args.root,
            args.merged or args.collect / "b4/work/global",
            args.results,
            args.repeats,
        )
    summarize(read(args.results), args.repeats)
