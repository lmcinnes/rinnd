"""Prewarm native CCNews indexes and measure fresh clients on macOS/APFS."""
import argparse
from collections import defaultdict
from contextlib import contextmanager, redirect_stdout
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

import numpy as np

from ooc_chain import BITS, EXE, emit, index_path, read
from ooc_shard_layouts import DIM, N, clone, residency, stage

MODES = ("none", "graph", "codes", "all")
CACHES = {"cold": MODES, "warm": MODES, "cold_rows": ("none", "all")}
DEPTHS = (4, 0)
MIB = 1 << 20


def audit(fixture, root):
    import rinnd_ooc as ooc

    q = np.fromfile(fixture / "queries.f32", "<f4").reshape(1000, DIM)
    truth = np.fromfile(fixture / "truth.i32", "<i4").reshape(1000, 10)
    settings = {}
    for b in BITS:
        src = index_path(root, b, "neighbor_chain")
        with ooc.GlobalIndex.open(src, verify=True, mmap_rows=True) as index:
            info = index.info
            assert info["rows"] == N and info["dim"] == DIM and info["unit_cosine"]
            assert info["row_order"] == "neighbor_chain" and info["quantization"] == f"sq{b}"
            assert info["routing_rows"] == 49635 and info["edges"] == 4718469
            for step in range(100 if b == 4 else 75, 201, 5):
                eps = step / 1000

                def hits(s):
                    ids, _ = index.query(
                        q[s], candidate_width=16, rerank_width=12 if b == 4 else 10, epsilon=eps
                    )
                    return int((ids[:, :, None] == truth[s, None, :]).any(2).sum())

                cal = hits(slice(300))
                emit(stage="calibration", bits=b, eps=eps, hits=cal)
                if cal >= 2850:
                    test = hits(slice(300, None))
                    assert test >= 6650
                    emit(stage="audit", bits=b, eps=eps, hits=test, info=info)
                    settings[b] = (eps, test)
                    break
    assert set(settings) == set(BITS)
    return settings


@contextmanager
def staged(root, bits, state):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        dst = Path(tmp)
        files = defaultdict(list)
        for p in (index_path(root, bits, "neighbor_chain") / "index").iterdir():
            path = dst / "index" / p.name
            clone(p, path)
            group = {
                "rows.f32": "rows",
                "codes.u8": "codes",
                "indptr.u64": "graph",
                "neighbors.u64": "graph",
            }.get(p.name, "other")
            files[group].append(path)
        initial = {
            k: stage(v, state == "warm" or (state == "cold_rows" and k != "rows"))
            for k, v in files.items()
        }
        yield dst, files, initial


def check_service(fixture, root):
    """Check cache admission, cold residency, warm reuse and held-out recall on APFS."""
    import rinnd_ooc as ooc

    queries = np.fromfile(fixture / "queries.f32", "<f4").reshape(1000, DIM)[300:]
    truth = np.fromfile(fixture / "truth.i32", "<i4").reshape(1000, 10)[300:]
    for b in BITS:
        options = dict(candidate_width=16, rerank_width=12 if b == 4 else 10,
                       epsilon=0.115 if b == 4 else 0.080)
        plan = ooc.estimate_preparation(N, DIM, row_order="neighbor_chain",
                                        quantization=f"sq{b}", unit_cosine=True)
        with ooc.GlobalIndex.open(index_path(root, b, "neighbor_chain")) as lazy:
            assert lazy.prewarm_report["status"] == "lazy"
            needed = lazy.prewarm_report["required_cache_bytes"]
            assert needed <= plan["max_cache_bytes"]
            assert lazy.info["mapped_bytes"] <= plan["max_mapped_bytes"]
            assert lazy.info["routing_rows"] == plan["routing_rows"]
            assert lazy.info["row_bytes"] == plan["row_bytes"]
        with staged(root, b, "cold") as (dst, files, _):
            with ooc.GlobalIndex.open(dst, service_cache_bytes=needed - 1) as small:
                assert small.prewarm_report["status"] == "over_budget"
                assert small.prewarm_report["read_bytes"] == 0
                assert residency(files["codes"])["resident_pages"] == 0
        with staged(root, b, "cold") as (dst, files, _):
            with ooc.GlobalIndex.open(dst, service_cache_bytes=needed) as service:
                cold = service.prewarm_report
                after = {k: residency(v) for k, v in files.items()}
                assert cold["status"] == "prewarmed" and 0 < cold["read_bytes"] <= needed
                for group, pages in after.items():
                    assert pages["resident_pages"] == (0 if group == "rows" else pages["pages"])
                ids, scores = service.query(queries, **options)
            with ooc.GlobalIndex.open(dst, service_cache_bytes=needed, mmap_rows=True) as warm:
                assert warm.prewarm_report["status"] == "already_warm"
                assert warm.prewarm_report["read_bytes"] == 0
                reopened = warm.query(queries, **options)
            with ooc.GlobalIndex.open(dst) as lazy:
                reference = lazy.query(queries, **options)
            for result in (reopened, reference):
                np.testing.assert_array_equal(result[0], ids)
                np.testing.assert_array_equal(result[1], scores)
            hits = int((ids[:, :, None] == truth[:, None, :]).any(2).sum())
            assert hits >= 6650
            emit(stage="service", bits=b, cold=cold, after=after, hits=hits)


def probe(root):
    """Observe residency on independent copies, outside the startup and query timers."""
    import rinnd_ooc as ooc

    for b in BITS:
        for mode in MODES:
            for depth in DEPTHS:
                with staged(root, b, "cold") as (dst, files, _):
                    with ooc.GlobalIndex.open(
                        dst, mmap_rows=depth == 0, read_depth=max(depth, 1), prewarm=mode
                    ):
                        after = {k: residency(v) for k, v in files.items()}
                    emit(stage="probe", bits=b, depth=depth, mode=mode, after=after)


def trial(fixture, root, b, depth, mode, state, sweep, settings):
    eps, hits = settings[b]
    with staged(root, b, state) as (dst, _, before):
        args = [
            EXE,
            fixture,
            "prewarm",
            str(b),
            str(sweep),
            dst,
            "first",
            str(depth),
            str(eps),
            mode,
        ]
        run, tail, profile, opened = map(
            json.loads, subprocess.check_output(args, text=True).splitlines()
        )
        assert [x["stage"] for x in (run, tail, profile, opened)] == [
            "pass",
            "tail",
            "profile",
            "open",
        ]
        assert run["hits"] == hits and run["engine"] == "neighbor_chain"
        assert run["bits"] == b and run["depth"] == depth and run["sweep"] == sweep
        opened.pop("stage")
        emit(
            **run,
            **opened,
            state=state,
            mode=mode,
            before=before,
            windows=tail["windows"],
            traversal=profile["traversal"],
            rerank=profile["rerank"],
        )


def collect(fixture, root, results, repeats):
    with results.open("x") as output, redirect_stdout(output):
        settings = audit(fixture, root)
        probe(root)
        for sweep in range(repeats):
            # Rotate modes through each position and reverse the order of
            # paired precisions and readers on alternating sweeps.
            for state, modes in CACHES.items():
                print(sweep + 1, state, file=sys.stderr, flush=True)
                for b in BITS if sweep % 2 == 0 else BITS[::-1]:
                    for d in DEPTHS if sweep % 2 == 0 else DEPTHS[::-1]:
                        for i in [0, 1, 3, 2] if len(modes) == 4 else [0, 1]:
                            mode = modes[(sweep + i) % len(modes)]
                            trial(fixture, root, b, d, mode, state, sweep + 1, settings)


def summarize(records, repeats):
    """Fail on a missing case, inconsistent results, or an incorrect cache state."""
    groups = defaultdict(list)
    settings, probes, signatures = {}, {}, {}
    calibration = defaultdict(list)
    for r in records:
        b = r["bits"]
        if r["stage"] == "calibration":
            calibration[b].append(r)
            continue
        if r["stage"] == "audit":
            assert r["hits"] >= 6650 and calibration[b][-1]["eps"] == r["eps"]
            assert calibration[b][-1]["hits"] >= 2850
            assert all(v["hits"] < 2850 for v in calibration[b][:-1])
            settings[b] = (r["eps"], r["hits"])
            continue
        d, mode = r["depth"], r["mode"]
        if r["stage"] == "probe":
            pages = r["after"]
            assert pages["rows"]["resident_pages"] == 0
            for name in ("graph", "codes", "other"):
                s = pages[name]
                expected = mode in (name, "all") or (name == "other" and mode != "none")
                assert (s["resident_pages"] == s["pages"]) == expected
            assert (b, d, mode) not in probes
            probes[b, d, mode] = sum(s["resident_pages"] * s["page_bytes"] for s in pages.values())
            continue
        state = r["state"]
        assert r["stage"] == "pass" and r["queries"] == 700 and r["engine"] == "neighbor_chain"
        assert r["cw"] == 16 and r["rw"] == (12 if b == 4 else 10)
        assert settings[b] == (round(r["eps"], 3), r["hits"]) and r["recall"] == r["hits"] / 7000
        sig = (r["ids_crc"], r["sets_crc"], r["scores_crc"])
        assert sig == signatures.setdefault(b, sig)
        assert set(r["before"]) == {"rows", "codes", "graph", "other"}
        for k, p in r["before"].items():
            hot = state == "warm" or (state == "cold_rows" and k != "rows")
            assert p["resident_pages"] == (p["pages"] if hot else 0)
        assert (r["disk_bytes"] == 0) == (state == "warm")
        assert 0 < r["index_us"] <= r["ready_us"] and r["rss_ready"] <= r["peak_ready"]
        assert r["peak_ready"] <= r["peak_rss"]
        assert 0 < r["traversal"]["mean_us"] + r["rerank"]["mean_us"] <= r["mean_us"]
        groups[b, state, d, mode].append(r)
    assert set(probes) == {(b, d, m) for b in BITS for d in DEPTHS for m in MODES}
    expected = [
        (b, s, d, m) for s, modes in CACHES.items() for b in BITS for d in DEPTHS for m in modes
    ]
    assert set(groups) == set(expected)
    print(
        "bits,initial_cache,depth,prewarm,recall,open_ms,ready_ms,first_query_ms,"
        "ready_plus_first_ms,mean_us,p95_us,p99_us,qps,ready_plus_700_ms,"
        "rss_before_mib,rss_ready_mib,peak_ready_mib,peak_query_mib,"
        "search_cache_ready_mib,read_open_mib,read_query_mib,traversal_us,rerank_us"
    )
    for key in expected:
        b, state, d, mode = key
        runs = groups[key]
        assert sorted(r["sweep"] for r in runs) == list(range(1, repeats + 1))

        def mid(field):
            return median(r[field] for r in runs)

        def elapsed(total):
            return median((r["ready_us"] + total(r)) / 1e3 for r in runs)

        cache = probes[b, d, mode if state == "cold" else "all"]
        print(
            *key,
            f"{mid('recall'):.6f}",
            *(round(mid(k) / 1e3, 3) for k in ("index_us", "ready_us", "first_us")),
            round(elapsed(lambda r: r["first_us"]), 3),
            *(round(mid(k), 1) for k in ("mean_us", "p95_us", "p99_us")),
            round(mid("qps")),
            round(elapsed(lambda r: 700e6 / r["qps"]), 1),
            *(
                round(mid(k) / MIB, 2)
                for k in ("rss_before", "rss_ready", "peak_ready", "peak_rss")
            ),
            round(cache / MIB, 2),
            round(mid("open_bytes") / MIB, 2),
            round(mid("disk_bytes") / MIB, 2),
            *(round(median(r[k]["mean_us"] for r in runs), 1) for k in ("traversal", "rerank")),
            sep=",",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--collect", type=Path, metavar="FIXTURE")
    action.add_argument("--check-service", type=Path, metavar="FIXTURE")
    parser.add_argument("--root", type=Path, help="defaults to FIXTURE/order-b4")
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).with_name("ooc_prewarm_results.jsonl")
    )
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if not __debug__ or args.repeats < 1:
        parser.error("enable assertions and run at least one sweep")
    if args.check_service:
        check_service(args.check_service, args.root or args.check_service / "order-b4")
        sys.exit(0)
    if args.collect:
        if args.results.exists():
            parser.error("choose a fresh --results path")
        collect(args.collect, args.root or args.collect / "order-b4", args.results, args.repeats)
    summarize(read(args.results), args.repeats)
