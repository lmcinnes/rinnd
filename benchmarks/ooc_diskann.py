"""Compare D2 exports to Microsoft DiskANN on the CCNews fixture (macOS/APFS)."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
from statistics import median
import struct
import tempfile
import time

from ooc_shard_layouts import clone, residency, stage

EXE = Path("target/ccnews-compare/release/ccnews-diskann")
FIXTURE = Path(".data/ooc-ccnews")
ROOT = FIXTURE / "diskann-compare"
DISK = {32: "disk", 64: "disk64"}


def measure(command, log):
    cmd = list(map(str, command))
    with log.open("wb") as out:
        pid = os.posix_spawn(cmd[0], cmd, os.environ,
                             file_actions=[(os.POSIX_SPAWN_DUP2, out.fileno(), 1)])
        _, status, stats = os.wait4(pid, 0)
    if status:
        raise RuntimeError(f"{cmd} failed with status {status}, see {log}")
    return dict(peak_rss_bytes=stats.ru_maxrss, user_s=stats.ru_utime, sys_s=stats.ru_stime)


def build(degree):
    # The public disk builder expects a little-endian (n,d) prefix.
    src = FIXTURE / "train.f32"
    binary = ROOT / "train.bin"
    if not binary.exists():
        assert src.stat().st_size == 495328*768*4
        with src.open("rb") as f, binary.open("xb") as dest:
            dest.write(struct.pack("<II", 495328, 768))
            shutil.copyfileobj(f, dest, 4 << 20)
    assert binary.stat().st_size == 8 + src.stat().st_size
    directory = ROOT / DISK[degree]
    directory.mkdir()
    log = directory.with_suffix(".log")
    stats = measure([EXE, "build", binary, directory / "index", degree, 100, 96], log)
    result = json.loads(log.read_text().splitlines()[-1]) | stats
    directory.with_suffix(".json").write_text(json.dumps(result))
    print(result)


def chain():
    import rinnd_ooc as ooc
    work = ROOT / "d2/work"
    source = ooc.StagedRows.open(work / "source")
    times = {}
    for bits in (4, 8):
        path = ROOT / f"chain{bits}"
        assert not path.exists()
        t = time.perf_counter()
        ooc.prepare_index(source, work / "global", path, threads=8, unit_cosine=True,
                          row_order="neighbor_chain", quantization=f"sq{bits}")
        times[str(bits)] = time.perf_counter()-t
        with ooc.GlobalIndex.open(path, verify=True):
            pass
    (ROOT / "chain.json").write_text(json.dumps(times))
    print(times)


def files(path):
    return sorted(p for p in path.iterdir() if p.is_file())


def warm(paths):
    state = residency(paths)
    if state["resident_pages"] != state["pages"]:
        state = stage(paths, True)
    return state


def sweep(degree, mode, pairs, reader="mmap", nodes=0):
    base = ROOT / DISK[degree]
    warm(files(base))
    command = [EXE, "disk", FIXTURE, mode, 1, 2, base / "index", nodes, reader]
    for search_list, beam in pairs:
        command.extend([search_list, beam])
    log = ROOT / "sweep.log"
    measure(command, log)
    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(records) == len(pairs)
    for record in records:
        # A sweep reuses the open index. Only take startup from fresh processes.
        for key in ("ready_ms", "open_read_bytes"):
            del record[key]
        record.update(degree=degree)
    return records


def curve():
    with (ROOT / "curve.jsonl").open("w") as dest:
        for degree in DISK:
            for mode in ("tune", "warm"):
                pairs = [(n, beam) for n in range(16, 53, 2) for beam in (1, 4)]
                for r in sweep(degree, mode, pairs):
                    print(json.dumps(r), file=dest, flush=True)
                    if 0.945 < r["recall"] < 0.962:
                        print(degree, mode, r["list"], r["beam"], r["hits"],
                              round(r["recall"]*100, 2), round(r["qps"]), flush=True)


def run_one(spec, mode, threads, rep):
    label, kind, *params = spec
    if kind == "disk":
        degree, nodes, reader, search_list, beam = params
        source = ROOT / DISK[degree]
        extra = dict(degree=degree)
        rel = Path("index")
        args = params[1:]
    else:
        layout, bits, reader, policy = params
        source = ROOT / (f"chain{bits}" if layout == "chain" else f"d2/sq{bits}") / "index"
        extra = dict(layout=layout)
        rel = Path(".")
        args = params[1:]
    passes = 1 if mode == "cold" else (8 if threads == 8 else 3)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        tmp = Path(tmp)
        directory = source
        if mode == "cold":
            directory = tmp / "index"
            for f in files(source):
                clone(f, directory / f.name)
        paths = files(directory)
        before = stage(paths, False) if mode == "cold" else warm(paths)
        path = directory / rel if kind == "disk" else directory.parent
        cmd = [EXE, kind, FIXTURE, mode, threads, passes, path, *args]
        stats = measure(cmd, tmp / "run.log")
        result = json.loads((tmp / "run.log").read_text()) | stats | extra
        result.update(label=label, trial=rep, bytes_on_disk=sum(p.stat().st_size for p in paths),
                      before=before, after=residency(paths))
        return result


def benchmark(groups, repeats, output):
    ids = {}
    rng = random.Random(42)
    with (ROOT / output).open("x") as dest:
        for trial in range(repeats):
            for mode, threads, cases in groups:
                cases = list(cases)
                rng.shuffle(cases)
                for spec in cases:
                    r = run_one(spec, mode, threads, trial)
                    key = tuple(r.get(k) for k in ("engine", "degree", "beam", "list", "layout", "bits"))
                    assert ids.setdefault(key, r["ordered_id_checksum"]) == r["ordered_id_checksum"]
                    print(json.dumps(r), file=dest, flush=True)
                    print(trial, mode, threads, r["label"], r["hits"], round(r["qps"]),
                          round(r["p95_us"]), round(r["ready_ms"]), round(r["peak_rss_bytes"]/2**20),
                          round(r["search_read_bytes"]/2**20), flush=True)

def settings():
    # Descriptive curve matching. Keep the calibration-only points in the report.
    rows = [json.loads(line) for line in (ROOT / "curve.jsonl").read_text().splitlines()]
    chosen = {}
    for degree in DISK:
        for beam in (1, 4):
            candidates = [r for r in rows if r["degree"] == degree and r["beam"] == beam
                          and r["mode"] == "warm" and r["recall"] >= .95]
            chosen[degree, beam] = min(candidates, key=lambda r: abs(r["recall"] - .955))["list"]
    return chosen


def cases(extra=False):
    chosen = settings()

    def disk(degree, reader, nodes=0, beam=1):
        label = f"R{degree}-{reader}" + ("-cache" if nodes else "")
        return (label, "disk", degree, nodes, reader, chosen[degree, beam], beam)

    def rinnd(bits, reader, layout="original", policy="lazy"):
        return (f"SQ{bits}-{layout}-{reader}-{policy}", "rinnd", layout, bits, reader, policy)

    mapped = [disk(d, "mmap") for d in DISK]
    mapped.extend(rinnd(b, "mmap", layout) for b in (4, 8) for layout in ("original", "chain"))
    if extra:
        return [
            ("warm", 1, [disk(32, "stock"), disk(32, "pread", 55000)]),
            ("warm", 8, [disk(d, "pread") for d in DISK] +
             [rinnd(b, "depth4") for b in (4, 8)]),
            ("cold", 1, [disk(32, "mmap"), disk(32, "depth4", 55000, beam=4)] +
             [rinnd(b, "mmap") for b in (4, 8)]),
        ]
    warm = mapped + [disk(d, "pread") for d in DISK] + [disk(64, "stock"),
            disk(64, "pread", 55000)] + [rinnd(b, "depth4") for b in (4, 8)]
    cold = [disk(d, "depth4", beam=4) for d in DISK] + [disk(64, "depth4", 55000, beam=4),
            disk(64, "pread"), disk(64, "mmap")]
    cold.extend(rinnd(b, "depth4", layout, policy) for b in (4, 8)
                for layout, policy in (("original", "lazy"), ("original", "service"), ("chain", "service")))
    return [("warm", 1, warm), ("warm", 8, mapped), ("cold", 1, cold)]


def summarize(repeats):
    """Check IDs across transports and emit raw records plus per-case medians."""
    def rows(name):
        return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]

    runs = rows("runs.jsonl") + rows("extra.jsonl")
    curves = rows("curve.jsonl")
    builds = {key: json.loads((ROOT / f"{key}.json").read_text())
              for key in ("disk", "disk64", "d2", "chain")}
    with (ROOT / "train.bin").open("rb") as f:
        assert struct.unpack("<II", f.read(8)) == (495328, 768)
        assert hashlib.file_digest(f, "sha256").hexdigest() == builds["d2"]["source_sha256"]
    groups = defaultdict(list)
    checks = {}
    for r in runs + curves:
        if "mean_sector_reads" in r:
            # DiskANN counts vertex requests here, including node-cache hits.
            r["mean_vertex_requests"] = r.pop("mean_sector_reads")
        key = tuple(r.get(k) for k in ("engine", "degree", "list", "beam", "layout", "bits", "queries"))
        assert checks.setdefault(key, r["ordered_id_checksum"]) == r["ordered_id_checksum"]
        if "trial" not in r:
            continue
        assert r["queries"] == 700
        assert r["before"]["resident_pages"] == (0 if r["mode"] == "cold" else r["before"]["pages"])
        if r.get("layout") == "original":
            assert r["hits"] == builds["d2"][f"sq{r['bits']}"]["hits"]
        groups[r["mode"], r["threads"], r["label"]].append(r)
    expected = {(mode, n, spec[0]) for extra in (False, True)
                for mode, n, group in cases(extra) for spec in group}
    assert set(groups) == expected

    summary = []
    for (mode, n, label), group in sorted(groups.items()):
        assert sorted(r["trial"] for r in group) == list(range(repeats))
        record = dict(mode=mode, threads=n, label=label, runs=repeats)
        for key in ("hits", "recall", "qps", "mean_us", "p50_us", "p95_us", "p99_us",
                    "ready_ms", "elapsed_s", "bytes_on_disk", "peak_rss_bytes",
                    "open_read_bytes", "search_read_bytes", "mean_vertex_requests"):
            record[key] = median(r[key] for r in group) if key in group[0] else None
        record["min_qps"] = min(r["qps"] for r in group)
        record["max_qps"] = max(r["qps"] for r in group)
        if mode == "cold":
            record["ready_plus_700_ms"] = median(r["ready_ms"] + 1000*r["elapsed_s"] for r in group)
        summary.append(record)

    output = Path(__file__).parent
    with (output / "ooc_diskann_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with (output / "ooc_diskann_results.jsonl").open("w") as f:
        for key, result in builds.items():
            print(json.dumps(dict(phase="build", index=key, result=result)), file=f)
        for phase, records in (("curve", curves), ("search", runs)):
            for r in records:
                print(json.dumps(dict(phase=phase, **r)), file=f)
    print(len(curves), "curve points,", len(runs), "search runs,", len(groups), "configurations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "chain", "curve", "run", "extra", "summarize"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output")
    args = parser.parse_args()
    ROOT.mkdir(exist_ok=True)
    if args.action == "build":
        for degree in DISK:
            build(degree)
    elif args.action == "chain":
        chain()
    elif args.action == "curve":
        curve()
    elif args.action == "summarize":
        summarize(args.repeats)
    else:
        extra = args.action == "extra"
        benchmark(cases(extra), args.repeats, args.output or ("extra.jsonl" if extra else "runs.jsonl"))


if __name__ == "__main__":
    main()
