"""Native CCNews build and matched-recall client benchmark on macOS/APFS."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from ooc_merge import counters
from ooc_shard_layouts import clone, stage, DIM


def emit(**row):
    print(json.dumps(row, separators=(",", ":")), flush=True)


def construct(fixture, root, bits, mode, destination=None):
    import rinnd_ooc as ooc

    src, out, work = fixture / "train.f32", root / f"native-sq{bits}", root / "work"
    if destination is not None:
        out = destination
    if out.exists():
        raise FileExistsError(f"benchmark needs a fresh output at {out}")
    kw = dict(dim=DIM, quantization=f"sq{bits}", threads=8, unit_cosine=True)
    before = counters()
    t = time.perf_counter()
    if mode == "build":
        result = ooc.build(src, work, out, n_clusters=16, cap_rows=130000, spill=3,
                           sample_size=100000, ids_only=True, **kw)
    else:
        def progress(phase, written, rows):
            if written == rows:
                emit(stage="checkpoint", phase=phase, bits=bits, seconds=time.perf_counter() - t)

        result = ooc.prepare_index(src, work / "global", out, progress=progress, **kw)
    seconds = time.perf_counter() - t
    peak, read, written = counters()
    size = sum(p.stat().st_size for p in work.rglob("*") if p.is_file())
    emit(stage=mode, bits=bits, seconds=seconds, peak_rss=peak, disk_read=read - before[1],
         disk_written=written - before[2], work_bytes=size, **result)
    with ooc.GlobalIndex.open(out, verify=True) as index:
        assert index.info == result


def calibrate(fixture, path, bits):
    import rinnd_ooc as ooc

    queries = np.fromfile(fixture / "queries.f32", "<f4").reshape(-1, DIM)[:300]
    truth = np.fromfile(fixture / "truth.i32", "<i4").reshape(-1, 10)[:300]
    base = 100 if bits == 4 else 75
    with ooc.GlobalIndex.open(path, mmap_rows=True, verify=True) as index:
        for offset in range(0, 105, 5):
            eps = (base + offset) / 1000
            ids, _ = index.query(queries, candidate_width=16, epsilon=eps,
                                 rerank_width=(12 if bits == 4 else 10))
            hits = int((ids[:, :, None] == truth[:, None, :]).any(2).sum())
            emit(stage="calibration", engine=index.info["source_graph"], bits=bits,
                 queries=300, eps=eps, hits=hits)
            if hits >= 2850:
                return eps, index.info
    raise ValueError("calibration failed")


def recover(fixture, root, scratch=None):
    import rinnd_ooc as ooc

    def stop(phase, written, total):
        if phase == "diversify" and written < total:
            os._exit(73)

    def prepare(dst, callback):
        return ooc.prepare_index(fixture / "train.f32", root / "work/global", dst,
                                 dim=DIM, unit_cosine=True, threads=8, progress=callback)

    if scratch:
        prepare(scratch, stop)
        raise RuntimeError("did not pause")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        dst = Path(tmp) / "paused"
        proc = subprocess.run([sys.executable, __file__, fixture, root, "--mode", "recover",
                               "--scratch", dst], check=False)
        assert proc.returncode == 73 and not (dst / "index").exists()
        state = json.loads((dst / "checkpoint.json").read_text())["state"]
        stages = []
        prepare(dst, lambda phase, n, total: stages.append((phase, n)))
        assert stages[0][0] == "diversify" and stages[0][1] > state["forward_rows"]
        with ooc.GlobalIndex.open(dst, verify=True):
            manifest = (dst / "index/manifest.json").read_bytes()
            assert manifest == (root / "native-sq4/index/manifest.json").read_bytes()
        emit(stage="recovery", pause_rows=state["forward_rows"], next_rows=stages[0][1],
             manifest_and_crcs_match=True)


def measure(fixture, root, repeats):
    answers = {}
    for bits in (4, 8):
        imported = fixture / f"mapped-sq{bits}"
        native = root / f"native-sq{bits}"
        a, ref = calibrate(fixture, imported, bits)
        b, info = calibrate(fixture, native, bits)
        assert ref["data_digest"] == info["data_digest"] and ref["unit_cosine"] and info["unit_cosine"]
        cases = [(imported, a), (native, b)]
        for rep in range(1, repeats + 1):
            for cache in ("warm", "cold_rows", "first"):
                for depth in (0, 4):
                    for path, eps in cases:
                        with tempfile.TemporaryDirectory(dir=root) as tmp:
                            staged = Path(tmp)
                            files = staged / "index"
                            for p in (path / "index").iterdir():
                                clone(p, files / p.name)
                            rows = stage([files / "rows.f32"], cache == "warm")
                            search = stage([p for p in files.iterdir() if p.name != "rows.f32"],
                                           cache != "first")
                            command = ["target/release/examples/ccnews", fixture, "index", str(bits),
                                       str(rep), staged, cache, str(depth), str(eps)]
                            for line in subprocess.check_output(command, text=True).splitlines():
                                record = json.loads(line)
                                if record["stage"] == "pass":
                                    record.update(rows_cache=rows, search_cache=search)
                                    key = bits, record["engine"]
                                    signature = tuple(record[k] for k in ("hits", "ids_crc", "scores_crc"))
                                    assert answers.setdefault(key, signature) == signature
                                    assert record["queries"] == 700
                                    assert (record["disk_bytes"] == 0) == (cache == "warm")
                                emit(**record)
            cases.reverse()
    assert all(x[0] >= 6650 for x in answers.values()), answers


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mode", choices=["build", "sq4", "prepare", "measure", "recover", "all"], default="all")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--scratch", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not __debug__ or args.repeats < 1:
        parser.error("need assertions enabled and at least one repetition")
    if args.mode == "all":
        args.root.mkdir()
        for phase in ("build", "sq4", "prepare", "recover", "measure"):
            subprocess.run([sys.executable, __file__, args.fixture, args.root, "--mode", phase,
                            "--repeats", str(args.repeats)], check=True)
    elif args.mode == "sq4":
        # Separate B4-only timing after the end-to-end SQ4 build.
        with tempfile.TemporaryDirectory(dir=args.root) as tmp:
            out = Path(tmp) / "sq4"
            construct(args.fixture, args.root, 4, "prepare", out)
            expected = (args.root / "native-sq4/index/manifest.json").read_bytes()
            assert (out / "index/manifest.json").read_bytes() == expected
    elif args.mode == "recover":
        recover(args.fixture, args.root, args.scratch)
    elif args.mode == "measure":
        measure(args.fixture, args.root, args.repeats)
    else:
        construct(args.fixture, args.root, 4 if args.mode == "build" else 8, args.mode)
