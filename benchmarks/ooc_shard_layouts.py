"""Compare B1 publication and a complete B2 loading pass on macOS/APFS."""

import argparse
import ctypes as ct
import hashlib
import json
import mmap
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

N, DIM, SPILL = 495328, 768, 3
LIBC = ct.CDLL(None, use_errno=True)
READERS = {"replicated": ["replicated"], "ids": ["buffer", "window", "mmap"]}


def clone(src, dest):
    # Independent inodes share immutable extents. No machine-wide eviction.
    dest.parent.mkdir(parents=True, exist_ok=True)
    if LIBC.clonefile(bytes(src), bytes(dest), 0):
        code = ct.get_errno()
        raise OSError(code, os.strerror(code), str(dest))


def residency(paths):
    """Inspect page residency without reading a single byte of file data."""
    count, resident = 0, 0
    for path in paths:
        if path.stat().st_size == 0:
            continue
        with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as view:
            length = (len(view) + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            pages = (ct.c_ubyte * length)()
            addr = ct.addressof(ct.c_char.from_buffer(view))
            if LIBC.mincore(ct.c_void_p(addr), ct.c_size_t(len(view)), pages):
                code = ct.get_errno()
                raise OSError(code, os.strerror(code), str(path))
            count += length
            resident += sum(x & 1 for x in pages)
    return {"resident_pages": resident, "pages": count, "page_bytes": mmap.PAGESIZE}


def stage(paths, warm):
    if warm:
        scratch = bytearray(4 << 20)
        for path in paths:
            with path.open("rb", buffering=0) as f:
                while f.readinto(scratch):
                    pass
    state = residency(paths)
    assert state["resident_pages"] == (state["pages"] if warm else 0), state
    return state


def worker(exe, phase, mode, src, out, seed, *options):
    command = [exe, phase, mode, src, out, str(seed), *options]
    return json.loads(subprocess.check_output(command, text=True))


def load(exe, seed, mode, src, out, cache):
    files = [out / "manifest.json", *sorted((out / "shards").iterdir())]
    paths = files if mode == "replicated" else [*files, src]
    if cache in ("cold", "cold-each"):
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            root = Path(tmp)
            for path in files:
                clone(path, root / path.relative_to(out))
            options = []
            if mode != "replicated":
                if cache == "cold-each":
                    # Give each shard its own cold inode. Replicas already
                    # have distinct vector files, read only once per pass.
                    for j in range(16):
                        clone(src, root / f"shards/c{j:05}.source")
                    options.append("--cold-per-shard")
                else:
                    clone(src, root / "train.f32")
            state = stage([p for p in root.rglob("*") if p.is_file()], warm=False)
            result = worker(exe, "load", mode, root / "train.f32", root, seed, *options)
            payload = N * DIM * 4 * (SPILL if mode == "replicated" else 1)
            assert result["disk_read"] >= payload, "cold read did not cover the FP32 payload"
    else:
        state = stage(paths, warm=True) if cache == "warm" else residency(paths)
        if cache == "after" and mode != "replicated":
            assert state["resident_pages"] == state["pages"], "cannot share partial B1 cache"
        result = worker(exe, "load", mode, src, out, seed)
    result.update(cache=cache, **state)
    return result


def trial(args, seed, layout, cache, i, root):
    src = root / "train.f32"
    clone(args.fixture / "train.f32", src)
    before = stage([src], warm=cache == "warm")
    out = root / "partition"
    b1 = worker(args.exe, "partition", layout, src, out, seed)
    assert b1["resumed_rows"] == 0 and b1["n_clusters"] == 16 and b1["spill"] == SPILL
    assert sum(b1["cluster_sizes"]) == N * SPILL
    assert max(b1["cluster_sizes"]) <= 130000
    assert b1["workspace_bytes"] <= 64 << 20
    if cache == "cold":
        assert b1["disk_read"] >= src.stat().st_size
    files = [f for f in out.rglob("*") if f.is_file()]
    assert len(list(out.glob("shards/*.ids.bin"))) == 16
    assert len(list(out.glob("shards/*.vecs.bin"))) == (16 if layout == "replicated" else 0)
    b1.update(
        seed=seed,
        cache=cache,
        **before,
        output_bytes=sum(f.stat().st_size for f in files),
        allocated_bytes=sum(f.stat().st_blocks * 512 for f in files),
        source_bytes=src.stat().st_size,
    )
    readers = READERS[layout]
    shift = i % len(readers)
    readers = readers[shift:] + readers[:shift]
    if args.cold_per_shard:
        loads = [load(args.exe, seed, mode, src, out, "cold-each") for mode in readers]
        return {"partition": b1, "loads": loads}
    # Preserve the cache left by B1 for the first pass. Subsequent loaders
    # share it only when all required pages are still resident.
    loads = [
        load(args.exe, seed, mode, src, out, cache="warm" if cache == "warm" else "after")
        for mode in readers
    ]
    if cache == "cold":
        loads.extend(
            load(args.exe, seed, mode, src, out, cache="cold") for mode in reversed(readers)
        )
    if layout == "ids":
        # Restart without a pinned source identity. Charge one full checksum
        # pass to the loader, including its effect on subsequent page faults.
        loads.append(load(args.exe, seed, "verified", src, out, cache))
    return {"partition": b1, "loads": loads}


def verify(root, trials, original):
    """Check all memberships and bytes only after both layouts were timed."""
    replicated, ids = (root / name / "partition" for name in ("replicated", "ids"))
    train = np.memmap(root / "ids/train.f32", mode="r", dtype="<f4", shape=(N, DIM))
    digest = hashlib.sha256()
    for name in ("centroids.f32", "offsets.f32", "labels.u32"):
        data = (replicated / name).read_bytes()
        assert data == (ids / name).read_bytes()
        digest.update(data)
    labels = np.fromfile(ids / "labels.u32", dtype="<u4").reshape(N, SPILL)
    assert (labels < 16).all() and (np.diff(np.sort(labels, axis=1), axis=1) > 0).all()
    manifest = json.loads((replicated / "manifest.json").read_text())["state"]
    expected = []
    for j, shard in enumerate(manifest["shards"]):
        name = f"shards/c{j:05}"
        data = (replicated / (name + ".ids.bin")).read_bytes()
        assert data == (ids / (name + ".ids.bin")).read_bytes()
        digest.update(data)
        rows = np.frombuffer(data, "<i8")
        np.testing.assert_array_equal(rows, np.flatnonzero((labels == j).any(axis=1)))
        with (replicated / (name + ".vecs.bin")).open("rb") as f:
            for first in range(0, len(rows), 4096):
                selection = rows[first : first + 4096]
                values = f.read(len(selection) * DIM * 4)
                assert values == train[selection].tobytes()
                digest.update(values)
            assert not f.read(1)
        expected.append((j, len(rows), shard["ids_crc32"], shard["vecs_crc32"]))
    expected.sort(key=lambda x: -x[1])
    for trial in trials:
        b1 = trial["partition"]
        if b1["seed"] in original:
            assert digest.hexdigest() == original[b1["seed"]]["partition_sha256"]
            assert b1["data_sha256"] == original[b1["seed"]]["data_sha256"]
        assert b1["data_sha256"] == manifest["data_sha256"]
        for item in trial.get("loads", []):
            assert item["data_sha256"] == b1["data_sha256"]
            assert [
                (s["id"], s["rows"], s["ids_crc32"], s["vectors_crc32"]) for s in item["shards"]
            ] == expected
        trial["partition_sha256"] = digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--exe", type=Path, default=Path("target/release/examples/shard_layouts"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    parser.add_argument(
        "--cold-per-shard",
        action="store_true",
        help="Run only the stress test that prevents source cache reuse across shards",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O to enable cache and correctness checks")
    if sys.platform != "darwin":
        parser.error("requires macOS and an APFS workspace for isolated cache experiments")
    baseline = Path(__file__).with_name("ooc_partition_speed_results.jsonl")
    original = {
        r["seed"]: r
        for r in map(json.loads, baseline.read_text().splitlines())
        if r["engine"] == "baseline"
    }
    for i, seed in enumerate(args.seeds):
        caches = ["warm", "cold"] if i % 2 == 0 else ["cold", "warm"]
        for cache in ["cold"] if args.cold_per_shard else caches:
            with tempfile.TemporaryDirectory(dir=args.fixture, prefix="layout-") as tmp:
                root = Path(tmp)
                layouts = (
                    ["ids", "replicated"]
                    if (i + int(cache == "cold")) % 2
                    else ["replicated", "ids"]
                )
                trials = []
                for layout in layouts:
                    result = trial(args, seed, layout, cache, i, root / layout)
                    trials.append(result)
                    print(
                        seed,
                        cache,
                        layout,
                        round(result["partition"]["seconds"], 3),
                        [
                            (
                                x["mode"],
                                x["cache"],
                                round(x["seconds"], 3),
                                x["resident_pages"],
                                x["pages"],
                            )
                            for x in result["loads"]
                        ],
                        file=sys.stderr,
                        flush=True,
                    )
                verify(root, trials, original)
                for trial_result in trials:
                    print(json.dumps(trial_result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
