"""Stage CCNews from each optional backend, then reproduce its B1 partition."""
import argparse
import importlib
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

FORMATS = ("zarr", "hdf5", "arrow", "parquet", "lance")
BLOCK = 2048


def batches(source, dim):
    with source.open("rb") as f:
        while True:
            data = np.fromfile(f, "<f4", BLOCK * dim)
            if not data.size:
                return
            yield data.reshape(-1, dim)


def write_source(kind, path, source, rows, dim):
    """Bound fixture creation to one block at a time, outside the timed worker."""
    if kind == "zarr":
        import zarr
        array = zarr.create_array(path, shape=(rows, dim), chunks=(1024, dim), dtype="f4")
        for i, block in enumerate(batches(source, dim)):
            array[i*BLOCK:i*BLOCK+len(block), :] = block
        return
    if kind == "hdf5":
        import h5py
        with h5py.File(path, "w") as f:
            array = f.create_dataset("vectors", (rows, dim), chunks=(1024, dim), dtype="f4")
            for i, block in enumerate(batches(source, dim)):
                array[i*BLOCK:i*BLOCK+len(block)] = block
        return
    import pyarrow as pa
    schema = pa.schema([("vector", pa.list_(pa.float32(), dim))])

    def records():
        for block in batches(source, dim):
            vectors = pa.FixedSizeListArray.from_arrays(pa.array(block.ravel()), dim)
            yield pa.record_batch([vectors], schema=schema)

    if kind == "arrow":
        with pa.ipc.new_file(str(path), schema) as writer:
            for batch in records():
                writer.write_batch(batch)
    elif kind == "parquet":
        import pyarrow.parquet as pq
        with pq.ParquetWriter(path, schema, use_dictionary=False) as writer:
            for batch in records():
                writer.write_batch(batch)
    else:
        import lance
        lance.write_dataset(pa.RecordBatchReader.from_batches(schema, records()), str(path),
                            max_rows_per_file=65536, max_rows_per_group=BLOCK)


def worker(fixture, kind, tmp):
    import rinnd_ooc as ooc
    names = dict(zarr=["zarr", "zarrs"], hdf5=["h5py"], arrow=["pyarrow"],
                 parquet=["pyarrow", "pyarrow.parquet"], lance=["pyarrow", "lance"])
    for name in names[kind]:
        importlib.import_module(name)
    versions = {m: sys.modules[m].__version__ for m in names[kind] if "." not in m}
    src = tmp / ("vectors." + kind)
    parts = fixture / "b4/work/partition"
    ref = json.loads((parts / "manifest.json").read_bytes())["state"]
    cfg = ref["config"]
    t = time.perf_counter()
    snapshot = getattr(ooc, "stage_" + kind)(src, tmp / "staged", block_rows=BLOCK)
    elapsed = time.perf_counter() - t
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss *= 1024
    assert snapshot.shape == (cfg["rows"], cfg["dim"])
    assert snapshot.data_sha256 == ref["data_sha256"]
    out = tmp / "partition"
    opts = {k: cfg[k] for k in ("metric", "n_clusters", "cap_rows", "cap_headroom",
                                "spill", "sample_size", "epochs", "seed")}
    info = ooc.partition(snapshot, out, ids_only=True, threads=8, **opts)
    assert info["resumed_rows"] == 0
    assert json.loads((out / "manifest.json").read_bytes())["state"] == ref
    assert (out / "labels.u32").read_bytes() == (parts / "labels.u32").read_bytes()
    print(json.dumps(dict(source=kind, versions=versions, shape=snapshot.shape, block_rows=BLOCK,
                          seconds=elapsed, peak_rss=rss, staged_bytes=Path(snapshot.path).stat().st_size,
                          data_sha256=snapshot.data_sha256, labels_crc32=ref["labels_crc32"],
                          router_crc32=ref["router_crc32"], shard_crc32=[s["ids_crc32"]
                          for s in ref["shards"]]), separators=(",", ":")), flush=True)


def run(fixture):
    cfg = json.loads((fixture / "b4/work/partition/manifest.json").read_bytes())["state"]["config"]
    for kind in FORMATS:
        with tempfile.TemporaryDirectory(dir=fixture, prefix="sources-") as folder:
            path = Path(folder) / ("vectors." + kind)
            write_source(kind, path, fixture / "train.f32", cfg["rows"], cfg["dim"])
            subprocess.run([sys.executable, __file__, "--fixture", fixture,
                            "--worker", kind, folder], check=True)


def summarize(path):
    results = list(map(json.loads, path.read_text().splitlines()))
    assert [r["source"] for r in results] == list(FORMATS)
    for key in ("data_sha256", "shape", "labels_crc32", "router_crc32", "shard_crc32"):
        assert all(r[key] == results[0][key] for r in results)
    print("source,seconds,MiB_per_second,peak_RSS_MiB")
    for r in results:
        assert r["staged_bytes"] == 4 * r["shape"][0] * r["shape"][1]
        print(r["source"], round(r["seconds"], 3),
              round(r["staged_bytes"]/2**20/r["seconds"], 1),
              round(r["peak_rss"]/2**20, 1), sep=",")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=Path(".data/ooc-ccnews"))
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("run with assertions enabled")
    if args.worker:
        worker(args.fixture, args.worker[0], Path(args.worker[1]))
    elif args.run:
        run(args.fixture)
    else:
        summarize(args.summarize or Path(__file__).with_name("ooc_sources_results.jsonl"))
