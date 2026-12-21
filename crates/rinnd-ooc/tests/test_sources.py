"""Optional backend and snapshot parity tests for the installed wheel."""
import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ooc = pytest.importorskip("rinnd_ooc")


def vectors():
    return np.random.default_rng(123).standard_normal((83, 17), dtype="f")


def arrow_table(pa, x):
    col = pa.FixedSizeListArray.from_arrays(pa.array(x.ravel()), x.shape[1])
    return pa.table({"id": np.arange(len(x)), "emb": col})


def fixture(tmp_path, kind, x):
    path = tmp_path / ("input." + kind)
    if kind.startswith("zarr"):
        zarr = pytest.importorskip("zarr")
        pytest.importorskip("zarrs")
        a = zarr.open_array(path, path="part/x", mode="w", shape=x.shape, dtype="f4",
                            chunks=(9, 6), zarr_format=int(kind[-1]))
        a[:] = x
        return ooc.stage_zarr, path, {"array": "part/x"}
    if kind == "hdf5":
        h5 = pytest.importorskip("h5py")
        with h5.File(path, "w") as f:
            f.create_dataset("part/x", data=x, chunks=(11, 8), compression="gzip", dtype=">f4")
        return ooc.stage_hdf5, path, {"dataset": "part/x"}
    pa = pytest.importorskip("pyarrow")
    table = arrow_table(pa, x)
    if kind in ("ipc", "stream"):
        writer = pa.ipc.new_file if kind == "ipc" else pa.ipc.new_stream
        with writer(str(path), table.schema) as out:
            out.write_table(table, max_chunksize=19)
        return ooc.stage_arrow, path, {"column": "emb"}
    if kind == "parquet":
        pq = pytest.importorskip("pyarrow.parquet")
        pq.write_table(table, path, row_group_size=13)
        return ooc.stage_parquet, path, {"column": "emb"}
    lance = pytest.importorskip("lance")
    lance.write_dataset(table, str(path), max_rows_per_file=25, max_rows_per_group=13)
    return ooc.stage_lance, path, {"column": "emb"}


def check_snapshot(snapshot, x):
    assert snapshot.shape == x.shape and len(snapshot) == len(x)
    assert snapshot.data_sha256 == hashlib.sha256(x.tobytes()).hexdigest()
    np.testing.assert_array_equal(np.fromfile(snapshot.path, "<f4").reshape(x.shape), x)


@pytest.mark.parametrize("kind", ["zarr2", "zarr3", "hdf5", "ipc", "stream", "parquet", "lance"])
def test_source_roundtrip_and_build(tmp_path, kind):
    x = vectors()
    stage, path, kw = fixture(tmp_path, kind, x)
    dest = tmp_path / "staged"
    snap = stage(path, dest, block_rows=7, **kw)
    check_snapshot(snap, x)
    stamp = Path(snap.path).stat().st_mtime_ns
    check_snapshot(stage(path, dest, block_rows=20, **kw), x)
    assert Path(snap.path).stat().st_mtime_ns == stamp
    path.rename(tmp_path / "offline")
    source = ooc.StagedRows.open(dest)
    assert source.origin == snap.origin
    check_snapshot(source, x)
    work, out = tmp_path / "work", tmp_path / "global"
    options = dict(n_clusters=4, spill=2, cap_rows=len(x), threads=2, metric="cosine",
                   ids_only=True, n_neighbors=7, quantization="sq8")
    info = ooc.build(source, work, out, **options)
    assert info == ooc.build(x, work, out, **options)
    with pytest.raises(ValueError, match="dim"):
        ooc.partition(source, tmp_path / "bad", dim=17)
    ref = tmp_path / "reference"
    assert ooc.prepare_index(x, work / "global", ref, threads=2, quantization="sq8") == info
    assert {p.name: p.read_bytes() for p in (ref / "index").iterdir()} == {
        p.name: p.read_bytes() for p in (out / "index").iterdir()}
    routed = tmp_path / "routed"
    ooc.prepare_partitions(work / "partition", work / "graphs", routed, source=source,
                           threads=2, code_store="shared", shared_row_order="neighbor_chain")
    dest.rename(tmp_path / "snapshot-offline")
    with ooc.PartitionedIndex.open(routed, verify=True) as index:
        ids, _ = index.query(x[:7], probes=4, rerank_width=len(x))
        np.testing.assert_array_equal(ids[:, 0], np.arange(7))


def test_no_optional_imports():
    subprocess.run([sys.executable, "-c", """
import sys
import rinnd_ooc
assert not set(sys.modules) & {"h5py", "zarr", "zarrs", "lance", "pyarrow", "dask", "ray", "distributed"}
"""], check=True)


def test_arrow_sliced_columns_and_partial_retry(tmp_path):
    pa = pytest.importorskip("pyarrow")
    x = vectors()
    table = arrow_table(pa, x)
    sliced = table.slice(4, 52)
    check_snapshot(ooc.stage_arrow(sliced, tmp_path / "table", column="emb", block_rows=3), x[4:56])
    first = table.to_batches()[0].slice(2, 44)
    check_snapshot(ooc.stage_arrow(first, tmp_path / "batch", column="emb"), x[2:46])
    dest = tmp_path / "replay"

    def intermittent():
        yield first
        raise RuntimeError("source stopped")

    with pytest.raises(RuntimeError, match="stopped"):
        ooc.stage_arrow(pa.RecordBatchReader.from_batches(table.schema, intermittent()), dest,
                        column="emb", block_rows=9)
    with pytest.raises(OSError):
        ooc.StagedRows.open(dest)
    with pytest.raises(ValueError, match="changed"):
        ooc.stage_arrow(table.to_reader(), dest, column="emb")
    replay = table.slice(2).to_reader(max_chunksize=11)
    check_snapshot(ooc.stage_arrow(replay, dest, column="emb", block_rows=8), x[2:])


def test_reject_invalid_arrow(tmp_path):
    pa = pytest.importorskip("pyarrow")
    for column in [pa.array([[1., 2.]], type=pa.list_(pa.float32())),
                   pa.array([[1., 2.]], type=pa.list_(pa.float64(), 2))]:
        with pytest.raises(ValueError, match="fixed-size"):
            ooc.stage_arrow(pa.table({"vector": column}), tmp_path / "bad")
    for row in (None, [1., None], [1., float("nan")]):
        data = pa.array([row], type=pa.list_(pa.float32(), 2))
        with pytest.raises(ValueError, match="null|nonfinite"):
            ooc.stage_arrow(pa.table({"vector": data}), tmp_path / "bad")
    with pytest.raises(ValueError, match="missing"):
        ooc.stage_arrow(arrow_table(pa, vectors()), tmp_path / "bad")


def test_zarr_pipeline_and_block_size(tmp_path):
    zarr = pytest.importorskip("zarr")
    pytest.importorskip("zarrs")
    before = zarr.config.get("codec_pipeline.path")
    x = vectors()
    stage, path, kw = fixture(tmp_path, "zarr3", x)
    with pytest.raises(ValueError, match="outside"):
        stage(path, path / "stage", **kw)
    for use in [True, False]:
        snap = stage(path, tmp_path / "store", use_zarrs=use, **kw)
        check_snapshot(snap, x)
        assert zarr.config.get("codec_pipeline.path") == before
    with pytest.raises(ValueError, match="block_rows"):
        stage(path, tmp_path / "bad", block_rows=0, **kw)


def test_hdf_stale_and_tampered_snapshot(tmp_path):
    h5 = pytest.importorskip("h5py")
    x = vectors()
    stage, path, kw = fixture(tmp_path, "hdf5", x)
    out = tmp_path / "store"
    snap = stage(path, out, **kw)
    with h5.File(path, "r+") as file:
        file["part/x"][0, 0] += 1
        file.create_dataset("other", data=x)
        file.create_dataset("float64", data=x.astype("d"))
        file.create_dataset("flat", data=x.ravel())
    for dataset in ["float64", "flat"]:
        with pytest.raises(ValueError, match="two-dimensional float32"):
            stage(path, tmp_path / "bad", dataset=dataset)
    with pytest.raises(ValueError, match="identity"):
        stage(path, out, dataset="other")
    with pytest.raises(ValueError, match="changed"):
        stage(path, out, **kw)
    check_snapshot(ooc.StagedRows.open(out), x)
    raw = Path(snap.path)
    raw.write_bytes(x[::-1].tobytes())
    with pytest.raises(ValueError, match="digest"):
        ooc.StagedRows.open(out)
    with pytest.raises(ValueError, match="digest"):
        ooc.partition(snap, tmp_path / "b1", n_clusters=4, spill=2, cap_rows=len(x))
    raw.write_bytes(x[:-1].tobytes())
    with pytest.raises(ValueError, match="length"):
        ooc.StagedRows.open(out)


def test_lance_version_pin(tmp_path):
    pa = pytest.importorskip("pyarrow")
    lance = pytest.importorskip("lance")
    x = vectors()
    stage, path, kw = fixture(tmp_path, "lance", x)
    out = tmp_path / "snapshot"
    initial = stage(path, out, **kw)
    version = int(initial.origin["version"])
    lance.write_dataset(arrow_table(pa, x[:3]), str(path), mode="append")
    with pytest.raises(ValueError, match="identity"):
        stage(path, out, **kw)
    check_snapshot(stage(path, out, version=version, **kw), x)
    check_snapshot(stage(path, tmp_path / "new", **kw), np.vstack([x, x[:3]]))
