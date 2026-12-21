"""Local storage adapters. Import optional codecs only when staging a source."""
from __future__ import annotations

import hashlib
import importlib
from contextlib import contextmanager
from operator import index
import os
from pathlib import Path
from threading import Lock

import numpy as np

from .rinnd_ooc import StagedRows, _stage_rows


def _dependency(name, extra):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        raise ImportError(f"Install rinnd-ooc[{extra}] for {name} support") from exc


def _size(dim, block_rows):
    if not 1 <= dim <= 65536:
        raise ValueError("vector dimension must be between 1 and 65536")
    n = index(block_rows)
    if n < 1:
        raise ValueError("block_rows must be positive")
    # Cap our block at 32 MiB. Input codecs can also allocate a page,
    # chunk or record batch independently of this conversion buffer.
    return min(n, (32 << 20) // (4 * dim))


def _stamp(path):
    """Detect local writes during a scan without retaining a chunk inventory."""
    digest = hashlib.sha256()

    def visit(p):
        s = os.stat(p, follow_symlinks=False)
        digest.update(os.fsencode(p))
        digest.update(repr((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)).encode())
        if os.path.isdir(p) and not os.path.islink(p):
            with os.scandir(p) as entries:
                for entry in entries:
                    visit(entry.path)

    visit(path)
    return digest.digest()


def _checked(blocks, path, stamp):
    yield from blocks
    if _stamp(path) != stamp:
        raise ValueError("source changed during staging")


def _array(source, output, array, block_rows, stamp, origin):
    if len(array.shape) != 2 or np.dtype(array.dtype).newbyteorder("<") != np.dtype("<f4"):
        raise ValueError("expected a two-dimensional float32 array")
    rows, dim = array.shape
    step = _size(dim, block_rows)
    # Align to complete row chunks where possible. Also handle column chunks,
    # odd tails, non-native byte order and Fortran-ordered decoded arrays.
    if array.chunks and array.chunks[0] <= step:
        step -= step % array.chunks[0]

    def blocks():
        for start in range(0, rows, step):
            stop = min(rows, start + step)
            data = array[start:stop, :]
            if data.shape != (stop-start, dim):
                raise ValueError("short array read")
            yield np.ascontiguousarray(data, dtype="<f4")

    return _stage_rows(output, _checked(blocks(), source, stamp), dim, rows,
                       dict(origin, path=str(source)))


_zarr_open_lock = Lock()


def stage_zarr(source, output, *, array="", block_rows=8192, use_zarrs=True) -> StagedRows:
    """Stage a local Zarr array or a named array inside a group, in row order.

    The default selects the Rust zarrs pipeline. Use use_zarrs=False for
    stores requiring the installed Zarr Python codec pipeline.
    """
    zarr = _dependency("zarr", "zarr")
    path = Path(source).resolve(strict=True)
    if Path(output).resolve().is_relative_to(path):
        raise ValueError("staging output must be outside the Zarr store")
    array = str(array).strip("/")
    if ".." in Path(array).parts:
        raise ValueError("array must be inside the Zarr store")
    stamp = _stamp(path / array)
    with _zarr_open_lock:
        if use_zarrs:
            _dependency("zarrs", "zarr")
            # Zarr binds its pipeline at open. Restore settings before scanning.
            with zarr.config.set({"codec_pipeline.path": "zarrs.ZarrsCodecPipeline",
                                  "codec_pipeline.strict": True}):
                data = zarr.open_array(path, path=array, mode="r")
        else:
            data = zarr.open_array(path, path=array, mode="r")
    return _array(path / array, output, data, block_rows, stamp,
                  dict(format="zarr", array=array))


def stage_hdf5(source, output, *, dataset="vectors", block_rows=8192) -> StagedRows:
    """Stage one dense FP32 dataset from a local read-only HDF5 file."""
    h5py = _dependency("h5py", "hdf5")
    path = Path(source).resolve(strict=True)
    stamp = _stamp(path)
    with h5py.File(path, "r") as store:
        data = store[dataset]
        if not isinstance(data, h5py.Dataset) or data.shape is None:
            raise ValueError("expected an HDF5 dataset")
        return _array(path, output, data, block_rows, stamp,
                      dict(format="hdf5", dataset=data.name))


def _width(pa, schema, column):
    pos = schema.get_field_index(column)
    if pos < 0:
        raise ValueError(f"missing or ambiguous vector column {column!r}")
    dtype = schema.field(pos).type
    if not pa.types.is_fixed_size_list(dtype) or dtype.value_type != pa.float32():
        raise ValueError("expected a fixed-size list of float32 vectors")
    return dtype.list_size


def _vectors(batches, column, dim, step):
    for batch in batches:
        vectors = batch.column(column)
        for start in range(0, len(vectors), step):
            piece = vectors.slice(start, step)
            if piece.null_count:
                raise ValueError("null vector in source")
            # values includes the unsliced parent's values. Apply the row
            # offset explicitly so sliced tables and batches retain their IDs.
            data = piece.values.slice(piece.offset * dim, len(piece) * dim)
            if data.null_count:
                raise ValueError("null element in vector")
            flat = data.to_numpy(zero_copy_only=True)
            yield flat.reshape(len(piece), dim)


@contextmanager
def _ipc(pa, path, column):
    # A whole-file mapping can retain every page after a sequential scan.
    # Use a file descriptor and project the vector field at the IPC reader.
    with pa.OSFile(str(path), "rb") as f:
        is_file = f.read(6) == b"ARROW1"
        f.seek(0)
        if is_file:
            schema = pa.ipc.open_file(f).schema
        else:
            schema = pa.ipc.read_schema(f)
        dim = _width(pa, schema, column)
        opts = pa.ipc.IpcReadOptions(included_fields=[schema.get_field_index(column)])
        f.seek(0)
        if is_file:
            file = pa.ipc.open_file(f, options=opts)
            yield dim, (file.get_batch(i) for i in range(file.num_record_batches))
        else:
            with pa.ipc.open_stream(f, options=opts) as stream:
                yield dim, stream


def stage_arrow(source, output, *, column="vector", block_rows=8192) -> StagedRows:
    """Stage an Arrow IPC file/stream, Table, RecordBatch or RecordBatchReader."""
    pa = _dependency("pyarrow", "arrow")
    origin = dict(format="arrow", column=column)
    if isinstance(source, (pa.Table, pa.RecordBatch, pa.RecordBatchReader)):
        dim = _width(pa, source.schema, column)
        step = _size(dim, block_rows)
        if isinstance(source, pa.Table):
            batches = source.select([column]).to_reader(max_chunksize=step)
            rows = len(source)
        elif isinstance(source, pa.RecordBatch):
            batches, rows = [source], len(source)
        else:
            batches, rows = source, None
        return _stage_rows(output, _vectors(batches, column, dim, step), dim, rows, origin)

    path = Path(source).resolve(strict=True)
    stamp = _stamp(path)
    with _ipc(pa, path, column) as (dim, batches):
        blocks = _vectors(batches, column, dim, _size(dim, block_rows))
        return _stage_rows(output, _checked(blocks, path, stamp), dim, None,
                           dict(origin, path=str(path)))


def stage_parquet(source, output, *, column="vector", block_rows=8192) -> StagedRows:
    """Stage a local Parquet file in row-group order, projecting one column."""
    pa = _dependency("pyarrow", "arrow")
    pq = _dependency("pyarrow.parquet", "arrow")
    path = Path(source).resolve(strict=True)
    stamp = _stamp(path)
    with pq.ParquetFile(path, pre_buffer=False) as file:
        dim = _width(pa, file.schema_arrow, column)
        step = _size(dim, block_rows)
        batches = file.iter_batches(batch_size=step, columns=[column], use_threads=False)
        blocks = _vectors(batches, column, dim, step)
        return _stage_rows(output, _checked(blocks, path, stamp), dim, file.metadata.num_rows,
                           dict(format="parquet", path=str(path), column=column))


def stage_lance(source, output, *, column="vector", version=None, block_rows=8192) -> StagedRows:
    """Stage one local Lance version. IDs are live-row ordinals in scan order."""
    lance = _dependency("lance", "lance")
    pa = _dependency("pyarrow", "lance")
    path = Path(source).resolve(strict=True)
    dataset = lance.dataset(str(path), version=version)
    pinned = dataset.version
    dim = _width(pa, dataset.schema, column)
    step = _size(dim, block_rows)
    batches = dataset.to_batches(columns=[column], batch_size=step, scan_in_order=True,
                                 batch_readahead=1, fragment_readahead=1, io_buffer_size=32 << 20)
    return _stage_rows(output, _vectors(batches, column, dim, step), dim, dataset.count_rows(),
                       dict(format="lance", path=str(path), column=column, version=str(pinned)))
