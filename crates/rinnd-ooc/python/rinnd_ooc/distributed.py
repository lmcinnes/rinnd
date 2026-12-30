"""Ordered, bounded input staging and coarse-grained distributed graph builds."""
from __future__ import annotations

from contextlib import closing
from itertools import chain
from operator import index as as_integer
import os
from pathlib import Path
import socket
from time import perf_counter

import numpy as np

from .rinnd_ooc import (
    StagedRows, _GraphJobs, _stage_rows, _worker_graph, merge_shard_graphs,
    partition, prepare_index,
)
from .sources import _dependency, _size


def _aligned(array):
    # Deserializing a Dask frame can produce contiguous but unaligned data.
    return np.require(array, requirements=["C", "A"])


def _blocks(array, block_rows, dim=None):
    if (not isinstance(array, np.ndarray) or array.ndim != 2
            or array.dtype != np.float32 or (dim is not None and array.shape[1] != dim)):
        raise ValueError("expected two-dimensional float32 blocks of consistent width")
    step = _size(array.shape[1], block_rows)
    for start in range(0, len(array), step):
        yield _aligned(array[start:start + step])


def _client(client):
    if client is None:
        client = _dependency("distributed", "dask").get_client()
    if client.asynchronous:
        raise ValueError("a synchronous Dask distributed Client is required")
    return client


def _dask_chunks(data, max_in_flight, retries, block_rows):
    da = _dependency("dask.array", "dask")
    if not isinstance(data, da.Array) or data.ndim != 2 or data.dtype != np.float32:
        raise ValueError("expected a two-dimensional float32 Dask Array")
    if max_in_flight < 1 or retries < 0 or not np.isfinite(data.shape[1]):
        raise ValueError("need a known width, positive max_in_flight and nonnegative retries")
    dim = int(data.shape[1])
    _size(dim, block_rows)
    rows = int(data.shape[0]) if np.isfinite(data.shape[0]) else None
    if data.numblocks[1] != 1:
        data = data.rechunk({1: -1})
    chunks = data.to_delayed().ravel()

    return rows, dim, data, chunks


def stage_dask(data, output, *, client=None, max_in_flight=2, retries=1, block_rows=8192):
    """Stream a Dask Array by row chunks. The caller owns the distributed Client."""
    client = _client(client)
    rows, dim, data, chunks = _dask_chunks(data, max_in_flight, retries, block_rows)

    def ordered():
        for start in range(0, len(chunks), max_in_flight):
            batch = list(chunks[start:start + max_in_flight])
            futures = client.compute(batch, retries=retries)
            try:
                for i, future in enumerate(futures, start):
                    chunk = future.result()
                    count = data.chunks[0][i]
                    if np.isfinite(count) and len(chunk) != count:
                        raise ValueError("Dask chunk length differs from declared shape")
                    yield from _blocks(chunk, block_rows, dim)
                    del chunk
            finally:
                for future in futures:
                    future.release()

    with closing(ordered()) as stream:
        return _stage_rows(output, stream, dim, rows, {"format": "dask"})


def _ray():
    ray = _dependency("ray", "ray")
    if not ray.is_initialized():
        raise RuntimeError("initialize the Ray runtime with ray.init() before building")
    return ray


def _ray_column(vectors):
    # Arrow list columns may decode as a 1-D array of NumPy rows.
    if vectors.ndim == 1 and vectors.dtype == object and len(vectors):
        if any(not isinstance(row, np.ndarray) or row.ndim != 1
               or row.dtype != np.float32 for row in vectors):
            raise ValueError("expected dense float32 vectors in the Ray column")
        vectors = np.stack(vectors)
    return vectors


def stage_ray(data, output, *, column=None, block_rows=8192):
    """Stream a Ray Dataset vector column or an ordered list/tuple of block refs."""
    ray = _ray()
    block_rows = as_integer(block_rows)
    if block_rows < 1:
        raise ValueError("block_rows must be positive")
    origin = {"format": "ray"}
    if isinstance(data, (list, tuple)):
        if column is not None or not all(isinstance(r, ray.ObjectRef) for r in data):
            raise ValueError("expected ordered Ray ObjectRefs to float32 matrices")

        def ordered():
            for ref in data:
                yield from _blocks(ray.get(ref), block_rows)
    elif isinstance(data, ray.data.Dataset):
        column = "data" if column is None else column
        origin["column"] = column
        # Ray Data can otherwise emit map results in completion order. Isolate
        # execution options so this scan doesn't change the caller's Dataset.
        view = ray.data.Dataset.copy(data, _deep_copy=True)
        view.context.execution_options.preserve_order = True

        def ordered():
            for batch in view.iter_batches(batch_size=block_rows, batch_format="numpy",
                                           prefetch_batches=1):
                if column not in batch:
                    raise ValueError(f"missing Ray vector column {column!r}")
                vectors = _ray_column(batch[column])
                yield from _blocks(vectors, block_rows)
    else:
        raise TypeError("expected a Ray Dataset or a list/tuple of Ray ObjectRefs")

    with closing(ordered()) as blocks:
        first = next(blocks, None)
        if first is None:
            raise ValueError("empty Ray input")
        dim = first.shape[1]

        stream = chain((first,), blocks)
        del first
        return _stage_rows(output, stream, dim, None, origin)


def _compute(values, k, width, seed, exact, threads):
    """Worker function. Inputs are immutable and retries have no side effects."""
    start = perf_counter()
    ids, distances = _worker_graph(_aligned(values), k, width, seed, exact, threads)
    stats = dict(host=socket.gethostname(), pid=os.getpid(), rows=len(values), exact=exact,
                 build_seconds=perf_counter() - start, input_bytes=values.nbytes,
                 result_bytes=ids.nbytes + distances.nbytes)
    return ids, distances, stats


class _Dask:
    def __init__(self, client, threads, retries):
        self.client = client
        self.retries = retries
        self.slots = [w for w, n in client.nthreads().items() if n >= threads]
        if not self.slots:
            raise ValueError("no Dask worker has enough threads for shard_threads")
        self.completed = _dependency("distributed", "dask").as_completed(loop=client.loop)

    def submit(self, values, *args):
        worker = self.slots.pop()
        # Scatter directly to a worker to avoid embedding large matrices in
        # the scheduler graph. Retain the input until the task has finished.
        source, = self.client.scatter([values], workers=[worker], hash=False, direct=True)
        try:
            future = self.client.submit(_compute, source, *args, workers=[worker],
                                        pure=False, retries=self.retries)
            self.completed.add(future)
        except BaseException:
            source.release()
            raise
        return future, (source, worker)

    def wait(self, pending):
        return next(self.completed)

    @staticmethod
    def result(future):
        return future.result()

    def release(self, future, context, cancel):
        source, worker = context
        self.slots.append(worker)
        future.release()
        source.release()


class _Ray:
    def __init__(self, threads, retries, limit):
        self.ray = _ray()
        capacity = sum(int(node["Resources"].get("CPU", 0) // threads)
                       for node in self.ray.nodes() if node["Alive"])
        if not capacity:
            raise ValueError("no Ray node has enough CPUs for shard_threads")
        self.slots = list(range(min(limit, capacity)))
        self.task = self.ray.remote(_compute).options(
            num_cpus=threads, max_retries=retries, retry_exceptions=True)

    def submit(self, values, *args):
        slot = self.slots.pop()
        ref = self.ray.put(values)
        return self.task.remote(ref, *args), (ref, slot)

    def wait(self, pending):
        ready, _ = self.ray.wait(list(pending), num_returns=1)
        return ready[0]

    def result(self, future):
        return self.ray.get(future)

    def release(self, future, context, cancel):
        if cancel:
            self.ray.cancel(future)
        self.slots.append(context[1])


def _schedule(jobs, total, scheduler, limit, k, width, threads, progress):
    todo = jobs.pending()
    resumed = total - len(todo)
    todo.reverse()
    pending, tasks = {}, []
    try:
        while todo or pending:
            while todo and scheduler.slots and len(pending) < limit:
                j = todo.pop()
                values, seed, exact = jobs.load(j)
                future, hold = scheduler.submit(values, k, width, seed, exact, threads)
                pending[future] = (j, hold)
                del values, hold
            future = scheduler.wait(pending)
            j, hold = pending.pop(future)
            try:
                ids, distances, info = scheduler.result(future)
                jobs.commit(j, _aligned(ids), _aligned(distances))
                del ids, distances
            finally:
                scheduler.release(future, hold, False)
                del future, hold
            tasks.append(dict(info, shard=j))
            if progress is not None:
                progress(resumed + len(tasks), total)
    finally:
        for future, (_, hold) in pending.items():
            scheduler.release(future, hold, True)
    return tasks, resumed


def build_distributed(
    data, work, output, *, client=None, column=None, max_in_flight=2, retries=1,
    strategy="coordinator", shuffle_layout="auto", merge_rows=32768, merge_progress=None,
    block_rows=8192, threads=4, shard_threads=1, metric="sqeuclidean",
    n_clusters=None, cap_rows=None, cap_headroom=0.1, spill=3, sample_size=1_000_000,
    epochs=2, seed=42, n_neighbors=30, build_width=None, brute_force_threshold=4096,
    quantization="sq4", unit_cosine=False, routing_sample_size=65536,
    row_order="original", memory_budget_bytes=536870912, progress=None,
):
    """Build a standalone global index from scheduled input.

    Pass a Dask Array and synchronous Client, a Ray Dataset or ordered Ray
    block refs. With StagedRows, pass client for Dask or omit it for Ray.
    Work and output are coordinator-local. The default strategy checkpoints
    every shard. strategy="shuffle" routes and merges on workers, checkpointing
    merged ranges. Its progress callback reports completed, ephemeral shards.
    With overlap, shuffle_layout="auto" gathers active shards when practical.
    "eager" materializes every destination, while "gather" forces on-demand
    selection without the optional single-node Ray repacking pass.
    merge_progress(written, rows) reports durable shuffle checkpoints.
    Each worker needs room for a complete shard plus native graph scratch.
    progress(done, total) runs after each new shard.
    """
    max_in_flight, retries = as_integer(max_in_flight), as_integer(retries)
    shard_threads = as_integer(shard_threads)
    if max_in_flight < 1 or retries < 0 or not 1 <= shard_threads <= 256:
        raise ValueError("invalid max_in_flight, retries or shard_threads")
    work = Path(work)
    staged = isinstance(data, StagedRows)
    use_dask = client is not None or hasattr(data, "__dask_graph__")
    if column is not None and (staged or use_dask):
        raise ValueError("column applies only to a Ray Dataset")
    if use_dask:
        client = _client(client)
        scheduler = _Dask(client, shard_threads, retries)
    else:
        if not (staged or isinstance(data, (list, tuple))
                or type(data).__module__.startswith("ray.")):
            raise TypeError("expected a Dask Array, Ray Dataset, Ray block refs or StagedRows")
        scheduler = _Ray(shard_threads, retries, max_in_flight)
    if n_clusters is None and cap_rows is None:
        raise ValueError("provide n_clusters or a positive cap_rows")
    if (quantization not in ("sq4", "sq8", "pq32", "pq64", "pq96")
            or row_order not in ("original", "neighbor_chain")):
        raise ValueError("invalid quantization or row_order")
    options = dict(metric=metric, n_clusters=n_clusters, cap_rows=cap_rows,
                   cap_headroom=cap_headroom, spill=spill, sample_size=sample_size,
                   epochs=epochs, seed=seed, memory_budget_bytes=memory_budget_bytes,
                   threads=threads)
    if shuffle_layout not in ("auto", "gather", "eager"):
        raise ValueError("shuffle_layout must be auto, gather or eager")
    if strategy == "shuffle":
        from .shuffle import shuffle
        source, report = shuffle(
            data, work, scheduler, client, column, block_rows, max_in_flight, retries,
            shard_threads, options,
            n_neighbors, build_width, brute_force_threshold, as_integer(merge_rows),
            progress, merge_progress, shuffle_layout)
    elif strategy == "coordinator":
        if shuffle_layout != "auto":
            raise ValueError("shuffle_layout requires strategy='shuffle'")
        if merge_progress is not None:
            raise ValueError("merge_progress requires strategy='shuffle'")
        source, report = _coordinator(
            data, work, scheduler, client, column, block_rows, max_in_flight, retries,
            shard_threads, options, n_neighbors, build_width, brute_force_threshold, progress)
    else:
        raise ValueError("strategy must be 'coordinator' or 'shuffle'")
    start = perf_counter()
    report["index"] = prepare_index(source, work / "global", output, quantization=quantization,
                                    unit_cosine=unit_cosine, threads=threads, row_order=row_order,
                                    routing_sample_size=routing_sample_size,
                                    memory_budget_bytes=memory_budget_bytes)
    report["seconds"]["prepare"] = perf_counter() - start
    return report


def _coordinator(data, work, scheduler, client, column, block_rows, max_in_flight, retries,
                 shard_threads, options, n_neighbors, build_width, brute_force_threshold, progress):
    part, graphs, merged = work / "partition", work / "graphs", work / "global"
    seconds = {}
    start = perf_counter()
    if isinstance(data, StagedRows):
        source = data
    elif client is not None:
        source = stage_dask(data, work / "source", client=client, block_rows=block_rows,
                            max_in_flight=max_in_flight, retries=retries)
    else:
        source = stage_ray(data, work / "source", column=column, block_rows=block_rows)
    seconds["stage"] = perf_counter() - start
    start = perf_counter()
    info = partition(source, part, ids_only=True, **options)
    seconds["partition"] = perf_counter() - start
    start = perf_counter()
    width = 2 * n_neighbors if build_width is None else build_width
    with closing(_GraphJobs(part, graphs, source, n_neighbors, width,
                            brute_force_threshold, shard_threads)) as jobs:
        tasks, resumed = _schedule(jobs, len(info["cluster_sizes"]), scheduler, max_in_flight,
                                   n_neighbors, width, shard_threads, progress)
    seconds["shards"] = perf_counter() - start
    start = perf_counter()
    merge_shard_graphs(part, graphs, merged, threads=options["threads"],
                       memory_budget_bytes=min(options["memory_budget_bytes"], 64 << 20))
    seconds["merge"] = perf_counter() - start
    return source, dict(seconds=seconds, tasks=tasks, resumed_shards=resumed)
