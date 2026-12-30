"""D2. Exchange routed vectors and candidate ranges through scheduler refs."""
from __future__ import annotations

from collections import deque
from contextlib import closing
from hashlib import sha256
from itertools import chain
from operator import getitem
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import NamedTuple
from zlib import crc32

import numpy as np

from .distributed import _aligned, _blocks, _compute, _dask_chunks, _ray_column
from .rinnd_ooc import (
    StagedRows, _MergeWriter, _RoutingPlan, _stage_rows, _worker_merge, _worker_route, partition,
)


class _GraphSettings(NamedTuple):
    k: int
    width: int
    seed: int
    exact: bool
    threads: int
    size: int
    total: int
    step: int
    compact: bool


def _project(block, column):
    # Decode only the embedding column, on the Ray Data worker.
    from ray.data.block import BlockAccessor
    vectors = BlockAccessor.for_block(block).to_numpy(columns=[column])[column]
    return _ray_column(vectors)


def _route(values, model, start, digest, spill, metric, threads, layout):
    values = _aligned(values)
    if sha256(values).digest() != digest:
        raise ValueError("input block changed after staging")
    centers, offsets = model
    normalized, labels = _worker_route(values, _aligned(centers), _aligned(offsets),
                                       spill, metric, threads)
    # A stable sort preserves ascending global IDs within each destination.
    order = np.argsort(labels.ravel(), kind="stable") // spill
    counts = np.bincount(labels.ravel(), minlength=len(offsets))
    if layout != "eager":
        # Keep one block and compact offsets until the last destination runs.
        # Ray can reuse the original object when normalization is unnecessary.
        dtype = np.min_scalar_type(len(values) - 1)
        cuts = np.empty(len(counts) + 1, dtype=np.int64)
        cuts[0] = 0
        np.cumsum(counts, out=cuts[1:])
        keep = None if layout == "local" and metric != "cosine" else normalized
        return labels, (start, order.astype(dtype), cuts, keep)
    streams = []
    pos = 0
    for size in counts:
        take = order[pos:pos + size]
        streams.append((start + take, normalized[take]))
        pos += size
    return (labels, *streams)


def _receipt(rows, ids, ds):
    return len(rows), crc32(rows.ravel()), crc32(ids.ravel()), crc32(ds.ravel())


def _select(block, shard):
    """Project just the active shard on the worker holding this block."""
    start, order, cuts, values = block
    take = order[cuts[shard]:cuts[shard+1]].astype(np.int64)
    return start + take, values[take]


def _split(data, routed, late):
    """Separate rows consumed by the first wave from rows needed later."""
    start, order, cuts, normalized = routed
    if normalized is not None:
        data = normalized
    live = np.zeros(len(data), dtype=bool)
    for j in late:
        live[order[cuts[j]:cuts[j+1]]] = True
    # A negative location identifies a row in the independently releasable part.
    position = np.empty(len(data), dtype=np.int32 if len(data) <= 2**31 else np.int64)
    count = live.sum()
    position[live] = np.arange(count)
    position[~live] = ~np.arange(len(data) - count)
    return data[~live], (start, order, cuts, data[live], position)


def _gather_ray(settings, shard, dim, blocks):
    """Pull nested refs one at a time on the same Ray node, into final storage."""
    import ray
    size = settings.size
    rows = np.empty(size, dtype=np.int64)
    values = np.empty((size, dim), dtype=np.float32)
    pos = 0
    for data_ref, route_ref in blocks:
        start, order, cuts, normalized, *packed = ray.get(route_ref)
        take = order[cuts[shard]:cuts[shard+1]].astype(np.intp)
        if len(take):
            block = ray.get(data_ref) if normalized is None else normalized
            end = pos + len(take)
            rows[pos:end] = start + take
            if packed:
                locations = packed[0][take]
                early = locations < 0
                values[pos:end][~early] = block[locations[~early]]
                if early.any():
                    values[pos:end][early] = ray.get(data_ref)[~locations[early]]
            else:
                # Sorted offsets. Check bounds before using the unbuffered take.
                if take[-1] >= len(block):
                    raise ValueError("routed offset exceeds block size")
                np.take(block, take, axis=0, out=values[pos:end], mode="clip")
            pos = end
            del block
        del normalized, order, cuts
    if pos != size:
        raise ValueError("wrong number of gathered rows")
    return _graph(settings, rows, values)


def _build(settings, *blocks):
    rows = np.concatenate([b[0] for b in blocks])
    values = np.concatenate([b[1] for b in blocks])
    return _graph(settings, rows, values)


def _graph(settings, rows, values):
    k, width, seed, exact, threads, size, total, step, compact = settings
    if (len(rows) != size or (size and (rows[0] < 0 or rows[-1] >= total))
            or np.any(rows[1:] <= rows[:-1])):
        raise ValueError("shuffled row order or count changed")
    if len(values) != size:
        raise ValueError("wrong number of vectors in shard")
    idx, ds, info = _compute(values, k, width, seed, exact, threads)
    del values
    # Remap local indices, retaining -1 padding for short shards.
    lookup = np.append(rows, np.int64(-1))
    neighbors = lookup[idx]
    receipt = _receipt(rows, neighbors, ds)
    if compact and total <= 2**31:
        # The canonical checksums, B3 merge and files always use int64.
        rows = rows.astype(np.int32)
        neighbors = neighbors.astype(np.int32)
    cuts = np.searchsorted(rows, np.arange(step, total, step, dtype=np.int64))
    pieces = []
    first = 0
    for end in chain(cuts, (size,)):
        pieces.append((rows[first:end], neighbors[first:end], ds[first:end]))
        first = end
    return ((receipt, info), *pieces)


def _merge(settings, *pieces):
    rows, start, count, spill, threads = settings
    sources = np.concatenate([p[0] for p in pieces], dtype=np.int64)
    if len(sources) != count * spill:
        raise ValueError("incomplete candidate range")
    ids = np.concatenate([p[1] for p in pieces], dtype=np.int64)
    ds = np.concatenate([p[2] for p in pieces])
    result = _worker_merge(rows, start, count, threads, sources, ids, ds)
    checks = []
    offset = 0
    for source, _, _ in pieces:
        part = slice(offset, offset + len(source))
        checks.append(_receipt(sources[part], ids[part], ds[part]))
        offset += len(source)
    return (*result, checks)


class _Exchange:
    """Keep arrays on the producer until a downstream worker requests them."""
    def __init__(self, scheduler, client, threads, retries, limit):
        self.scheduler = scheduler
        self.client = client
        self.threads = threads
        self.retries = retries
        self.slots = scheduler.slots[:limit]
        self.limit = len(self.slots)
        if client is None:
            self.ray = scheduler.ray
            functions = (_project, _route, _select, _build, _gather_ray, _split, _merge)
            self.remote = {f: self.ray.remote(f) for f in functions}

    def layout(self, requested, shape, spill, k, external_refs):
        """Choose transport and whether to repack Ray input for early release."""
        if requested == "eager" or spill == 1:
            return "eager", False
        if self.client is not None:
            return "project", False
        nodes = [n for n in self.ray.nodes() if n["Alive"]]
        capacity = sum(n["Resources"].get("object_store_memory", 0) for n in nodes)
        rows, dim = shape
        vectors = rows * dim * 4
        # Leave headroom for Ray Data and active tasks. Repeatedly restoring
        # the same oversized input for every shard can cost more than overlap.
        budget = capacity * 3 // 4
        if requested == "auto" and vectors > budget:
            return "eager", False
        if len(nodes) != 1:
            # Keep shard projection upstream instead of pulling entire blocks.
            return "project", False
        id_bytes = 4 if rows <= 2**31 else 8
        candidates = rows * spill * (id_bytes + k * (id_bytes + 4))
        # Caller-owned refs can outlive the build, so copying those blocks
        # cannot release the originals. Forced gather skips repacking too.
        split = requested == "auto" and not external_refs and vectors + candidates > budget
        return "local", split

    def put(self, obj):
        if self.client is None:
            return self.ray.put(obj)
        return self.client.scatter([obj], hash=False, direct=True)[0]

    def submit(self, slot, function, count, *args):
        if self.client is None:
            return self.remote[function].options(
                num_cpus=1 if function is _select else self.threads,
                num_returns=count, max_retries=self.retries,
                retry_exceptions=True).remote(*args)
        options = dict(workers=[slot], pure=False, retries=self.retries)
        task = self.client.submit(function, *args, **options)
        if count == 1:
            return task
        # Project each piece where it was produced. A consumer depends only
        # on its own piece, never on the complete tuple of outgoing arrays.
        return [self.client.submit(getitem, task, i, **options) for i in range(count)]

    def ordered(self, inputs, submit):
        queue = deque()
        for i, item in enumerate(inputs):
            slot = self.slots[i % self.limit]
            queue.append((item, submit(slot, item)))
            if len(queue) == self.limit:
                yield queue.popleft()
        yield from queue

    def get(self, ref):
        return self.scheduler.result(ref)


def _source(data, dest, exchange, column, block_rows, traffic):
    """Stage in stream order and retain the exact task outputs for routing."""
    refs = deque()
    if isinstance(data, StagedRows):
        from .sources import _size

        rows, dim = data.shape
        block_rows = _size(dim, block_rows)
        with open(data.path, "rb") as f:
            for first in range(0, rows, block_rows):
                n = min(block_rows, rows-first)
                block = np.fromfile(f, "<f4", count=n*dim).reshape(n, dim)
                refs.append((exchange.put(block), first, sha256(block).digest()))
                traffic["stage_out"] += block.nbytes
        return data, refs

    rows = dim = None
    if exchange.client is not None:
        rows, dim, array, chunks = _dask_chunks(data, exchange.limit, exchange.retries, block_rows)
        origin = {"format": "dask"}

        def scheduled():
            for i in range(0, len(chunks), exchange.limit):
                tasks = list(chunks[i:i + exchange.limit])
                futures = exchange.client.compute(tasks, retries=exchange.retries)
                for j, future in enumerate(futures, i):
                    yield future, array.chunks[0][j]
    else:
        ray = exchange.ray
        origin = {"format": "ray"}
        if isinstance(data, (tuple, list)):
            if column is not None or not all(isinstance(r, ray.ObjectRef) for r in data):
                raise ValueError("expected ordered Ray ObjectRefs to float32 matrices")

            def scheduled():
                for ref in data:
                    yield ref, None
        else:
            column = "data" if column is None else column
            origin["column"] = column
            view = ray.data.Dataset.copy(data, _deep_copy=True)
            view.context.execution_options.preserve_order = True

            def scheduled():
                chunks = (entry.ref for bundle in view.iter_internal_ref_bundles()
                          for entry in bundle.blocks)
                for _, ref in exchange.ordered(chunks, lambda slot, r: exchange.submit(
                        slot, _project, 1, r, column)):
                    yield ref, None

    def ordered():
        start = 0
        for ref, declared in scheduled():
            block = exchange.get(ref)
            if declared is not None and np.isfinite(declared) and len(block) != declared:
                raise ValueError("Dask chunk length differs from declared shape")
            yield from _blocks(block, block_rows, dim)
            if len(block):
                refs.append((ref, start, sha256(_aligned(block)).digest()))
                start += len(block)
                traffic["stage_in"] += block.nbytes
            del block

    with closing(ordered()) as stream:
        first = next(stream, None)
        if first is None:
            raise ValueError("empty scheduled input")
        dim = first.shape[1]
        blocks = chain((first,), stream)
        del first
        return _stage_rows(dest, blocks, dim, rows, origin), refs


def _partition(exchange, source, refs, work, settings, traffic, layout):
    metric, spill = settings["metric"], settings["spill"]
    plan = _RoutingPlan(source, **settings)
    centers, offsets = plan.model()
    model = exchange.put((centers, offsets))
    traffic["router_out"] = centers.nbytes + offsets.nbytes
    inputs = [[] for _ in offsets] if layout == "eager" else []
    returns = len(offsets)+1 if layout == "eager" else 2

    def submit(slot, item):
        ref, start, digest = item
        result = exchange.submit(slot, _route, returns, ref, model, start,
                                 digest, spill, metric, exchange.threads, layout)
        return slot, result

    # Spool labels in order, so native B1 can enforce the cap and publish
    # its usual checked ID lists without retaining all labels in Python.
    with NamedTemporaryFile(dir=work) as stream:
        # Retire input refs as we go. Otherwise the scheduler has to retain
        # the entire source even after its overlapping copies have been made.
        ordered = (refs.popleft() for _ in range(len(refs)))
        for (ref, start, digest), (slot, result) in exchange.ordered(ordered, submit):
            metadata, *parts = result
            labels = exchange.get(metadata)
            if (stream.tell() != start * spill * 4 or labels.dtype != np.uint32
                    or labels.ndim != 2 or labels.shape[1] != spill):
                raise ValueError("wrong routed label block")
            stream.write(_aligned(labels))
            traffic["labels_in"] += labels.nbytes
            traffic["digests_out"] += len(digest)
            if layout == "eager":
                for group, piece in zip(inputs, parts, strict=True):
                    group.append(piece)
            elif layout == "local":
                inputs.append((ref if metric != "cosine" else None, parts[0]))
            else:
                inputs.append((slot, parts[0]))
        stream.flush()
        sizes = plan.publish(work / "partition", stream.name)
    return sizes, inputs


def _split_inputs(exchange, inputs, todo, sizes, spill):
    # Limit the first group to 40% of memberships so it finishes before
    # most candidate arrays accumulate. Each row belongs to spill shards.
    cumulative = np.cumsum([sizes[j] for j in reversed(todo)])
    count = int(np.searchsorted(cumulative, cumulative[-1] * 0.40))
    if count < spill:
        return 0
    later = todo[:-count]

    def pack(slot, i):
        return exchange.submit(slot, _split, 2, *inputs[i], later)

    for i, packed in exchange.ordered(range(len(inputs)), pack):
        # Bound concurrent copies without fetching the results on the driver.
        exchange.ray.wait(packed, num_returns=2, fetch_local=False)
        inputs[i] = tuple(packed)
    return count


def _graphs(exchange, inputs, sizes, shape, graph, seed, step, progress, layout, split, spill):
    rows, dim = shape
    k, width, threshold, threads = graph
    ranges = (rows + step - 1) // step
    outputs = [None] * len(sizes)
    checks = [None] * len(sizes)
    tasks = []
    pending = {}
    slots = exchange.slots.copy()
    todo = sorted(range(len(sizes)), key=sizes.__getitem__)
    split_after = _split_inputs(exchange, inputs, todo, sizes, spill) if split else 0
    release_at = len(todo) - split_after if split_after else None

    while todo or pending:
        while todo and slots:
            if len(todo) == release_at:
                # Submitted tasks retain their own refs until completion.
                inputs[:] = [(None, block) for _, block in inputs]
            j, slot = todo.pop(), slots.pop()
            settings = _GraphSettings(
                k, width, (seed+j) % (1 << 64), sizes[j] <= max(threshold, width+1),
                threads, sizes[j], rows, step, layout != "eager")
            if layout == "local":
                task = exchange.submit(slot, _gather_ray, 1+ranges, settings, j, dim, inputs)
            else:
                if layout == "project":
                    blocks = [exchange.submit(owner, _select, 1, ref, j) for owner, ref in inputs]
                else:
                    blocks = inputs[j]
                    inputs[j] = None
                task = exchange.submit(slot, _build, 1+ranges, settings, *blocks)
                del blocks
            ready, *pieces = task
            outputs[j] = pieces
            pending[ready] = (j, slot)
            if exchange.client is not None:
                exchange.scheduler.completed.add(ready)
        ready = exchange.scheduler.wait(pending)
        j, slot = pending.pop(ready)
        slots.append(slot)
        checks[j], info = exchange.get(ready)
        tasks.append(dict(info, shard=j))
        if progress is not None:
            progress(len(tasks), len(sizes))
    return outputs, checks, tasks, split_after


def _publish(exchange, work, source, graph, checks, outputs, step, spill, traffic, progress):
    rows = len(source)
    # Each receipt has a u64 row count and three CRC32 values.
    traffic["receipts_in"] = len(checks)*20
    with closing(_MergeWriter(work / "partition", work / "global", source.data_sha256,
                              *graph, checks)) as writer:
        resumed = writer.written()
        if resumed != rows and resumed % step:
            raise ValueError("reuse merge_rows when resuming a partial merge")

        def submit(slot, start):
            pos = start // step
            pieces = [shard[pos] for shard in outputs]
            for shard in outputs:
                shard[pos] = None
            settings = (rows, start, min(step, rows-start), spill, exchange.threads)
            return exchange.submit(slot, _merge, 1, settings, *pieces)

        starts = range(resumed, rows, step)
        for start, ref in exchange.ordered(starts, submit):
            ids, ds, parts = exchange.get(ref)
            if ids.shape != (min(step, rows-start), graph[0]):
                raise ValueError("wrong merge worker output shape")
            writer.append(start, _aligned(ids), _aligned(ds), parts)
            traffic["merged_in"] += ids.nbytes + ds.nbytes
            traffic["receipts_in"] += len(parts)*20
            del ids, ds
            if progress is not None:
                progress(writer.written(), rows)
        return resumed, len(starts)


def shuffle(data, work, scheduler, client, column, block_rows, limit, retries, threads,
            options, k, width, threshold, step, progress, merge_progress, shuffle_layout):
    width = 2*k if width is None else width
    if step < 1 or block_rows < 1 or not 0 < k <= width < 2**31-1 or threshold < 0:
        raise ValueError("invalid block size, merge_rows, graph width or threshold")
    graph = (k, width, threshold, threads)
    spill, seed, budget = options["spill"], options["seed"], options["memory_budget_bytes"]
    if spill < 1:
        raise ValueError("spill must be positive")
    exchange = _Exchange(scheduler, client, threads, retries, limit)
    seconds = {}
    traffic = dict(stage_in=0, stage_out=0, digests_out=0, labels_in=0, merged_in=0)
    start = perf_counter()
    work.mkdir(exist_ok=True, parents=True)
    complete = _MergeWriter.completed(work / "global")
    if complete is not None and isinstance(data, StagedRows):
        source, refs = data, []
    else:
        source, refs = _source(data, work / "source", exchange, column, block_rows, traffic)
    seconds["stage"] = perf_counter() - start
    if k >= len(source):
        raise ValueError("n_neighbors must be smaller than the dataset")
    # Limit each worker's input/output arrays and the Rust copies of the
    # candidate streams. Scheduler-managed objects have a separate budget.
    step = min(step, len(source), budget // (spill*(24*k+16) + 12*k))
    if step < 1:
        raise ValueError("insufficient merge workspace")
    start = perf_counter()
    if complete is not None:
        del refs
        partition(source, work / "partition", ids_only=True, **options)
        seconds.update(partition=perf_counter()-start, shards=0.)
        start = perf_counter()
        with closing(_MergeWriter(work / "partition", work / "global", source.data_sha256,
                                  *graph, complete)) as writer:
            if writer.written() != len(source):
                raise ValueError("merged graph changed during resume")
        seconds["merge"] = perf_counter()-start
        return source, dict(seconds=seconds, tasks=[], resumed_shards=len(complete),
                            shuffle_layout="reused", split_after_shards=0,
                            resumed_merge_rows=len(source), route_tasks=0, merge_tasks=0,
                            merge_rows=step, traffic_bytes=traffic)
    route_tasks = len(refs)
    external_refs = isinstance(data, (tuple, list)) and options["metric"] != "cosine"
    layout, split = exchange.layout(shuffle_layout, source.shape, spill, k, external_refs)
    sizes, inputs = _partition(exchange, source, refs, work, options, traffic, layout)
    del refs
    seconds["partition"] = perf_counter() - start
    start = perf_counter()
    outputs, checks, tasks, split_after = _graphs(
        exchange, inputs, sizes, source.shape, graph, seed, step, progress, layout, split, spill)
    del inputs
    seconds["shards"] = perf_counter() - start
    start = perf_counter()
    resumed, merges = _publish(exchange, work, source, graph, checks, outputs, step, spill,
                               traffic, merge_progress)
    seconds["merge"] = perf_counter() - start
    return source, dict(seconds=seconds, tasks=tasks, resumed_shards=0, shuffle_layout=layout,
                        split_after_shards=split_after, resumed_merge_rows=resumed,
                        route_tasks=route_tasks, merge_tasks=merges, merge_rows=step,
                        traffic_bytes=traffic)
