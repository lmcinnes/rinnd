"""Build CCNews with the local builder or independent Dask/Ray processes."""
import argparse
from contextlib import contextmanager, ExitStack
import filecmp
import hashlib
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter

import numpy as np
import psutil

import rinnd_ooc as ooc

DIM = 768
PARTITION = dict(n_clusters=16, cap_rows=130000, sample_size=100000, spill=3)
PREPARE = dict(unit_cosine=True, threads=8)


@contextmanager
def measure_memory(include_children):
    stop, process = Event(), psutil.Process()
    peaks = {"driver": 0, "tree": 0, "largest_child": 0}

    def sample():
        while not stop.is_set():
            driver = total = process.memory_info().rss
            for child in process.children(recursive=True) if include_children else ():
                try:
                    rss = child.memory_info().rss
                    total += rss
                    peaks["largest_child"] = max(peaks["largest_child"], rss)
                except psutil.Error:
                    pass
            peaks["driver"] = max(peaks["driver"], driver)
            peaks["tree"] = max(peaks["tree"], total)
            stop.wait(0.2)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield peaks
    finally:
        stop.set()
        thread.join()


def worker_spill(dask_worker):
    # spilled_total is current occupancy, not cumulative I/O.
    metrics = dask_worker.data.cumulative_metrics
    return {op: int(metrics.get(("disk-" + op, "bytes"), 0)) for op in ("read", "write")}


def spill_meter(engine, kwargs):
    """Scheduler-reported logical spill writes/restores, excluding index I/O."""
    if engine == "ray":
        # Same byte counters as Ray's CLI, without rounding to MiB.
        from ray._private.internal_api import get_memory_info_reply, get_state_from_address
        state = get_state_from_address()

        def sample():
            stats = get_memory_info_reply(state).store_stats
            return dict(write=stats.spilled_bytes_total, read=stats.restored_bytes_total)
    elif engine == "dask":
        def sample():
            workers = kwargs["client"].run(worker_spill)
            return {op: sum(w[op] for w in workers.values()) for op in ("read", "write")}
    else:
        raise ValueError("spill counters require a scheduler")
    before = sample()

    def delta():
        return {op: n - before[op] for op, n in sample().items()}
    return delta


def read_block(path, start, rows):
    return np.fromfile(path, dtype="<f4", count=rows * DIM,
                       offset=start * DIM * 4).reshape(rows, DIM)


def ray_block(batch, *, path, rows, chunk):
    start = int(batch["id"][0]) * chunk
    return {"vector": read_block(path, start, min(chunk, rows - start))}


def scheduled_input(stack, engine, path, rows, chunk, jobs):
    if engine == "dask":
        import dask
        import dask.array as da
        from distributed import Client, LocalCluster
        cluster = stack.enter_context(LocalCluster(
            host="127.0.0.1", dashboard_address=None, processes=True, n_workers=jobs,
            threads_per_worker=8 // jobs, memory_limit="8GiB"))
        client = stack.enter_context(Client(cluster))
        tasks = []
        for start in range(0, rows, chunk):
            size = min(chunk, rows - start)
            block = dask.delayed(read_block)(path, start, size)
            tasks.append(da.from_delayed(block, shape=(size, DIM), dtype=np.float32))
        return da.concatenate(tasks), dict(client=client), dask.__version__

    import ray
    ray.init(num_cpus=8, include_dashboard=False, object_store_memory=2 << 30,
             _node_ip_address="127.0.0.1")
    stack.callback(ray.shutdown)
    blocks = (rows + chunk - 1) // chunk
    data = ray.data.range(blocks, override_num_blocks=blocks).map_batches(
        ray_block, batch_size=1, batch_format="numpy", num_cpus=1,
        fn_kwargs=dict(path=path, rows=rows, chunk=chunk))
    return data, dict(column="vector"), ray.__version__


def local(src, work, out, shard_threads):
    seconds = dict(stage=0.)
    part, graphs, merged = work / "partition", work / "graphs", work / "global"
    t = perf_counter()
    ooc.partition(src, part, dim=DIM, threads=8, ids_only=True, **PARTITION)
    seconds["partition"] = perf_counter() - t
    t = perf_counter()
    ooc.build_shard_graphs(part, graphs, source=src, dim=DIM, threads=shard_threads)
    seconds["shards"] = perf_counter() - t
    t = perf_counter()
    ooc.merge_shard_graphs(part, graphs, merged, threads=8)
    seconds["merge"] = perf_counter() - t
    t = perf_counter()
    ooc.prepare_index(src, merged, out, dim=DIM, **PREPARE)
    seconds["prepare"] = perf_counter() - t
    return dict(seconds=seconds, tasks=[])


def verify(fixture, out, bits):
    queries = np.fromfile(fixture / "queries.f32", "<f4").reshape(-1, DIM)[300:]
    truth = np.fromfile(fixture / "truth.i32", "<i4").reshape(-1, 10)[300:]
    with ooc.GlobalIndex.open(out, verify=True, mmap_rows=True) as index:
        ids, _ = index.query(queries, candidate_width=16, epsilon=.115 if bits == 4 else .08,
                             rerank_width=12 if bits == 4 else 10)
        hits = int((ids[:, :, None] == truth[:, None, :]).any(2).sum())
    return dict(hits=hits, total=truth.size, recall=hits / truth.size,
                ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest())


def check_exports(root, reference):
    """Compare against a local control with the same threads per shard."""
    for directory in ("work/global", "sq4/index", "sq8/index"):
        left, right = root / directory, reference / directory
        comparison = filecmp.dircmp(left, right, ignore=[])
        if comparison.left_only or comparison.right_only or comparison.common_funny:
            raise ValueError(f"export layout mismatch under {directory}")
        for name in comparison.common_files:
            if not filecmp.cmp(left / name, right / name, shallow=False):
                raise ValueError(f"export mismatch in {left / name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["local", "dask", "ray"])
    parser.add_argument("root", type=Path, help="fresh directory for this run")
    parser.add_argument("--fixture", type=Path, default=Path(".data/ooc-ccnews"))
    parser.add_argument("--chunk", type=int, default=8192)
    parser.add_argument("--jobs", type=int, default=2, choices=[1, 2, 4, 8])
    parser.add_argument("--shuffle", action="store_true", help="D2 worker routing and merge")
    parser.add_argument("--shuffle-layout", choices=["auto", "gather", "eager"], default="auto")
    parser.add_argument("--spill-stats", action="store_true", help="read scheduler spill counters")
    parser.add_argument("--merge-rows", type=int, default=32768)
    parser.add_argument("--local-shard-threads", type=int, default=8,
                        help="match distributed per-shard threads for a graph parity control")
    parser.add_argument("--check-against", type=Path,
                        help="compare both indexes and the merged graph to another run")
    a = parser.parse_args()
    if a.shuffle and a.engine == "local":
        parser.error("--shuffle needs dask or ray")
    if a.shuffle_layout != "auto" and not a.shuffle:
        parser.error("--shuffle-layout needs --shuffle")
    a.root.mkdir(parents=True, exist_ok=False)
    work, out = a.root / "work", a.root / "sq4"
    src = (a.fixture / "train.f32").resolve()
    rows = src.stat().st_size // (4 * DIM)
    assert rows == 495328
    # All engines read the same warm fixture. Work and indexes are always new.
    with src.open("rb") as f:
        while f.read(8 << 20):
            pass
    with ExitStack() as stack:
        startup, version = 0., None
        if a.engine != "local":
            t = perf_counter()
            data, kwargs, version = scheduled_input(stack, a.engine, src, rows, a.chunk, a.jobs)
            startup = perf_counter() - t
            if a.shuffle:
                kwargs.update(strategy="shuffle", merge_rows=a.merge_rows)
                if a.shuffle_layout != "auto":
                    kwargs["shuffle_layout"] = a.shuffle_layout
        counter = spill_meter(a.engine, kwargs) if a.spill_stats and version else None
        with measure_memory(a.engine != "local") as peaks:
            start = perf_counter()
            if a.engine == "local":
                report = local(src, work, out, a.local_shard_threads)
            else:
                report = ooc.build_distributed(
                    data, work, out, shard_threads=8 // a.jobs, max_in_flight=a.jobs,
                    **kwargs, **PARTITION, **PREPARE)
            build = perf_counter() - start
        if not peaks["driver"]:
            raise RuntimeError("no memory samples collected, check process permissions")
        spill = counter() if counter else None
    # Measure both published indexes after worker shutdown. SQ8 reuses the graph.
    fp32 = src if a.engine == "local" else ooc.StagedRows.open(work / "source").path
    t = perf_counter()
    ooc.prepare_index(fp32, work / "global", a.root / "sq8", dim=DIM,
                      quantization="sq8", **PREPARE)
    sq8 = perf_counter() - t

    def state(stage):
        return json.loads((work / stage / "manifest.json").read_text())["state"]

    part, merged = state("partition"), state("global")
    tasks = report["tasks"]
    stage = src.stat().st_size if version else 0
    traffic = report.get("traffic_bytes", dict(
        stage_in=stage, shard_out=sum(r["input_bytes"] for r in tasks),
        candidates_in=sum(r["result_bytes"] for r in tasks)))
    result = dict(engine=a.engine, version=version, rows=rows, dim=DIM,
                  strategy="shuffle" if a.shuffle else ("coordinator" if version else "local"),
                  shuffle_layout=report.get("shuffle_layout", "eager" if a.shuffle else None),
                  split_after_shards=report.get("split_after_shards", 0),
                  traffic_bytes=traffic, coordinator_bytes=sum(traffic.values()),
                  route_tasks=report.get("route_tasks", 0), merge_tasks=report.get("merge_tasks", 0),
                  merge_rows=report.get("merge_rows"),
                  shard_threads=8 // a.jobs if version else a.local_shard_threads,
                  jobs=a.jobs if version else 1, chunk=a.chunk if version else None,
                  workers=len({(r["host"], r["pid"]) for r in tasks}),
                  startup=startup, build=build, seconds=report["seconds"],
                  prepare_sq8=sq8, peak_rss_bytes=peaks, spill_bytes=spill,
                  source_bytes=src.stat().st_size, tasks=len(tasks),
                  input_bytes=sum(r["input_bytes"] for r in tasks),
                  result_bytes=sum(r["result_bytes"] for r in tasks),
                  work_bytes=sum(p.stat().st_size for p in work.rglob("*") if p.is_file()),
                  source_sha256=part["data_sha256"], labels_crc32=part["labels_crc32"],
                  ids_crc32=merged["indices_crc32"], distances_crc32=merged["distances_crc32"],
                  sq4=verify(a.fixture, out, 4), sq8=verify(a.fixture, a.root / "sq8", 8))
    if a.check_against:
        check_exports(a.root, a.check_against)
        result["verified_against"] = a.check_against.name
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
