"""Real schedulers and the installed wheel, including coordinator recovery."""
import os
import time

import numpy as np
import pytest

ooc = pytest.importorskip("rinnd_ooc")
OPTIONS = dict(n_clusters=4, cap_rows=100, spill=2, threads=1, metric="cosine",
               n_neighbors=7, quantization="sq8")


def vectors():
    return np.random.default_rng(123).standard_normal((151, 17), dtype="f")


@pytest.fixture(scope="module")
def client():
    distributed = pytest.importorskip("distributed")
    with distributed.LocalCluster(host="127.0.0.1", n_workers=2, processes=True,
                                  threads_per_worker=1, dashboard_address=None,
                                  memory_limit="1GiB") as cluster:
        with distributed.Client(cluster) as client:
            yield client


@pytest.fixture(scope="module")
def ray():
    ray = pytest.importorskip("ray")
    pytest.importorskip("ray.data")
    ray.init(num_cpus=2, include_dashboard=False, object_store_memory=256 << 20,
             _node_ip_address="127.0.0.1")
    try:
        yield ray
    finally:
        ray.shutdown()


def check_build(root, result, x, options=OPTIONS):
    assert all(task["pid"] != os.getpid() for task in result["tasks"])
    assert len(result["tasks"]) + result["resumed_shards"] == 4
    snap = ooc.StagedRows.open(root / "work/source")
    np.testing.assert_array_equal(np.fromfile(snap.path, "<f4").reshape(x.shape), x)
    ref = ooc.build(x, root / "local", root / "reference", ids_only=True, **options)
    assert ref == result["index"]
    for name in ("indices.i64", "distances.f32"):
        assert (root / "work/global" / name).read_bytes() == (
            root / "local/global" / name).read_bytes()
    with ooc.GlobalIndex.open(root / "result", verify=True) as index:
        ids, _ = index.query(x[:10], k=1)
        np.testing.assert_array_equal(ids[:, 0], np.arange(10))


def test_dask_rechunk_resume(client, tmp_path):
    da = pytest.importorskip("dask.array")
    x = vectors()
    data = da.from_array(x, chunks=(23, 6))
    work, out = tmp_path / "work", tmp_path / "result"

    def stop(done, total):
        assert (done, total) == (1, 4)
        raise InterruptedError("stop after one shard")

    with pytest.raises(InterruptedError, match="stop after"):
        ooc.build_distributed(data, work, out, client=client, progress=stop, **OPTIONS)
    assert not out.exists()
    # The retry can skip input execution, even with a different scheduling window.
    snap = ooc.StagedRows.open(work / "source")
    result = ooc.build_distributed(snap, work, out, client=client, max_in_flight=1, **OPTIONS)
    assert result["resumed_shards"] == 1
    check_build(tmp_path, result, x)
    again = ooc.build_distributed(data.rechunk((14, 17)), work, out, **OPTIONS)
    assert again["resumed_shards"] == 4 and not again["tasks"]
    changed = da.from_array(x[::-1].copy(), chunks=(20, 17))
    with pytest.raises(ValueError):
        ooc.build_distributed(changed, work, out, client=client, **OPTIONS)


def test_dask_unknown_rows(client, tmp_path):
    da = pytest.importorskip("dask.array")
    x = vectors()
    data = da.from_array(x, chunks=(17, 17))
    snap = ooc.stage_dask(data[data[:, 0] > 0], tmp_path / "filtered", block_rows=4)
    np.testing.assert_array_equal(np.fromfile(snap.path, "<f4").reshape(snap.shape),
                                  x[x[:, 0] > 0])
    with pytest.raises(ValueError, match="float32"):
        ooc.stage_dask(data.astype("f8"), tmp_path / "bad")
    with pytest.raises(ValueError, match="threads"):
        ooc.build_distributed(data, tmp_path / "work", tmp_path / "bad", shard_threads=2)


def test_dask_retry_and_spilled_input(client, tmp_path):
    da = pytest.importorskip("dask.array")
    from dask import delayed
    from distributed import wait

    # Simulate a transient upstream read error before a successful retry.
    marker = tmp_path / "tried"

    @delayed
    def flaky():
        if not marker.exists():
            marker.touch()
            raise RuntimeError("retry this read")
        return vectors()

    data = da.from_delayed(flaky(), shape=vectors().shape, dtype=np.float32)
    first = ooc.stage_dask(data, tmp_path / "retry", retries=1)
    assert marker.exists()
    # Force persisted chunks out of memory on this dedicated test cluster.
    blocks = client.persist(da.from_array(vectors(), chunks=(25, 17)))
    wait(blocks)

    def evict(dask_worker):
        cache = dask_worker.data
        while cache.fast:
            if cache.evict() <= 0:
                break
        return cache.spilled_total.disk

    assert sum(client.run(evict).values()) > 0
    result = ooc.build_distributed(blocks, tmp_path / "work", tmp_path / "result",
                                   client=client, **OPTIONS)
    assert first.data_sha256 == ooc.StagedRows.open(tmp_path / "work/source").data_sha256
    check_build(tmp_path, result, vectors())
    np.testing.assert_array_equal(client.compute(blocks).result(), vectors())


def test_graph_result_validation(tmp_path):
    from rinnd_ooc.rinnd_ooc import _GraphJobs, _stage_rows, _worker_graph
    x = vectors()
    source = _stage_rows(tmp_path / "source", iter([x]), 17, len(x), {"format": "test"})
    part, graphs = tmp_path / "partition", tmp_path / "graphs"
    ooc.partition(source, part, ids_only=True, n_clusters=4, cap_rows=100, spill=2)
    jobs = _GraphJobs(part, graphs, source, 7, 14, 4096, 1)
    j = jobs.pending()[0]
    values, seed, exact = jobs.load(j)
    ids, distances = _worker_graph(values, 7, 14, seed, exact, 1)
    with pytest.raises(ValueError, match="shape"):
        jobs.commit(j, ids.T.copy(), distances.T.copy())
    bad = ids.copy()
    bad[0, 1] = bad[0, 0]
    with pytest.raises(ValueError, match="duplicate"):
        jobs.commit(j, bad, distances)
    assert len(jobs.pending()) == 4
    jobs.commit(j, ids, distances)
    with pytest.raises(ValueError, match="already committed"):
        jobs.commit(j, ids, distances)
    jobs.close()
    with pytest.raises(RuntimeError, match="closed"):
        jobs.pending()


def test_ray_dataset(ray, tmp_path):
    x = vectors()

    def rename(batch):
        # Deliberately vary the time spent on each block.
        if batch["data"][0, 0] == x[0, 0]:
            time.sleep(.15)
        return {"vectors": batch["data"]}

    data = ray.data.from_numpy(list(np.array_split(x, 7))).map_batches(
        rename, batch_format="numpy")
    original = data.context.execution_options.preserve_order
    result = ooc.build_distributed(data, tmp_path / "work", tmp_path / "result",
                                   block_rows=13, column="vectors", **OPTIONS)
    assert data.context.execution_options.preserve_order == original
    assert len(result["tasks"]) == 4
    check_build(tmp_path, result, x)


def test_ray_refs(ray, tmp_path):
    x = vectors()
    refs = [ray.put(block) for block in np.array_split(x, 5)]
    result = ooc.build_distributed(refs, tmp_path / "work", tmp_path / "result", **OPTIONS)
    check_build(tmp_path, result, x)
    with pytest.raises(ValueError, match="width"):
        ooc.stage_ray([refs[0], ray.put(x[:, :5])], tmp_path / "inconsistent")
    with pytest.raises(ValueError, match="ObjectRefs"):
        ooc.stage_ray([x], tmp_path / "not_refs")
    with pytest.raises(ValueError, match="CPUs"):
        ooc.build_distributed(refs, tmp_path / "no_work", tmp_path / "bad", shard_threads=3)


def test_ray_arrow_vectors(ray, tmp_path):
    import pyarrow as pa
    x = vectors()
    vectors_col = pa.FixedSizeListArray.from_arrays(pa.array(x.ravel()), x.shape[1])
    data = ray.data.from_arrow(pa.table({"embeddings": vectors_col, "id": np.arange(len(x))}))
    snap = ooc.stage_ray(data, tmp_path / "table", column="embeddings", block_rows=19)
    np.testing.assert_array_equal(np.fromfile(snap.path, "<f4").reshape(snap.shape), x)


@pytest.mark.parametrize("engine", ["dask", "ray", "refs"])
@pytest.mark.parametrize("layout", ["auto", "eager"])
def test_shuffle_parity(engine, request, tmp_path, layout):
    x = vectors()
    kw = {}
    if engine == "dask":
        kw["client"] = request.getfixturevalue("client")
        da = pytest.importorskip("dask.array")
        data = da.from_array(x, chunks=(29, 7))
    else:
        runtime = request.getfixturevalue("ray")
        pieces = list(np.array_split(x, 6))
        data = (runtime.data.from_numpy(pieces) if engine == "ray"
                else [runtime.put(b) for b in pieces])
    checkpoints = []
    result = ooc.build_distributed(
        data, tmp_path / "work", tmp_path / "result", strategy="shuffle",
        shuffle_layout=layout, merge_rows=37, merge_progress=lambda n, total: checkpoints.append(n),
        **kw, **OPTIONS)
    expected = "project" if engine == "dask" else "local"
    assert result["shuffle_layout"] == (expected if layout == "auto" else "eager")
    assert result["split_after_shards"] == 0
    assert checkpoints == [37, 74, 111, 148, 151]
    traffic = result["traffic_bytes"]
    assert traffic["stage_in"] == x.nbytes and not traffic["stage_out"]
    assert traffic["labels_in"] == len(x)*2*4
    assert traffic["merged_in"] == len(x)*7*12
    assert not (tmp_path / "work/graphs").exists()
    check_build(tmp_path, result, x)
    assert (tmp_path / "work/global/manifest.json").read_bytes() == (
        tmp_path / "local/global/manifest.json").read_bytes()


def test_ray_gather_reuses_refs(ray, tmp_path):
    x = vectors()
    refs = [ray.put(block) for block in np.array_split(x, 6)]
    options = dict(OPTIONS, metric="sqeuclidean")
    result = ooc.build_distributed(refs, tmp_path / "work", tmp_path / "result",
                                   strategy="shuffle", shuffle_layout="gather", **options)
    assert result["shuffle_layout"] == "local" and result["split_after_shards"] == 0
    np.testing.assert_array_equal(np.concatenate(ray.get(refs)), x)
    check_build(tmp_path, result, x, options)


def test_ray_projected_shards(ray, tmp_path, monkeypatch):
    # Exercise the multi-node task dependency structure on a local scheduler.
    from rinnd_ooc.shuffle import _Exchange
    monkeypatch.setattr(_Exchange, "layout", lambda *args: ("project", False))
    x = vectors()
    refs = [ray.put(block) for block in np.array_split(x, 5)]
    result = ooc.build_distributed(refs, tmp_path / "work", tmp_path / "result",
                                   strategy="shuffle", merge_rows=39, **OPTIONS)
    check_build(tmp_path, result, x)


@pytest.mark.parametrize("engine", ["dask", "ray"])
def test_shuffle_merge_recovery(engine, request, tmp_path):
    x = vectors()
    client = request.getfixturevalue("client") if engine == "dask" else None
    if client is not None:
        da = pytest.importorskip("dask.array")
        data = da.from_array(x, chunks=(38, 17))
    else:
        runtime = request.getfixturevalue("ray")
        data = [runtime.put(x)]
    work, out = tmp_path / "work", tmp_path / "result"
    opts = dict(OPTIONS, client=client, strategy="shuffle", merge_rows=40)

    def stop(n, total):
        assert (n, total) == (40, len(x))
        raise InterruptedError("after first range")

    with pytest.raises(InterruptedError, match="after first range"):
        ooc.build_distributed(data, work, out, merge_progress=stop, **opts)
    assert not out.exists()
    prefix = work / "global/indices.i64"
    assert prefix.stat().st_size == 40*7*8
    with prefix.open("ab") as f:
        f.write(b"uncommitted")
    staged = ooc.StagedRows.open(work / "source")
    # Checkpoint identity is independent of the ephemeral transport.
    result = ooc.build_distributed(staged, work, out, block_rows=65, max_in_flight=1,
                                   shuffle_layout="eager", **opts)
    assert result["resumed_merge_rows"] == 40
    assert result["merge_tasks"] == 3 and result["traffic_bytes"]["stage_out"] == x.nbytes
    check_build(tmp_path, result, x)
    reused = ooc.build_distributed(staged, work, out, **opts)
    assert not reused["tasks"] and reused["resumed_shards"] == 4
    assert sum(reused["traffic_bytes"].values()) == 0
    with pytest.raises(ValueError, match="merge inputs changed"):
        ooc.build_distributed(staged, work, out, build_width=17, **opts)


def test_shuffle_offset_width_and_order():
    from rinnd_ooc.shuffle import _route, _select
    from hashlib import sha256
    # A source block with offsets wider than u8 and an empty destination.
    x = np.ones((257, 2), dtype="f4")
    model = (np.ones(6, dtype="f4"), np.arange(3, dtype="f4"))
    args = (x, model, 2**31, sha256(x).digest(), 2, "sqeuclidean", 1)
    labels, block = _route(*args, "project")
    assert block[1].dtype == np.uint16
    assert block[-1].nbytes == x.nbytes
    assert block[1].size == labels.size
    for j in range(3):
        rows, values = _select(block, j)
        take = np.where(labels == j)[0]
        np.testing.assert_array_equal(rows, take + 2**31)
        np.testing.assert_array_equal(values, x[take])
    with pytest.raises(ValueError, match="changed"):
        _route(x*2, *args[1:], "project")


def test_ray_layout_selection():
    from types import SimpleNamespace
    from rinnd_ooc.shuffle import _Exchange

    nodes = [{"Alive": True, "Resources": {"object_store_memory": 2 << 30}}]
    exchange = SimpleNamespace(client=None, ray=SimpleNamespace(nodes=lambda: nodes))

    def choose(requested="auto", rows=495328, spill=3, external=False):
        return _Exchange.layout(exchange, requested, (rows, 768), spill, 30, external)

    assert choose() == ("local", True)
    assert choose(rows=1000) == choose(external=True) == ("local", False)
    assert choose(rows=1_000_000) == choose(spill=1) == ("eager", False)
    assert choose("gather", rows=1_000_000) == ("local", False)
    nodes.append(nodes[0])
    assert choose() == ("project", False)


@pytest.mark.parametrize("normalize", [False, True])
def test_ray_early_release(ray, normalize):
    from rinnd_ooc.shuffle import _GraphSettings, _gather_ray, _graph, _split

    # Rows 0 and 2 are exclusive to shards 0 and 1. Each other row still
    # has a consumer after the first pair of shards has been submitted.
    x = vectors()[:6]
    groups = [[0, 1, 2, 4], [0, 2, 3, 5], [1, 3, 4, 5]]
    order = np.array(groups, dtype=np.uint8).ravel()
    cuts = np.arange(0, 13, 4)
    values = x / np.linalg.norm(x, axis=1, keepdims=True) if normalize else x
    routed = (100, order, cuts, values if normalize else None)
    early, rest = _split(None if normalize else x, routed, [2])
    np.testing.assert_array_equal(early, values[[0, 2]])
    np.testing.assert_array_equal(rest[3], values[[1, 3, 4, 5]])
    rest_ref = ray.put(rest)
    settings = _GraphSettings(3, 6, 42, True, 1, 4, 106, 106, True)
    for j, group in enumerate(groups):
        refs = [(ray.put(early) if j < 2 else None, rest_ref)]
        (receipt, _), piece = _gather_ray(settings, j, x.shape[1], refs)
        (expected, _), reference = _graph(settings, 100 + np.array(group), values[group])
        assert receipt == expected
        for actual, target in zip(piece, reference, strict=True):
            np.testing.assert_array_equal(actual, target)


@pytest.mark.parametrize("total,dtype", [(2**31, np.int32), (2**31+1, np.int64)])
def test_shuffle_wide_ids_and_padding(total, dtype):
    from rinnd_ooc.shuffle import _graph, _merge

    rows = np.arange(total-3, total, dtype=np.int64)
    x = np.arange(6, dtype="f4").reshape(3, 2)
    settings = (4, 8, 42, True, 1, 3, total, total)
    (checksum, _), compact = _graph((*settings, True), rows, x)
    (canonical, _), full = _graph((*settings, False), rows, x)
    assert compact[0].dtype == compact[1].dtype == dtype
    assert canonical == checksum
    ids, ds, receipts = _merge((total, total-3, 3, 1, 1), compact)
    assert receipts == [canonical]
    assert ids.dtype == np.int64 and np.all(ids[:, 2:] == -1)
    np.testing.assert_array_equal(ids, full[1])
    np.testing.assert_array_equal(ds, full[2])


def test_worker_merge_rejects_bad_ranges():
    from rinnd_ooc.rinnd_ooc import _worker_merge
    ids = np.array([[3], [3], [3], [3]], dtype="i8")
    ds = np.ones_like(ids, dtype="f4")
    with pytest.raises(ValueError, match="outside"):
        _worker_merge(4, 0, 2, 1, np.array([0, 1, 0, 2], dtype="i8"), ids, ds)
    with pytest.raises(ValueError, match="memberships"):
        _worker_merge(4, 0, 2, 1, np.array([0, 0, 0, 1], dtype="i8"), ids, ds)
    with pytest.raises(ValueError, match="neighbor"):
        _worker_merge(4, 0, 2, 1, np.array([0, 1, 0, 1], dtype="i8"), ids*0, ds)


@pytest.mark.skipif(os.environ.get("RINND_OOC_SPILL_TEST") != "1",
                    reason="needs 320 MiB for Ray spill pressure")
@pytest.mark.parametrize("strategy", ["coordinator", "shuffle"])
def test_ray_small_object_store(ray, tmp_path, strategy):
    x = np.random.default_rng(8).standard_normal((151, 512), dtype="f")
    refs = [ray.put(x)]
    # Keep live, independently restorable objects larger than the 256 MiB
    # test store. Leave the source and graph jobs competing with them.
    pressure = [ray.put(np.full(8 << 20, i, dtype=np.uint8)) for i in range(40)]
    result = ooc.build_distributed(refs, tmp_path / "work", tmp_path / "result",
                                   strategy=strategy, **OPTIONS)
    check_build(tmp_path, result, x)
    assert ray.get(pressure[1])[0] == 1
