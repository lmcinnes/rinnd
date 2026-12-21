"""Serving format, checkpoint and cache-policy tests for routed search."""
import json
import mmap
import zlib

import numpy as np
import pytest

ooc = pytest.importorskip("rinnd_ooc")


def inputs(tmp_path, metric="sqeuclidean", replicas=False):
    x = np.random.default_rng(93).normal(size=(327, 45)).astype("f")
    part, graphs = tmp_path / "part", tmp_path / "graphs"
    source = None if replicas else x
    ooc.partition(x, part, n_clusters=4, cap_rows=len(x), metric=metric,
                  spill=2, ids_only=not replicas, threads=2)
    ooc.build_shard_graphs(part, graphs, source=source, n_neighbors=7, threads=2)
    return x, part, graphs, source


def identical(a, b):
    for actual, expected in zip(a[:2], b[:2]):
        np.testing.assert_array_equal(actual, expected)
    assert a[2] == b[2]


@pytest.mark.parametrize("quant", ["sq4", "sq8"])
@pytest.mark.parametrize("metric,replicas", [("sqeuclidean", False), ("cosine", True),
                                            ("euclidean", True)])
def test_shared_table_order_and_exact_distances(tmp_path, quant, metric, replicas):
    x, part, graphs, source = inputs(tmp_path, metric, replicas)
    previous = None
    for placement in ("original", "neighbor_chain"):
        out = tmp_path / placement
        info = ooc.prepare_partitions(part, graphs, out, source=source, threads=2,
                                      quantization=quant, code_store="shared",
                                      row_order="neighbor_chain", shared_row_order=placement)
        assert info["compact_graph"] and info["code_store"] == "shared"
        assert (out / "codes/norms.f32").exists() == (metric != "cosine")
        assert list(out.rglob("codes.u8")) == [out / "codes/codes.u8"]
        assert not list(out.rglob("neighbors.u64"))
        positions = (np.arange(len(x)) if placement == "original" else
                     np.fromfile(out / "shared/physical.u64", "<u8"))
        for j, size in enumerate(info["cluster_sizes"]):
            if size < 2:
                continue
            d = out / f"c{j:05}/index"
            ids = np.fromfile(d.parent / "ids.i64", "<i8")
            order = np.fromfile(d / "original.u64", "<u8")
            slots = np.fromfile(d / "slots.u32", "<u4")
            np.testing.assert_array_equal(slots, positions[ids[order]])
            ptr = np.fromfile(d / "indptr.u64", "<u8")
            edges = np.fromfile(d / "neighbors.u32", "<u4")
            assert len(ptr) == size + 1 and ptr[-1] == len(edges) and edges.max() < size
        # Change FP32 reader and exercise shard eviction and both scoring paths.
        q = x[::13]
        with ooc.PartitionedIndex.open(out, cache_shards=0, verify=True,
                                       mmap_rows=placement == "original") as index:
            assert index.info == info
            result = index.query(q, probes=2, return_stats=True)
            if previous is not None:
                identical(previous, result)
            previous = result
            ids, scores = index.query(q, probes=4, rerank_width=len(x))
            a, b = q.astype("d"), x.astype("d")
            if metric == "cosine":
                a /= np.linalg.norm(a, axis=1, keepdims=True)
                b /= np.linalg.norm(b, axis=1, keepdims=True)
                distances = 1 - a @ b.T
            else:
                distances = ((a[:, None] - b) ** 2).sum(axis=2)
                if metric == "euclidean":
                    distances = np.sqrt(distances)
            wanted = np.argsort(distances)[:, :10]
            np.testing.assert_array_equal(ids, wanted)
            np.testing.assert_allclose(scores, np.take_along_axis(distances, wanted, axis=1),
                                       rtol=2e-5, atol=2e-6)
            assert index.cached_shards == 0


def test_shared_resume_and_corruption(tmp_path):
    x, part, graphs, source = inputs(tmp_path)
    out = tmp_path / "index"

    def build(**kwargs):
        return ooc.prepare_partitions(part, graphs, out, source=source,
                                      code_store="shared", **kwargs)

    def stop(done, count):
        assert (done, count) == (1, 4)
        raise RuntimeError("pause")

    with pytest.raises(ValueError, match="row_store"):
        build(row_store="per_shard")
    with pytest.raises(ValueError, match="code_store"):
        ooc.prepare_partitions(part, graphs, out, source=source, code_store="unknown")
    with pytest.raises(RuntimeError, match="pause"):
        build(progress=stop)
    codes = out / "codes/codes.u8"
    stamp = codes.stat().st_mtime_ns
    with pytest.raises(OSError):
        ooc.PartitionedIndex.open(out)
    with pytest.raises(ValueError, match="changed"):
        ooc.prepare_partitions(part, graphs, out, source=source)
    completed = []
    info = build(progress=lambda i, n: completed.append(i))
    assert completed == [2, 3, 4]
    assert build() == info and codes.stat().st_mtime_ns == stamp
    d = out / "c00000/index"
    for path in (codes, out / "codes/norms.f32", out / "codes/affine.f32",
                 d / "neighbors.u32", d / "slots.u32"):
        data = path.read_bytes()
        path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        with pytest.raises(ValueError, match="checksum"):
            build()
        with pytest.raises(ValueError, match="checksum"):
            ooc.PartitionedIndex.open(out, verify=True)
        if path.name == "slots.u32":
            with ooc.PartitionedIndex.open(out) as index:
                with pytest.raises(ValueError, match="checksum"):
                    index.query(x[:1], probes=4)
        path.write_bytes(data)
    codes.write_bytes(codes.read_bytes()[:-1])
    with pytest.raises(ValueError, match="length"):
        ooc.PartitionedIndex.open(out)


@pytest.mark.parametrize("store", ["per_shard", "shared"])
def test_routed_prewarm(tmp_path, store):
    x, part, graphs, source = inputs(tmp_path)
    out = tmp_path / "index"
    ooc.prepare_partitions(part, graphs, out, source=source, code_store=store)
    graph = {"neighbors.u32", "indptr.u64"}
    codes = {"affine.f32", "codes.u8", "slots.u32", "norms.f32"}
    selected = [p for p in out.rglob("*") if p.name in graph | codes]
    page = mmap.PAGESIZE
    needed = sum((p.stat().st_size + page - 1)//page * page for p in selected)
    with ooc.PartitionedIndex.open(out) as reader:
        assert reader.prewarm_report == dict(status="lazy", required_cache_bytes=needed, read_bytes=0)
        expected = reader.query(x[:7], return_stats=True)
    for mode, names in [("graph", graph), ("codes", codes), ("all", graph | codes),
                        (True, graph | codes)]:
        with ooc.PartitionedIndex.open(out, prewarm=mode, cache_shards=1) as reader:
            assert reader.cached_shards == 0
            size = sum(p.stat().st_size for p in selected if p.name in names)
            assert reader.prewarm_report == dict(status="prewarmed", required_cache_bytes=needed,
                                                  read_bytes=size)
            identical(reader.query(x[:7], return_stats=True), expected)
            assert reader.cached_shards == 1
            assert reader.prewarm_report["read_bytes"] == size
    for budget, allowed in [(needed - 1, {"over_budget"}),
                            (needed, {"already_warm", "prewarmed", "probe_unavailable"})]:
        with ooc.PartitionedIndex.open(out, service_cache_bytes=budget) as reader:
            report = reader.prewarm_report
            assert report["status"] in allowed
            if budget < needed or report["status"] == "already_warm":
                assert report["read_bytes"] == 0
            identical(reader.query(x[:7], return_stats=True), expected)
    with ooc.PartitionedIndex.open(out, service_cache_bytes=needed, verify=True) as reader:
        assert reader.prewarm_report == dict(status="verified", required_cache_bytes=needed,
                                              read_bytes=0)
    with pytest.raises(ValueError, match="mutually exclusive"):
        ooc.PartitionedIndex.open(out, service_cache_bytes=needed, prewarm=True)


def legacy_fixture(out, version):
    """Translate a tiny freshly prepared fixture to the exact v1-v3 wire format."""
    def publish(path, state):
        def encode(obj):
            return json.dumps(obj, separators=(",", ":")).encode()
        path.write_bytes(encode(dict(state=state, crc32=zlib.crc32(encode(state)))))

    manifest = json.loads((out / "manifest.json").read_bytes())["state"]
    cfg = manifest["identity"]
    del cfg["layout"]
    cfg["format"] = f"rinnd-routed-v{version}-le"
    publish(out / "config.json", cfg)
    for j, entry in enumerate(manifest["shards"]):
        if entry["rows"] < 2:
            continue
        d = out / f"c{j:05}/index"
        local = json.loads((d / "manifest.json").read_bytes())
        old = d / "neighbors.u32"
        edges = np.fromfile(old, "<u4").astype("<u8")
        edges.tofile(d / "neighbors.u64")
        old.unlink()
        del local["files"]["neighbors.u32"]
        local["files"]["neighbors.u64"] = dict(bytes=edges.nbytes, crc32=zlib.crc32(edges))
        raw = json.dumps(local).encode()
        (d / "manifest.json").write_bytes(raw)
        entry["payload_crc32"] = zlib.crc32(raw)
        entry["mapped_bytes"] += 4 * len(edges)
        (d / "manifest.crc32").write_bytes(entry["payload_crc32"].to_bytes(4, "little"))
        publish(d.parent / "entry.json", entry)
    publish(out / "manifest.json", manifest)


@pytest.mark.parametrize("version,kwargs", [(1, dict(row_store="per_shard")),
                                             (2, {}), (3, dict(shared_row_order="neighbor_chain"))])
def test_legacy_open_and_resume(tmp_path, version, kwargs):
    x, part, graphs, source = inputs(tmp_path)
    out = tmp_path / "out"
    compact = ooc.prepare_partitions(part, graphs, out, source=source, **kwargs)
    assert compact["compact_graph"] and compact["code_store"] == "per_shard"
    with ooc.PartitionedIndex.open(out) as index:
        expected = index.query(x[:23], return_stats=True)
    legacy_fixture(out, version)
    resumed = ooc.prepare_partitions(part, graphs, out, source=source, **kwargs)
    assert not resumed["compact_graph"] and resumed["search_bytes"] > compact["search_bytes"]
    for options in (dict(prewarm=True), dict(verify=True)):
        with ooc.PartitionedIndex.open(out, **options) as index:
            assert resumed == index.info
            identical(expected, index.query(x[:23], return_stats=True))
