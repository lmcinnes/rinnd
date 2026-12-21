"""Native preparation, standalone search, recovery, and independent CSR oracle."""
import json
import mmap
import os
import struct
import zlib

import numpy as np
import pytest

ooc = pytest.importorskip("rinnd_ooc")


def data(n=211):
    return np.random.default_rng(11).standard_normal((n, 17), dtype=np.float32)


def components(path):
    return {p.name: p.read_bytes() for p in (path / "index").iterdir()}


@pytest.mark.parametrize("metric", ["sqeuclidean", "euclidean", "cosine"])
@pytest.mark.parametrize("ids_only", [False, True])
@pytest.mark.parametrize("row_order", ["original", "neighbor_chain"])
def test_full_build_and_reopen(tmp_path, metric, ids_only, row_order):
    x = data(43)
    queries = data(67)[43:]
    source, work = tmp_path / "train.npy", tmp_path / "work"
    np.save(source, x)
    expected = ((queries[:, None] - x) ** 2).sum(axis=2)
    if metric == "euclidean":
        expected = np.sqrt(expected)
    elif metric == "cosine":
        expected = 1 - (queries / np.linalg.norm(queries, axis=1, keepdims=True)) @ (
            x / np.linalg.norm(x, axis=1, keepdims=True)).T
    truth = np.argsort(expected, axis=1)[:, :8]
    outputs = {}
    for quant in ("sq4", "sq8"):
        dest = tmp_path / quant
        kw = dict(n_clusters=4, spill=2, cap_rows=len(x), ids_only=ids_only,
                  metric=metric, n_neighbors=7, quantization=quant, threads=2, row_order=row_order)
        info = ooc.build(source, work, dest, **kw)
        plan = ooc.estimate_preparation(*x.shape, n_neighbors=7, metric=metric,
                                        row_order=row_order, quantization=quant, threads=2)
        assert plan["routing_rows"] == info["routing_rows"]
        assert plan["row_bytes"] == info["row_bytes"]
        assert info["mapped_bytes"] <= plan["max_mapped_bytes"] <= plan["max_cache_bytes"]
        assert info["row_bytes"] + info["mapped_bytes"] <= plan["max_disk_bytes"]
        assert info["row_order"] == row_order
        assert info == ooc.build(x, work, dest, **kw)
        assert info["source_graph"] == "native" and info["routing_rows"] == len(x)
        if not ids_only:
            other = tmp_path / ("replica-" + quant)
            assert ooc.prepare_index(work / "partition", work / "global", other,
                                     quantization=quant, threads=1, row_order=row_order) == info
            assert components(other) == components(dest)
        outputs[dest] = info
    work.rename(tmp_path / "offline")
    source.unlink()
    for dest, info in outputs.items():
        for mapped in (True, False):
            with ooc.GlobalIndex.open(dest, mmap_rows=mapped, verify=True) as index:
                assert index.info == info
                ids, distances = index.query(queries, k=8, rerank_width=len(x))
                np.testing.assert_array_equal(ids, truth)
                np.testing.assert_allclose(distances, np.take_along_axis(expected, truth, 1),
                                           rtol=3e-6, atol=2e-6)


def reference_graph(x, merged, k):
    # Apply relative-neighborhood pruning, union, and a global-ID tie break.
    ids = np.fromfile(merged / "indices.i64", "<i8").reshape(len(x), k)
    scores = np.fromfile(merged / "distances.f32", "<f4").reshape(len(x), k)
    adjacency = [dict() for _ in x]
    for i in range(len(x)):
        kept = {}
        for v, d in zip(ids[i], scores[i]):
            if v == -1:
                break
            if any(w > 0 and ((x[u] - x[v]) ** 2).sum() < d for u, w in kept.items()):
                continue
            kept[v] = d
            adjacency[i][v] = adjacency[v][i] = max(adjacency[i].get(v, 0), d)
    for row in adjacency:
        yield sorted(sorted(row, key=lambda v: (row[v], v))[:(3 * k + 1) // 2])


def test_csr_and_stage_recovery(tmp_path):
    x, k = data(), 9
    work, ref, dst = tmp_path / "work", tmp_path / "ref", tmp_path / "out"
    graph = work / "global"
    ooc.build(x, work, ref, n_clusters=5, cap_rows=len(x), spill=2, n_neighbors=k,
              routing_sample_size=80, threads=2)
    ptr = np.fromfile(ref / "index/indptr.u64", "<u8")
    edges = np.fromfile(ref / "index/neighbors.u64", "<u8")
    for i, expected in enumerate(reference_graph(x, graph, k)):
        np.testing.assert_array_equal(edges[ptr[i]:ptr[i + 1]], expected)
    raw = tmp_path / "raw"
    x.tofile(raw)
    stages = []

    def pause(phase, done, total):
        stages.append(phase)
        assert done == total == len(x)
        with pytest.raises(ValueError, match="busy"):
            ooc.prepare_index(x, graph, dst, routing_sample_size=80)
        raise RuntimeError(phase)

    for stage in ["rows", "routing", "diversify", "graph", "codes"]:
        with pytest.raises(RuntimeError, match=stage):
            ooc.prepare_index(raw, graph, dst, dim=x.shape[1], routing_sample_size=80,
                              progress=pause, threads=1)
        assert not (dst / "index").exists()
        if stage == "diversify":
            with (dst / ".forward").open("ab") as f:
                f.write(b"uncommitted")
        if stage == "routing":
            (dst / ".building/codes.u8").write_bytes(b"uncommitted")
    assert stages == ["rows", "routing", "diversify", "graph", "codes"]
    info = ooc.prepare_index(x, graph, dst, routing_sample_size=80)
    assert info["routing_rows"] == 80 and info["tree_nodes"] > 1
    assert components(dst) == components(ref)
    assert not (dst / ".forward").exists()
    with pytest.raises(ValueError, match="changed"):
        ooc.prepare_index(x, graph, dst, quantization="sq8", routing_sample_size=80)
    with pytest.raises(ValueError, match="changed"):
        ooc.prepare_index(x + 1, graph, dst, routing_sample_size=80)
    with pytest.raises(ValueError, match="memory_budget"):
        ooc.prepare_index(x, graph, tmp_path / "tiny", memory_budget_bytes=128)
    with pytest.raises(ValueError, match="unit"):
        ooc.prepare_index(x, graph, tmp_path / "unit", unit_cosine=True)
    assert components(dst) == components(ref)


def test_integrity_and_unrelated_directory(tmp_path):
    x = data()
    work, dest = tmp_path / "work", tmp_path / "out"
    ooc.build(x, work, tmp_path / "ref", n_clusters=4, cap_rows=len(x), spill=2)
    graph = work / "global"
    dest.mkdir()
    keep = dest / "keep"
    keep.write_bytes(b"user")
    with pytest.raises(ValueError, match="empty"):
        ooc.prepare_index(x, graph, dest)
    assert keep.read_bytes() == b"user"

    def stop(stage, *args):
        if stage == "diversify":
            raise KeyboardInterrupt

    dst = tmp_path / "paused"
    with pytest.raises(KeyboardInterrupt):
        ooc.prepare_index(x, graph, dst, progress=stop)
    for path in [dst / ".forward", dst / ".building/rows.f32", graph / "indices.i64",
                 graph / "distances.f32", work / "partition/shards/c00000.vecs.bin"]:
        payload = path.read_bytes()
        assert payload
        path.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
        with pytest.raises(ValueError, match="checksum"):
            ooc.prepare_index(work / "partition", graph, dst)
        assert not (dst / "index").exists()
        path.write_bytes(payload)
    ooc.prepare_index(x, graph, dst)
    assert components(dst) == components(tmp_path / "ref")


@pytest.mark.skipif(not os.getenv("RINND_OOC_SPARSE_TEST"),
                    reason="needs a sparse filesystem and about 400 GiB of virtual address space")
@pytest.mark.parametrize("chain", [False, True])
def test_sparse_wide_id_search(tmp_path, chain):
    # Two high vertices connected by an edge beyond the unsigned u32 offset
    # limit. Only the final two rows of this synthetic graph are reachable.
    n = 2**32 + 7
    edges = 2**32 + 9
    root = tmp_path / "index"
    root.mkdir()
    files = {}

    def component(name, length, tail=b""):
        with (root / name).open("xb") as f:
            f.truncate(length)
            f.seek(length - len(tail))
            f.write(tail)
        files[name] = dict(bytes=length, crc32=zlib.crc32(tail))

    component("seeds.u64", 8, struct.pack("<Q", n - 2))
    component("planes.f32", 4, bytes(4))
    component("bias.f32", 4, bytes(4))
    component("children.i32", 8, struct.pack("<ii", 0, -1))
    component("indptr.u64", (n + 1) * 8, struct.pack("<QQQ", edges - 1, edges, edges))
    component("neighbors.u64", edges * 8, struct.pack("<Q", n - 1))
    component("codes.u8", n * 64)
    component("affine.f32", 66 * 4, bytes(66 * 4))
    component("norms.f32", n * 4)
    padded = (n * 4 + 65535) // 65536 * 65536
    component("rows.f32", padded, struct.pack("<ff", 2., 1.) + bytes(padded - n * 4))
    if chain:
        component("original.u64", n * 8, struct.pack("<QQ", n - 1, n - 2))
    fmt = "rinnd-ooc-v3-le" if chain else "rinnd-ooc-v2-le"
    manifest = json.dumps(dict(format=fmt, rows=n, dim=1, neighbors=1,
                               edges=edges, tree_nodes=1, routing_rows=1, quantization="sq8",
                               code_stride=64, metric="sqeuclidean", unit_cosine=False,
                               source_graph="native", source_metric="sqeuclidean",
                               min_distance=0., files=files)).encode()
    (root / "manifest.json").write_bytes(manifest)
    (root / "manifest.crc32").write_bytes(struct.pack("<I", zlib.crc32(manifest)))
    for mapped, cache, depth in [(False, None, 1), (True, None, 1), (False, 0, 1),
                                 (True, mmap.PAGESIZE, 1), (False, 2 * mmap.PAGESIZE, 2)]:
        with ooc.GlobalIndex.open(tmp_path, mmap_rows=mapped, service_cache_bytes=1 << 30,
                                  graph_cache_bytes=cache, graph_read_depth=depth) as index:
            assert index.prewarm_report["status"] == "over_budget"
            assert index.prewarm_report["read_bytes"] == 0
            ids, distances = index.query(np.zeros((1, 1), "f4"), k=2)
            assert ids.tolist() == [[n - 2, n - 1] if chain else [n - 1, n - 2]]
            assert distances.tolist() == [[1., 4.]]


def test_reject_incomplete_merge_and_stale_checkpoint(tmp_path):
    x = data(120)
    part, graphs, merged, output = [tmp_path / stage for stage in ("part", "graphs", "merged", "out")]
    ooc.partition(x, part, n_clusters=4, cap_rows=len(x), spill=2)
    ooc.build_shard_graphs(part, graphs, n_neighbors=6)

    def pause(*_):
        raise RuntimeError("paused")

    with pytest.raises(RuntimeError, match="paused"):
        ooc.merge_shard_graphs(part, graphs, merged, range_rows=30, progress=pause)
    with pytest.raises(ValueError, match="incomplete"):
        ooc.prepare_index(x, merged, output)
    assert not output.exists()
    ooc.merge_shard_graphs(part, graphs, merged)
    with pytest.raises(RuntimeError, match="paused"):
        ooc.prepare_index(x, merged, output, progress=pause)
    with pytest.raises(ValueError, match="changed"):
        ooc.prepare_index(x, merged, output, routing_sample_size=64)
    ckpt = output / "checkpoint.json"
    state = json.loads(ckpt.read_bytes())
    state["state"]["forward_rows"] = 1
    ckpt.write_text(json.dumps(state))
    with pytest.raises(ValueError, match="checksum"):
        ooc.prepare_index(x, merged, output)
    assert not (output / "index").exists()


@pytest.mark.parametrize("row_order", ["original", "neighbor_chain"])
def test_native_padding_unit_cosine_and_sparse_workspace(tmp_path, row_order):
    x = data(600)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    output = tmp_path / "out"
    # A wide k relative to local shard sizes leaves some B3 padding.
    result = ooc.build(x, tmp_path / "work", output, n_clusters=12, spill=1, cap_rows=200,
                       n_neighbors=100, routing_sample_size=96, unit_cosine=True, row_order=row_order)
    assert result["metric"] == "cosine" and result["unit_cosine"]
    assert (np.fromfile(tmp_path / "work/global/indices.i64", "<i8") == -1).any()
    with ooc.GlobalIndex.open(output, mmap_rows=True) as index:
        ids, ds = index.query(x[:20], k=3)
        with pytest.raises(ValueError, match="unit"):
            index.query(x[:1] * 2)
    valid = ids >= 0
    exact = 1 - (x[:20, None, :] * x[ids]).sum(2)
    np.testing.assert_allclose(ds[valid], exact[valid], atol=1e-6)
    assert np.isposinf(ds[~valid]).all()
    with ooc.GlobalIndex.open(output, mmap_rows=True, memory_budget_bytes=5500) as index:
        with pytest.raises(ValueError, match="visited set"):
            index.query(x[:1], k=1, candidate_width=1)


def test_chain_order_checkpoint_and_logical_graph(tmp_path):
    x = data(321)
    n, k = len(x), 15
    work, base, ordered = tmp_path / "work", tmp_path / "base", tmp_path / "ordered"
    plain = ooc.build(x, work, base, n_clusters=8, cap_rows=n, spill=1, n_neighbors=k,
                      routing_sample_size=68, ids_only=True)
    graph = work / "global"
    opt = dict(row_order="neighbor_chain", routing_sample_size=68, memory_budget_bytes=4 << 20)
    with pytest.raises(ValueError, match="row_order"):
        ooc.prepare_index(x, graph, ordered, row_order="chain_typo")

    def pause(stage, *_):
        raise RuntimeError(stage)

    for stage in ["rows", "order", "routing", "diversify", "graph", "codes"]:
        with pytest.raises(RuntimeError, match=stage):
            ooc.prepare_index(x, graph, ordered, progress=pause, **opt)
        assert not (ordered / "index").exists()
        with pytest.raises(ValueError, match="changed"):
            ooc.prepare_index(x, graph, ordered, routing_sample_size=68)
        if stage == "order":
            path = ordered / ".building/original.u64"
            original = path.read_bytes()
            path.write_bytes(bytes(len(original)))
            with pytest.raises(ValueError, match="checksum"):
                ooc.prepare_index(x, graph, ordered, **opt)
            path.write_bytes(original)
        if stage == "graph":
            (ordered / ".building/rows.f32").write_bytes(b"partial output")
    info = ooc.prepare_index(x, graph, ordered, **opt)
    assert ooc.prepare_index(x, graph, ordered, **opt) == info
    assert info["mapped_bytes"] == plain["mapped_bytes"] + n * 8
    assert info["row_order"] == "neighbor_chain"
    clean = tmp_path / "clean"
    ooc.prepare_index(x, graph, clean, threads=1, **opt)
    assert components(ordered) == components(clean)

    a, b = base / "index", ordered / "index"
    assert not (b / "logical.f32").exists()
    ids = np.fromfile(graph / "indices.i64", "<i8").reshape(n, k)
    remaining = set(range(n))
    expected = []
    while remaining:
        i = min(remaining)
        while i is not None:
            remaining.remove(i)
            expected.append(i)
            i = next((v for v in ids[i] if v in remaining), None)
    perm = np.fromfile(b / "original.u64", "<i8")
    np.testing.assert_array_equal(perm, expected)
    assert np.any(perm != np.arange(n))
    for name in ("planes.f32", "children.i32", "bias.f32", "affine.f32"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    for name, dtype in (("norms.f32", "f4"), ("codes.u8", "u1")):
        before, after = (np.fromfile(p / name, dtype).reshape(n, -1) for p in (a, b))
        np.testing.assert_array_equal(before[perm], after)
    np.testing.assert_array_equal(perm[np.fromfile(b / "seeds.u64", "<i8")],
                                  np.fromfile(a / "seeds.u64", "<i8"))
    ptr = np.fromfile(b / "indptr.u64", "<i8")
    logical = perm[np.fromfile(b / "neighbors.u64", "<i8")]
    oracle = list(reference_graph(x, graph, k))
    for i, v in enumerate(perm):
        np.testing.assert_array_equal(logical[ptr[i]:ptr[i+1]], oracle[v])

    with (b / "original.u64").open("r+b") as file:
        file.write(struct.pack("<Q", n))
    with pytest.raises(ValueError, match="checksum"):
        ooc.GlobalIndex.open(ordered, verify=True)
    with ooc.GlobalIndex.open(ordered) as index, pytest.raises(ValueError, match="original ID"):
        index.query(x[:1], k=1, candidate_width=n, rerank_width=n)
    (b / "original.u64").unlink()
    with pytest.raises(OSError):
        ooc.GlobalIndex.open(ordered)


@pytest.mark.parametrize("row_order", ["original", "neighbor_chain"])
@pytest.mark.parametrize("quantization", ["sq4", "sq8"])
def test_prewarm_native(tmp_path, row_order, quantization):
    x = data(175)
    q = x[::13]
    dest = tmp_path / "index"
    info = ooc.build(x, tmp_path / "work", dest, n_clusters=3, spill=2, cap_rows=len(x),
                     row_order=row_order, quantization=quantization)
    with ooc.GlobalIndex.open(dest) as lazy:
        expected = lazy.query(q)
        page = mmap.PAGESIZE
        files = json.loads((dest / "index/manifest.json").read_text())["files"]
        needed = sum((c["bytes"] + page - 1) // page * page
                     for name, c in files.items() if name != "rows.f32")
        assert lazy.prewarm_report == dict(status="lazy", required_cache_bytes=needed, read_bytes=0)
    with pytest.raises(RuntimeError, match="closed"):
        _ = lazy.prewarm_report
    for mapped in (False, True):
        for mode in (None, False, "none", "graph", "codes", True, "all"):
            with ooc.GlobalIndex.open(dest, mmap_rows=mapped, prewarm=mode) as index:
                assert index.info == info
                ids, scores = index.query(q)
                np.testing.assert_array_equal(ids, expected[0])
                np.testing.assert_array_equal(scores, expected[1])
                if mode in (True, "all"):
                    assert index.prewarm_report["read_bytes"] == sum(
                        c["bytes"] for name, c in files.items()
                        if name not in ("rows.f32", "affine.f32", "children.i32", "seeds.u64"))
        for budget in (0, needed - 1, needed):
            with ooc.GlobalIndex.open(dest, service_cache_bytes=budget, mmap_rows=mapped) as index:
                assert index.info == info
                report = index.prewarm_report
                if budget < needed:
                    assert report["status"] == "over_budget" and report["read_bytes"] == 0
                else:
                    # The previous explicit scan normally leaves this tiny index cached.
                    # Hosts under memory pressure can reclaim pages immediately.
                    assert report["status"] in ("already_warm", "prewarmed", "probe_unavailable")
                    assert 0 <= report["read_bytes"] <= info["mapped_bytes"]
                ids, scores = index.query(q)
                np.testing.assert_array_equal(ids, expected[0])
                np.testing.assert_array_equal(scores, expected[1])
    with ooc.GlobalIndex.open(dest, service_cache_bytes=needed, verify=True) as index:
        assert index.prewarm_report == dict(status="verified", required_cache_bytes=needed, read_bytes=0)
    with pytest.raises(ValueError, match="mutually exclusive"):
        ooc.GlobalIndex.open(dest, service_cache_bytes=needed, prewarm=True)
    with pytest.raises(OverflowError):
        ooc.GlobalIndex.open(dest, service_cache_bytes=-1)
    with ooc.GlobalIndex.open(dest, prewarm=True, verify=True) as index:
        np.testing.assert_array_equal(index.query(q)[0], expected[0])
    for invalid in ("rows", "false", 1, []):
        with pytest.raises(ValueError, match="prewarm"):
            ooc.GlobalIndex.open(dest, prewarm=invalid)
    with pytest.raises(ValueError, match="mutually exclusive"):
        ooc.GlobalIndex.open(dest, prewarm=True, direct_io=True, mmap_rows=True)
