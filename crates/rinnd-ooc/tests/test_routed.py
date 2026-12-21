"""Exercise retained B1/B2 graphs independently of global merge and preparation."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

ooc = pytest.importorskip("rinnd_ooc")


def shards(tmp_path, x, *, ids=True, metric="sqeuclidean", spill=2, clusters=5):
    part, graphs = tmp_path / "b1", tmp_path / "b2"
    ooc.partition(x, part, cap_rows=len(x), n_clusters=clusters, metric=metric,
                  spill=spill, ids_only=ids, threads=2)
    ooc.build_shard_graphs(part, graphs, source=x if ids else None, threads=2,
                           n_neighbors=min(7, len(x) - 1))
    return part, graphs


@pytest.mark.parametrize("metric", ["sqeuclidean", "euclidean", "cosine"])
@pytest.mark.parametrize("ids_only", [True, False])
@pytest.mark.parametrize("quant,order", [("sq4", "original"), ("sq8", "neighbor_chain")])
def test_reference(tmp_path, metric, ids_only, quant, order):
    rng = np.random.default_rng(43)
    x = rng.standard_normal((41, 17), dtype="f")
    q = rng.standard_normal((261, 34), dtype="f")[:, ::2]
    part, graphs = shards(tmp_path, x, ids=ids_only, metric=metric)
    labels = np.fromfile(part / "labels.u32", "<u4").reshape(len(x), 2)
    centers = np.fromfile(part / "centroids.f32", "<f4").reshape(5, -1)
    offsets = np.fromfile(part / "offsets.f32", "<f4")
    dest = tmp_path / "routed"
    src = tmp_path / "x.npy"
    np.save(src, x)
    info = ooc.prepare_partitions(part, graphs, dest, source=src if ids_only else None,
                                  quantization=quant, row_order=order, threads=2)
    assert info["row_store"] == "shared"
    store = dest / "shared/rows.f32"
    assert info["row_bytes"] == store.stat().st_size == (x.nbytes + 65535) // 65536 * 65536
    assert list(dest.rglob("rows.f32")) == [store]
    assert not list(dest.rglob("one.f32"))
    assert info["metric"] == metric and sum(info["cluster_sizes"]) == 2 * len(x)
    assert info["row_order"] == order and info["quantization"] == quant
    # No dependency on a B3 merge, source, or upstream graph directories.
    part.rename(tmp_path / "offline-b1")
    graphs.rename(tmp_path / "offline-b2")
    src.unlink()
    a, b = x.astype("d"), q.astype("d")
    if metric == "cosine":
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        distances = 1 - b @ a.T
    else:
        distances = ((a[None] - b[:, None]) ** 2).sum(2)
        if metric == "euclidean":
            distances = np.sqrt(distances)
    order = np.argsort(((b[:, None] - centers) ** 2).sum(2) + offsets, axis=1, kind="stable")
    for mapped, cache in [(False, 1), (True, 5)]:
        with ooc.PartitionedIndex.open(dest, cache_shards=cache, verify=True,
                                       mmap_rows=mapped) as index:
            assert index.info == info
            np.testing.assert_array_equal(index.route(x), labels)
            np.testing.assert_array_equal(index.route(q, probes=5), order)
            assert index.cached_shards == 0
            for probes in [1, 2, 5]:
                # Every shard fits in a single leaf, with all rows reranked.
                ids, scores = index.query(q, k=8, probes=probes, rerank_width=len(x))
                included = (labels[None, :, :, None] == order[:, None, None, :probes]).any((2, 3))
                costs = np.where(included, distances, np.inf)
                truth = np.argsort(costs, axis=1, kind="stable")[:, :8]
                expected = np.take_along_axis(costs, truth, 1)
                np.testing.assert_array_equal(ids, np.where(np.isfinite(expected), truth, -1))
                np.testing.assert_allclose(scores, expected, rtol=4e-6, atol=2e-6)
                assert 0 < index.cached_shards <= cache
            assert index.query(q[:0])[0].shape == (0, 10)
            assert index.route(q[:0]).shape == (0, 2)
        with pytest.raises(RuntimeError, match="closed"):
            index.query(q)


@pytest.mark.parametrize("x,spill", [(np.eye(6, dtype="f"), 1), (np.zeros((20, 3), "f"), 2)])
@pytest.mark.parametrize("placement", ["original", "neighbor_chain"])
def test_singletons_empty_ties_and_padding(tmp_path, x, spill, placement):
    part, graphs = shards(tmp_path, x, spill=spill)
    out = tmp_path / "out"
    info = ooc.prepare_partitions(part, graphs, out, source=x, row_order="neighbor_chain",
                                  shared_row_order=placement)
    assert min(info["cluster_sizes"]) <= 1
    assert not list(out.rglob("one.f32"))
    q = np.zeros((1, x.shape[1]), "f")
    with ooc.PartitionedIndex.open(out, cache_shards=0, verify=True) as index:
        ids, scores, stats = index.query(q, k=len(x), probes=5, return_stats=True)
        assert stats == {"shortlisted": len(x) * spill, "reranked": len(x)}
        np.testing.assert_array_equal(ids[0], np.arange(len(x)))
        np.testing.assert_array_equal(scores[0], (x**2).sum(1))
        assert index.cached_shards == 0
        ids, scores = index.query(q, k=len(x), probes=1)
        n = info["cluster_sizes"][index.route(q, probes=1)[0, 0]]
        assert (ids[0, n:] == -1).all() and np.isposinf(scores[0, n:]).all()


def test_resume_and_corruption(tmp_path):
    x = np.random.default_rng(19).normal(size=(320, 23)).astype("f")
    part, graphs = shards(tmp_path, x)
    out = tmp_path / "out"
    raw = tmp_path / "raw"
    x.tofile(raw)

    def pause(done, total):
        assert (done, total) == (1, 5)
        with pytest.raises(ValueError, match="busy"):
            ooc.prepare_partitions(part, graphs, out, source=x)
        raise RuntimeError("pause")

    with pytest.raises(RuntimeError, match="pause"):
        ooc.prepare_partitions(part, graphs, out, source=raw, dim=23, progress=pause)
    with pytest.raises(OSError):
        ooc.PartitionedIndex.open(out)
    with pytest.raises(ValueError, match="changed"):
        ooc.prepare_partitions(part, graphs, out, source=x + 1)
    with pytest.raises(ValueError, match="changed"):
        ooc.prepare_partitions(part, graphs, out, source=x, quantization="sq8")
    with pytest.raises(ValueError, match="changed"):
        ooc.prepare_partitions(part, graphs, out, source=x, row_store="per_shard")
    with pytest.raises(ValueError, match="row_store"):
        ooc.prepare_partitions(part, graphs, out, source=x, row_store="unknown")
    with pytest.raises(ValueError, match="source"):
        ooc.prepare_partitions(part, graphs, out)
    saved = out / "c00000/index/manifest.json"
    store = out / "shared/rows.f32"
    row_stamp = store.stat().st_mtime_ns
    stamp = saved.stat().st_mtime_ns
    completed = []
    info = ooc.prepare_partitions(part, graphs, out, source=x,
                                  progress=lambda i, n: completed.append(i))
    assert completed == [2, 3, 4, 5]
    assert info == ooc.prepare_partitions(part, graphs, out, source=x, threads=1)
    assert saved.stat().st_mtime_ns == stamp
    assert store.stat().st_mtime_ns == row_stamp
    for file in [part / "offsets.f32", graphs / "c00001.idx.i64", out / "c00000/ids.i64",
                 out / "c00000/index/codes.u8", out / "centroids.f32", store]:
        data = file.read_bytes()
        file.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        with pytest.raises(ValueError, match="checksum"):
            ooc.prepare_partitions(part, graphs, out, source=x)
        if out in file.parents:
            with pytest.raises(ValueError, match="checksum"):
                ooc.PartitionedIndex.open(out, verify=True)
        file.write_bytes(data)
    payload = store.read_bytes()
    store.write_bytes(payload[:-1])
    for mapped in (False, True):
        with pytest.raises(ValueError, match="length"):
            ooc.PartitionedIndex.open(out, mmap_rows=mapped)
    store.write_bytes(payload)
    # A missing routed shard cannot silently reduce recall.
    (out / "c00000").rename(out / "offline")
    with ooc.PartitionedIndex.open(out) as index:
        with pytest.raises(OSError):
            index.query(x[:1], probes=5)


def test_concurrent_search_and_invalid_options(tmp_path):
    x = np.random.default_rng(107).normal(size=(330, 17)).astype("f")
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    part, graphs = shards(tmp_path, x)
    out = tmp_path / "out"
    ooc.prepare_partitions(part, graphs, out, source=x, unit_cosine=True, row_order="neighbor_chain")
    with pytest.raises(ValueError):
        ooc.PartitionedIndex.open(out, direct_io=True, mmap_rows=True)
    with pytest.raises(ValueError):
        ooc.PartitionedIndex.open(out, read_depth=0)
    with ooc.PartitionedIndex.open(out, cache_shards=2) as index:
        expected = index.query(x[:16], probes=3)
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda i: index.query(x[i:i+1], probes=3), range(16)))
        for actual, wanted in zip(zip(*results), expected):
            np.testing.assert_array_equal(np.concatenate(actual), wanted)
        for opts in [dict(probes=0), dict(probes=6), dict(epsilon=np.nan), dict(k=0),
                     dict(candidate_width=9), dict(k=331), dict(rerank_width=8)]:
            with pytest.raises(ValueError):
                index.query(x[:1], **opts)
        for bad in [x[:, :-1], x*2, x*np.nan]:
            with pytest.raises(ValueError):
                index.query(bad)
            with pytest.raises(ValueError):
                index.route(bad)
        assert index.cached_shards == 2


@pytest.mark.parametrize("quant,order", [("sq4", "neighbor_chain"), ("sq8", "original")])
def test_shared_vs_c1_shortlists(tmp_path, quant, order):
    rng = np.random.default_rng(278)
    x = rng.normal(size=(127, 23)).astype("f")
    q = np.repeat(x[:1], 259, axis=0)
    part, graphs = shards(tmp_path, x, spill=3, metric="cosine")
    results = {}
    for store, placement in [("per_shard", "original"), ("shared", "original"),
                             ("shared", "neighbor_chain")]:
        out = tmp_path / f"{store}-{placement}"
        info = ooc.prepare_partitions(part, graphs, out, source=x, quantization=quant,
                                      row_order=order, row_store=store, shared_row_order=placement)
        assert info["row_store"] == store
        assert info["shared_row_order"] == (placement if store == "shared" else None)
        for mapped in (False, True):
            with ooc.PartitionedIndex.open(out, mmap_rows=mapped, cache_shards=1,
                                           verify=True) as index:
                assert index.info == info
                for probes in (1, 2, 5):
                    ids, distances, counts = index.query(q, probes=probes, return_stats=True)
                    assert counts["shortlisted"] == len(q) * probes * 12
                    if store == "per_shard" or probes == 1:
                        assert counts["reranked"] == counts["shortlisted"]
                    else:
                        assert len(q) * 12 <= counts["reranked"] < counts["shortlisted"]
                    expected = results.setdefault(probes, (ids, distances))
                    for actual, wanted in zip((ids, distances), expected):
                        np.testing.assert_array_equal(actual, wanted)
                assert index.query(q[:0], return_stats=True)[2] == {"shortlisted": 0, "reranked": 0}
                # Counting is per query. A full union has exactly one copy of each ID.
                _, _, full = index.query(q[:2], probes=5, rerank_width=len(x), return_stats=True)
                assert full["shortlisted"] == 2 * 3 * len(x)
                assert full["reranked"] == 2 * len(x) * (3 if store == "per_shard" else 1)


@pytest.mark.parametrize("ids_only", [False, True])
def test_shared_chain_resume_and_map_integrity(tmp_path, ids_only):
    x = np.random.default_rng(133).normal(size=(389, 31)).astype("f")
    part, graphs = shards(tmp_path, x, ids=ids_only, spill=3)
    out = tmp_path / "out"
    source = x if ids_only else None

    def build(**kw):
        return ooc.prepare_partitions(part, graphs, out, source=source,
                                      shared_row_order="neighbor_chain", **kw)

    def pause(done, total):
        assert done == 1
        raise RuntimeError("pause")

    with pytest.raises(ValueError, match="shared_row_order"):
        build(row_store="per_shard")
    with pytest.raises(ValueError, match="shared_row_order"):
        ooc.prepare_partitions(part, graphs, out, source=source, shared_row_order="unknown")
    with pytest.raises(RuntimeError, match="pause"):
        build(progress=pause)
    with pytest.raises(OSError):
        ooc.PartitionedIndex.open(out)
    with pytest.raises(ValueError, match="changed"):
        ooc.prepare_partitions(part, graphs, out, source=source)
    positions = out / "shared/physical.u64"
    stamp = positions.stat().st_mtime_ns
    info = build(threads=1)
    assert info == build()
    assert positions.stat().st_mtime_ns == stamp
    assert info["row_order"] == "original"
    slots = np.fromfile(positions, "<u8")
    np.testing.assert_array_equal(np.sort(slots), np.arange(len(x)))
    # Reconstruct the order directly from the B1 memberships and B2 rows.
    # An overlapping ID may already have been placed by an earlier chain.
    expected = []
    sizes = info["cluster_sizes"]
    for j in sorted(range(len(sizes)), key=lambda j: (-sizes[j], j)):
        gids = np.fromfile(part / f"shards/c{j:05}.ids.bin", "<i8")
        edges = np.fromfile(graphs / f"c{j:05}.idx.i64", "<i8").reshape(-1, 7)
        neighbors = dict(zip(gids, edges))
        remaining = set(gids).difference(expected)
        while remaining:
            current = min(remaining)
            while current is not None:
                remaining.remove(current)
                expected.append(current)
                current = next((v for v in neighbors[current] if v in remaining), None)
    np.testing.assert_array_equal(np.argsort(slots), expected)
    rows = np.fromfile(out / "shared/rows.f32", "<f4", count=x.size).reshape(x.shape)
    np.testing.assert_array_equal(rows[slots], x)
    assert len(list(out.rglob("rows.f32"))) == 1
    with ooc.PartitionedIndex.open(out, verify=True, cache_shards=0) as index:
        ids, distances = index.query(x[:7], probes=5, k=1, rerank_width=len(x))
        np.testing.assert_array_equal(ids[:, 0], np.arange(7))
        assert (distances == 0).all()
    # Invalid physical IDs must fail before either reader sees an unsafe offset.
    np.full_like(slots, np.iinfo("u8").max).tofile(positions)
    with pytest.raises(ValueError, match="checksum"):
        build()
    with pytest.raises(ValueError, match="checksum"):
        ooc.PartitionedIndex.open(out, verify=True)
    for mapped in (False, True):
        with ooc.PartitionedIndex.open(out, mmap_rows=mapped) as index:
            with pytest.raises(ValueError, match="position"):
                index.query(x[:1], probes=5)
    np.zeros_like(slots).tofile(positions)
    with ooc.PartitionedIndex.open(out) as index:
        with pytest.raises(ValueError, match="position"):
            index.query(x[:1], probes=5)
    slots[:-1].tofile(positions)
    with pytest.raises(ValueError, match="length"):
        ooc.PartitionedIndex.open(out)
