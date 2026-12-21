"""Global product codes, disk layout, and exact scoring across both readers."""
import numpy as np
import pytest

ooc = pytest.importorskip("rinnd_ooc")


@pytest.mark.parametrize("parts,order", [(32, "neighbor_chain"), (64, "original"),
                                          (96, "neighbor_chain")])
def test_product_codes(tmp_path, parts, order):
    rng = np.random.default_rng(15)
    x = rng.standard_normal((321, 101), dtype=np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = rng.standard_normal((17, x.shape[1]), dtype=np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    opts = dict(quantization=f"pq{parts}", row_order=order, unit_cosine=True)
    work, dest = tmp_path / "work", tmp_path / "pq"
    info = ooc.build(x, work, dest, n_clusters=4, spill=2, cap_rows=len(x),
                     n_neighbors=15, threads=2, metric="sqeuclidean", **opts)
    assert info["quantization"] == f"pq{parts}"
    plan = ooc.estimate_preparation(*x.shape, n_neighbors=15, threads=2, **opts)
    assert info["mapped_bytes"] <= plan["max_mapped_bytes"]
    assert ooc.prepare_index(x, work / "global", dest, threads=1, **opts) == info
    second = tmp_path / "again"
    ooc.prepare_index(x, work / "global", second, threads=1, **opts)
    path = dest / "index"
    for name in ["codes.u8", "centroids.f32"]:
        assert (path / name).read_bytes() == (second / "index" / name).read_bytes()

    # Independent nearest-centroid oracle in physical row order.
    codes = np.fromfile(path / "codes.u8", np.uint8).reshape(len(x), parts)
    centers = np.fromfile(path / "centroids.f32", "<f4").reshape(x.shape[1], 256)
    rows = np.fromfile(path / "rows.f32", "<f4", count=x.size).reshape(x.shape)
    for i in range(parts):
        cols = slice(i * x.shape[1] // parts, (i + 1) * x.shape[1] // parts)
        dist = ((rows[:17, cols, None] - centers[None, cols, :]) ** 2).sum(axis=1)
        chosen = dist[np.arange(17), codes[:17, i]]
        np.testing.assert_allclose(chosen, dist.min(axis=1), atol=1e-7)

    # Exercise a partial shortlist, then rerank the entire connected graph.
    reference = None
    for mapped in [True, False]:
        with ooc.GlobalIndex.open(dest, mmap_rows=mapped, verify=True) as index:
            result = index.query(q, k=10, candidate_width=64, rerank_width=32, epsilon=0.)
            if reference is not None:
                for actual, expected in zip(result, reference):
                    np.testing.assert_array_equal(actual, expected)
            reference = result
            ids, distances = result
            assert np.all(ids >= 0)
            expected = 1 - (q[:, None, :] * x[ids]).sum(axis=2)
            np.testing.assert_allclose(distances, expected, atol=1e-6)
            ids, _ = index.query(q, k=10, rerank_width=len(x))
            np.testing.assert_array_equal(ids, np.argsort(-(q @ x.T))[:, :10])

    with ooc.GlobalIndex.open(dest, mmap_rows=True, memory_budget_bytes=24000) as index:
        with pytest.raises(ValueError, match="memory_budget_bytes"):
            index.query(q, k=10)
    # Centroid metadata is verified even for lazy opens.
    pivot = path / "centroids.f32"
    damaged = bytearray(pivot.read_bytes())
    damaged[0] ^= 1
    pivot.write_bytes(damaged)
    with pytest.raises(ValueError, match="checksum"):
        ooc.GlobalIndex.open(dest)


def test_pq_invalid_shape_and_training_budget():
    with pytest.raises(ValueError, match="dimension"):
        ooc.estimate_preparation(512, 63, quantization="pq64")
    with pytest.raises(ValueError, match="memory_budget"):
        ooc.estimate_preparation(500000, 768, quantization="pq32",
                                 memory_budget_bytes=8 << 20, threads=8)
