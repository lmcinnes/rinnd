"""End-to-end B1 and B2 contracts with tiny, independently scored graphs."""

import json

import numpy as np
import pytest

ooc = pytest.importorskip("rinnd_ooc")


def read_graph(root, j, rows, k):
    index = np.fromfile(root / f"c{j:05}.idx.i64", "<i8").reshape(rows, k)
    distances = np.fromfile(root / f"c{j:05}.dist.f32", "<f4").reshape(rows, k)
    return index, distances


@pytest.mark.parametrize("metric", ["sqeuclidean", "euclidean", "cosine"])
def test_exact_graphs_with_padding_and_original_ids(tmp_path, metric):
    x = np.random.default_rng(16).normal(size=(43, 5)).astype("f")
    source = tmp_path / "vectors.npy"
    np.save(source, x)
    k = 24
    expected = x.copy()
    if metric == "cosine":
        expected /= np.linalg.norm(x.astype("d"), axis=1, keepdims=True)
    for ids_only in (False, True):
        part = tmp_path / f"part-{ids_only}"
        out = tmp_path / f"graphs-{ids_only}"
        b1 = ooc.partition(
            source,
            part,
            ids_only=ids_only,
            metric=metric,
            n_clusters=6,
            cap_rows=len(x),
            spill=2,
            threads=2,
        )
        b2 = ooc.build_shard_graphs(
            part,
            out,
            source=source if ids_only else None,
            n_neighbors=k,
            threads=2,
        )
        assert b2["resumed_shards"] == 0 and b2["build_width"] == k * 2
        assert [s["rows"] for s in b2["shards"]] == sorted(b1["cluster_sizes"], reverse=True)
        assert all(s["exact"] for s in b2["shards"])
        manifest = json.loads((out / "manifest.json").read_bytes())["state"]
        assert manifest["settings"]["metric"] == metric
        for j, n in enumerate(b1["cluster_sizes"]):
            ids = np.fromfile(part / "shards" / f"c{j:05}.ids.bin", "<i8")
            idx, distances = read_graph(out, j, n, k)
            for i, point in enumerate(ids):
                others = ids[ids != point]
                scores = ((expected[others] - expected[point]) ** 2).sum(axis=1)
                order = np.lexsort((others, scores))[:k]
                np.testing.assert_array_equal(idx[i, : len(order)], others[order])
                np.testing.assert_allclose(distances[i, : len(order)], scores[order], rtol=2e-6)
                assert (idx[i, len(order) :] == -1).all()
                assert np.isposinf(distances[i, len(order) :]).all()
            if ids_only:
                old_idx, old_d = read_graph(tmp_path / "graphs-False", j, n, k)
                np.testing.assert_array_equal(idx, old_idx)
                np.testing.assert_array_equal(distances, old_d)
        # An equivalent immutable array can resume a partition made from a path.
        again = ooc.build_shard_graphs(
            part, out, source=x if ids_only else None, n_neighbors=k, threads=2
        )
        assert again["resumed_shards"] == 6
        assert all(s["resumed"] and s["build_seconds"] == 0 for s in again["shards"])


def test_nn_descent_raw_snapshot_and_corruption(tmp_path):
    x = np.random.default_rng(1).normal(size=(1901, 41)).astype("<f4")
    path = tmp_path / "train.f32"
    x.tofile(path)
    for ids_only in (False, True):
        part, out = tmp_path / f"part-{ids_only}", tmp_path / f"graphs-{ids_only}"
        b1 = ooc.partition(x, part, ids_only=ids_only, spill=2, n_clusters=5, cap_rows=len(x))
        kwargs = dict(source=path, dim=x.shape[1]) if ids_only else {}
        result = ooc.build_shard_graphs(
            part, out, n_neighbors=10, build_width=20, brute_force_threshold=0, threads=2, **kwargs
        )
        assert any(not s["exact"] for s in result["shards"])
        for j, n in enumerate(b1["cluster_sizes"]):
            ids = np.fromfile(part / "shards" / f"c{j:05}.ids.bin", "<i8")
            idx, distances = read_graph(out, j, n, 10)
            assert (idx != ids[:, None]).all() and np.isin(idx, ids).all()
            assert (np.diff(np.sort(idx, axis=1), axis=1) > 0).all()
            assert (np.diff(distances, axis=1) >= 0).all()
            scores = ((x[ids, None] - x[idx]) ** 2).sum(axis=2)
            np.testing.assert_allclose(distances, scores, rtol=2e-6)
        if not ids_only:
            vecfile = part / "shards" / "c00000.vecs.bin"
            bad = bytearray(vecfile.read_bytes())
            bad[-1] ^= 1
            vecfile.write_bytes(bad)
            with pytest.raises(ValueError, match="checksum"):
                ooc.build_shard_graphs(part, tmp_path / "bad", n_neighbors=10)
        else:
            with pytest.raises(ValueError, match="changed"):
                ooc.build_shard_graphs(part, out, source=x[::-1].copy(), n_neighbors=10)
            with pytest.raises(ValueError, match="source"):
                ooc.build_shard_graphs(part, out, n_neighbors=10)
