"""End-to-end tests of the native partitioner, without a PyNNDescent runtime."""

import hashlib
import json

import numpy as np
import pytest

ooc = pytest.importorskip("rinnd_ooc")


@pytest.mark.parametrize("metric", ["cosine", "euclidean", "sqeuclidean"])
def test_membership_model_and_order(tmp_path, metric):
    x = np.random.default_rng(17).normal(size=(9013, 13)).astype("<f4")
    path = tmp_path / "input.npy"
    np.save(path, x)
    options = dict(
        n_clusters=7,
        spill=3,
        sample_size=1025,
        cap_rows=6600,
        metric=metric,
        memory_budget_bytes=3 << 20,
        threads=2,
    )
    out = tmp_path / "build"
    report = ooc.partition(path, out, **options)
    assert report["data_sha256"] == hashlib.sha256(x).hexdigest()
    assert report["workspace_bytes"] <= options["memory_budget_bytes"]
    assert report["block_rows"] < len(x)
    config = json.loads((out / "manifest.json").read_text())["state"]
    assert config["rows_written"] == len(x)
    assert config["config"]["metric"] == metric
    centers = np.fromfile(out / "centroids.f32", "<f4").reshape(7, -1)
    offsets = np.fromfile(out / "offsets.f32", "<f4")
    assert (offsets >= 0).all()
    labels = np.fromfile(out / "labels.u32", "<u4").reshape(-1, 3)
    values = x.copy()
    if metric == "cosine":
        values /= np.linalg.norm(x.astype("f8"), axis=1, keepdims=True)
    cost = ((values[:, None, :] - centers) ** 2).sum(axis=2) + offsets
    selected = np.take_along_axis(cost, labels, axis=1)
    np.testing.assert_allclose(selected, np.sort(cost, axis=1)[:, :3], rtol=2e-6)
    assert (np.diff(np.sort(labels, axis=1), axis=1) > 0).all()
    for j, size in enumerate(report["cluster_sizes"]):
        assert size <= options["cap_rows"]
        root = out / "shards" / f"c{j:05}"
        ids = np.fromfile(root.with_suffix(".ids.bin"), "<i8")
        vecs = np.fromfile(root.with_suffix(".vecs.bin"), "<f4").reshape(size, x.shape[1])
        np.testing.assert_array_equal(ids, np.flatnonzero((labels == j).any(axis=1)))
        np.testing.assert_array_equal(vecs, values[ids])
    assert sum(report["cluster_sizes"]) == 3 * len(x)
    # Source identity follows raw array contents across formats.
    raw = tmp_path / "rows.f32"
    x.tofile(raw)
    assert ooc.partition(raw, out, dim=x.shape[1], **options)["resumed_rows"] == len(x)
    assert ooc.partition(x, out, **options)["resumed_rows"] == len(x)
    with pytest.raises(ValueError, match="changed"):
        ooc.partition(path, out, seed=13, **options)
    x[-1, -1] += 1
    with pytest.raises(ValueError, match="changed"):
        ooc.partition(x, out, **options)
    with (out / "labels.u32").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="length"):
        ooc.partition(path, out, **options)


def test_invalid_source_and_private_directory(tmp_path):
    x = np.ones((12, 7), dtype="f")
    out = tmp_path / "build"
    for kwargs in (
        dict(spill=4),
        dict(sample_size=3),
        dict(threads=0),
        dict(epochs=0),
        dict(cap_headroom=1),
        dict(memory_budget_bytes=1),
    ):
        with pytest.raises(ValueError):
            ooc.partition(x, out, n_clusters=4, **kwargs)
    with pytest.raises(ValueError, match="C-order"):
        ooc.partition(x.T, out, n_clusters=4)
    np.save(tmp_path / "double.npy", x.astype("d"))
    with pytest.raises(ValueError, match="float32"):
        ooc.partition(tmp_path / "double.npy", out, n_clusters=4)
    x[7] = 0
    with pytest.raises(ValueError, match="nonzero"):
        ooc.partition(x, out, n_clusters=4, metric="cosine")
    assert not out.exists()
    out.mkdir()
    keep = out / "labels.u32"
    keep.write_bytes(b"mine")
    with pytest.raises(ValueError, match="empty"):
        ooc.partition(x, out, n_clusters=4)
    assert keep.read_bytes() == b"mine"
