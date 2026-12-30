"""Rotated query and database codes share a transform. Reranking uses the input space."""

import pickle

import numpy as np
import pytest
import rinnd


@pytest.mark.parametrize("metric", ["cosine", "euclidean", "l2", "sqeuclidean"])
@pytest.mark.parametrize("clip", [0.0, None])
def test_rotation_only_changes_code_distances(metric, clip):
    rng = np.random.default_rng(125)
    x = rng.standard_normal((1400, 73), dtype=np.float32)
    queries = rng.standard_normal((16, 73), dtype=np.float32)
    options = dict(
        n_neighbors=13, random_state=11, n_jobs=1, metric=metric, quantization_clip=clip
    )
    if metric == "cosine":
        options.update(normalize=True, cosine_distance_mode="direct")
    plain = rinnd.RINND(x, quantization="sq4", **options)
    rotated = rinnd.RINND(x, quantization="sq4_rotated", **options)
    assert rotated.quantization == "sq4_rotated"
    info = rotated.storage_info()
    assert info["encoding"] == "sq4_affine_rotated"
    assert info["code_bytes"] == plain.storage_info()["code_bytes"]
    assert (
        info["metadata_bytes"]
        == plain.storage_info()["metadata_bytes"] + 4 * x.shape[1]
    )
    for a, b in zip(plain.search_graph[:2], rotated.search_graph[:2]):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(plain.export_search_tree(), rotated.export_search_tree()):
        np.testing.assert_array_equal(a, b)
    opts = dict(k=12, candidate_width=64, rerank_width=64, expansion_budget=60)
    ids, dist = rotated.query_quantized(queries, **opts)
    assert (ids >= 0).all()
    if metric == "cosine":
        y = x / np.linalg.norm(x, axis=1, keepdims=True)
        q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
        truth = 1 - np.einsum("ijd,id->ij", y[ids], q)
    else:
        truth = np.linalg.norm(x[ids] - queries[:, None], axis=-1)
        if metric == "sqeuclidean":
            truth **= 2
    np.testing.assert_allclose(dist, truth, rtol=2e-5, atol=2e-6)
    raw = dict(opts, rerank_width=0)
    scores = rotated.query_quantized(queries, **raw)
    assert not np.array_equal(scores[0], plain.query_quantized(queries, **raw)[0])
    restored = pickle.loads(pickle.dumps(rotated))
    assert restored.storage_info() == info
    for a, b in zip(scores, restored.query_quantized(queries, **raw)):
        np.testing.assert_array_equal(a, b)


def test_rotated_code_retrieval():
    # An unrotated query scored against rotated codes fails even self-retrieval.
    x = np.random.default_rng(1).standard_normal((2200, 256), dtype=np.float32)
    idx = rinnd.RINND(
        x,
        quantization="sq4_rotated",
        metric="cosine",
        normalize=True,
        cosine_distance_mode="direct",
        n_neighbors=25,
        n_jobs=2,
        random_state=15,
    )
    ids, scores = idx.query_quantized(x[:50], k=1, candidate_width=80, rerank_width=0)
    assert np.isfinite(scores).all()
    assert (ids[:, 0] == np.arange(len(ids))).mean() >= 0.98


def test_incompatible_modes():
    x = np.random.default_rng(1).standard_normal((300, 24), dtype=np.float32)
    for kwargs in [
        dict(metric="mips"),
        dict(quantization_dims=8),
        dict(quantization_dims=0.9),
    ]:
        with pytest.raises(ValueError, match="sq4_rotated"):
            rinnd.RINND(x, quantization="sq4_rotated", **kwargs)
    with pytest.raises(ValueError, match="normalize=True"):
        rinnd.RINND(x, quantization="sq4_rotated", metric="cosine")
