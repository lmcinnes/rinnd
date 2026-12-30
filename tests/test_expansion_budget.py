"""Expansion budgets on the regular (non-MIPS) SQ paths."""

import pickle

import numpy as np
import pytest
import rinnd


@pytest.mark.parametrize("quantization", ["sq4", "sq8", "sq4_rotated"])
@pytest.mark.parametrize("metric", ["cosine", "euclidean", "sqeuclidean", "l2"])
@pytest.mark.parametrize("rerank", [0, 24])
def test_native_budget(quantization, metric, rerank):
    rng = np.random.default_rng(42)
    data = rng.standard_normal((1500, 37), dtype=np.float32)
    queries = rng.standard_normal((12, 37), dtype=np.float32)
    options = (
        dict(normalize=True, cosine_distance_mode="direct")
        if metric == "cosine"
        else {}
    )
    index = rinnd.RINND(
        data,
        n_neighbors=12,
        metric=metric,
        quantization=quantization,
        n_jobs=1,
        random_state=9,
        rerank_precision="float16",
        **options,
    )
    opts = dict(k=15, candidate_width=40, rerank_width=rerank)
    radius = index.query_quantized(queries, epsilon=0, **opts)
    ids, distances = index.query_quantized(queries, expansion_budget=27, **opts)
    assert ids.min() >= 0 and ids.max() < len(data)
    assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
    assert (np.diff(distances, axis=1) >= 0).all()
    short = index.query_quantized(queries, expansion_budget=1, **opts)
    assert not np.array_equal(short[0], ids)
    for q, row, scores in zip(queries, ids, distances):
        one, d = index.query_one_quantized(q, expansion_budget=27, epsilon=1.0, **opts)
        np.testing.assert_array_equal(row, one)
        np.testing.assert_array_equal(scores, d)
        found = index.query_one_indices_quantized(
            q, expansion_budget=27, epsilon=0.0, **opts
        )
        np.testing.assert_array_equal(row, found)
    # Search scratch is shared between calls. A budget must never leak into the next one.
    for before, after in zip(radius, index.query_quantized(queries, epsilon=0, **opts)):
        np.testing.assert_array_equal(before, after)
    loaded = pickle.loads(pickle.dumps(index))
    np.testing.assert_array_equal(
        ids, loaded.query_quantized(queries, expansion_budget=27, **opts)[0]
    )


def test_small_budget_and_invalid_modes():
    x = np.random.default_rng(29).standard_normal((1200, 16), dtype=np.float32)
    idx = rinnd.RINND(x, n_jobs=1, quantization="sq8", n_neighbors=10, random_state=31)
    ids, d = idx.query_one_quantized(
        x[0], k=300, candidate_width=320, expansion_budget=1
    )
    valid = (ids >= 0).sum()
    assert 0 < valid < len(ids)
    assert (ids[valid:] == -1).all() and np.isposinf(d[valid:]).all()
    with pytest.raises(ValueError, match="positive"):
        idx.query_one_quantized(x[0], expansion_budget=0)
    legacy = rinnd.RINND(
        x, metric="cosine", normalize=True, cosine_distance_mode="int8", n_jobs=1
    )
    with pytest.raises(ValueError, match="SQ4 or SQ8"):
        legacy.query_quantized(x[:1], expansion_budget=5)
