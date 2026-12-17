"""The public MIPS options must also work without benchmark instrumentation."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import rinnd


def arrays(d=19):
    rng = np.random.default_rng(401)
    data = rng.normal(size=(331, d)).astype('f')
    sample = rng.normal(size=(143, d)).astype('f')
    labels = np.argsort(-(sample @ data.T), axis=1)[:, :32].astype('i')
    return data, sample, labels


@pytest.mark.parametrize("quantization", ["sq4", "sq8"])
@pytest.mark.parametrize("precision", ["float16", "float32"])
def test_budget_is_per_query(quantization, precision):
    data, queries, labels = arrays()
    idx = rinnd.RINND(data, metric="mips", n_neighbors=12, random_state=9, n_jobs=1,
                      quantization=quantization, rerank_precision=precision,
                      query_sample=queries, query_neighbors=labels,
                      query_aware_sq4=quantization == "sq4")
    kw = dict(k=10, epsilon=0.003, candidate_width=32, rerank_width=20)
    queries = queries[:12]
    old = idx.query_quantized(queries, **kw)
    plain = idx.query(queries, k=10)
    budget = dict(kw, expansion_budget=51)
    ids, scores = idx.query_quantized(queries, **budget)
    assert ids.min() >= 0
    assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
    for i, q in enumerate(queries):
        one, d = idx.query_one_quantized(q, **budget)
        np.testing.assert_array_equal(ids[i], one)
        np.testing.assert_array_equal(scores[i], d)
        found = idx.query_one_indices_quantized(q, **dict(budget, epsilon=1.))
        np.testing.assert_array_equal(one, found)
        np.testing.assert_array_equal(old[0][i], idx.query_one_indices_quantized(q, **kw))
    np.testing.assert_array_equal(plain[0], idx.query(queries, k=10)[0])
    # The query and the selection of its limit use the same workspace lock.
    def query(i):
        return idx.query_one_indices_quantized(queries[i % len(queries)], **(kw if i % 2 else budget))
    with ThreadPoolExecutor(4) as pool:
        for i, actual in enumerate(pool.map(query, range(96))):
            np.testing.assert_array_equal((old[0] if i % 2 else ids)[i % len(queries)], actual)
    with pytest.raises(ValueError, match="expansion_budget"):
        idx.query_one_indices_quantized(queries[0], **dict(budget, expansion_budget=0))


@pytest.mark.parametrize("dim,rank", [(7, 1), (8, 8), (129, 8), (513, 1)])
def test_auto_rounding_without_labels(dim, rank):
    x, q, _ = arrays(dim)
    kw = dict(metric="mips", n_neighbors=12, random_state=81, n_jobs=1, quantization="sq4",
              query_aware_sq4=True, query_sample=q[:, ::-1])
    idx = rinnd.RINND(x, **kw)
    explicit = rinnd.RINND(x, **kw, query_sample_options={"sq4_rank": rank})
    ordinary = rinnd.RINND(x, **dict(kw, query_aware_sq4=False, query_sample=None))
    for a, b in zip(idx.search_graph, ordinary.search_graph):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(idx.export_search_tree(), ordinary.export_search_tree()):
        np.testing.assert_array_equal(a, b)
    opts = dict(k=10, candidate_width=20, rerank_width=0, expansion_budget=20)
    predicted = idx.query_quantized(q, **opts)
    for a, b in zip(predicted, explicit.query_quantized(q, **opts)):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(predicted[1], ordinary.query_quantized(q, **opts)[1])


def test_mips_options_validation():
    x, q, _ = arrays()
    kw = dict(quantization="sq4", n_jobs=1, metric="mips", query_aware_sq4=True, query_sample=q)
    for bad in (dict(metric="euclidean"), dict(quantization="sq8"), dict(query_sample=None),
                dict(query_sample=q[:0]), dict(query_sample_options={"sq4_rank": 5}),
                dict(query_sample_options={"edges": 0})):
        with pytest.raises(ValueError):
            rinnd.RINND(x, **dict(kw, **bad))
    for idx in (rinnd.RINND(x, metric="mips", n_jobs=1),
                rinnd.RINND(x, quantization="sq8", n_jobs=1)):
        with pytest.raises(ValueError):
            idx.query_one_indices_quantized(q[0], expansion_budget=20)
    q[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        rinnd.RINND(x, **kw)
