"""Correctness checks for the covariance fit and expansion-budget experiments."""
import numpy as np
import pytest

rinnd = pytest.importorskip("rinnd")
from mips95 import model
from mips_bounds import timing


def test_moment_decomposition():
    x = np.random.default_rng(34).normal(size=(2048, 8))
    shifted = x + x[:, :1] * np.arange(8) + 1
    for rank in (1, 2, 4, 8):
        kw = model(shifted, rank, penalty=1.)
        mu, diag = kw["moments"]
        u = np.array([mu, *kw["factors"]])
        approx = u.T @ u + np.diag(diag)
        np.testing.assert_allclose(approx.diagonal(), (shifted**2).mean(0))
        assert np.min(diag) >= 0
        assert len(u) == rank
    with pytest.raises(ValueError):
        model(x, 3)

    # The wide path projects onto a small subspace. On a rank-seven
    # centered sample it should recover every nonzero component.
    rng = np.random.default_rng(903)
    a = rng.normal(size=(128, 7)) @ rng.normal(size=(7, 513))
    kw = model(a, 8, penalty=1.)
    assert np.max(kw["moments"][1]) < 1e-10
    u = np.array(kw["factors"])
    np.testing.assert_allclose(u.T @ u, np.cov(a.T, bias=True), atol=1e-10)


@pytest.mark.skipif(not hasattr(rinnd.RINND, "_mips_visits"), reason="requires bench-internals")
def test_construction_fit_matches_reference_and_checks_inputs():
    rng = np.random.default_rng(803)
    x = rng.normal(size=(381, 17)).astype("f")
    learn = rng.normal(size=(4111, 17)).astype("f")
    labels = np.argsort(-(learn @ x.T), axis=1)[:, :32].astype("i")
    args = dict(metric="mips", n_neighbors=12, random_state=42, n_jobs=1,
                query_sample=learn, query_neighbors=labels, quantization="sq4",
                query_sample_options={"sq4_rank": 8})
    idx = rinnd.RINND(x, **args)
    q = rng.normal(size=(42, 17)).astype("f")
    native = timing(idx, q, 10, "visits:23:4")
    idx._refit_mips_sq4(**model(learn, 8, divisor=2.), batched=False)
    replay = timing(idx, q, 10, "visits:23:4")
    for a, b in zip(native[:2], replay[:2]):
        np.testing.assert_array_equal(a, b)
    for bad in (dict(quantization="sq8"), dict(metric="euclidean"),
                dict(query_sample_options={"sq4_rank": 3}),
                dict(query_sample=learn[:0], query_neighbors=labels[:0])):
        with pytest.raises(ValueError, match="sq4_rank"):
            rinnd.RINND(x, **dict(args, **bad))


def test_serial_driver_uses_one_call_per_query():
    from mips95_confirmation import serial

    class Index:
        def __init__(self):
            self.calls = 0

        def query_one_indices_quantized(self, vector, **kw):
            self.calls += 1
            assert vector.ndim == 1
            assert kw == dict(candidate_width=150, rerank_width=150, k=100, epsilon=.002)
            return np.arange(100)

    idx = Index()
    ids, latencies = serial(idx, np.ones((71, 5)), "graph:0.002", 150)
    assert ids.shape == (71, 100) and len(latencies) == 71
    assert idx.calls == 32 + 71


@pytest.mark.skipif(not hasattr(rinnd.RINND, "_mips_visits"), reason="requires bench-internals")
@pytest.mark.parametrize("bits", ["sq4", "sq8"])
def test_visits_and_encoder(bits):
    rng = np.random.default_rng(507)
    data = rng.normal(size=(997, 33)).astype("f")
    q = rng.normal(size=(64, 33)).astype("f")
    q[0] = 0
    idx = rinnd.RINND(data, metric="mips", quantization=bits, random_state=3, n_jobs=2)
    reference = timing(idx, q, 10, "graph:0.002")
    for limit, batch in [(3, 1), (43, 4), (32, 32), (2000, 16)]:
        ids, work, _ = timing(idx, q, 10, f"visits:{limit}:{batch}")
        assert np.all((work[:, 0] > 0) & (work[:, 0] <= min(limit, len(data))))
        assert np.all(work[:, 1] <= len(data))
        np.testing.assert_array_equal(work[:, 2], work[:, 0] == limit)
        assert ids.min() >= 0 and ids.max() < len(data)
        assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
        many, distances = idx.query_quantized(q, k=10, candidate_width=20, rerank_width=20, epsilon=0.02)
        np.testing.assert_array_equal(ids, many)
        np.testing.assert_allclose(distances, -np.einsum("ij,ikj->ik", q, data[many]), atol=1e-3)
    again = timing(idx, q, 10, "graph:0.002")
    for old, new in zip(reference[:2], again[:2]):
        np.testing.assert_array_equal(old, new)
    for invalid in [(0, 1), (10, 0), (10, 33)]:
        with pytest.raises(ValueError):
            idx._mips_visits(*invalid)
    with pytest.raises(ValueError):
        rinnd.RINND(data, quantization=bits, n_jobs=2)._mips_visits(10)
    kw = model(q, 8)
    for bad in (dict(factors=[[1.0]]), dict(factors=[q[1].tolist()]*2), dict(batched=True, passes=0)):
        with pytest.raises(ValueError):
            idx._refit_mips_sq4(**dict(kw, **bad))
    for rank in (1, 2, 4, 8):
        kw = model(q, rank)
        idx._refit_mips_sq4(**kw)
        a = timing(idx, q, 10, "visits:100:8")
        idx._refit_mips_sq4(**kw, batched=True)
        b = timing(idx, q, 10, "visits:100:8")
        for old, new in zip(a[:2], b[:2]):
            np.testing.assert_array_equal(old, new)
