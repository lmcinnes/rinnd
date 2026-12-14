"""Opt-in learned SQ4 MIPS encoding and fixed-index replay."""
import numpy as np
import pytest

from centered_mips import profile

rinnd = pytest.importorskip("rinnd")
pytestmark = pytest.mark.skipif(not hasattr(rinnd.RINND, "_refit_mips_sq4"),
                                reason="requires bench-internals")


@pytest.mark.parametrize("rerank", ["float16", "float32"])
def test_adapted_sq4_refit(monkeypatch, rerank):
    rng = np.random.default_rng(472)
    x = rng.standard_normal((512, 33), dtype=np.float32)
    q = rng.standard_normal((284, 33), dtype=np.float32) + 2
    learn, test = q[:250], q[250:]
    labels = np.argsort(-(learn @ x.T), axis=1)[:, :30].astype(np.int32)
    opts = dict(metric="mips", quantization="sq4", rerank_precision=rerank, n_jobs=2,
                n_neighbors=12, random_state=42, progressive_build="sq8")
    adapt = dict(query_sample=learn, query_neighbors=labels)
    monkeypatch.setenv("RINND_CENTER_SQ8", "1")
    monkeypatch.delenv("RINND_MIPS_SQ4_FIT", raising=False)
    base = rinnd.RINND(x, **opts, **adapt)
    plain = rinnd.RINND(x, **opts)
    monkeypatch.setenv("RINND_MIPS_SQ4_FIT", "1")
    trial = rinnd.RINND(x, **opts, **adapt)
    no_sample = rinnd.RINND(x, **opts)

    def run(index):
        # Return the entire shortlist. Extra reranking can hide differences
        # in the codes when every true top-10 neighbor already survived.
        return index.query_quantized(test, k=10, epsilon=0.005, candidate_width=10, rerank_width=10)

    for a, b in zip(run(plain), run(no_sample)):
        np.testing.assert_array_equal(a, b)
    original = run(base)
    _, ranges = base._refit_mips_sq4()
    for a, b in zip(original, run(base)):
        np.testing.assert_array_equal(a, b)
    mean, variance = profile(learn)
    moments = mean.tolist(), (variance*4).tolist()
    base._refit_mips_sq4(stable=True, moments=moments, passes=1)
    for a, b in zip(run(base), run(trial)):
        np.testing.assert_array_equal(a, b)
    assert np.any(original[0] != run(trial)[0])
    for attr in ("_construction_graph", "search_graph"):
        for a, b in zip(getattr(base, attr), getattr(trial, attr)):
            np.testing.assert_array_equal(a, b)
    for option in (dict(ranges=ranges, stable=True), dict(clip=0.5), dict(passes=1),
                   dict(moments=([1], [2]), passes=1)):
        with pytest.raises(ValueError):
            base._refit_mips_sq4(**option)
    with pytest.raises(ValueError):
        rinnd.RINND(x, quantization='sq4', n_jobs=2)._refit_mips_sq4()
