"""Check Euclidean reference distances and held-out VIBE query selection."""
import numpy as np
import pytest

from euclidean_workloads import reference


def test_l2_reference_matches_direct_search():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((148, 23)).astype("f")
    q = rng.standard_normal((17, 23)).astype("f")
    q[0] = x[46]
    d = np.linalg.norm(q.astype("d")[:, None] - x, axis=-1)
    batches = list(reference(x, q, k=100, block=5))
    assert [s for s, _, _ in batches] == [0, 5, 10, 15]
    np.testing.assert_array_equal(np.vstack([ids for _, ids, _ in batches]), d.argsort(axis=1)[:, :100])
    np.testing.assert_allclose(np.vstack([ds for _, _, ds in batches]), np.sort(d)[:, :100])


def test_query_splits():
    pytest.importorskip("rinnd")
    from mips_public import subset

    a, b = subset(1000, "tuning"), subset(1000, "confirmation")
    assert len(a) == 200 and len(b) == 800 and len(set(a) | set(b)) == 1000
