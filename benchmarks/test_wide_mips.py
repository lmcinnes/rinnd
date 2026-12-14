"""Tests for the label-free SQ4 calibration and paired VIBE measurements."""
import h5py
import numpy as np
import pytest

from summarize_wide_mips import group, paired_ci


def test_settings_in_vibe_grid():
    pytest.importorskip("rinnd")
    from vibe_mips_grid import grid
    from wide_mips import SETTINGS
    assert len(set(SETTINGS)) == 6
    assert set(SETTINGS).issubset(grid())


def test_query_bootstrap_keeps_paired_seeds():
    # Both seeds saw the same two queries. Their per-query average is
    # exactly one point for each query, so there is no sampling variation.
    np.testing.assert_array_equal(paired_ci(np.array([[0, 4], [2, -2]])), [1, 1])


def test_reject_changed_tree_and_missing_control():
    with pytest.raises(ValueError, match="incomplete"):
        list(group([dict(dataset="v", seed=42, arm="sq4")]))
    base = dict(dataset="v", seed=42, shape=[5000, 2048], jobs=8, train_sha256="a",
                test_sha256="b", reference_sha256="c", graph_sha256="d",
                pruned_sha256="e", tree_sha256="f", graph_hits=[15]*4096,
                graph_recall=0.5, queries=1000, peak=1, wall=1., encode=0.1,
                stats=dict(progressive_bits=8), learn_sha256=None, records=[])
    builds = [dict(base, arm=a) for a in ("sq4", "sq8", "aware")]
    builds[-1].update(learn_sha256="g", tree_sha256="h")
    with pytest.raises(ValueError, match="changed tree"):
        list(group(builds))


def test_calibration_source_and_overlap(tmp_path):
    pytest.importorskip("rinnd")
    from wide_mips import calibration
    path, sample = tmp_path/"data.h5", tmp_path/"sample.npy"
    rows = np.arange(8192*4, dtype=np.float32).reshape(-1, 4)
    test = -rows[:10]-1
    with h5py.File(path, "w") as f:
        f["learn"] = rows
    a = calibration(path, None, test)
    np.testing.assert_array_equal(a, rows.reshape(32, 256, 4)[:, 64:192].reshape(4096, 4))
    np.save(sample, a)
    np.testing.assert_array_equal(calibration(path, sample, test), a)
    with pytest.raises(ValueError, match="duplicate query"):
        calibration(path, sample, a[:2])


def test_calibration_is_search_only(monkeypatch):
    rinnd = pytest.importorskip("rinnd")
    if not hasattr(rinnd.RINND, "_refit_mips_sq4"):
        pytest.skip("requires bench-internals")
    from wide_mips import calibration_options
    rng = np.random.default_rng(2104)
    x = rng.normal(size=(512, 33)).astype("f")
    q = rng.normal(2, size=(128, 33)).astype("f")
    opts = dict(metric="mips", n_neighbors=12, n_jobs=2, random_state=1,
                quantization="sq4", progressive_build="sq8", rerank_precision="float16")
    monkeypatch.setenv("RINND_MIPS_SQ4_FIT", "1")
    base = rinnd.RINND(x, **opts)
    trial = rinnd.RINND(x, **opts, **calibration_options(q[:100]))
    for a, b in [(base._construction_graph, trial._construction_graph),
                 (base.search_graph, trial.search_graph),
                 (base.export_search_tree(), trial.export_search_tree())]:
        for i, j in zip(a, b):
            np.testing.assert_array_equal(i, j)

    def search(index):
        return index.query_quantized(q[100:], k=10, epsilon=0.005,
                                     candidate_width=10, rerank_width=10)[0]

    expected = search(trial)
    assert np.any(expected != search(base))
    a = q[:100].astype(np.float64)
    base._refit_mips_sq4(stable=True, moments=(a.mean(0).tolist(), (4*a.var(0)).tolist()),
                          passes=1)
    np.testing.assert_array_equal(expected, search(base))
