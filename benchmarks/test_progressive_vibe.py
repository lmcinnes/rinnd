"""Reference checks for the sampled graph comparisons on VIBE."""

import numpy as np
import pytest

rinnd = pytest.importorskip("rinnd")
from progressive_vibe import (
    augment_mips, blocked_mips_truth, graph_truth, handoff_options, paired_graph_deltas, query_recall,
    resolve_handoff, training_reference,
)


def test_proposed_handoff_selects_only_the_requested_precision():
    assert resolve_handoff("proposed", "sq4") == "early"
    assert resolve_handoff("proposed", "sq8") == "adaptive"
    for mode in ("sq4", "sq8"):
        for name in ("default", "pilot", "early", "adaptive"):
            assert resolve_handoff(name, mode) == name


def test_tile_overrides_are_scoped(monkeypatch):
    import os

    keys = ("RINND_SQ4_TILE", "RINND_SQ8_TILE")
    for k in keys:
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError):
        with handoff_options("tile-auto", {}) as opts:
            assert opts == {}
            assert all(os.environ[k] == "auto" for k in keys)
            raise RuntimeError
    assert all(k not in os.environ for k in keys)
    monkeypatch.setenv(keys[0], "0")
    with pytest.raises(ValueError, match="unset"):
        with handoff_options("tile-2", {}):
            pass
    assert os.environ[keys[0]] == "0"


@pytest.mark.skipif(not hasattr(rinnd.RINND, "_construction_graph"), reason="needs bench-internals")
@pytest.mark.parametrize("mode", ["sq4", "sq8"])
def test_auto_tile_matches_untiled_graph(monkeypatch, mode):
    for k in ("RINND_SQ4_TILE", "RINND_SQ8_TILE"):
        monkeypatch.delenv(k, raising=False)
    data = np.random.default_rng(131).standard_normal((700, 129), dtype=np.float32)
    kwargs = dict(n_neighbors=30, n_trees=3, progressive_build=mode, n_jobs=2, random_state=47)
    with handoff_options("tile-0", kwargs) as opts:
        untiled = rinnd.RINND(data, **opts)
    with handoff_options("tile-auto", kwargs) as opts:
        auto = rinnd.RINND(data, **opts)
    assert untiled.build_stats["join_tile_rows"] == 0
    assert untiled.build_stats["join_tile_kernel"] is None
    stats = auto.build_stats
    assert stats["join_tile_rows"] == {
        None: 0, "neon-dotprod": 4, "avx512vnni": 4, "avxvnni": 2, "avx2": 2,
    }[stats["join_tile_kernel"]]
    assert stats["updates"] == untiled.build_stats["updates"]
    for x, y in zip(untiled.neighbor_graph, auto.neighbor_graph):
        assert x.tobytes() == y.tobytes()


def test_blocked_mips_reference_matches_full_including_partial_blocks():
    x = np.random.default_rng(9).standard_normal((554, 63), dtype=np.float32)
    sample, truth = blocked_mips_truth(x, 30, 513, 93, block=55)
    rows, expected = graph_truth(augment_mips(x), False, 30, 513, 93)
    np.testing.assert_array_equal(sample, rows)
    np.testing.assert_array_equal(np.sort(truth, axis=1), np.sort(expected, axis=1))


def test_cache_separates_metrics_seeds_and_data(tmp_path):
    x = np.random.default_rng(19).standard_normal((71, 7), dtype=np.float32)
    for metric, seed in [("ip", 13), ("ip", 13), ("cosine", 13), ("ip", 14)]:
        sample, truth = training_reference(x, metric, 5, 32, seed, tmp_path)
        expected = graph_truth(augment_mips(x) if metric == "ip" else x, metric == "cosine", 5, 32, seed)
        np.testing.assert_array_equal(sample, expected[0])
        np.testing.assert_array_equal(truth, expected[1])
    assert len(list(tmp_path.glob("*.npz"))) == 3
    x[0, 0] += 1
    training_reference(x, "ip", 5, 32, 14, tmp_path)
    assert len(list(tmp_path.glob("*.npz"))) == 4


def test_handoff_overrides_are_scoped(monkeypatch):
    import os

    for name in ("RINND_CODE_ITERS", "RINND_REFRESH"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError):
        with handoff_options("pilot", {}) as opts:
            assert opts == dict(initial_single_pass_rounds=2, n_iters=3)
            assert os.environ["RINND_CODE_ITERS"] == "2"
            assert os.environ["RINND_REFRESH"] == "0"
            raise RuntimeError
    assert "RINND_CODE_ITERS" not in os.environ and "RINND_REFRESH" not in os.environ
    with handoff_options("default", {}) as opts:
        assert opts == {}


@pytest.mark.skipif(not hasattr(rinnd.RINND, "_construction_graph"), reason="needs bench-internals")
@pytest.mark.parametrize("mode", ["sq4", "sq8"])
def test_mips_handoff_measures_actual_augmented_build(mode):
    data = np.random.default_rng(91).standard_normal((650, 63), dtype=np.float32)
    base = dict(n_jobs=2, n_neighbors=15, n_trees=3, progressive_build=mode,
                delta=0.0, random_state=28)
    with handoff_options("pilot", base) as opts:
        index = rinnd.RINND(data, metric="mips", quantization="sq4", **opts)
        augmented = rinnd.RINND(augment_mips(data), graph_only=True, **opts)
    with pytest.raises(NotImplementedError):
        _ = index.neighbor_graph
    assert index.build_stats["approximate_iterations"] == 2
    assert len(index.build_stats["updates"]) == 3
    np.testing.assert_array_equal(index._construction_graph[0], augmented.neighbor_graph[0])
    assert index.build_stats["updates"] == augmented.build_stats["updates"]


@pytest.mark.skipif(not hasattr(rinnd.RINND, "_construction_graph"), reason="needs bench-internals")
def test_short_sq4_refresh_two_matches_public_settings():
    data = np.random.default_rng(117).standard_normal((800, 129), dtype=np.float32)
    base = dict(n_jobs=2, n_neighbors=30, n_trees=4, progressive_build="sq4",
                delta=0.0, random_state=32, graph_only=True)
    with handoff_options("refresh-two", base) as opts:
        candidate = rinnd.RINND(data, **opts)
    public = rinnd.RINND(data, initial_single_pass_rounds=2, n_iters=4, **base)
    assert public.build_stats["approximate_iterations"] == 2
    assert public.build_stats["updates"] == candidate.build_stats["updates"]
    for old, new in zip(public.neighbor_graph, candidate.neighbor_graph):
        assert old.tobytes() == new.tobytes()


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "augmented_l2"])
def test_graph_truth_compares_sample_against_entire_training_set(metric):
    data = np.random.default_rng(4).normal(size=(177, 16)).astype(np.float32)
    if metric == "augmented_l2":
        data = augment_mips(data)
        norm2 = np.einsum("ij,ij->i", data, data)
        np.testing.assert_allclose(norm2, norm2.max(), rtol=1e-6)
    rows, truth = graph_truth(data, metric == "cosine", 13, 71)
    assert len(np.unique(rows)) == len(rows)
    x = data.astype(np.float64)
    if metric == "cosine":
        x /= np.linalg.norm(x, axis=1)[:, None]
    distances = np.linalg.norm(x[rows, None, :] - x[None, :, :], axis=2)
    distances[np.arange(len(rows)), rows] = np.inf
    expected = np.argsort(distances, axis=1)[:, :13]
    np.testing.assert_array_equal(np.sort(truth, axis=1), np.sort(expected, axis=1))


@pytest.mark.parametrize("control,policy", [("default", "single-pass"), ("early", "adaptive")])
def test_paired_uncertainty_uses_rows_shared_across_seeds(control, policy):
    common = dict(
        dataset="fixture", mode="sq4", k=10, graph_metric="cosine", sample_sha256="same", n=20,
    )
    records = [
        dict(common, seed=seed, sampling=name, graph_hits=hits)
        for seed in (42, 73)
        for name, hits in ((control, [9, 9, 8]), (policy, [9, 10, 7]))
    ]
    [result] = paired_graph_deltas(records)
    assert result["control"] == control and result["sampling"] == policy
    assert result["graph_recall_delta"] == pytest.approx(0)
    half = 1.96 * 0.1 * np.sqrt((1 - 3 / 20) / 3)
    assert result["row_sampling_ci95"] == pytest.approx([-half, half])
    records[1]["sample_sha256"] = "different"
    with pytest.raises(ValueError, match="sample_sha256"):
        list(paired_graph_deltas(records))


def test_query_recall_does_not_credit_missing_or_duplicate_ids():
    data = np.array([[1, 0], [1, 1], [0, 0.1]], np.float32)
    query = np.array([[1, 0]], np.float32)
    found = np.array([[0, 0, 1, -1]])
    assert query_recall(data, query, found, [-1.0], "ip") == 0.5
    assert query_recall(data, query, found, [0.0], "normalized") == 0.25


def test_serial_latency_sweep_checks_each_query(tmp_path, capsys):
    from argparse import Namespace
    import json

    import h5py
    from single_query_vibe import run

    rng = np.random.default_rng(45)
    train = rng.standard_normal((175, 37), dtype=np.float32)
    queries = rng.standard_normal((11, 37), dtype=np.float32)
    dataset = tmp_path / "small.hdf5"
    with h5py.File(dataset, "w") as f:
        f.attrs["distance"] = "euclidean"
        f["train"] = train
        f["test"] = queries
        d = np.linalg.norm(train[None, :, :] - queries[:, None, :], axis=2)
        f["distances"] = np.sort(d, axis=1)[:, :5]
    run(Namespace(
        dataset=str(dataset), k=5, sample_queries=7, seed=42, jobs=2, learn=False,
        baseline_extension=None, build="sq4", widths=[(12, 0), (12, 9)], eps=[0.01], runs=2,
    ))
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["rerank_width"] for r in rows] == [0, 9]
    for row in rows:
        assert row["queries"] == 7 and len(row["seconds"]) == 2
        assert row["p50_us"] <= row["p95_us"] <= row["p99_us"]
        assert row["median_qps"] > 0 and 0 <= row["recall"] <= 1
