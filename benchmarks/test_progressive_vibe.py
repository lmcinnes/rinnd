"""Reference checks for the sampled graph comparisons on VIBE."""

import numpy as np
import pytest

pytest.importorskip("rinnd")
from progressive_vibe import augment_mips, graph_truth, paired_graph_deltas, query_recall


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


def test_paired_uncertainty_uses_rows_shared_across_seeds():
    common = dict(
        dataset="fixture", mode="sq4", k=10, graph_metric="cosine", sample_sha256="same", n=20,
    )
    records = [
        dict(common, seed=seed, sampling=name, graph_hits=hits)
        for seed in (42, 73)
        for name, hits in (("default", [9, 9, 8]), ("single-pass", [9, 10, 7]))
    ]
    [result] = paired_graph_deltas(records)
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
