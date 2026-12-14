import numpy as np
import pytest

from precision_policy import DATASETS, SCHEDULES, compare, recall_stats


def test_bounds_account_for_seed_and_row_variation():
    a = np.full((10, 1000), .8)
    assert recall_stats(a, a)["passes"]
    assert not recall_stats(a[:5], a[:5])["passes"]
    # The mean delta for each seed is zero but shared rows vary substantially.
    b = a.copy()
    b[:, ::2] += .1
    b[:, 1::2] -= .1
    stats = recall_stats(a, b)
    assert stats["seed_status"] == "non_inferior"
    assert stats["lower_pp"] < -.1 and not stats["passes"]
    assert recall_stats(a, b, population=1000)["passes"]
    # A census of vertices still leaves uncertainty from build seeds.
    b = a.copy()
    b[0] -= .05
    assert not recall_stats(a, b, population=1000)["passes"]


def test_pairs_require_matching_samples_and_unique_builds():
    records = [
        dict(dataset=d, mode=m, seed=seed, sampling=arm, initial_single_pass_rounds=rounds,
             jobs=8, k=30, cw=200, rw=200, epsilon=.01, learn=False, dim=128, n=20,
             graph_sample=2, sample_sha256="same", graph_metric="cosine", width=40,
             graph_hits=[30, 27], graph_recall=.95, query_hits=[85] * 1000, recall100=.85,
             bits=int(m[-1]), wall=10 - rounds, graph_phases=6, generation=2, application=1,
             candidates=1, rescore=1, join_pairs=[100, 50, 20], approx_iters=2,
             emitted=[20, 10, 5], changes=[10, 5, 2])
        for d in DATASETS for m, policy in SCHEDULES.items() for seed in (10, 20)
        for arm, rounds in (("default", 0), (policy, 2))
    ]
    results = compare(records)
    assert len(results) == 10
    assert all(r["wall_saved_pct"] == pytest.approx(20) for r in results)
    assert all(r["paired_wall_saved_pct"] == pytest.approx(20) for r in results)
    assert all(r["query_seed_status"] == "insufficient_seeds" for r in results)
    with pytest.raises(ValueError, match="duplicate"):
        compare(records + [records[0]])
    with pytest.raises(ValueError, match="unpaired"):
        compare(records[:-1])
    with pytest.raises(ValueError, match="join_tile_rows"):
        compare([dict(records[0], join_tile_rows=2), *records[1:]])
    records[0]["sample_sha256"] = "changed"
    with pytest.raises(ValueError, match="sample_sha256"):
        compare(records)
