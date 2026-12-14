"""Tests for SQ8 controls, matching and inference."""
from itertools import combinations

import numpy as np
import pytest

from precision_policy import recall_stats
from sq8_schedule import FACTORIAL, SCHEDULES, order, settings, validate
from summarize_sq8 import DATASETS, FAMILY, effects, paired_time


def test_width_and_sampling_are_independent():
    assert {settings(a) for a in FACTORIAL} == {(38, 0), (40, 0), (38, 2), (40, 2)}
    assert settings("w44r3") == (44, 3)
    for name in ("w29r1", "w040r3", "w41r-2", "40-2"):
        with pytest.raises(ValueError):
            settings(name)
    for d in range(5):
        runs = [order(SCHEDULES, i, d) for i in range(10)]
        for a, b in combinations(SCHEDULES, 2):
            assert sum(run.index(a) < run.index(b) for run in runs) == 5


def measurement(arm, seconds):
    w, r = settings(arm)
    return dict(arm=arm, dataset="fixture", seed=1, position=0, mode="sq8", graph_only=False,
                search="sq4", sample_size=4096, wall=seconds, peak_bytes=2**20, graph_recall=.9,
                query_recall=.85, query_hits=[85]*1000, query_us=7, short_queries=0,
                missing_query_ids=0, short_query_rows=[], duplicate_query_ids=0, duplicate_graph_ids=0,
                missing_graph_ids=0, self_ids=0, stats=dict(
                    initial_single_pass_rounds=r, approximate_width=w, adaptive_handoff=False,
                    join_tile_rows=4, progressive_bits=8, intermediate_iterations=0,
                    approximate_iterations=3, raw_graph_seconds=1, join_pairs=[100, 12, 4, 1],
                    emitted_updates=[10, 4, 1, 0], updates=[8, 3, 1, 0], candidate_seconds=[.1]*4,
                    update_generation_seconds=[.1]*4, update_application_seconds=[.1]*4))


def test_reject_ignored_configuration_and_inflated_hits():
    r = measurement("w40r2", 1)
    validate(r, 4)
    with pytest.raises(ValueError):
        validate(r, 0)
    for changed in ("w38r2", "w40r0"):
        with pytest.raises(ValueError):
            validate(dict(r, arm=changed))
    r.update(short_queries=1, short_query_rows=[0], missing_query_ids=8, query_hits=[100]*1000)
    with pytest.raises(ValueError):
        validate(r)
    r["query_hits"][0] = 92
    validate(r)


def test_pairing_and_interaction():
    assert paired_time([1, 10], [.5, 5]) == pytest.approx([-50, -50, -50])
    # Independent +10% time for width and -20% for sampling.
    rows = {arm: {(d, 1): measurement(arm, wall) for d in DATASETS}
            for arm, wall in zip(SCHEDULES, [1, 1.1, .8, .88, .968, .704])}
    for r in effects(rows):
        expected = {"width": 10, "rounds": -20, "interaction": 0, "40": 10, "2": -20}[r["contrast"].split()[0]]
        assert r["seconds_change_pct"] == pytest.approx(expected)
    assert FAMILY == 50
    a = np.full((10, 100), .8)
    b = a.copy()
    b[0] -= .002
    assert recall_stats(a, b, family_size=30)["lower_pp"] < recall_stats(a, b, family_size=10)["lower_pp"]


def test_panel_checks_dataset_seed_coverage_and_order(monkeypatch):
    import summarize_sq8 as report

    # Exercise the panel checks without serializing 300 full hit vectors.
    rows = {a: {} for a in SCHEDULES}
    for d, dataset in enumerate(sorted(DATASETS)):
        for seed in range(10):
            for position, arm in enumerate(order(SCHEDULES, seed, d)):
                r = measurement(arm, 1)
                r.update(dataset=dataset, seed=seed, position=position, extension_sha256="ext",
                         jobs=8, sample_seed=100499, n=5000, dim=128, metric="ip",
                         train_sha256="x", reference_sha256="same", sample_size=4096, test_sha256="test")
                r["stats"]["join_tile_kernel"] = "neon-dotprod"
                rows[arm][dataset, seed] = r
    monkeypatch.setattr(report, "rows_by_arm", lambda _: rows)
    assert report.checked(None, factorial=True) is rows
    key = next(iter(rows[SCHEDULES[0]]))
    a, b = (rows[arm][key] for arm in SCHEDULES[:2])
    a["position"], b["position"] = b["position"], a["position"]
    with pytest.raises(ValueError, match="unbalanced"):
        report.checked(None, factorial=True)
    del rows[SCHEDULES[0]][key]
    with pytest.raises(ValueError, match="rectangular"):
        report.checked(None, factorial=True)
