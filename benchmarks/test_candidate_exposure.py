"""Checks for the candidate experiments and their paired measurements."""
import json

import pytest

from candidate_exposure import audit, settings
from summarize_exposure import builds, diagnostics


def test_exposure_options():
    assert not settings("base")
    assert settings("anchor-80-3") == dict(
        RINND_EXPOSURE="anchor", RINND_EXPOSURE_LEVEL="80", RINND_EXPOSURE_ROUNDS="3")
    assert settings("old-8-3+fast-12-3") == {**settings("old-8-3"), **settings("fast-12-3")}
    for value in ("unknown-40-2", "anchor-101-2", "random-257-2", "shared-8-0",
                  "history-0-3", "old-8-3+degree-8-3"):
        with pytest.raises(ValueError):
            settings(value)


def test_separate_comparison_and_proposal_counts(tmp_path):
    sample = audit("EXPOSURE 20 18 14 12 5 2", 1)
    with pytest.raises(RuntimeError):
        audit("", 1)
    lists = audit("LISTS 10 15 25 2 12 20 40 4\nEXPOSURE 20 18 14 12 5 2", 1, True)
    assert lists[0]["union_squares"] == 40
    path = tmp_path / "audit"
    path.write_text(json.dumps(dict(dataset="a", seed=3, arm="base", mode="sq4", audit=sample)))
    [r] = diagnostics(path)
    assert (r["within_hub"], r["across_hubs"], r["repeated"], r["novel"]) == (2, 4, 7, 3)


def test_paired_delivery_and_invalid_inputs(tmp_path):
    path = tmp_path / "pair"

    def save(rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return list(builds(path))

    stats = dict(raw_graph_seconds=1.0, candidate_seconds=[0.1, 0.1], update_generation_seconds=[0.2, 0.1],
                 update_application_seconds=[0.1, 0.01], join_pairs=[10, 5], emitted_updates=[3, 2],
                 updates=[1, 0])
    a = dict(dataset="d", mode="sq8", arm="base", seed=5, graph_only=True, jobs=8,
             wall=1.0, peak_bytes=1, delivered_seconds=2.0, delivered_peak_bytes=2**20,
             stats=stats, graph_hits=[30, 28], sample_size=2, sample_seed=42,
             reference_sha256="ref", train_sha256="train", extension_sha256="ext",
             n=200, dim=100, audit=[])
    b = dict(a, arm="anchor-80-3", delivered_seconds=1.5, graph_hits=[30, 29])
    [summary] = save([b, a])
    assert summary["wall_pct"] == -25
    assert summary["rss_mib"] == 1
    assert summary["graph_pp"] == pytest.approx(100/60)
    assert "query_pp" not in summary
    for mismatch in (dict(seed=6), dict(reference_sha256="x"), dict(audit=[1]),
                     dict(stats=dict(stats, join_pairs=[11, 5]))):
        with pytest.raises(ValueError):
            save([a, dict(b, **mismatch)])
