"""Checks for the candidate experiments and their paired measurements."""
import json

import pytest

from candidate_exposure import audit, coverage, settings
from summarize_exposure import builds, diagnostics, recovery


def test_exposure_options():
    assert not settings("base")
    assert settings("anchor-80-3") == dict(
        RINND_EXPOSURE="anchor", RINND_EXPOSURE_LEVEL="80", RINND_EXPOSURE_ROUNDS="3")
    assert settings("old-8-3+fast-12-3") == {**settings("old-8-3"), **settings("fast-12-3")}
    assert settings("bridge-4-2+width-28-1") == dict(
        RINND_RANK="bridge", RINND_RANK_SCALE="2", RINND_RANK_POWER="4", RINND_RANK_ROUNDS="2",
        RINND_EARLY_CANDIDATES="28", RINND_EARLY_ROUNDS="1")
    assert settings("full-16-99")["RINND_RANK_SCALE"] == "16"
    for value in ("unknown-40-2", "anchor-101-2", "random-257-2", "shared-8-0",
                  "history-0-3", "old-8-3+degree-8-3", "near-3-1", "width-30-1", "width-0-2"):
        with pytest.raises(ValueError):
            settings(value)


def test_require_matched_coverage():
    line = "COVERAGE 35 51 67 49 7 19 8 15"
    [r] = coverage(line, [35])
    assert (r["possible"], r["covered"], r["visits"]) == (19, 8, 15)
    with pytest.raises(ValueError):
        coverage(line, [36])
    with pytest.raises(ValueError):
        coverage(line.replace("19 8", "19 20"), [35])


def test_recovery_partitions_true_edges(tmp_path):
    # First edge present, second met only in the control, third only in
    # the trial. The trial recovers the second and adds the third.
    line = "COVERAGE 3 10 10 5 1 2 1 2 1 6 "
    base = dict(dataset="d", mode="sq4", seed=9, train_sha256="t", reference_sha256="r",
                extension_sha256="e", graph_only=True, jobs=8, sample_size=1,
                arm="base", coverage=coverage(line+"2", [3]), final_bits=[3], graph_hits=[2])
    trial = dict(base, arm="degree-2-1", coverage=coverage(line+"4", [3]), final_bits=[7], graph_hits=[3])
    path = tmp_path / "trace"
    path.write_text(json.dumps(base)+"\n"+json.dumps(trial))
    rows = {r["initial"]: r for r in recovery(path)}
    assert sum(r["edges"] for r in rows.values()) == 30
    assert rows["lost"]["final"] == 1
    assert rows["gained"]["net"] == 1
    with pytest.raises(ValueError):
        coverage(line+"8", [3])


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
    control = "degree-2-99+fast-12-3"
    [custom] = save([dict(a, control=control), dict(b, control=control)])
    assert custom["control"] == control
    for mismatch in (dict(seed=6), dict(reference_sha256="x"), dict(audit=[1]), dict(coverage=[1]),
                     dict(control=control),
                     dict(stats=dict(stats, join_pairs=[11, 5]))):
        with pytest.raises(ValueError):
            save([a, dict(b, **mismatch)])


def test_replay_budget_counts_and_schedule():
    from candidate_exposure import budget_records, budget_settings
    rows, other = budget_records("note\nBUDGET 6 6 0 9\nBUDGET 11 9 1 8", {"join_pairs": [6, 10]})
    assert other == "note"
    assert budget_settings(dict(code=1, refresh=3, pairs=rows), 80) == dict(
        RINND_PAIR_CAPS="6,7", RINND_CODE_ITERS="1", RINND_REFRESH="3")
    assert settings("free+moving-2-99") == settings("moving-2-99")
    with pytest.raises(ValueError):
        budget_records("BUDGET 8 6 1 9", {"join_pairs": [8]})
    with pytest.raises(ValueError):
        budget_records("", {"join_pairs": [10]})


def test_conditional_allocation_needs_degree_counts():
    assert settings("rare+degree-2-99") == dict(settings("degree-2-99"), RINND_KEEP="rare")
    with pytest.raises(ValueError):
        settings("rare+degree-2-1")


def test_budget_validates_every_prefix():
    from summarize_exposure import budget_metrics
    counts = [dict(before=n, used=n, overlap=1, nanoseconds=25) for n in (10, 20)]
    stats = dict(join_pairs=[11, 21], approximate_iterations=1, rescore_refresh=0)
    ref = dict(calibration=dict(pairs=counts, graph="g", code=1, refresh=0), graph_sha256="g", stats=stats)
    trial = dict(ref, arm="uniform", pairs=counts, budget_pct=100)
    assert budget_metrics(ref, trial)["utilization_pct"] == 100
    early = [dict(row, before=n, used=n) for row, n in zip(counts, [11, 19])]
    with pytest.raises(ValueError, match="comparison budget"):
        budget_metrics(ref, dict(trial, pairs=early, stats=dict(stats, join_pairs=[12, 20])))


def test_validate_sampled_partner_counts(tmp_path):
    from summarize_exposure import partners
    line = "COVERAGE 3 10 10 5 1 2 1 2 1 6 2\nPARTNERS 3 12 8 7 2 8"
    base = dict(dataset="d", mode="sq4", seed=9, train_sha256="t", reference_sha256="r",
                extension_sha256="e", graph_only=True, jobs=8, sample_size=1, stats=dict(approximate_width=30),
                arm="base", coverage=coverage(line, [3]), final_bits=[11], graph_hits=[3])
    path = tmp_path / "trace"
    path.write_text(json.dumps(base)+"\n"+json.dumps(dict(base, arm="degree-2-99")))
    row = next(partners(path))
    assert row["repeats"] == 4 and row["discovered"] == 2 and row["final_later"] == 1
    # Both compared edge 2 on codes. Only the trial tried it on floats.
    trial = dict(base, arm="degree-2-99", coverage=coverage(line.replace("7 2 8", "7 2 10"), [3]))
    path.write_text(json.dumps(dict(base, final_bits=[9], graph_hits=[2]))+"\n"+json.dumps(trial))
    after = next(r for r in partners(path) if r["arm"] != "base")
    assert after["fp_after_codes_net"] == after["shared_net"] == 1
    assert after["exclusive_gain"] == after["exclusive_loss"] == 0
    with pytest.raises(ValueError):
        coverage(line.replace("7 2 8", "7 0 8"), [3])
    with pytest.raises(ValueError):
        coverage(line.replace("12 8 7", "8 12 7"), [3])


def test_route_controls_keep_the_degree_offset():
    from candidate_exposure import ROUTES, WEIGHTED
    for rule in ROUTES:
        opts = settings(f"{rule}-50-99+fast-12-3")
        assert opts["RINND_ROUTE_LEVEL"] == "50"
        if rule in WEIGHTED:
            with pytest.raises(ValueError):
                settings(f"{rule}-0-99")
        assert opts["RINND_RANK_SCALE"] == "2"
        assert opts["RINND_EXPOSURE_ROUNDS"] == "3"
        with pytest.raises(ValueError):
            settings(f"{rule}-120-99")


def test_held_out_routes_and_matched_scores():
    from summarize_exposure import route_auc
    lines = "COVERAGE 3 10 12 5 1 3 1 2 1 14 2\nROUTES 3 2 4 3 1 2 1"
    [a] = coverage(lines, [3])
    for bad in ["3 2 4 3 1 2 3", "3 2 4 3 1 4 1", "3 2 1 3 1 2 1", "4 2 4 3 1 2 1"]:
        with pytest.raises(ValueError):
            coverage(lines.split("ROUTES")[0]+"ROUTES "+bad, [3])
    b = dict(a, repeat=4, alternatives=2)
    c = dict(a, repeat=6, alternatives=0, sample_degree=3)
    result = route_auc([a, b, c], "repeat", ["sample_degree"])
    assert result == dict(pairs=3, wins=2, ties=1, auc=2.5/3)
    assert route_auc([a, b, c], "repeat", [])["auc"] == 2.5/9
    assert route_auc([b], "repeat", [])["auc"] is None
