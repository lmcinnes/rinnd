"""Integrity checks for the build comparison report."""

import pytest

from summarize_builds import check_pairs, rows_by_arm, summary


def row(arm, wall):
    return dict(arm=arm, dataset="a", seed=1, mode="sq8", wall=wall, peak_bytes=2**20,
                n=100, dim=12, jobs=2, metric="cosine", graph_only=False,
                sample_size=2, sample_seed=42, train_sha256="x", reference_sha256="ref",
                graph_sha256="graph", pruned_sha256="pruned", tree_sha256="tree",
                query_sha256="queries", test_sha256="test", search="sq4", extension_sha256="bin",
                graph_hits=[10, 20], graph_recall=0.5, query_hits=[75], query_recall=0.75,
                stats=dict(updates=[5, 3], candidate_active_vertices=[7, 4], approximate_iterations=2,
                           candidate_seconds=[.1], update_generation_seconds=[.2, .1],
                           update_application_seconds=[.1]))


def test_build_pairs():
    a, b = row("a", 4), row("b", 3)
    before, after = {("a", 1): a}, {("a", 1): b}
    records = list(summary({"a": before, "b": after}, {"a": "a", "b": "a"}, {"b"}))
    assert records[1]["seconds_change_pct"] == -25
    assert records[1]["graph_recall_pct"] == 50
    assert records[1]["query_recall_pp"] == 0
    with pytest.raises(ValueError, match="unpaired"):
        check_pairs(before, {}, False)
    b["query_sha256"] = "changed"
    with pytest.raises(ValueError, match="query_sha256"):
        check_pairs(before, after, True)
    check_pairs(before, after, False)
    # The timer split for the first arm must not disable the second arm's
    # equality checks by shadowing the set of exact controls.
    with pytest.raises(ValueError, match="query_sha256"):
        list(summary({"a": before, "b": after}, {"a": "a", "b": "a"}, {"b"}))
    b["reference_sha256"] = "other"
    with pytest.raises(ValueError, match="reference"):
        check_pairs(before, after, False)


def test_duplicate_and_incomplete_runs(tmp_path):
    import json

    path = tmp_path / "builds.jsonl"
    record = row("a", 4)
    path.write_text((json.dumps(record) + "\n") * 2)
    with pytest.raises(ValueError, match="repeated"):
        rows_by_arm(path)
    record["query_hits"] = [70]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="invalid query"):
        rows_by_arm(path)


def test_generation_split_and_paired_times():
    a = {("a", i): row("a", wall) for i, wall in enumerate([1, 3, 10])}
    b = {("a", i): row("b", wall) for i, wall in enumerate([1, 1.5, 20])}
    for i, r in enumerate(b.values()):
        r["stats"]["approximate_iterations"] = i
        r["stats"]["update_generation_seconds"] = [0.25, 0.5]
    result = list(summary({"a": a, "b": b}, {"a": "a", "b": "a"}, set()))[1]
    assert result["seconds_change_pct"] == -50
    assert result["seconds_paired_change_pct"] == 0
    assert result["coded_generation_seconds"] == .25
    assert result["exact_generation_seconds"] == .5
    b["a", 2]["stats"]["approximate_iterations"] = 3
    with pytest.raises(ValueError, match="iteration count"):
        list(summary({"a": a, "b": b}, {"a": "a", "b": "a"}, set()))


def test_three_stage_settings_and_validation():
    from three_stage import settings, validate

    assert settings("sq8") == ("sq8", {})
    for bad in ("2-0-38", "3-2-35", "x-2-40", "1-1-45"):
        with pytest.raises(ValueError):
            settings(bad)
    mode, matched = settings("sq8-40-sp")
    assert mode == "sq8" and matched["RINND_BUILD_WIDTH"] == 40
    validate(dict(approximate_iterations=3, intermediate_iterations=0, approximate_width=40,
                  intermediate_width=0), matched)
    assert settings("2-99-40-sp")[1]["RINND_EARLY_ROUNDS"] == 2
    mode, config = settings("2-4-38")
    assert mode == "sq4"
    stats = dict(intermediate_iterations=2, approximate_iterations=4, intermediate_width=38,
                 rescore_refresh=0, updates=[10, 9, 4, 1, 0])
    validate(stats, config)
    with pytest.raises(RuntimeError):
        validate(stats, {})
    with pytest.raises(RuntimeError):
        validate(dict(stats, updates=[10, 9, 4, 1]), config)
