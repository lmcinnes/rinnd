import copy

import pytest

from join_stages import validate
from summarize_join_stages import audit, compare


def pair():
    a = dict(arm="before", dataset="test", mode="sq4", seed=6, jobs=8, graph_only=False,
             train_sha256="train", test_sha256="test", reference_sha256="truth",
             wall=2, peak_bytes=2**20, graph_recall=0.8, query_recall=0.9,
             graph_hits=[24], query_hits=[90], graph_sha256="g", pruned_sha256="p",
             tree_sha256="t", query_sha256="i", query_distances_sha256="d",
             stats=dict(approximate_iterations=1, leaf_initialization_seconds=0.3,
                        update_generation_seconds=[0.25, 0.5], rescore_seconds=0.25,
                        update_application_seconds=[0.04, 0.06], candidate_seconds=[0.3, 0.1],
                        join_pairs=[200, 40], emitted_updates=[50, 10],
                        updates=[10, 1], candidate_active_vertices=[100, 5]))
    b = copy.deepcopy(a)
    b.update(arm="after", wall=1.5)
    return a, b


def test_validate():
    a, b = pair()
    validate(a, b, True)
    for field in ("graph_sha256", "tree_sha256", "query_distances_sha256", "query_hits"):
        with pytest.raises(ValueError, match=field):
            validate(a, dict(b, **{field: "changed"}), True)
    b["stats"]["join_pairs"][1] += 1
    with pytest.raises(ValueError, match="join_pairs"):
        validate(a, b, True)
    validate(a, b, False)
    with pytest.raises(ValueError, match="reference"):
        validate(a, dict(b, reference_sha256="changed"), False)
    with pytest.raises(ValueError, match="self_ids"):
        validate(a, dict(b, self_ids=1), False)


def test_existing_query_padding_must_match_exactly():
    a, b = pair()
    a.update(missing_query_ids=8, short_query_rows=[12])
    b.update(missing_query_ids=8, short_query_rows=[12])
    validate(a, b, True)
    with pytest.raises(ValueError, match="short_query_rows"):
        validate(a, dict(b, short_query_rows=[15]), True)
    with pytest.raises(ValueError, match="missing_query_ids"):
        validate(a, dict(b, missing_query_ids=9), True)
    with pytest.raises(ValueError, match="query_sha256"):
        validate(a, dict(b, query_sha256="changed"), True)


def test_compare():
    a, b = pair()
    b["query_recall"] = .91
    b["graph_hits"] = [23]
    b["graph_recall"] = 23 / 30
    b["stats"]["join_pairs"][1] = 30
    _, result = compare([a, b], "before")
    assert result["wall_pct"] == -25
    assert result["exact_pairs_pct"] == -25
    assert result["codes"] == .25
    assert result["fp32"] == .5
    assert result["query_pp"] == pytest.approx(1)
    assert result["rows_worse"] == 1 and result["rows_improved"] == 0
    with pytest.raises(ValueError):
        list(compare([a, b, b], "before"))
    with pytest.raises(ValueError, match="incomplete"):
        list(compare([a, b, dict(a, seed=7)], "before"))


def test_handoff_audit_is_excluded_from_timing():
    row = dict(dataset="test", mode="sq4", seed=42, graph_recall=.9,
               sample_size=2, sample_ids=[0, 1], graph_hits=[26, 28],
               handoff=[[6, 0, .45, 25, 2], [0, 1, .15, 25, 2]])
    stats = audit(row)
    assert stats["live_share"] == 25
    assert stats["beyond_two_hop_share"] == 25
    assert stats["six_or_more_new_pct"] == 50
    assert stats["no_new_gain_share"] == 75
    assert stats["promotions_share"] == stats["small_gap_share"] == stats["oracle_share"] == 75
    with pytest.raises(ValueError, match="instrumented"):
        list(compare([row], "base"))
