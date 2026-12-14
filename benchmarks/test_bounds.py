"""Paired automatic selection and experimental single-query bounds."""
import numpy as np
import pytest

from euclidean_workloads import reference
from progressive_bounds import aggregate, compare
from summarize_mips_bounds import summarize

rinnd = pytest.importorskip("rinnd")
from mips_bounds import parse, subset, timing
from vibe_mips_grid import grid, summarize as summarize_grid, trials


def test_vibe_mips_query_grid():
    settings = list(grid())
    assert len(set(settings)) == len(settings) == 28
    assert [w for rule, w in settings if rule == "graph:0.0075"] == [120, 150]
    assert [w for rule, w in settings if rule == "graph:0.01"] == [150, 200, 300, 400, 600, 800, 1200]
    ds = "yi-128-ip"
    records = [dict(bits=b, width=w, spec=s, hits=[98]*1000, calls_ns=[2300]*1000,
                    work=[[123, 456, 0]]*1000, missing=0)
               for b in (4, 8) for s, w in settings + list(trials(ds))]
    data = dict(dataset=ds, records=records)
    rows = list(summarize_grid(data))
    assert sum(row["vibe"] for row in rows) == 56
    assert all(row["recall"] == 98 and row["mean_us"] == pytest.approx(2.3) for row in rows)
    records[-1] = records[0]
    with pytest.raises(ValueError, match="incomplete"):
        list(summarize_grid(data))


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


def test_auto_comparison():
    a = dict(dataset="toy", graph_only=True, seed=4, mode="auto",
             stats=dict(progressive_bits=0, leaf_initialization_seconds=0.5),
             delivered_seconds=2.0, delivered_peak_bytes=2**20,
             train_sha256="x", reference_sha256="ref", graph_sha256="g",
             extension_sha256="a", sample_seed=1, sample_size=2, metric="normalized",
             n=50, dim=300, jobs=1, graph_hits=[15, 18], graph_recall=0.55)
    b = dict(a, mode="sq8", stats=dict(a["stats"], progressive_bits=8),
             delivered_seconds=1.5, delivered_peak_bytes=2**21)
    _, result = aggregate(compare([a, b]))
    assert result["time_pct"] == -25 and result["extra_mib"] == 1
    with pytest.raises(ValueError, match="missing"):
        list(compare([b]))
    with pytest.raises(ValueError, match="duplicate"):
        list(compare([a, b, b]))
    with pytest.raises(ValueError, match="unmatched"):
        list(compare([a, dict(b, extension_sha256="bad")]))
    with pytest.raises(ValueError, match="disagree"):
        list(compare([dict(a, stats=b["stats"]), dict(b, graph_sha256="changed")]))


def test_splits_and_rules():
    for spec in ("spread:nan", "graph:-0.1", "norm:0:inf", "Graph:0", "norm:1:2:3"):
        with pytest.raises(ValueError):
            parse(spec)
    assert parse("graph:0.01") == ("graph", 0.01, 0.0)
    a, b = subset(1000, "tuning"), subset(1000, "confirmation")
    assert len(a) == 200 and len(b) == 800 and len(set(a) | set(b)) == 1000


def test_matched_timing_and_recall():
    ref = dict(bits=4, entries=0, k=10, spec="graph:0.01", missing=0, hits=[7, 5],
               recall=60, calls_ns=[[2000, 4000]], work=[[80, 155, 0], [90, 179, 0]])
    alt = dict(ref, spec="spread:1", hits=[6, 7], recall=65, calls_ns=[[1000, 2000]])
    a = dict(dataset="ip", build="sq8", split="all", seed=2, selected=[0, 1],
             records=[ref, alt], train_sha256="x", threshold_sha256="q", reference_sha256="r")
    b = dict(a, seed=3)
    _, r = summarize([a, b], ref["spec"])
    assert r["mean_pct"] == -50 and r["delta_pp"] == 5 and r["row_se_pp"] == 15
    for other in (a, dict(b, selected=[1, 0]), dict(b, records=[alt])):
        with pytest.raises(ValueError):
            list(summarize([a, other], ref["spec"]))


@pytest.mark.skipif(not hasattr(rinnd.RINND, "_mips_bound"), reason="needs bench-internals")
@pytest.mark.parametrize("bits", ["sq4", "sq8"])
def test_control_and_experimental_search(bits):
    rng = np.random.default_rng(513)
    data = rng.standard_normal((777, 48), dtype=np.float32)
    q = rng.standard_normal((18, 48), dtype=np.float32)
    q[0] = 0
    kw = dict(metric="mips", random_state=42, quantization=bits, n_jobs=2,
              progressive_build=bits, mips_entry_points=35)
    index = rinnd.RINND(data, **kw)
    graph = index.search_graph
    reference, _ = index.query_quantized(q, k=10, candidate_width=20, rerank_width=20, epsilon=0.01)
    base, counts, _ = timing(index, q, 10, "graph:0.01")
    np.testing.assert_array_equal(base, reference)
    wider, _, _ = timing(index, q, 10, "graph:0.002", width=120)
    want, _ = index.query_quantized(q, k=10, candidate_width=120, rerank_width=120, epsilon=0.002)
    np.testing.assert_array_equal(wider, want)
    zero, _, _ = timing(index, q, 10, "graph:0")
    for rule in ("spread", "norm"):
        found, _, _ = timing(index, q, 10, rule + ":0")
        np.testing.assert_array_equal(found, zero)
        ids, work, _ = timing(index, q, 10, rule + ":0.5:0.1")
        # With a full set of tied seeds the zero query has no extra
        # score range to explore. The beam can finish immediately.
        assert tuple(work[0]) == (0, 0, 0)
        assert (work[1:, 0] > 0).all()
        batch, distances = index.query_quantized(q, k=10, candidate_width=20,
                                                 rerank_width=20, epsilon=0.5)
        np.testing.assert_array_equal(ids, batch)
        want = -np.einsum("ij,ikj->ik", q, data[batch])
        np.testing.assert_allclose(distances, want, atol=1e-3)
    again, replay, _ = timing(index, q, 10, "graph:0.01")
    np.testing.assert_array_equal(again, base)
    np.testing.assert_array_equal(replay, counts)
    for a, b in zip(graph, index.search_graph):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        index._mips_bound("spread", -0.01)
    with pytest.raises(ValueError):
        index._mips_bound("other")
    for opts in (dict(metric="mips"), dict(quantization=bits)):
        with pytest.raises(ValueError):
            rinnd.RINND(data, n_jobs=2, **opts)._mips_bound("norm")
