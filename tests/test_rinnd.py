import copy
import inspect
import pickle
import re
from pathlib import Path

import numpy as np
import pytest

import rinnd


def test_named_distances_reports_supported_names():
    assert isinstance(rinnd.named_distances, dict)
    assert "euclidean" in rinnd.named_distances
    assert "cosine" in rinnd.named_distances
    assert "symmetric_kullback_liebler" in rinnd.named_distances
    assert "not-a-metric" not in rinnd.named_distances


def make_data(n_points=32, dimension=4):
    return np.arange(n_points * dimension, dtype=np.float32).reshape(
        n_points, dimension
    )


def test_builds_neighbor_graph_and_queries():
    data = make_data()
    index = rinnd.RINND(data, n_neighbors=6, n_trees=2, n_iters=3, random_state=42)

    indices, distances = index.neighbor_graph
    assert indices.shape == (len(data), 6)
    assert distances.shape == (len(data), 6)
    assert indices.dtype == np.int32
    assert distances.dtype == np.float32

    query_indices, query_distances = index.query(data[:3], k=4)
    assert query_indices.shape == (3, 4)
    assert query_distances.shape == (3, 4)
    assert np.all(np.isfinite(query_distances))


def test_single_query_matches_batch_query():
    data = make_data()
    index = rinnd.RINND(data, n_neighbors=6, n_trees=2, n_iters=3, random_state=42)
    query = data[0]

    batch_indices, batch_distances = index.query(query[None, :], k=4)
    single_indices, single_distances = index.query_one(query, k=4)

    np.testing.assert_array_equal(single_indices, batch_indices[0])
    np.testing.assert_allclose(single_distances, batch_distances[0])


def test_n_jobs_applies_to_construction_preparation_and_batch_query():
    data = make_data(n_points=64)
    index = rinnd.RINND(
        data,
        n_neighbors=6,
        n_trees=2,
        n_iters=3,
        random_state=42,
        n_jobs=1,
    )

    assert index.is_prepared is False
    index.prepare()
    assert index.is_prepared is True
    indices, distances = index.query(data[:8], k=4)
    assert indices.shape == (8, 4)
    assert np.all(np.isfinite(distances))


@pytest.mark.parametrize("graph_only", [False, True])
@pytest.mark.parametrize("n_jobs", [1, 4])
def test_candidate_phase_statistics_partition_candidate_time(graph_only, n_jobs):
    index = rinnd.RINND(
        make_data(n_points=300),
        n_neighbors=30,
        n_trees=2,
        n_iters=3,
        random_state=42,
        graph_only=graph_only,
        n_jobs=n_jobs,
    )
    stats = dict(index.build_stats)
    phases = stats["candidate_phases"]
    assert set(phases) == {"initialization", "forward", "reverse", "mark", "release"}
    count = len(stats["updates"])
    assert count > 0
    assert len(stats["candidate_seconds"]) == count
    for values in phases.values():
        assert len(values) == count
        assert np.isfinite(values).all()
        assert np.all(np.asarray(values) >= 0.0)
    for iteration, total in enumerate(stats["candidate_seconds"]):
        assert sum(values[iteration] for values in phases.values()) <= total
    if n_jobs == 1:
        assert phases["reverse"] == [0.0] * count
    expected = (
        stats["forest_seconds"]
        + stats["code_seconds"]
        + stats["leaf_initialization_seconds"]
        + sum(stats["candidate_seconds"])
        + sum(stats["update_seconds"])
        + stats["handoff_probe_seconds"]
        + stats["rescore_seconds"]
    )
    assert stats["nn_descent_seconds"] == pytest.approx(expected)
    assert dict(index.build_stats) == stats


@pytest.mark.parametrize("n_jobs", [None, -1, 2])
def test_n_jobs_accepts_all_cores_and_positive_limits(n_jobs):
    data = make_data()
    index = rinnd.RINND(
        data,
        graph_only=True,
        n_neighbors=6,
        n_trees=2,
        n_iters=3,
        random_state=42,
        n_jobs=n_jobs,
    )

    indices, distances = index.neighbor_graph
    assert indices.shape == (len(data), 6)
    assert np.all(np.isfinite(distances))


@pytest.mark.parametrize("n_jobs", [0, -2])
def test_n_jobs_rejects_invalid_values(n_jobs):
    with pytest.raises(ValueError, match="n_jobs must be -1 or a positive integer"):
        rinnd.RINND(make_data(), n_jobs=n_jobs)


def test_cosine_direct_mode_and_simd_info():
    data = make_data().astype(np.float32)
    index = rinnd.RINND(
        data,
        metric="cosine",
        normalize=True,
        cosine_distance_mode="direct",
        n_neighbors=6,
        n_trees=2,
        n_iters=3,
        random_state=42,
    )

    indices, distances = index.query(data[:2], k=3)
    assert indices.shape == (2, 3)
    assert np.all((distances >= 0.0) & (distances <= 2.0))
    assert isinstance(rinnd.simd_info(), str)


def test_rejects_unknown_metric_and_query_dimension():
    data = make_data()
    with pytest.raises(ValueError, match="Unknown metric"):
        rinnd.RINND(data, metric="not-a-metric")

    index = rinnd.RINND(data, n_neighbors=6, n_trees=2, n_iters=3)
    with pytest.raises(ValueError, match="dimension"):
        index.query(np.zeros((1, data.shape[1] + 1), dtype=np.float32), k=2)


def test_search_preparation_is_lazy_idempotent_and_automatic():
    data = make_data(n_points=64)
    index = rinnd.RINND(data, n_neighbors=6, n_trees=2, n_iters=3, random_state=42)

    assert index.is_prepared is False
    indices, _ = index.neighbor_graph
    assert indices.shape == (len(data), 6)
    assert index.is_prepared is False

    index.prepare()
    assert index.is_prepared is True
    first_stats = dict(index.build_stats)
    iteration_count = len(first_stats["updates"])
    assert len(first_stats["update_generation_seconds"]) == iteration_count
    assert len(first_stats["update_application_seconds"]) == iteration_count
    for total, generation, application in zip(
        first_stats["update_seconds"],
        first_stats["update_generation_seconds"],
        first_stats["update_application_seconds"],
    ):
        assert np.isfinite([total, generation, application]).all()
        assert generation >= 0.0 and application >= 0.0
        assert generation + application <= total
    index.prepare()
    assert dict(index.build_stats) == first_stats

    lazy_index = rinnd.RINND(data, n_neighbors=6, n_trees=2, n_iters=3, random_state=42)
    lazy_index.query(data[:1], k=2)
    assert lazy_index.is_prepared is True


def test_pre_normalized_cosine_input_contract():
    data = make_data().astype(np.float32)
    data /= np.linalg.norm(data, axis=1, keepdims=True)
    index = rinnd.RINND(
        data,
        metric="cosine",
        normalize=True,
        input_normalized=True,
        cosine_distance_mode="direct",
        n_neighbors=6,
        n_trees=2,
        n_iters=3,
    )
    assert index.is_prepared is False

    with pytest.raises(ValueError, match="requires metric='cosine' and normalize=True"):
        rinnd.RINND(data, input_normalized=True, n_neighbors=6, n_trees=2, n_iters=3)


def test_graph_only_retains_graph_and_disables_search():
    data = make_data()
    common = dict(n_neighbors=6, n_trees=2, n_iters=3, random_state=42)
    index = rinnd.RINND(data, graph_only=True, **common)

    indices, distances = index.neighbor_graph
    assert indices.shape == (len(data), 6)
    assert np.all((indices >= 0) & (indices < len(data)))
    assert np.all(np.isfinite(distances))
    assert index.is_prepared is False

    storage = dict(index.storage_info())
    assert storage["graph_only"] is True
    assert storage["retained_fp32_bytes"] == 0
    assert storage["graph_bytes"] == indices.nbytes + distances.nbytes
    assert storage["allocated_bytes"] == storage["graph_bytes"]

    disabled = "search is disabled.*graph_only=True"
    with pytest.raises(ValueError, match=disabled):
        index.prepare()
    with pytest.raises(ValueError, match=disabled):
        index.query(data[:1], k=2)
    with pytest.raises(ValueError, match=disabled):
        _ = index.search_graph
    with pytest.raises(ValueError, match=disabled):
        index.export_search_tree()


def test_graph_only_accepts_transformed_non_contiguous_input():
    data = np.asfortranarray(make_data())
    index = rinnd.RINND(
        data,
        metric="cosine",
        normalize=True,
        cosine_distance_mode="direct",
        graph_only=True,
        n_neighbors=6,
        n_trees=2,
        n_iters=3,
    )
    indices, distances = index.neighbor_graph
    assert indices.shape == (len(data), 6)
    assert np.all(np.isfinite(distances))

    with pytest.raises(ValueError, match="incompatible with quantized cosine modes"):
        rinnd.RINND(
            data,
            metric="cosine",
            normalize=True,
            cosine_distance_mode="int8",
            graph_only=True,
            n_neighbors=6,
            n_trees=2,
            n_iters=3,
        )


def test_graph_only_accepts_breadth_first_forest():
    data = make_data()
    common = dict(
        graph_only=True,
        tree_batch_width=4,
        n_neighbors=6,
        n_trees=4,
        n_iters=3,
        random_state=42,
    )
    default_index = rinnd.RINND(data, **common)
    explicit_index = rinnd.RINND(
        data,
        tree_build_strategy="breadth_first",
        **common,
    )

    indices, distances = default_index.neighbor_graph
    expected_indices, expected_distances = explicit_index.neighbor_graph
    np.testing.assert_array_equal(indices, expected_indices)
    np.testing.assert_allclose(distances, expected_distances)
    assert indices.shape == (len(data), 6)
    assert np.all((indices >= 0) & (indices < len(data)))
    assert np.all(np.isfinite(distances))
    assert np.all(distances[:, 1:] >= distances[:, :-1])


def test_search_index_uses_breadth_first_forest_by_default():
    data = make_data()
    common = dict(
        n_neighbors=6, n_trees=4, n_iters=3, random_state=42, tree_batch_width=4
    )
    default_index = rinnd.RINND(data, **common)
    explicit_index = rinnd.RINND(data, tree_build_strategy="breadth_first", **common)
    graph_index = rinnd.RINND(data, graph_only=True, adaptive_handoff=False, **common)

    indices, distances = default_index.neighbor_graph
    for other in (explicit_index, graph_index):
        other_indices, other_distances = other.neighbor_graph
        np.testing.assert_array_equal(indices, other_indices)
        np.testing.assert_array_equal(distances, other_distances)

    query_indices, _ = default_index.query(data[:10], k=6)
    assert np.all(query_indices[:, 0] == np.arange(10))

    legacy = rinnd.RINND(data, tree_build_strategy="depth_first", **common)
    assert legacy.query(data[:10], k=6)[0].shape == (10, 6)


def test_breadth_first_forest_rejects_invalid_batch_width():
    data = make_data()
    with pytest.raises(ValueError, match="tree_batch_width must be in 1..=8"):
        rinnd.RINND(data, tree_build_strategy="breadth_first", tree_batch_width=0)

    with pytest.raises(ValueError, match="tree_batch_width must be in 1..=8"):
        rinnd.RINND(
            data,
            graph_only=True,
            tree_build_strategy="breadth_first",
            tree_batch_width=0,
        )


def test_graph_only_accepts_explicit_depth_first_forest():
    data = make_data()
    index = rinnd.RINND(
        data,
        graph_only=True,
        tree_build_strategy="depth_first",
        n_neighbors=6,
        n_trees=2,
        n_iters=3,
    )
    assert index.neighbor_graph[0].shape == (len(data), 6)


def clustered_data(n_points=4000, n_queries=60, dimension=48, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(30, dimension)).astype(np.float32) * 3
    data = centers[rng.integers(0, 30, n_points)] + rng.normal(size=(n_points, dimension))
    queries = centers[rng.integers(0, 30, n_queries)] + rng.normal(size=(n_queries, dimension))
    return data.astype(np.float32), queries.astype(np.float32)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("quantization", ["sq8", "sq4"])
@pytest.mark.parametrize("rerank_precision", ["float32", "float16"])
def test_sq_quantization_searches_and_reranks(metric, quantization, rerank_precision):
    data, queries = clustered_data()
    kwargs = dict(normalize=True, cosine_distance_mode="direct") if metric == "cosine" else {}
    index = rinnd.RINND(
        data, metric=metric, n_neighbors=15, random_state=42, quantization=quantization,
        rerank_precision=rerank_precision, **kwargs
    )
    info = index.storage_info()
    assert info["encoding"] == f"{quantization}_affine"
    # Code rows are padded to whole 64-byte lines.
    assert info["code_bytes"] >= len(data) * 64
    if metric == "euclidean":
        exact = np.sqrt(((queries[:, None] - data[None]) ** 2).sum(-1))
    else:
        unit = lambda values: values / np.linalg.norm(values, axis=1, keepdims=True)
        exact = 1.0 - unit(queries) @ unit(data).T
    true = np.argsort(exact, axis=1)[:, :10]

    # Sixteen levels per feature need more candidates on this 48-feature data.
    width = 40 if quantization == "sq8" else 80
    found = np.vstack(
        [
            index.query_one_indices_quantized(
                query, k=10, epsilon=0.05, candidate_width=width, rerank_width=width
            )
            for query in queries
        ]
    )
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, true)])
    assert recall > 0.95

    indices, distances = index.query(queries, k=10, epsilon=0.05)
    # Candidates are reranked with the exact distance (from float16 values,
    # which carry about three significant digits).
    tolerance = dict(rtol=1e-4, atol=1e-5) if rerank_precision == "float32" else dict(rtol=5e-3, atol=2e-3)
    np.testing.assert_allclose(distances, np.take_along_axis(exact, indices, axis=1), **tolerance)
    assert np.all(np.diff(distances, axis=1) >= 0)


def test_sq_quantization_rejects_unsupported_settings():
    data, _ = clustered_data(n_points=200)
    with pytest.raises(ValueError):
        rinnd.RINND(data, metric="manhattan", n_neighbors=10, quantization="sq8")
    with pytest.raises(ValueError):
        rinnd.RINND(data, metric="cosine", normalize=False, n_neighbors=10, quantization="sq8")
    with pytest.raises(ValueError):
        rinnd.RINND(data, n_neighbors=10, quantization="sq2")
    with pytest.raises(ValueError):
        rinnd.RINND(data, n_neighbors=10, rerank_precision="float16")
    with pytest.raises(ValueError):
        rinnd.RINND(data, n_neighbors=10, quantization="sq8", rerank_precision="bfloat16")
    with pytest.raises(ValueError):
        rinnd.RINND(data, n_neighbors=10, quantization_clip=0.01)
    with pytest.raises(ValueError):
        rinnd.RINND(data, n_neighbors=10, quantization="sq4", quantization_clip=0.6)


def test_sq4_clipping_survives_outliers():
    data, queries = clustered_data()
    data = data.copy()
    data[0, :] = 1e4  # an outlier that would stretch every feature's code range
    unit_true = np.argsort(((queries[:, None] - data[None]) ** 2).sum(-1), axis=1)[:, :10]
    recalls = {}
    for clip in (0.0, None):
        index = rinnd.RINND(data, n_neighbors=15, random_state=42, quantization="sq4", quantization_clip=clip)
        found = np.vstack(
            [
                index.query_one_indices_quantized(q, k=10, epsilon=0.05, candidate_width=40, rerank_width=40)
                for q in queries
            ]
        )
        recalls[clip] = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, unit_true)])
    # Without clipping sixteen levels span the outlier and the codes say little.
    assert recalls[None] > 0.9
    assert recalls[None] > recalls[0.0] + 0.1


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("dims", [12, 0.99])
def test_sq8_quantization_dims_projects_low_rank_data(metric, dims):
    rng = np.random.default_rng(0)
    basis = rng.normal(size=(8, 64)).astype(np.float32)
    data = (rng.normal(size=(4000, 8)) @ basis + 0.05 * rng.normal(size=(4000, 64))).astype(np.float32)
    queries = (rng.normal(size=(60, 8)) @ basis + 0.05 * rng.normal(size=(60, 64))).astype(np.float32)
    kwargs = dict(normalize=True, cosine_distance_mode="direct") if metric == "cosine" else {}
    index = rinnd.RINND(
        data, metric=metric, n_neighbors=15, random_state=42, quantization="sq8",
        quantization_dims=dims, **kwargs
    )
    info = index.storage_info()
    assert info["encoding"] == "sq8_affine_pca"
    # One 64-byte line per row (and a norm for euclidean) instead of 64 features.
    assert info["code_bytes"] <= (64 + 4) * len(data)
    if metric == "euclidean":
        exact = np.sqrt(((queries[:, None] - data[None]) ** 2).sum(-1))
    else:
        unit = lambda values: values / np.linalg.norm(values, axis=1, keepdims=True)
        exact = 1.0 - unit(queries) @ unit(data).T
    true = np.argsort(exact, axis=1)[:, :10]
    indices, distances = index.query(queries, k=10, epsilon=0.05)
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(indices, true)])
    assert recall > 0.9
    np.testing.assert_allclose(
        distances, np.take_along_axis(exact, indices, axis=1), rtol=1e-4, atol=1e-5
    )


def test_sq8_quantization_dims_skips_projection_for_spread_variance():
    data = np.random.default_rng(0).normal(size=(2000, 32)).astype(np.float32)
    index = rinnd.RINND(data, n_neighbors=10, quantization="sq8", quantization_dims=0.95)
    assert index.storage_info()["encoding"] == "sq8_affine"


@pytest.mark.parametrize("dims", [0.0, 2.5, -4.0])
def test_sq8_quantization_dims_rejects_invalid_values(dims):
    data, _ = clustered_data(n_points=200)
    with pytest.raises(ValueError):
        rinnd.RINND(data, n_neighbors=10, quantization="sq8", quantization_dims=dims)
    with pytest.raises(ValueError):
        rinnd.RINND(data, n_neighbors=10, quantization_dims=8)


def shifted_queries(data_dim=32, n_points=3000, n_sample=600, n_test=100, seed=0):
    """Data and queries from different distributions, with exact sample neighbours."""
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(n_points, data_dim)).astype(np.float32)
    shift = np.linspace(0, 2, data_dim).astype(np.float32)
    queries = (rng.normal(size=(n_sample + n_test, data_dim)) * 0.6 + shift).astype(np.float32)
    return data, queries[:n_sample], queries[n_sample:]


def exact_neighbors(data, queries, k, metric="euclidean"):
    if metric == "euclidean":
        d = ((queries[:, None] - data[None]) ** 2).sum(-1)
    else:
        unit = lambda values: values / np.linalg.norm(values, axis=1, keepdims=True)
        d = 1.0 - unit(queries) @ unit(data).T
    return np.argsort(d, axis=1)[:, :k].astype(np.int32)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("quantization", [None, "sq8"])
def test_query_sample_adapts_the_index(metric, quantization):
    data, sample, tests = shifted_queries()
    kwargs = dict(normalize=True, cosine_distance_mode="direct") if metric == "cosine" else {}
    if quantization:
        kwargs["quantization"] = quantization
    neighbors = exact_neighbors(data, sample, 30, metric)
    true = exact_neighbors(data, tests, 10, metric)

    def recall(index):
        if quantization:
            found = np.vstack([index.query_one_indices_quantized(q, k=10, epsilon=0.02, candidate_width=30, rerank_width=30) for q in tests])
        else:
            found = np.vstack([index.query_one_indices(q, k=10, epsilon=0.1) for q in tests])
        return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, true)])

    plain = rinnd.RINND(data, metric=metric, n_neighbors=10, random_state=42, **kwargs)
    adapted = rinnd.RINND(
        data, metric=metric, n_neighbors=10, random_state=42, query_sample=sample,
        query_neighbors=neighbors, **kwargs
    )
    adapted.prepare()
    assert len(adapted.search_graph[1]) > len(plain.search_graph[1])
    assert recall(adapted) > 0.9
    # The queries are far from the data, which the unadapted index finds hard.
    assert recall(adapted) > recall(plain) + 0.1


def test_query_sample_options_and_validation():
    data, sample, _ = shifted_queries(n_points=500, n_sample=100)
    neighbors = exact_neighbors(data, sample, 20)
    no_edges = rinnd.RINND(
        data, n_neighbors=10, random_state=42, query_sample=sample, query_neighbors=neighbors,
        query_sample_options={"edges": 0},
    )
    plain = rinnd.RINND(data, n_neighbors=10, random_state=42)
    no_edges.prepare()
    plain.prepare()
    # Without query edges only the search tree changes.
    np.testing.assert_array_equal(no_edges.search_graph[1], plain.search_graph[1])
    with pytest.raises(ValueError):
        rinnd.RINND(data, n_neighbors=10, query_sample=sample)
    with pytest.raises(ValueError):
        rinnd.RINND(data, n_neighbors=10, query_neighbors=neighbors)
    with pytest.raises(ValueError):
        rinnd.RINND(data, n_neighbors=10, query_sample=sample[:, :5], query_neighbors=neighbors)
    with pytest.raises(ValueError):
        rinnd.RINND(data, n_neighbors=10, query_sample=sample, query_neighbors=neighbors + 1000)
    with pytest.raises(ValueError):
        rinnd.RINND(data, n_neighbors=10, query_sample=sample, query_neighbors=neighbors,
                    query_sample_options={"bogus": 3})


def mips_data(n_points=4000, n_queries=60, dimension=48, seed=0):
    rng = np.random.default_rng(seed)
    # Varied norms, so inner product order differs from euclidean and cosine order.
    scale = rng.uniform(0.3, 2.0, size=(n_points, 1))
    data = rng.normal(size=(n_points, dimension)) * scale
    queries = rng.normal(size=(n_queries, dimension))
    return data.astype(np.float32), queries.astype(np.float32)


@pytest.mark.parametrize(
    "quantization,rerank_precision",
    [(None, "float32"), ("sq8", "float32"), ("sq8", "float16"), ("sq4", "float16")],
)
def test_mips_finds_largest_inner_products(quantization, rerank_precision):
    data, queries = mips_data()
    kwargs = dict(quantization=quantization, rerank_precision=rerank_precision) if quantization else {}
    index = rinnd.RINND(data, metric="mips", n_neighbors=15, random_state=42, **kwargs)
    inner = queries @ data.T
    true = np.argsort(-inner, axis=1)[:, :10]
    if quantization:
        width = 40 if quantization == "sq8" else 80
        found = np.vstack(
            [
                index.query_one_indices_quantized(
                    query, k=10, epsilon=0.3, candidate_width=width, rerank_width=width
                )
                for query in queries
            ]
        )
        assert index.storage_info()["encoding"] == f"{quantization}_affine"
    else:
        found = np.vstack([index.query_one_indices(query, k=10, epsilon=0.3) for query in queries])
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, true)])
    assert recall > 0.95

    # Distances are negative inner products.
    indices, distances = index.query(queries, k=10, epsilon=0.3)
    want = -np.take_along_axis(inner, indices, axis=1)
    atol = 1e-2 if rerank_precision == "float32" else 0.05 * np.abs(inner).max() / 100
    np.testing.assert_allclose(distances, want, rtol=1e-4, atol=atol)
    assert np.all(np.diff(distances, axis=1) >= 0)
    one_indices, one_distances = index.query_one(queries[0], k=10, epsilon=0.3)
    np.testing.assert_array_equal(one_indices, indices[0])
    np.testing.assert_allclose(one_distances, distances[0], rtol=1e-6)


@pytest.mark.parametrize("bits", ["sq4", "sq8"])
@pytest.mark.parametrize("order", ["tree", "rcm"])
def test_mips_extra_entries_preserve_graph_and_rerank(bits, order):
    data, queries = mips_data(n_points=875, n_queries=12, dimension=63)
    opts = dict(metric="mips", quantization=bits, n_neighbors=12, n_jobs=2,
                vertex_order=order, random_state=24, progressive_build="sq8")
    plain = rinnd.RINND(data, **opts)
    entries = rinnd.RINND(data, mips_entry_points=259, **opts)
    assert entries.storage_info()["metadata_bytes"] == plain.storage_info()["metadata_bytes"] + 259 * 4
    for a, b in zip(plain.search_graph, entries.search_graph):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(plain.export_search_tree(), entries.export_search_tree()):
        np.testing.assert_array_equal(a, b)
    kwargs = dict(k=10, epsilon=0.01, candidate_width=40, rerank_width=40)
    batch, distances = entries.query_quantized(queries, **kwargs)
    single = [entries.query_one_indices_quantized(q, **kwargs) for q in queries]
    np.testing.assert_array_equal(batch, single)
    assert all(len(set(ids)) == 10 and min(ids) >= 0 for ids in batch)
    want = -np.einsum("ij,ikj->ik", queries, data[batch])
    np.testing.assert_allclose(distances, want, atol=1e-3)


@pytest.mark.skipif(not hasattr(rinnd.RINND, "_replay_mips_search"), reason="needs bench-internals")
def test_mips_entry_replay_matches_fresh_search():
    data, queries = mips_data(n_points=875, n_queries=12, dimension=63)
    opts = dict(metric="mips", n_neighbors=12, n_jobs=2, random_state=24, progressive_build="sq4")
    index = rinnd.RINND(data, quantization="sq4", **opts)
    for bits, entries in [(4, 259), (8, 0), (8, 259), (4, 0)]:
        index._replay_mips_search(bits, entries)
        fresh = rinnd.RINND(data, quantization=f"sq{bits}", mips_entry_points=entries, **opts)
        for a, b in zip(index._construction_graph, fresh._construction_graph):
            np.testing.assert_array_equal(a, b)
        for query in queries:
            for a, b in zip(index.query_one(query, k=10), fresh.query_one(query, k=10)):
                np.testing.assert_array_equal(a, b)
    for bits, entries in [(7, 0), (4, 876)]:
        with pytest.raises(ValueError):
            index._replay_mips_search(bits, entries)
    for opts in [dict(metric="mips"), dict(quantization="sq4")]:
        with pytest.raises(ValueError):
            rinnd.RINND(data, **opts)._replay_mips_search(4, 100)


def test_mips_entry_validation():
    data, _ = mips_data(n_points=100)
    for kwargs in (dict(metric="mips"), dict(quantization="sq4"),
                   dict(metric="mips", quantization="sq8", mips_entry_points=101)):
        with pytest.raises(ValueError, match="mips_entry_points"):
            rinnd.RINND(data, **dict({"mips_entry_points": 16}, **kwargs))


def test_mips_learn_queries_and_validation():
    data, queries = mips_data(n_points=3000, n_queries=200)
    index = rinnd.RINND(data, metric="mips", n_neighbors=10, random_state=42)
    # The graph is of the augmented points, not an inner-product k-NN graph.
    with pytest.raises(NotImplementedError):
        index.neighbor_graph

    sample, tests = queries[:150], queries[150:]
    neighbors = np.argsort(-(sample @ data.T), axis=1)[:, :20].astype(np.int32)
    adapted = rinnd.RINND(
        data, metric="mips", n_neighbors=10, random_state=42, quantization="sq8",
        query_sample=sample, query_neighbors=neighbors,
    )
    true = np.argsort(-(tests @ data.T), axis=1)[:, :10]
    found = np.vstack(
        [
            adapted.query_one_indices_quantized(q, k=10, epsilon=0.3, candidate_width=40, rerank_width=40)
            for q in tests
        ]
    )
    assert np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, true)]) > 0.95

    with pytest.raises(ValueError):
        rinnd.RINND(data, metric="mips", n_neighbors=10, quantization="sq8", quantization_dims=8)
    with pytest.raises(ValueError):
        rinnd.RINND(data, metric="mips", n_neighbors=10, graph_only=True)
    with pytest.raises(ValueError):
        index.query(queries[:, :5], k=10)


def test_diversify_alpha_and_vertex_order():
    data, queries = clustered_data(n_points=3000)
    base = dict(n_neighbors=15, random_state=42)
    plain = rinnd.RINND(data, **base)
    relaxed = rinnd.RINND(data, diversify_alpha=1.2, **base)
    rcm = rinnd.RINND(data, vertex_order="rcm", **base)
    for index in (plain, relaxed, rcm):
        index.prepare()
    # alpha-pruning keeps more edges; the vertex order does not change the graph.
    assert len(relaxed.search_graph[1]) > len(plain.search_graph[1])
    assert len(rcm.search_graph[1]) == len(plain.search_graph[1])
    true = np.argsort(((queries[:, None] - data[None]) ** 2).sum(-1), axis=1)[:, :10]
    for index in (relaxed, rcm):
        found = np.vstack([index.query_one_indices(q, k=10, epsilon=0.1) for q in queries])
        assert np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, true)]) > 0.95
    with pytest.raises(ValueError):
        rinnd.RINND(data, diversify_alpha=0.9, **base)
    with pytest.raises(ValueError):
        rinnd.RINND(data, vertex_order="random", **base)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_progressive_build_matches_exact_build(metric):
    data, _ = clustered_data(n_points=1500, dimension=64)
    kwargs = dict(normalize=True, cosine_distance_mode="direct") if metric == "cosine" else {}
    base = dict(metric=metric, n_neighbors=10, graph_only=True, random_state=42, **kwargs)
    if metric == "euclidean":
        squared = (data**2).sum(1)
        d = squared[:, None] - 2 * data @ data.T + squared[None]
    else:
        unit = data / np.linalg.norm(data, axis=1, keepdims=True)
        d = 1.0 - unit @ unit.T
    np.fill_diagonal(d, np.inf)
    true = np.argsort(d, axis=1)[:, :10]

    graphs = {}
    for mode in (True, False):
        index = rinnd.RINND(data, progressive_build=mode, **base)
        stats = dict(index.build_stats)
        assert (stats["approximate_iterations"] > 0) == mode
        assert (stats["code_seconds"] > 0) == mode
        graphs[mode] = index.neighbor_graph
    recall = {
        mode: np.mean([len(set(a) & set(b)) / 10 for a, b in zip(indices, true)])
        for mode, (indices, _) in graphs.items()
    }
    assert recall[True] > 0.97 and recall[True] >= recall[False] - 0.01
    # Both graphs hold exact distances.
    exact = {}
    for indices, distances in graphs.values():
        for point, (row, values) in enumerate(zip(indices, distances)):
            for neighbor, value in zip(row, values):
                exact.setdefault((point, neighbor), value)
                assert np.isclose(exact[(point, neighbor)], value, rtol=1e-4, atol=1e-5)

    # Both forms of auto use the explicit SQ8 graph schedule.
    for mode in ("auto", None):
        kwargs = {} if mode is None else dict(progressive_build=mode)
        auto = rinnd.RINND(data, **kwargs, **base)
        assert auto.build_stats["progressive_bits"] == 8
        assert auto.build_stats["adaptive_handoff"]
        for actual, expected in zip(auto.neighbor_graph, graphs[True]):
            np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="progressive_build"):
        rinnd.RINND(data, progressive_build="always", **base)


@pytest.mark.parametrize("metric,dim,normalize,bits", [
    ("euclidean", 32, False, 8), ("l2", 511, False, 8), ("sqeuclidean", 512, False, 8),
    ("cosine", 128, True, 8), ("cosine", 128, False, 0), ("dot", 128, False, 0),
    ("manhattan", 64, False, 0), ("mips", 128, False, 0),
    ("mips", 510, False, 0), ("mips", 511, False, 8),
])
def test_auto_build_precision(metric, dim, normalize, bits):
    data = np.random.default_rng(91).standard_normal((200, dim), dtype=np.float32)
    opts = dict(metric=metric, normalize=normalize, n_neighbors=10, n_jobs=2,
                n_trees=2, n_iters=5, random_state=31)
    auto = rinnd.RINND(data, **opts)
    forced = rinnd.RINND(data, progressive_build="sq8" if bits else False, **opts)
    assert auto.build_stats["progressive_bits"] == bits
    assert not auto.build_stats["adaptive_handoff"]
    assert auto.build_stats["updates"] == forced.build_stats["updates"]
    for actual, expected in zip(auto.query(data[:8], k=5), forced.query(data[:8], k=5)):
        np.testing.assert_array_equal(actual, expected)
    if metric == "mips":
        for mode, precision in [("sq4", 4), ("sq8", 8), (False, 0)]:
            explicit = rinnd.RINND(data, progressive_build=mode, **opts)
            assert explicit.build_stats["progressive_bits"] == precision


@pytest.mark.parametrize("mode", ["sq4", "sq8"])
@pytest.mark.parametrize("graph_only", [True, False])
def test_single_pass_candidates(mode, graph_only):
    data, _ = clustered_data(n_points=1500, dimension=64)
    options = dict(
        n_neighbors=16, progressive_build=mode, graph_only=graph_only, n_jobs=2, random_state=42,
    )
    default = rinnd.RINND(data, **options)
    explicit = rinnd.RINND(data, single_pass_candidates=False, candidate_cap_multiplier=1.5, **options)
    # Compare single-pass lists with uncapped ones, so the cap doesn't mask them.
    uncapped = rinnd.RINND(data, single_pass_candidates=False, candidate_cap_multiplier=0, **options)
    pruned = rinnd.RINND(data, single_pass_candidates=True, candidate_cap_multiplier=0, **options)
    ids, distances = pruned.neighbor_graph
    switch = pruned.build_stats["approximate_iterations"]
    assert 0 < switch <= 2
    if mode == "sq8":
        # Half-width lists in the float pass allow at most 8*7/2 + 8*8 pairs per row.
        assert all(pairs <= len(data) * 92 for pairs in pruned.build_stats["join_pairs"][switch:])
    np.testing.assert_array_equal(default.neighbor_graph[0], explicit.neighbor_graph[0])
    assert sum(pruned.build_stats["join_pairs"]) < sum(uncapped.build_stats["join_pairs"])
    assert np.all(ids >= 0)
    assert np.all(ids != np.arange(len(data))[:, None])
    x = data.astype(np.float64)
    d = np.sum(x * x, axis=1)
    d = np.sqrt(np.maximum(d[:, None] + d[None, :] - 2 * x @ x.T, 0))
    np.fill_diagonal(d, np.inf)
    np.testing.assert_allclose(distances, np.take_along_axis(d, ids, axis=1), rtol=1e-5, atol=2e-6)
    truth = np.argpartition(d, 15, axis=1)[:, :16]
    recall = (ids[:, :, None] == truth[:, None, :]).any(axis=2).mean()
    assert recall > 0.97


@pytest.mark.parametrize("mode", ["sq4", "sq8", False])
@pytest.mark.parametrize("graph_only,jobs", [(True, 2), (False, 1)])
def test_degree_weighting(mode, graph_only, jobs):
    data, _ = clustered_data(n_points=900, dimension=64)
    opts = dict(n_neighbors=12, max_candidates=9, graph_only=graph_only, n_jobs=jobs,
                progressive_build=mode, n_trees=2, n_iters=6, random_state=27, delta=0.0)
    base = rinnd.RINND(data, **opts)
    off = rinnd.RINND(data, degree_weighting=False, **opts)
    weighted = rinnd.RINND(data, degree_weighting=True, **opts)
    repeat = rinnd.RINND(data, degree_weighting=True, **opts)
    assert not base.build_stats["degree_weighting"]
    assert weighted.build_stats["degree_weighting"]
    assert weighted.build_stats["updates"] != base.build_stats["updates"]
    for key in ("initial_single_pass_rounds", "adaptive_handoff"):
        assert weighted.build_stats[key] == base.build_stats[key]
    for x, y in ((base, off), (weighted, repeat)):
        for a, b in zip(x.neighbor_graph, y.neighbor_graph):
            np.testing.assert_array_equal(a, b)
    ids, distances = weighted.neighbor_graph
    assert np.all(ids >= 0) and np.isfinite(distances).all()
    assert np.all(ids != np.arange(len(data))[:, None])
    assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)


def test_candidate_cap_multiplier():
    data, _ = clustered_data(n_points=500, dimension=32)
    for invalid in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="candidate_cap_multiplier"):
            rinnd.RINND(data, candidate_cap_multiplier=invalid)
    index = rinnd.RINND(data, n_neighbors=10, candidate_cap_multiplier=1.5)
    assert np.all(index.neighbor_graph[0] >= 0)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("dim", [129, 513])
def test_packed_progressive_build(metric, dim):
    data, _ = clustered_data(n_points=750, dimension=dim)
    cosine = metric == "cosine"
    base = dict(
        metric=metric, normalize=cosine, cosine_distance_mode="direct" if cosine else "log",
        n_neighbors=12, random_state=42, graph_only=True, n_jobs=2,
    )
    index = rinnd.RINND(data, progressive_build="sq4", **base)
    stats = index.build_stats
    assert stats["progressive_bits"] == 4
    assert stats["approximate_width"] == 16
    assert 0 < stats["approximate_iterations"] <= (2 if dim < 512 else len(stats["updates"]))
    sq8 = rinnd.RINND(data, progressive_build="sq8", **base)
    assert sq8.build_stats["progressive_bits"] == 8
    for counters in (stats, sq8.build_stats):
        pairs, emitted, changes = (counters[k] for k in ("join_pairs", "emitted_updates", "updates"))
        assert len(pairs) == len(emitted) == len(changes) > 0
        assert all(0 <= u <= 2 * e and e <= 2 * p for p, e, u in zip(pairs, emitted, changes))
    if dim == 513:
        assert stats["progressive_bytes"] < sq8.build_stats["progressive_bytes"]
    ids, distances = index.neighbor_graph
    assert np.all(ids >= 0)
    assert np.all(ids != np.arange(len(data))[:, None])
    assert np.all(np.diff(distances, axis=1) >= 0)
    x = data.astype(np.float64)
    if cosine:
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        d = 1 - x @ x.T
    else:
        z = np.sum(x * x, axis=1)
        d = np.sqrt(np.maximum(z[:, None] + z[None] - 2 * x @ x.T, 0))
    np.fill_diagonal(d, np.inf)
    np.testing.assert_allclose(distances, np.take_along_axis(d, ids, axis=1), rtol=1e-5, atol=2e-6)
    truth = np.argpartition(d, 12, axis=1)[:, :12]
    assert (ids[:, :, None] == truth[:, None, :]).any(axis=2).mean() > 0.95


def test_sq4_construction_is_independent_of_search_precision():
    data, queries = clustered_data(n_points=400, dimension=63)
    for precision in (None, "sq8", "sq4"):
        index = rinnd.RINND(data, n_neighbors=12, n_iters=1, random_state=2,
                            progressive_build="sq4", quantization=precision)
        assert index.build_stats["progressive_bits"] == 4
        assert index.build_stats["approximate_iterations"] == 1
        ids, distances = index.query(queries[:4], k=6)
        expected = np.linalg.norm(data[ids] - queries[:4, None], axis=2)
        np.testing.assert_allclose(distances, expected, rtol=1e-5)
    for metric in ("manhattan", "cosine"):
        with pytest.raises(ValueError, match="progressive_build"):
            rinnd.RINND(data, metric=metric, progressive_build="sq4")


def test_normalize_copies_any_layout_in_parallel():
    data, _ = clustered_data(n_points=2000, dimension=40)
    unit = data / np.linalg.norm(data, axis=1, keepdims=True)
    d = 1.0 - unit @ unit.T
    np.fill_diagonal(d, np.inf)
    true = np.argsort(d, axis=1)[:, :8]
    base = dict(metric="cosine", normalize=True, cosine_distance_mode="direct", n_neighbors=8, random_state=7)
    # Reversing the features keeps cosine distances, through negative strides.
    for layout in (data, np.asfortranarray(data), data[:, ::-1]):
        indices, distances = rinnd.RINND(layout, graph_only=True, n_jobs=4, **base).neighbor_graph
        assert np.mean([len(set(a) & set(b)) / 8 for a, b in zip(indices, true)]) > 0.97
        assert np.allclose(distances, np.take_along_axis(d, indices, axis=1), atol=1e-5)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_hub_search_tree(metric):
    data, queries = clustered_data(n_points=3000)
    kwargs = dict(normalize=True, cosine_distance_mode="direct") if metric == "cosine" else {}
    base = dict(metric=metric, n_neighbors=15, random_state=42, **kwargs)
    graph = rinnd.RINND(data, graph_only=True, adaptive_handoff=False, **base).neighbor_graph
    index = rinnd.RINND(data, search_tree_leaf_size=40, **base)
    # Match the searchable index's ordinary sampling schedule.
    np.testing.assert_array_equal(index.neighbor_graph[0], graph[0])
    index.prepare()
    assert dict(index.build_stats)["search_tree_seconds"] > 0
    _, _, children, leaf_indices = index.export_search_tree()
    assert sorted(leaf_indices) == list(range(len(data)))
    leaves = children[children[:, 0] <= 0]
    assert np.all(leaves[:, 0] - leaves[:, 1] <= 40)
    exact = exact_neighbors(data, queries, 10, metric)
    found = np.vstack([index.query_one_indices(q, k=10, epsilon=0.1) for q in queries])
    assert np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, exact)]) > 0.95

    with pytest.raises(ValueError, match="search_tree_leaf_size"):
        rinnd.RINND(data, search_tree_leaf_size=0, **base)
    with pytest.raises(TypeError):
        rinnd.RINND(data, n_search_trees=2, **base)


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "mips"])
@pytest.mark.parametrize("precision", ["float32", "float16"])
def test_single_quantized_widths_and_output_bits(metric, precision):
    rng = np.random.default_rng(178)
    data = rng.standard_normal((500, 65), dtype=np.float32)
    data[10:20] = data[0]
    options = {}
    if metric == "cosine":
        options.update(normalize=True, cosine_distance_mode="direct")
    index = rinnd.RINND(
        data, n_neighbors=15, random_state=67, quantization="sq4",
        n_jobs=2, metric=metric, rerank_precision=precision, **options,
    )
    queries = data[:6]
    for cw, rw in [(33, 33), (40, 21), (37, 19), (35, 10), (41, 0), (0, 0), (0, 10)]:
        kwargs = dict(k=10, epsilon=0.01, candidate_width=cw, rerank_width=rw)
        ids, distances = index.query_quantized(queries, **kwargs)
        for i, q in enumerate(queries):
            one, scores = index.query_one_quantized(q, **kwargs)
            np.testing.assert_array_equal(one, ids[i])
            np.testing.assert_array_equal(scores.view("u4"), distances[i].view("u4"))
            np.testing.assert_array_equal(index.query_one_indices_quantized(q, **kwargs), one)
    with pytest.raises(ValueError):
        index.query_one_quantized(queries[0], k=10, candidate_width=12, rerank_width=13)
    with pytest.raises(ValueError, match="dimension"):
        index.query_one_quantized(queries[0, :-1], k=10)


def test_normalized_single_query_paths_share_scratch_safely():
    from concurrent.futures import ThreadPoolExecutor

    rng = np.random.default_rng(79)
    data = rng.standard_normal((300, 67), dtype=np.float32)
    index = rinnd.RINND(
        data, metric="cosine", normalize=True, cosine_distance_mode="direct",
        n_neighbors=12, random_state=18, quantization="sq4", n_jobs=2,
    )
    queries = data[:64]
    kwargs = dict(k=9, epsilon=0.02, candidate_width=21, rerank_width=17)
    expected, _ = index.query_quantized(queries, **kwargs)
    with ThreadPoolExecutor(max_workers=3) as threads:
        ids = list(threads.map(lambda q: index.query_one_indices_quantized(q, **kwargs), queries))
    np.testing.assert_array_equal(np.stack(ids), expected)


@pytest.mark.parametrize("graph_only", [True, False])
def test_initial_single_pass_preserves_precision_schedule(graph_only):
    data, _ = clustered_data(n_points=900, dimension=127)
    kwargs = dict(graph_only=graph_only, n_neighbors=15, progressive_build="sq8",
                  n_jobs=2, n_trees=2, n_iters=8, random_state=11, delta=0.0)
    regular = rinnd.RINND(data, adaptive_handoff=False, **kwargs)
    early = rinnd.RINND(data, initial_single_pass_rounds=2, **kwargs)
    legacy = rinnd.RINND(data, single_pass_candidates=True, **kwargs)
    assert early.build_stats["approximate_iterations"] > 2
    assert legacy.build_stats["approximate_iterations"] == 2
    assert early.build_stats["updates"][:2] == legacy.build_stats["updates"][:2]
    assert early.build_stats["updates"] != regular.build_stats["updates"]
    explicit = rinnd.RINND(data, initial_single_pass_rounds=0, **kwargs)
    for a, b in zip(regular.neighbor_graph, explicit.neighbor_graph):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="initial_single_pass_rounds"):
        rinnd.RINND(data, initial_single_pass_rounds=2, single_pass_candidates=True, **kwargs)


@pytest.mark.parametrize("mode", ["sq4", "sq8", "auto"])
def test_graph_only_defaults_and_opt_out(mode):
    data, _ = clustered_data(n_points=900, dimension=127)
    kwargs = dict(n_neighbors=15, progressive_build=mode, n_jobs=2,
                  n_trees=2, n_iters=8, random_state=11, delta=0.0)
    policy = dict(initial_single_pass_rounds=2) if mode == "sq4" else dict(adaptive_handoff=True)
    graph = rinnd.RINND(data, graph_only=True, **kwargs)
    assert graph.build_stats["initial_single_pass_rounds"] == 2
    assert graph.build_stats["adaptive_handoff"] == (mode != "sq4")
    explicit = rinnd.RINND(data, **policy, **kwargs)
    ordinary = rinnd.RINND(data, **kwargs)
    assert not ordinary.build_stats["adaptive_handoff"]
    assert ordinary.build_stats["initial_single_pass_rounds"] == 0
    for a, b in zip(graph.neighbor_graph, explicit.neighbor_graph):
        np.testing.assert_array_equal(a, b)
    for opt_out in [dict(initial_single_pass_rounds=0), dict(adaptive_handoff=False)]:
        old = rinnd.RINND(data, graph_only=True, **opt_out, **kwargs)
        assert old.build_stats["initial_single_pass_rounds"] == 0
        assert old.build_stats["updates"] == ordinary.build_stats["updates"]
        for a, b in zip(old.neighbor_graph, ordinary.neighbor_graph):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("mode", ["sq4", "sq8"])
def test_adaptive_handoff_preserves_budget_and_graph_api(mode):
    data, _ = clustered_data(n_points=1100, dimension=127)
    opts = dict(n_neighbors=15, progressive_build=mode, n_jobs=2, n_trees=3, n_iters=6,
                random_state=97, delta=0.0)
    fixed = rinnd.RINND(data, initial_single_pass_rounds=2, **opts)
    adaptive = rinnd.RINND(data, adaptive_handoff=True, **opts)
    graph = rinnd.RINND(data, adaptive_handoff=True, graph_only=True, **opts)
    stats = adaptive.build_stats
    assert stats["adaptive_handoff"]
    assert stats["updates"][:2] == fixed.build_stats["updates"][:2]
    assert stats["updates"] == graph.build_stats["updates"]
    assert 2 <= stats["approximate_iterations"] <= len(stats["updates"]) <= 6
    assert stats["handoff_promoted_fraction"] == graph.build_stats["handoff_promoted_fraction"]
    if mode == "sq8":
        assert 0 <= stats["handoff_promoted_fraction"] <= 1
    else:
        assert stats["handoff_promoted_fraction"] is None
        assert stats["approximate_iterations"] == 2
    for a, b in zip(adaptive.neighbor_graph, graph.neighbor_graph):
        assert a.tobytes() == b.tobytes()
    ids, distances = adaptive.neighbor_graph
    direct = np.linalg.norm(data[:, None, :] - data[ids], axis=2)
    np.testing.assert_allclose(distances, direct, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mode,dim,budget", [
    ("sq4", 512, 5), ("sq8", 512, 5), ("sq8", 64, 2), ("sq4", 64, 1),
    ("auto", 512, 5), ("auto", 128, 2), (False, 128, 5),
])
def test_adaptive_handoff_leaves_unsupported_schedules_unchanged(mode, dim, budget):
    data, _ = clustered_data(n_points=400, dimension=dim)
    opts = dict(n_neighbors=12, progressive_build=mode, graph_only=True, n_jobs=2,
                n_trees=2, n_iters=budget, random_state=14)
    fixed = rinnd.RINND(data, **opts)
    adaptive = rinnd.RINND(data, adaptive_handoff=True, **opts)
    assert fixed.build_stats["initial_single_pass_rounds"] == 0
    assert not adaptive.build_stats["adaptive_handoff"]
    assert adaptive.build_stats["handoff_probe_seconds"] == 0
    assert fixed.build_stats["updates"] == adaptive.build_stats["updates"]
    for x, y in zip(fixed.neighbor_graph, adaptive.neighbor_graph):
        assert x.tobytes() == y.tobytes()


def test_adaptive_handoff_controls_sampling():
    for option in [dict(single_pass_candidates=True), dict(initial_single_pass_rounds=2)]:
        with pytest.raises(ValueError, match="adaptive_handoff"):
            rinnd.RINND(make_data(), adaptive_handoff=True, **option)


def test_adaptive_sq8_uses_the_probe_and_continues_large_corrections():
    data = np.random.default_rng(201).standard_normal((1500, 63), dtype=np.float32)
    opts = dict(n_neighbors=30, n_trees=4, n_jobs=2, random_state=97, graph_only=True,
                n_iters=9, delta=0.0, progressive_build="sq8")
    # On well-resolved data the probe must leave the full schedule intact.
    fixed = rinnd.RINND(data, initial_single_pass_rounds=2, **opts)
    adaptive = rinnd.RINND(data, adaptive_handoff=True, **opts)
    assert adaptive.build_stats["handoff_promoted_fraction"] < 0.25
    assert not adaptive.build_stats["handoff_early_sq8"]
    assert adaptive.build_stats["updates"] == fixed.build_stats["updates"]
    for x, y in zip(fixed.neighbor_graph, adaptive.neighbor_graph):
        assert x.tobytes() == y.tobytes()

    # Two separated groups, with less SQ8 precision for within-group distances.
    data[::2, 0] = 35
    data[1::2, 0] = -35
    stats = rinnd.RINND(data, adaptive_handoff=True, **opts).build_stats
    assert stats["handoff_early_sq8"] and stats["approximate_iterations"] == 2
    assert stats["rescore_refresh"] == (3 if stats["updates"][1] < len(data) else 0)
    updates = stats["updates"]
    assert len(updates) >= 4 and stats["handoff_stopped"]
    limit = len(data) * opts["n_neighbors"] // 6
    assert all(count > limit for count in updates[2:-1])
    assert 0 < updates[-1] <= limit


@pytest.mark.skipif(not hasattr(rinnd.RINND, "_construction_graph"), reason="needs bench-internals")
@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_intermediate_sq8_rescores_exactly(monkeypatch, metric):
    data, _ = clustered_data(n_points=1000, dimension=129)
    options = dict(metric=metric, n_neighbors=12, n_iters=6, random_state=13, n_jobs=2)
    if metric == "cosine":
        options.update(normalize=True, cosine_distance_mode="direct")
    monkeypatch.setenv("RINND_CODE_ITERS", "2")
    monkeypatch.setenv("RINND_SQ8_ROUNDS", "99")
    monkeypatch.setenv("RINND_SQ8_WIDTH", "14")
    index = rinnd.RINND(data, progressive_build="sq4", **options)
    stats = index.build_stats
    assert stats["approximate_width"] == 16
    assert stats["intermediate_width"] == 14
    assert 1 <= stats["intermediate_iterations"] <= 3
    assert stats["approximate_iterations"] == 2 + stats["intermediate_iterations"]
    assert stats["approximate_iterations"] < len(stats["updates"]) <= 6
    assert 0 < stats["intermediate_code_seconds"] < stats["code_seconds"]
    assert 0 < stats["intermediate_rescore_seconds"] < stats["rescore_seconds"]
    ids, distances = index.neighbor_graph
    assert np.all(ids >= 0) and np.all(ids != np.arange(len(data))[:, None])
    assert np.all(np.diff(distances, axis=1) >= 0)
    x = data.astype(np.float64)
    if metric == "cosine":
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        expected = 1 - np.einsum("ij,ikj->ik", x, x[ids])
    else:
        expected = np.linalg.norm(x[:, None] - x[ids], axis=2)
    np.testing.assert_allclose(distances, expected, rtol=1e-5, atol=2e-6)

    # SQ8-only and exact builds ignore the extra stage. With just three
    # iterations there is no room between two SQ4 rounds and one FP32 round.
    for mode, budget in [("sq4", 3), ("sq8", 6), (False, 6)]:
        control = rinnd.RINND(data, progressive_build=mode, **dict(options, n_iters=budget))
        assert control.build_stats["intermediate_iterations"] == 0
        assert control.build_stats["intermediate_width"] == 0


def test_cosine_zero_vectors():
    data, _ = clustered_data(n_points=300, dimension=16)
    data[:3] = 0.0
    options = dict(metric="cosine", n_neighbors=10, random_state=3, n_jobs=1)
    default = rinnd.RINND(data, **options)
    normalized = rinnd.RINND(data, normalize=True, **options)
    assert not default.normalize
    for index, zero_pair in [(default, 0.0), (normalized, 1.0)]:
        ids, distances = index.query(data[:3], k=len(data), epsilon=10.0)
        for row in range(3):
            found = dict(zip(ids[row].tolist(), distances[row].tolist()))
            for other in range(3):
                assert found[other] == pytest.approx(zero_pair)
            assert all(found[i] == pytest.approx(1.0) for i in found if i >= 3)
    # nonzero pairs agree between the two paths
    ids, distances = default.query(data[3:23], k=5)
    _, normalized_distances = normalized.query(data[3:23], k=5)
    np.testing.assert_allclose(np.sort(distances, axis=1), np.sort(normalized_distances, axis=1), atol=1e-4)


@pytest.mark.parametrize("quantization", ["sq8", "sq4"])
def test_quantized_batches_match_single_queries(quantization):
    data, queries = clustered_data(n_points=1500, dimension=48)
    index = rinnd.RINND(data, n_neighbors=12, random_state=4, quantization=quantization, n_jobs=4)
    batch_ids, batch_distances = index.query_quantized(
        queries, k=8, epsilon=0.05, candidate_width=24, rerank_width=16
    )
    for row, query in enumerate(queries):
        ids, distances = index.query_one_quantized(query, k=8, epsilon=0.05, candidate_width=24, rerank_width=16)
        np.testing.assert_array_equal(batch_ids[row], ids)
        np.testing.assert_array_equal(batch_distances[row], distances)
    ids, distances = index.query(queries, k=8)
    for row, query in enumerate(queries):
        one_ids, one_distances = index.query_one(query, k=8)
        np.testing.assert_array_equal(ids[row], one_ids)
        np.testing.assert_array_equal(distances[row], one_distances)


def test_quantized_width_defaults_rerank():
    data, queries = clustered_data(n_points=1500, dimension=48)
    index = rinnd.RINND(data, n_neighbors=12, random_state=5, quantization="sq4")

    def exact(ids):
        return np.linalg.norm(data[ids] - queries[:, None], axis=2)

    # no widths: the same search as query()
    ids, distances = index.query_quantized(queries, k=6)
    query_ids, query_distances = index.query(queries, k=6)
    np.testing.assert_array_equal(ids, query_ids)
    np.testing.assert_array_equal(distances, query_distances)
    # a candidate width alone reranks every candidate: exact distances
    ids, distances = index.query_quantized(queries, k=6, candidate_width=30)
    np.testing.assert_allclose(distances, exact(ids), rtol=1e-4, atol=1e-4)
    single = index.query_one_indices_quantized(queries[0], k=6, candidate_width=30)
    np.testing.assert_array_equal(single, ids[0])
    # an explicit rerank_width=0 still skips reranking (squared-scale code distances)
    ids, distances = index.query_quantized(queries, k=6, candidate_width=30, rerank_width=0)
    assert not np.allclose(distances, exact(ids), rtol=1e-3)


def low_rank_data(n_points=1500, n_queries=20, dimension=48, seed=0):
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(8, dimension))
    data = rng.normal(size=(n_points, 8)) @ basis + 0.05 * rng.normal(size=(n_points, dimension))
    queries = rng.normal(size=(n_queries, 8)) @ basis + 0.05 * rng.normal(size=(n_queries, dimension))
    return data.astype(np.float32), queries.astype(np.float32)


COSINE = dict(metric="cosine", normalize=True)
# Each internal index type and distance family; the last value is whether
# query_quantized applies (with the rerank width it accepts).
PICKLE_CASES = {
    "euclidean": (dict(), None),
    "sqeuclidean": (dict(metric="sqeuclidean"), None),
    "manhattan": (dict(metric="manhattan"), None),
    "cosine_log": (dict(metric="cosine"), None),
    "cosine_normalized_log": (dict(COSINE), None),
    "cosine_direct": (dict(COSINE, cosine_distance_mode="direct"), None),
    "inner_product": (dict(metric="inner_product"), None),
    "rcm_order": (dict(vertex_order="rcm", search_tree_leaf_size=20), None),
    "int8_released": (
        dict(COSINE, cosine_distance_mode="int8", tree_quantization="int8", retain_fp32_data=False),
        0,
    ),
    "sq8u": (dict(COSINE, cosine_distance_mode="sq8u"), 30),
    "sq8p_trees": (
        dict(COSINE, cosine_distance_mode="sq8p", tree_quantization="int8", retain_fp32_data=True),
        30,
    ),
    "sq8": (dict(quantization="sq8"), 30),
    "sq4_float16": (dict(quantization="sq4", rerank_precision="float16"), 30),
    "sq8_pca": (dict(quantization="sq8", quantization_dims=12), 30),
    "sq8_cosine": (dict(COSINE, cosine_distance_mode="direct", quantization="sq8"), 30),
    "mips": (dict(metric="mips"), None),
    "mips_sq8_float16": (dict(metric="mips", quantization="sq8", rerank_precision="float16"), 30),
}


# Constructor parameters an index keeps as attributes, by attribute name
# (pynndescent's name for pruning_degree_multiplier); the arrays are not kept.
ATTRIBUTE_NAMES = {"pruning_degree_multiplier": "prune_degree_multiplier"}
NOT_KEPT = {"data", "query_sample", "query_neighbors"}


def argument_attributes(index):
    parameters = inspect.signature(rinnd.RINND).parameters
    return {
        ATTRIBUTE_NAMES.get(name, name): getattr(index, ATTRIBUTE_NAMES.get(name, name))
        for name in parameters
        if name not in NOT_KEPT
    }


def test_constructor_arguments_are_kept_as_attributes():
    data, _ = low_rank_data(n_points=400)
    parameters = inspect.signature(rinnd.RINND).parameters
    index = rinnd.RINND(data)

    kept = argument_attributes(index)
    # None means "choose for me"; the index holds the choice, as pynndescent does.
    resolved = {"n_trees": 5, "n_iters": 9}
    for name, parameter in parameters.items():
        if name in NOT_KEPT:
            continue
        attribute = ATTRIBUTE_NAMES.get(name, name)
        assert kept[attribute] == resolved.get(name, parameter.default), name
    assert index.dim == data.shape[1]

    given = dict(
        COSINE,
        cosine_distance_mode="direct",
        quantization="sq8",
        quantization_dims=4,
        rerank_precision="float16",
        n_neighbors=12,
        n_trees=4,
        leaf_size=20,
        max_candidates=16,
        n_iters=6,
        delta=0.01,
        random_state=7,
        diversify_prob=0.5,
        pruning_degree_multiplier=2.0,
        diversify_alpha=1.2,
        progressive_build=False,
        search_tree_leaf_size=25,
        candidate_cap_multiplier=1.5,
        vertex_order="rcm",
        n_jobs=1,
    )
    index = rinnd.RINND(data, **given)
    kept = argument_attributes(index)
    for name, value in given.items():
        attribute = ATTRIBUTE_NAMES.get(name, name)
        assert kept[attribute] == value and type(kept[attribute]) is type(value), name

    fraction = rinnd.RINND(data, quantization="sq8", quantization_dims=0.9)
    assert fraction.quantization_dims == 0.9
    with pytest.raises(AttributeError):
        index.n_trees = 3


def assert_same_results(original, restored, queries, quantized_rerank, neighbor_graph=True):
    if neighbor_graph:
        np.testing.assert_array_equal(restored.neighbor_graph[0], original.neighbor_graph[0])
        np.testing.assert_array_equal(restored.neighbor_graph[1], original.neighbor_graph[1])
    assert restored.storage_info() == original.storage_info()
    assert dict(restored.build_stats) == dict(original.build_stats)
    assert argument_attributes(restored) == argument_attributes(original)
    for got, want in zip(restored.search_graph, original.search_graph):
        np.testing.assert_array_equal(got, want)
    for got, want in zip(restored.query(queries, k=10), original.query(queries, k=10)):
        np.testing.assert_array_equal(got, want)
    for query in queries[:5]:
        for got, want in zip(restored.query_one(query, k=10), original.query_one(query, k=10)):
            np.testing.assert_array_equal(got, want)
    if quantized_rerank is not None:
        widths = dict(k=10, candidate_width=30, rerank_width=quantized_rerank)
        for got, want in zip(
            restored.query_quantized(queries, **widths), original.query_quantized(queries, **widths)
        ):
            np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("case", list(PICKLE_CASES))
def test_pickled_index_gives_identical_results(case):
    kwargs, quantized_rerank = PICKLE_CASES[case]
    data, queries = low_rank_data()
    index = rinnd.RINND(data, n_neighbors=10, random_state=42, **kwargs)
    if kwargs.get("quantization_dims"):
        assert index.storage_info()["encoding"] == "sq8_affine_pca"

    restored = pickle.loads(pickle.dumps(index))

    assert type(restored) is rinnd.RINND
    assert restored.is_prepared and index.is_prepared
    # metric='mips' indexes have no (inner-product) neighbor graph.
    has_graph = kwargs.get("metric") != "mips"
    assert_same_results(index, restored, queries, quantized_rerank, neighbor_graph=has_graph)


def test_pickling_prepares_the_index_first():
    data, queries = low_rank_data()
    index = rinnd.RINND(data, n_neighbors=10, random_state=42)
    assert index.is_prepared is False

    restored = pickle.loads(pickle.dumps(index))

    assert index.is_prepared and restored.is_prepared
    assert_same_results(index, restored, queries, None)


def test_pickled_query_sample_index_keeps_its_adaptation():
    data, sample, tests = shifted_queries()
    neighbors = exact_neighbors(data, sample, 30)
    index = rinnd.RINND(
        data, n_neighbors=10, random_state=42, query_sample=sample, query_neighbors=neighbors
    )
    restored = pickle.loads(pickle.dumps(index))
    assert_same_results(index, restored, tests, None)


def test_pickled_graph_only_index_keeps_graph_and_disables_search():
    data, _ = low_rank_data()
    index = rinnd.RINND(data, n_neighbors=10, random_state=42, graph_only=True)

    restored = pickle.loads(pickle.dumps(index))

    np.testing.assert_array_equal(restored.neighbor_graph[0], index.neighbor_graph[0])
    np.testing.assert_array_equal(restored.neighbor_graph[1], index.neighbor_graph[1])
    assert restored.storage_info() == index.storage_info()
    assert dict(restored.build_stats) == dict(index.build_stats)
    assert argument_attributes(restored) == argument_attributes(index)
    assert restored.graph_only is True
    with pytest.raises(ValueError, match="graph_only=True"):
        restored.query(data[:2], k=3)


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_pickle_protocols_and_copies(protocol):
    data, queries = low_rank_data(n_points=400)
    index = rinnd.RINND(data, n_neighbors=8, random_state=42, n_jobs=1)
    restored = pickle.loads(pickle.dumps(index, protocol=protocol))
    assert_same_results(index, restored, queries, None)
    for duplicate in (copy.copy(index), copy.deepcopy(index)):
        assert duplicate is not index
        assert_same_results(index, duplicate, queries, None)


PICKLE_FIXTURES = sorted((Path(__file__).parent / "data").glob("pickle-format-*.pkl"))


@pytest.mark.parametrize("path", PICKLE_FIXTURES, ids=lambda path: path.stem)
def test_pickles_of_every_released_format_still_load(path):
    # Written by tests/data/write_pickle_fixture.py when the format was
    # introduced; fields added since must default for them.
    fixture = pickle.loads(path.read_bytes())
    data = fixture["data"]
    for name, (index, graph) in fixture["indexes"].items():
        assert type(index) is rinnd.RINND, name
        assert index.n_neighbors == 8 and index.random_state == 42, name
        argument_attributes(index)  # every current attribute reads
        if graph is not None:
            for got, want in zip(index.neighbor_graph, graph):
                np.testing.assert_array_equal(got, want, err_msg=name)
        if name == "graph_only":
            continue
        ids, _ = index.query(data[:30], k=5)
        assert ids.shape == (30, 5) and np.all((ids >= 0) & (ids < len(data))), name
        if name != "mips":
            # Every point finds itself among its nearest neighbours.
            assert np.mean([i in row for i, row in enumerate(ids)]) >= 0.9, name


def test_pickle_fixtures_cover_the_current_format():
    formats = {int(path.stem.rsplit("-", 1)[1]) for path in PICKLE_FIXTURES}
    state = pickle_state(rinnd.RINND(low_rank_data(n_points=200)[0], n_neighbors=8, random_state=42))
    current = int.from_bytes(state[8:12], "little")
    assert current in formats, (
        f"no pickle fixture for format {current}: run tests/data/write_pickle_fixture.py {current}"
    )


def pickle_state(index):
    restore, (state,) = index.__reduce__()
    assert restore == rinnd.RINND._from_pickle
    return state


def test_unpickling_rejects_foreign_corrupt_and_other_format_states():
    data, _ = low_rank_data(n_points=400)
    state = pickle_state(rinnd.RINND(data, n_neighbors=8, random_state=42))

    with pytest.raises(ValueError, match="not a pickled RINND index"):
        rinnd.RINND._from_pickle(b"not an index")
    with pytest.raises(ValueError, match="corrupt RINND pickle"):
        rinnd.RINND._from_pickle(state[: len(state) // 2])
    with pytest.raises(ValueError, match="trailing data"):
        rinnd.RINND._from_pickle(state + b"\0")
    other_format = state[:8] + (999).to_bytes(4, "little") + state[12:]
    message = re.escape(f"pickled by rinnd {rinnd.version()} in format version 999")
    with pytest.raises(ValueError, match=message):
        rinnd.RINND._from_pickle(other_format)


# ---- Sparse input ----

try:
    import scipy.sparse as sp
    import scipy.spatial.distance as scipy_distance
except ModuleNotFoundError:  # the sparse tests need scipy; the rest do not
    sp = scipy_distance = None
requires_scipy = pytest.mark.skipif(sp is None, reason="needs scipy")

# Each sparse metric: the data it is tested on ("real" signed values,
# "positive" values for the distribution metrics, "binary" 0/1 values), and
# its scipy name where scipy agrees with rinnd's convention on that data.
SPARSE_METRICS = {
    "euclidean": ("real", "euclidean"),
    "l2": ("real", "euclidean"),
    "sqeuclidean": ("real", "sqeuclidean"),
    "manhattan": ("real", "cityblock"),
    "chebyshev": ("real", "chebyshev"),
    "canberra": ("real", "canberra"),
    "braycurtis": ("positive", "braycurtis"),
    # Cosine distances above 1 (negative correlation) are reported as 1.
    "cosine": ("positive", "cosine"),
    "correlation": ("real", "correlation"),
    "inner_product": ("positive", None),
    "hellinger": ("positive", None),
    "jensen-shannon": ("positive", None),
    "symmetric-kl": ("positive", None),
    "hamming": ("real", "hamming"),
    "jaccard": ("binary", "jaccard"),
    "matching": ("binary", "hamming"),
    "dice": ("binary", "dice"),
    "kulsinski": ("binary", None),
    "rogerstanimoto": ("binary", "rogerstanimoto"),
    "russellrao": ("binary", "russellrao"),
    "sokalmichener": ("binary", "rogerstanimoto"),
    "sokalsneath": ("binary", "sokalsneath"),
    "yule": ("binary", None),
}


def sparse_data(kind, n_points=120, n_features=30, density=0.15, seed=0):
    """Sparse data with all-zero rows, duplicate rows and rows sharing no columns."""
    rng = np.random.default_rng(seed)
    dense = rng.random((n_points, n_features)).astype(np.float32)
    dense *= rng.random((n_points, n_features)) < density
    if kind == "real":
        dense *= rng.choice([-1, 1], size=dense.shape)
    elif kind == "binary":
        dense = (dense != 0).astype(np.float32)
    dense[:3] = 0  # empty rows
    dense[5] = dense[4]  # a duplicate row
    dense[6] = 0
    dense[6, :2] = 1  # rows 6 and 7 share no columns
    dense[7] = 0
    dense[7, 2:4] = 1
    return sp.csr_matrix(dense)


def all_distances(index, queries, n_points):
    """{(query, point): distance} from a query for every point."""
    indices, distances = index.query(queries, k=n_points, epsilon=10.0)
    return {
        (q, int(i)): float(d)
        for q in range(indices.shape[0])
        for i, d in zip(indices[q], distances[q])
        if i >= 0
    }


@requires_scipy
@pytest.mark.parametrize("metric", sorted(SPARSE_METRICS))
def test_sparse_metrics_match_dense_index_and_scipy(metric):
    kind, scipy_name = SPARSE_METRICS[metric]
    data = sparse_data(kind)
    dense = data.toarray()
    n_points = dense.shape[0]
    options = dict(metric=metric, n_neighbors=10, random_state=1, n_jobs=1)
    sparse_index = rinnd.RINND(data, **options)
    dense_index = rinnd.RINND(dense, **options)

    found = all_distances(sparse_index, data, n_points)
    expected = all_distances(dense_index, dense, n_points)
    shared = sorted(set(found) & set(expected))
    # Searches for every point find many pairs in both indexes. Hamming's
    # many tied distances leave the search graph poorly connected: each index
    # reaches 52-56% of the pairs (pynndescent 61%) from its own leaf, and the
    # two reach different components, so 35% of the pairs are in both. Its
    # nearest neighbours are what a search must find, checked below.
    assert len(shared) >= (0.3 if metric == "hamming" else 0.4) * n_points * n_points
    np.testing.assert_allclose(
        [found[pair] for pair in shared], [expected[pair] for pair in shared], rtol=1e-4, atol=1e-5
    )

    if scipy_name is not None:
        reference = scipy_distance.cdist(dense.astype(np.float64), dense.astype(np.float64), scipy_name)
        pairs = [pair for pair in found if np.isfinite(reference[pair])]
        assert len(pairs) >= 0.5 * len(found)
        np.testing.assert_allclose(
            [found[pair] for pair in pairs], [reference[pair] for pair in pairs], rtol=1e-4, atol=1e-5
        )
        if metric == "hamming":
            # Both indexes find nearly every point's 10 nearest neighbours (a
            # point tied with the 10th counts): 0.98-0.985 when searches
            # started in random leaves, 0.997 from each point's own leaf.
            kth = np.sort(reference, axis=1)[:, 9]
            for index, x in ((sparse_index, data), (dense_index, dense)):
                indices, _ = index.query(x, k=10, epsilon=0.1)
                found_ids = [row[row >= 0] for row in indices]
                recall = np.mean([(reference[q, found_ids[q]] <= kth[q] + 1e-6).sum() / 10 for q in range(n_points)])
                assert recall >= 0.99


@requires_scipy
def test_sparse_zero_row_conventions_match_dense():
    data = sp.csr_matrix(np.array([[0, 0, 0], [0, 0, 0], [1, 2, 0], [-1, -2, 0]], dtype=np.float32))
    index = rinnd.RINND(data, metric="cosine", n_neighbors=3, random_state=1)
    indices, distances = index.query(data, k=4, epsilon=10.0)
    lookup = {(q, int(i)): d for q in range(4) for i, d in zip(indices[q], distances[q])}
    assert lookup[(0, 1)] == 0.0  # two zero rows
    assert lookup[(0, 2)] == 1.0  # a zero row and another
    assert lookup[(2, 3)] == 1.0  # opposite rows: capped at 1, as for dense data


def canonical_test_matrix():
    rng = np.random.default_rng(3)
    dense = (rng.random((300, 50)) * (rng.random((300, 50)) < 0.1)).astype(np.float32)
    dense[:2] = 0
    return sp.csr_matrix(dense)


def equivalent_inputs(csr):
    """The same matrix in other formats and non-canonical forms."""
    coo = csr.tocoo()
    # Unsorted indices within rows.
    unsorted = csr.copy()
    for row in range(unsorted.shape[0]):
        start, end = unsorted.indptr[row], unsorted.indptr[row + 1]
        unsorted.indices[start:end] = unsorted.indices[start:end][::-1]
        unsorted.data[start:end] = unsorted.data[start:end][::-1]
    unsorted.has_sorted_indices = False
    # Duplicates summing to each value, plus explicit zeros.
    halves = sp.coo_matrix(
        (
            np.concatenate([coo.data * 0.5, coo.data * 0.5, np.zeros(10, np.float32)]),
            (
                np.concatenate([coo.row, coo.row, np.arange(10)]),
                np.concatenate([coo.col, coo.col, np.arange(10)]),
            ),
        ),
        shape=csr.shape,
    )
    # Explicit zeros: every 7th stored value set to zero, and the same matrix
    # with them removed.
    stored_zeros = csr.copy()
    stored_zeros.data[::7] = 0
    explicit_zeros = stored_zeros.copy()
    explicit_zeros.eliminate_zeros()
    int64 = csr.copy()
    int64.indices = int64.indices.astype(np.int64)
    int64.indptr = int64.indptr.astype(np.int64)
    return {
        "csc": csr.tocsc(),
        "coo": coo,
        "csr_array": sp.csr_array(csr),
        "coo_array": sp.coo_array(csr),
        "unsorted": unsorted,
        "duplicates": halves,
        "int64": int64,
        "float64": csr.astype(np.float64),
    }, (explicit_zeros, stored_zeros)


def assert_same_sparse_results(index, other, queries):
    np.testing.assert_array_equal(index.neighbor_graph[0], other.neighbor_graph[0])
    np.testing.assert_array_equal(index.neighbor_graph[1], other.neighbor_graph[1])
    for got, want in zip(other.query(queries, k=10), index.query(queries, k=10)):
        np.testing.assert_array_equal(got, want)


@requires_scipy
@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_sparse_formats_and_noncanonical_input_give_identical_results(metric):
    csr = canonical_test_matrix()
    options = dict(metric=metric, n_neighbors=8, random_state=2, n_jobs=1)
    index = rinnd.RINND(csr, **options)
    inputs, (without_zeros, with_zeros) = equivalent_inputs(csr)
    for name, data in inputs.items():
        snapshot = (data.copy(), getattr(data, "has_sorted_indices", None))
        other = rinnd.RINND(data, **options)
        assert_same_sparse_results(index, other, csr)
        # The query also accepts every form.
        for got, want in zip(index.query(data, k=10), index.query(csr, k=10)):
            np.testing.assert_array_equal(got, want, err_msg=name)
        # The caller's object is unchanged.
        assert (data != snapshot[0]).nnz == 0, name
        assert type(data) is type(snapshot[0])
        if snapshot[1] is not None:
            assert data.has_sorted_indices == snapshot[1], name
    # Stored zeros are dropped.
    assert with_zeros.nnz > without_zeros.nnz
    assert_same_sparse_results(
        rinnd.RINND(without_zeros, **options), rinnd.RINND(with_zeros, **options), csr
    )


@requires_scipy
def test_sparse_input_is_not_modified():
    csr = canonical_test_matrix()
    unsorted = equivalent_inputs(csr)[0]["unsorted"]
    before = (unsorted.indptr.copy(), unsorted.indices.copy(), unsorted.data.copy())
    rinnd.RINND(unsorted, n_neighbors=5)
    np.testing.assert_array_equal(unsorted.indptr, before[0])
    np.testing.assert_array_equal(unsorted.indices, before[1])
    np.testing.assert_array_equal(unsorted.data, before[2])
    assert not unsorted.has_sorted_indices


def sparse_clusters(n_points=3000, n_queries=100, n_features=2000, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.integers(0, n_features, size=(20, 30))
    rows, cols, vals = [], [], []
    for i in range(n_points + n_queries):
        center = centers[i % 20]
        chosen = np.unique(np.concatenate([center[rng.random(30) < 0.7], rng.integers(0, n_features, 5)]))
        rows.extend([i] * len(chosen))
        cols.extend(chosen)
        vals.extend(rng.random(len(chosen)) + 0.1)
    data = sp.csr_matrix((vals, (rows, cols)), shape=(n_points + n_queries, n_features), dtype=np.float32)
    return data[:n_points], data[n_points:]


@requires_scipy
@pytest.mark.parametrize("metric", ["euclidean", "cosine", "manhattan", "jaccard"])
def test_sparse_graph_and_queries_have_high_recall(metric):
    data, queries = sparse_clusters()
    index = rinnd.RINND(data, metric=metric, n_neighbors=15, random_state=3)
    scipy_name = {"manhattan": "cityblock"}.get(metric, metric)
    dense, dense_queries = data.toarray().astype(np.float64), queries.toarray().astype(np.float64)
    if metric == "jaccard":
        dense, dense_queries = dense != 0, dense_queries != 0

    graph, graph_distances = index.neighbor_graph
    assert graph.shape == (3000, 15) and graph.dtype == np.int32 and graph_distances.dtype == np.float32
    assert not np.any(graph == np.arange(3000)[:, None]), "the graph excludes each point itself"
    sample = np.arange(0, 3000, 15)
    exact = scipy_distance.cdist(dense[sample], dense, scipy_name)
    exact[np.arange(len(sample)), sample] = np.inf
    truth = np.argsort(exact, axis=1, kind="stable")[:, :15]
    # Ties make neighbour identity ambiguous: compare by distance.
    kth = np.take_along_axis(exact, truth, axis=1)[:, -1:]
    hits = np.take_along_axis(exact, graph[sample], axis=1) <= kth + 1e-6
    assert hits.mean() > 0.95

    indices, distances = index.query(queries, k=10)
    assert indices.shape == (100, 10) and indices.dtype == np.int32 and distances.dtype == np.float32
    exact = scipy_distance.cdist(dense_queries, dense, scipy_name)
    kth = np.sort(exact, axis=1)[:, 9:10]
    recall = (np.take_along_axis(exact, indices, axis=1) <= kth + 1e-6).mean()
    # The clusters use their own columns, so the graph has a component per
    # cluster, and a query whose tree leaf lies in another cluster (rows
    # sharing no column with a node's hubs go to a random side) cannot reach
    # its neighbours, at any epsilon. pynndescent, whose search this follows,
    # gets 0.82-0.84 (jaccard), 0.82-0.87 (cosine) and 0.955-0.975
    # (euclidean) on this data for random_state 3-5.
    assert recall >= 0.75, recall
    np.testing.assert_allclose(distances, np.take_along_axis(exact, indices, axis=1), rtol=1e-4, atol=1e-5)
    assert np.all(np.diff(distances, axis=1) >= 0)


@requires_scipy
def test_sparse_query_forms_and_padding():
    data, queries = sparse_clusters(n_points=500, n_queries=20, n_features=300)
    index = rinnd.RINND(data, n_neighbors=10, random_state=4)
    sparse_result = index.query(queries, k=10)
    dense_result = index.query(queries.toarray().astype(np.float32), k=10)
    for got, want in zip(dense_result, sparse_result):
        np.testing.assert_array_equal(got, want)
    for row in range(3):
        single = index.query_one(queries[row], k=10)
        assert single[0].shape == (10,) and single[0].dtype == np.int32
        np.testing.assert_array_equal(single[0], sparse_result[0][row])
        np.testing.assert_allclose(single[1], sparse_result[1][row])
        dense_single = index.query_one(queries[row].toarray()[0].astype(np.float32), k=10)
        np.testing.assert_array_equal(dense_single[0], sparse_result[0][row])
        np.testing.assert_array_equal(index.query_one_indices(queries[row], k=10), sparse_result[0][row])
    # More neighbours than points: -1 and infinite distances pad the rows.
    small = rinnd.RINND(data[:20], n_neighbors=5, random_state=4)
    indices, distances = small.query(queries[:2], k=25)
    assert np.all(indices[:, 20:] == -1) and np.all(np.isinf(distances[:, 20:]))
    assert sorted(indices[0, :20]) == list(range(20))


@requires_scipy
def test_sparse_options_and_graph_only():
    data, queries = sparse_clusters(n_points=800, n_queries=10, n_features=300)
    graph_only = rinnd.RINND(data, n_neighbors=10, random_state=5, graph_only=True, n_jobs=1)
    full = rinnd.RINND(data, n_neighbors=10, random_state=5, n_jobs=1)
    np.testing.assert_array_equal(graph_only.neighbor_graph[0], full.neighbor_graph[0])
    with pytest.raises(ValueError, match="search is disabled"):
        graph_only.query(queries)
    rcm = rinnd.RINND(data, n_neighbors=10, random_state=5, vertex_order="rcm", search_tree_leaf_size=20,
                      search_tree_leaf_budget=2, diversify_alpha=1.2, n_trees=3, leaf_size=40, n_iters=3,
                      max_candidates=10, n_jobs=2)
    assert rcm.query(queries, k=5)[0].shape == (10, 5)
    with pytest.raises(ValueError, match="no retained search tree"):
        rcm.export_search_tree()
    # random_state controls the build.
    other = rinnd.RINND(data, n_neighbors=10, random_state=6, n_jobs=1)
    assert not np.array_equal(other.neighbor_graph[0], full.neighbor_graph[0])


@requires_scipy
def test_sparse_verbose_reports_progress(capfd):
    data, _ = sparse_clusters(n_points=300, n_queries=1, n_features=200)
    rinnd.RINND(data, n_neighbors=5, verbose=True)
    assert "sparse RP forest" in capfd.readouterr().out


@requires_scipy
def test_sparse_pickling_gives_identical_results():
    data, queries = sparse_clusters(n_points=600, n_queries=20, n_features=300)
    for metric in ["euclidean", "cosine", "jaccard"]:
        index = rinnd.RINND(data, metric=metric, n_neighbors=8, random_state=7, n_jobs=1)
        for restored in (pickle.loads(pickle.dumps(index)), copy.deepcopy(index)):
            assert_same_results(index, restored, queries.toarray().astype(np.float32), None)
            for got, want in zip(restored.query(queries, k=10), index.query(queries, k=10)):
                np.testing.assert_array_equal(got, want)
    graph_only = rinnd.RINND(data, n_neighbors=8, graph_only=True)
    restored = pickle.loads(pickle.dumps(graph_only))
    np.testing.assert_array_equal(restored.neighbor_graph[0], graph_only.neighbor_graph[0])


@requires_scipy
def test_sparse_indexes_keep_their_arguments():
    data, _ = sparse_clusters(n_points=600, n_queries=1, n_features=300)
    index = rinnd.RINND(data, metric="cosine", n_neighbors=8, random_state=7, leaf_size=40)
    dense = rinnd.RINND(data.toarray().astype(np.float32), metric="cosine", n_neighbors=8, random_state=7)
    # The defaults resolve from the number of points, as for dense input.
    assert (index.n_trees, index.n_iters) == (dense.n_trees, dense.n_iters)
    assert (index.metric, index.leaf_size, index.dim) == ("cosine", 40, 300)
    assert argument_attributes(pickle.loads(pickle.dumps(index))) == argument_attributes(index)


@requires_scipy
def test_sparse_pickle_corruption_is_rejected():
    data, _ = sparse_clusters(n_points=200, n_queries=1, n_features=100)
    state = pickle_state(rinnd.RINND(data, n_neighbors=5, random_state=1))
    with pytest.raises(ValueError, match="corrupt RINND pickle"):
        rinnd.RINND._from_pickle(state[: len(state) // 2])


@requires_scipy
@pytest.mark.parametrize(
    "options, message",
    [
        (dict(metric="true_angular"), "metric 'true_angular' is not supported for sparse input; supported metrics: euclidean"),
        (dict(metric="dot"), "not supported for sparse input"),
        (dict(metric="mips"), "metric='mips' is not supported for sparse input"),
        (dict(metric="cosine", normalize=True), "normalize=True is not supported"),
        (dict(quantization="sq8"), "quantization is not supported"),
        (dict(progressive_build=True), "progressive_build=True is not supported"),
        (dict(tree_build_strategy="breadth_first"), "tree_build_strategy='breadth_first' is not supported"),
        (dict(tree_build_strategy="sideways"), "Unknown tree_build_strategy"),
        (dict(metric="nonsense"), "Unknown metric"),
    ],
)
@requires_scipy
def test_sparse_rejects_unsupported_metrics_and_options(options, message):
    data = canonical_test_matrix()
    with pytest.raises(ValueError, match=re.escape(message)):
        rinnd.RINND(data, **options)


@requires_scipy
def test_sparse_query_errors():
    data = canonical_test_matrix()
    sparse_index = rinnd.RINND(data, n_neighbors=5)
    dense_index = rinnd.RINND(data.toarray(), n_neighbors=5)
    with pytest.raises(TypeError, match="sparse queries need an index built from sparse data"):
        dense_index.query(data[:3])
    with pytest.raises(TypeError, match="sparse queries need an index built from sparse data"):
        dense_index.query_one(data[0])
    with pytest.raises(ValueError, match="Query dimension 49 does not match data dimension 50"):
        sparse_index.query(data[:3, :49])
    with pytest.raises(ValueError, match="must have one row"):
        sparse_index.query_one(data[:2])
    with pytest.raises(ValueError, match="invalid sparse input"):
        bad = data[:3].copy()
        bad.indices[0] = 99
        rinnd.RINND(bad)
    # Dense input errors are unchanged.
    with pytest.raises(TypeError, match="type mismatch"):
        rinnd.RINND(data.toarray().astype(np.float64))


@requires_scipy
@pytest.mark.parametrize("sparse_input", [False, True])
def test_max_candidates_is_used_as_given(sparse_input):
    """As in pynndescent, max_candidates above n_neighbors samples more
    candidates (it is not capped at n_neighbors), and the default is
    min(60, n_neighbors)."""
    data, _ = clustered_data(n_points=2000, n_queries=1, dimension=24)
    if sparse_input:
        data = pytest.importorskip("scipy.sparse").csr_matrix(data)
    options = dict(n_neighbors=5, random_state=3, n_jobs=1, graph_only=True)
    default = rinnd.RINND(data, **options).neighbor_graph[0]
    explicit_default = rinnd.RINND(data, max_candidates=5, **options).neighbor_graph[0]
    wider = rinnd.RINND(data, max_candidates=40, **options).neighbor_graph[0]
    np.testing.assert_array_equal(default, explicit_default)
    assert not np.array_equal(default, wider)


# ---- Robustness: corrupt pickles, query widths and degenerate inputs ----


def _pickle_values(index):
    """The pickle state of `index` as its header bytes and MessagePack values."""
    msgpack = pytest.importorskip("msgpack")
    state = index.__reduce__()[1][0]
    unpacker = msgpack.Unpacker(raw=False, strict_map_key=False)
    unpacker.feed(state[12:])
    return state[:12], list(unpacker)


def _forge(prefix, values):
    msgpack = pytest.importorskip("msgpack")
    return prefix + b"".join(msgpack.packb(value, use_bin_type=True) for value in values)


def _assert_rejected(prefix, values):
    with pytest.raises(ValueError, match="corrupt RINND pickle"):
        rinnd.RINND._from_pickle(_forge(prefix, values))


def _small_data(n=500, dim=16, seed=0):
    return np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)


def test_forged_pickles_with_inconsistent_shapes_are_rejected():
    data = _small_data()
    index = rinnd.RINND(data, n_neighbors=10, random_state=1)
    prefix, values = _pickle_values(index)
    # the untouched values still load
    loaded = rinnd.RINND._from_pickle(_forge(prefix, values))
    np.testing.assert_array_equal(loaded.query(data[:3], k=5)[0], index.query(data[:3], k=5)[0])

    def corrupted(edit):
        forged = copy.deepcopy(values)
        edit(forged[1], forged[3])
        return forged

    # header shape disagreeing with the index (queries are checked against the header)
    for dim in (64, 1 << 22):
        _assert_rejected(prefix, corrupted(lambda header, ix: header.update(dim=dim)))
    _assert_rejected(prefix, corrupted(lambda header, ix: header.update(n_points=499)))
    _assert_rejected(prefix, corrupted(lambda header, ix: header.update(mips=True)))
    # search tree of the wrong dimension, or with truncated hyperplanes
    _assert_rejected(prefix, corrupted(lambda header, ix: ix["search_tree"].update(dim=1)))
    _assert_rejected(prefix, corrupted(
        lambda header, ix: ix["search_tree"].update(hyperplanes=ix["search_tree"]["hyperplanes"][:-4])))

    # a tree node pointing back at itself would make descents loop forever
    def cycle(header, ix):
        children = ix["search_tree"]["children"]
        internal = next(i for i, (left, _) in enumerate(children) if left > 0)
        children[internal][0] = internal
    _assert_rejected(prefix, corrupted(cycle))

    def leaf_out_of_range(header, ix):
        children = ix["search_tree"]["children"]
        leaf = next(i for i, (left, _) in enumerate(children) if left <= 0)
        children[leaf][1] = -(len(ix["search_tree"]["indices"]) // 4 + 5)
    _assert_rejected(prefix, corrupted(leaf_out_of_range))

    # graph entries and the vertex order must refer to indexed points
    def neighbor_out_of_range(header, ix):
        ix["neighbor_indices"] = np.int32(500).tobytes() + ix["neighbor_indices"][4:]
    _assert_rejected(prefix, corrupted(neighbor_out_of_range))

    def duplicate_vertex(header, ix):
        ix["vertex_order"][0] = ix["vertex_order"][1]
    _assert_rejected(prefix, corrupted(duplicate_vertex))


def test_forged_pickles_with_huge_sizes_are_rejected_not_aborted():
    prefix, values = _pickle_values(rinnd.RINND(_small_data(), n_neighbors=10, random_state=1))
    forged = copy.deepcopy(values)
    forged[1].update(n_points=1 << 46, dim=0)
    forged[3].update(n_points=1 << 46, dim=0, n_neighbors=0, data=b"", neighbor_indices=b"",
                     neighbor_distances=b"", prepared=False, vertex_order=[])
    _assert_rejected(prefix, forged)
    forged = copy.deepcopy(values)
    forged[1].update(n_jobs=10**6)
    with pytest.raises(ValueError, match="n_jobs"):
        rinnd.RINND._from_pickle(_forge(prefix, forged))


def test_rotation_pickle_validation_and_ordinary_compatibility():
    data = _small_data()
    kwargs = dict(n_neighbors=10, n_jobs=1, random_state=9)
    idx = rinnd.RINND(data, quantization="sq4_rotated", **kwargs)
    prefix, records = _pickle_values(idx)
    assert records[4]["rotated"]
    _assert_rejected(prefix, records[:-1])
    for signs in ([1.0], [1.0] * 15 + [0.0], [float("nan")] * 16):
        _assert_rejected(prefix, records[:-1] + [dict(signs=signs)])
    records[4]["rotated"] = False
    _assert_rejected(prefix, records)
    _assert_rejected(prefix, records[:-1])

    for kind in ("sq4", "sq8"):
        plain = rinnd.RINND(data, quantization=kind, **kwargs)
        prefix, records = _pickle_values(plain)
        del records[4]["rotated"]  # Older ordinary SQ indexes lack this flag.
        loaded = rinnd.RINND._from_pickle(_forge(prefix, records))
        np.testing.assert_array_equal(plain.query(data[:10])[0], loaded.query(data[:10])[0])


def test_forged_mips_and_quantized_pickles_are_rejected():
    data = _small_data()
    prefix, values = _pickle_values(rinnd.RINND(data, metric="mips", n_neighbors=10, random_state=1))
    forged = copy.deepcopy(values)
    forged[1]["dim"] = forged[3]["dim"] = 1 << 22  # header and wrapper agree, the points do not
    _assert_rejected(prefix, forged)

    index = rinnd.RINND(data, n_neighbors=10, random_state=1, quantization="sq4", rerank_precision="float16")
    prefix, values = _pickle_values(index)
    assert rinnd.RINND._from_pickle(_forge(prefix, values)).query(data[:2], k=3)[0].shape == (2, 3)
    for field, value in (("stride", 32), ("n_rows", 499), ("dim", 8)):
        forged = copy.deepcopy(values)
        forged[4]["codes"][field] = value
        _assert_rejected(prefix, forged)
    forged = copy.deepcopy(values)
    forged[4]["half"]["stride"] = 16
    _assert_rejected(prefix, forged)
    forged = copy.deepcopy(values)
    forged[4]["features"] = 17
    _assert_rejected(prefix, forged)


@pytest.mark.parametrize("widths", [
    dict(quantized_rerank_width=5),
    dict(quantized_candidate_width=8),
    dict(quantized_candidate_width=40, quantized_rerank_width=5),
])
def test_constructor_quantized_widths_adapt_to_k(widths):
    data = _small_data(n=2000, dim=16)
    index = rinnd.RINND(data, n_neighbors=10, random_state=2, quantization="sq8", **widths)
    for k in (10, 5, 12):
        ids, distances = index.query(data[:4], k=k)
        assert ids.shape == (4, k) and (ids >= 0).all()
    # earlier queries leave the index usable
    ids, distances = index.query_quantized(data[:4], k=5, candidate_width=20, rerank_width=20)
    exact = np.linalg.norm(data[ids] - data[:4, None], axis=2)
    np.testing.assert_allclose(distances, exact, rtol=1e-4, atol=1e-4)


def test_quantized_cosine_constructor_widths_adapt_to_k():
    data = _small_data(n=2000, dim=16)
    index = rinnd.RINND(data, metric="cosine", normalize=True, cosine_distance_mode="int8",
                        quantized_candidate_width=5, n_neighbors=10, random_state=2)
    for k in (10, 3):
        assert index.query(data[:4], k=k)[0].shape == (4, k)


def test_query_quantized_rerank_width_without_candidate_width_reranks():
    data = _small_data(n=2000, dim=32)
    queries = _small_data(n=20, dim=32, seed=5)
    index = rinnd.RINND(data, n_neighbors=10, random_state=3, quantization="sq8")
    ids, distances = index.query_quantized(queries, k=5, rerank_width=5)
    exact = np.linalg.norm(data[ids] - queries[:, None], axis=2)
    np.testing.assert_allclose(distances, exact, rtol=1e-4, atol=1e-4)
    explicit = index.query_quantized(queries, k=5, candidate_width=5, rerank_width=5)
    np.testing.assert_array_equal(ids, explicit[0])
    for widths in (dict(rerank_width=3), dict(candidate_width=10, rerank_width=3)):
        with pytest.raises(ValueError, match="rerank_width"):
            index.query_quantized(queries, k=5, **widths)


@pytest.mark.parametrize("shape, options, message", [
    ((0, 5), {}, "no rows"),
    ((0, 5), {"graph_only": True}, "no rows"),
    ((10, 0), {}, "no features"),
    ((10, 4), {"n_neighbors": 0}, "n_neighbors"),
    ((10, 4), {"n_jobs": 10**6}, "n_jobs"),
])
def test_degenerate_inputs_are_rejected(shape, options, message):
    with pytest.raises(ValueError, match=message):
        rinnd.RINND(np.zeros(shape, dtype=np.float32), **options)


def stacked_duplicates(seed, n=150, dim=50, sparse=False):
    """`n` rows stacked on themselves: row `i` and row `twin[i]` are equal."""
    rows = np.random.RandomState(seed).normal(100, 50, (n, dim))
    data = np.vstack([rows, rows]).astype(np.float32)
    twin = np.concatenate([np.arange(n, 2 * n), np.arange(n)])
    return (sp.csr_matrix(data) if sparse else data), twin


@requires_scipy
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("progressive_build", [None, False])
@pytest.mark.parametrize("seed", range(10))
def test_queries_find_indexed_points_and_their_exact_duplicates(seed, progressive_build, metric, sparse):
    # A query for an indexed point starts from the search-tree leaf it routes
    # to, which must be the leaf holding it: the graph alone need not lead
    # there, since diversification keeps at most one edge into a pair of
    # exact duplicates from any other point.
    if sparse and progressive_build is not None:
        pytest.skip("sparse builds are never progressive")
    data, twin = stacked_duplicates(seed, sparse=sparse)
    options = {} if progressive_build is None else dict(progressive_build=progressive_build)
    index = rinnd.RINND(data, n_neighbors=14, metric=metric, random_state=12345, n_jobs=1,
                        n_trees=7, n_iters=8, max_candidates=60, **options)
    indices, distances = index.query(data, k=31, epsilon=0.1)
    rows = np.arange(len(twin))
    assert all(i in indices[i] for i in rows)
    assert all(twin[i] in indices[i] for i in rows)
    np.testing.assert_allclose(distances[:, :2], 0, atol=1e-3)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_search_tree_has_no_zero_hyperplanes_on_duplicates(metric):
    # Identical hubs are not paired: their all-zero plane would tie every
    # point of the node, which a query cannot route back to its own leaf.
    data, _ = stacked_duplicates(0)
    index = rinnd.RINND(data, n_neighbors=14, metric=metric, random_state=12345, n_jobs=1,
                        n_trees=7, n_iters=8, max_candidates=60)
    index.prepare()
    hyperplanes, _, children, _ = index.export_search_tree()
    internal = children[:, 0] > 0
    assert internal.sum() > 0
    assert not np.any(internal & np.all(hyperplanes == 0, axis=1))
