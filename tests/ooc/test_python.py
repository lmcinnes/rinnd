"""Import PyNNDescent graphs into rinnd.ooc (needs pynndescent.out_of_core)."""

import numpy as np
import pytest

import rinnd.ooc as ooc


@pytest.mark.parametrize("metric", ["cosine", "sqeuclidean", "euclidean"])
def test_local_pynndescent(tmp_path, metric):
    build = pytest.importorskip("pynndescent.out_of_core").build_knn_graph
    rng = np.random.default_rng(17)
    rows = rng.standard_normal((41, 17), dtype=np.float32)
    source = tmp_path / "pynn"
    # Use the real builder's self-first public graph. The importer should
    # select the full internal graph, including the refined one if requested.
    build(
        rows, work_dir=str(source), n_neighbors=6, metric=metric,
        n_clusters=4, spill=2, block_size=13, random_state=42, n_jobs=2,
        refine_probes=int(metric == "cosine"), preflight_queries=0,
    )
    queries = rng.standard_normal((260, 34), dtype=np.float32)[:, ::2]
    if metric == "cosine":
        exact = 1 - (queries / np.linalg.norm(queries, axis=1, keepdims=True)) @ (
            rows / np.linalg.norm(rows, axis=1, keepdims=True)
        ).T
    else:
        exact = ((queries[:, None] - rows) ** 2).sum(axis=2)
        if metric == "euclidean":
            exact = np.sqrt(exact)
    expected_ids = np.argsort(exact, axis=1)[:, :5]
    expected_dist = np.take_along_axis(exact, expected_ids, axis=1)
    for quantization in ("sq4", "sq8"):
        path = tmp_path / quantization
        report = ooc.import_pynndescent(source, path, quantization=quantization)
        assert report["source_graph"] == ("refined" if metric == "cosine" else "merged")
        assert report["rows"] == len(rows)
        assert report["metric"] == metric
        assert report["quantization"] == quantization
        with ooc.GlobalIndex.open(path, verify=True) as index:
            assert index.info == report
            # A single leaf and a full shortlist make the exact reference
            # independent of approximate recall and quantization.
            ids, distances = index.query(queries, k=5, rerank_width=len(rows))
            assert ids.dtype == np.int64 and distances.dtype == np.float32
            np.testing.assert_array_equal(ids, expected_ids)
            np.testing.assert_allclose(distances, expected_dist, rtol=2e-6, atol=2e-6)
            assert index.query(queries[:0], k=5)[0].shape == (0, 5)
            with pytest.raises(ValueError, match="dimension"):
                index.query(queries[:, :-1])
            with pytest.raises(ValueError, match="rerank_width"):
                index.query(queries, k=5, rerank_width=4)
        with pytest.raises(RuntimeError, match="closed"):
            index.query(queries)
        with ooc.GlobalIndex.open(path, mmap_rows=True, verify=True) as mapped:
            assert mapped.info == report
            mapped_ids, mapped_distances = mapped.query(queries, k=5, rerank_width=len(rows))
            np.testing.assert_array_equal(mapped_ids, ids)
            np.testing.assert_array_equal(mapped_distances, distances)
        with pytest.raises(ValueError, match="mutually exclusive"):
            ooc.GlobalIndex.open(path, mmap_rows=True, direct_io=True)
        with pytest.raises(FileExistsError):
            ooc.import_pynndescent(source, path)
