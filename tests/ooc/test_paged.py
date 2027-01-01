"""The global 64-bit graph can use a bounded adjacency cache without re-export."""
from concurrent.futures import ThreadPoolExecutor
import mmap
from shutil import copytree
import sys

import numpy as np
import pytest

import rinnd.ooc as ooc
PAGE = mmap.PAGESIZE


@pytest.fixture(scope="module", params=["pq32", "pq64", "pq96", "sq4"])
def built(request, tmp_path_factory):
    path = tmp_path_factory.mktemp("wide")
    rng = np.random.default_rng(812)
    rows = rng.standard_normal((1100, 128), dtype=np.float32)
    queries = rng.standard_normal((12, 128), dtype=np.float32)
    dest = path / "search"
    ooc.build(rows, path / "work", dest, n_clusters=4, spill=2,
              cap_rows=len(rows), n_neighbors=19, threads=2,
              quantization=request.param, row_order="neighbor_chain")
    size = (dest / "index/neighbors.u64").stat().st_size
    assert size > 0
    with ooc.GlobalIndex.open(dest, mmap_rows=True) as index:
        assert index.graph_cache_stats is None
        expected = query(index, queries)
        required = index.prewarm_report["required_cache_bytes"]
    return dest, queries, expected, size, required


def query(index, queries):
    return index.query(queries, k=10, candidate_width=64, rerank_width=32, epsilon=0.)


def check(result, expected):
    for actual, ref in zip(result, expected):
        np.testing.assert_array_equal(actual, ref)


def test_cache_modes(built):
    path, queries, expected, size, required = built
    full = (size + PAGE - 1) // PAGE
    for budget in (0, PAGE + 7, (full + 1) * PAGE):
        capacity = min(full, budget // PAGE)
        for mapped in (True, False):
            with ooc.GlobalIndex.open(path, graph_cache_bytes=budget, mmap_rows=mapped) as index:
                expected_bytes = required - (full - capacity) * PAGE
                assert index.prewarm_report["required_cache_bytes"] == expected_bytes
                assert index.graph_cache_stats["resident_pages"] == 0
                check(query(index, queries), expected)
                first = index.graph_cache_stats
                check(query(index, queries), expected)
                second = index.graph_cache_stats
                assert first["requests"] > 0 and first["bytes"] > 0
                assert first["peak_reads"] == 1 and first["prefetched"] == 0
                assert first["capacity_pages"] == capacity
                assert first["resident_pages"] <= capacity
                assert second["requests"] == 2 * first["requests"]
                if not capacity:
                    assert second["misses"] == second["requests"]
                if capacity == full:
                    assert first["misses"] == second["misses"]
            with pytest.raises(RuntimeError, match="closed"):
                _ = index.graph_cache_stats


def test_shared_cache_and_prefill(built):
    path, queries, expected, size, required = built
    with ooc.GlobalIndex.open(path, mmap_rows=True, graph_cache_bytes=PAGE) as index:
        with ThreadPoolExecutor(4) as pool:
            for result in pool.map(lambda _: query(index, queries), range(8)):
                check(result, expected)
        assert index.graph_cache_stats["resident_pages"] == 1
    for allowance in (required - 1, required):
        with ooc.GlobalIndex.open(path, graph_cache_bytes=size + PAGE,
                                  service_cache_bytes=allowance) as index:
            stats = index.graph_cache_stats
            if allowance < required:
                assert index.prewarm_report["status"] == "over_budget"
                assert stats["bytes"] == 0
            elif sys.platform not in ("linux", "darwin"):
                # No mincore residency probe: the files stay lazy.
                assert index.prewarm_report["status"] == "probe_unavailable"
                assert stats["bytes"] == 0
                check(query(index, queries), expected)
            else:
                assert stats["bytes"] == size
                check(query(index, queries), expected)
                assert index.graph_cache_stats["misses"] == stats["misses"]
    with ooc.GlobalIndex.open(path, verify=True, graph_cache_bytes=PAGE) as index:
        assert index.prewarm_report["status"] == "verified"
        assert index.graph_cache_stats["requests"] == 0
        check(query(index, queries), expected)
    for mode in ("graph", "codes", "all"):
        with ooc.GlobalIndex.open(path, graph_cache_bytes=PAGE, prewarm=mode) as index:
            stats = index.graph_cache_stats
            assert stats["resident_pages"] == int(mode != "codes")
            assert stats["bytes"] == (min(size, PAGE) if mode != "codes" else 0)
            check(query(index, queries), expected)
    if sys.platform == "darwin":
        with ooc.GlobalIndex.open(path, graph_cache_bytes=PAGE, direct_io=True) as index:
            check(query(index, queries), expected)


def test_graph_read_depth(built):
    path, queries, expected, size, _ = built
    with pytest.raises(ValueError, match="graph_cache_bytes"):
        ooc.GlobalIndex.open(path, graph_read_depth=2)
    for depth in (0, 3, 4):
        with pytest.raises(ValueError, match="graph_read_depth"):
            ooc.GlobalIndex.open(path, graph_cache_bytes=4 * PAGE, graph_read_depth=depth)
    with pytest.raises(ValueError, match="graph cache"):
        ooc.GlobalIndex.open(path, graph_cache_bytes=2 * PAGE - 1, graph_read_depth=2)
    if size <= PAGE:
        pytest.skip("the fixture has only one neighbor page on this platform")
    for rows in ({"mmap_rows": True}, {"read_depth": 1}, {"read_depth": 4}):
        with ooc.GlobalIndex.open(path, graph_read_depth=2, graph_cache_bytes=2 * PAGE,
                                  **rows) as index:
            check(query(index, queries), expected)
            stats = index.graph_cache_stats
            assert 1 <= stats["peak_reads"] <= 2
            assert stats["capacity_pages"] == 2
            assert stats["prefetch_hits"] <= stats["prefetched"] <= stats["misses"]
            with ThreadPoolExecutor(3) as pool:
                for result in pool.map(lambda _: query(index, queries), range(6)):
                    check(result, expected)
    with ooc.GlobalIndex.open(path, graph_read_depth=2, graph_cache_bytes=size + PAGE,
                              prewarm="graph") as index:
        check(query(index, queries), expected)
        assert index.graph_cache_stats["bytes"] == size
        assert index.graph_cache_stats["prefetched"] == 0
    if sys.platform == "darwin":
        with ooc.GlobalIndex.open(path, graph_read_depth=2, graph_cache_bytes=2 * PAGE,
                                  direct_io=True) as index:
            check(query(index, queries), expected)


def test_graph_file_checks(built, tmp_path):
    path, _, _, _, _ = built
    dest = tmp_path / "copy"
    copytree(path, dest)
    edge = dest / "index/neighbors.u64"
    data = bytearray(edge.read_bytes())
    data[-1] ^= 1
    edge.write_bytes(data)
    with pytest.raises(ValueError, match="checksum"):
        ooc.GlobalIndex.open(dest, graph_cache_bytes=PAGE, verify=True)
    edge.write_bytes(data[:-8])
    with pytest.raises(ValueError, match="length"):
        ooc.GlobalIndex.open(dest, graph_cache_bytes=PAGE)
