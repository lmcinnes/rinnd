"""Replay CCNews shortlists to count FP32 file pages independently of OS counters."""
import argparse
import json
import mmap
from pathlib import Path

import numpy as np

from ooc_routed import DIM, data, emit, opened, options, path, references


def record_pages(seen, file_id, positions):
    """Rows may span two pages. Count a page once per file across all queries."""
    stride = DIM * 4
    assert stride <= mmap.PAGESIZE
    for offset in (0, stride - 1):
        pages = np.unique((positions * stride + offset) // mmap.PAGESIZE)
        seen.update((file_id, int(page)) for page in pages)


def reconstruct(fixture, queries, refs, bits, probes):
    c1 = path(fixture, bits, probes)
    ref = refs[bits, probes, "shared"]
    kw = options(bits, probes, ref["eps"])
    with opened(c1, probes, mmap_rows=True) as index:
        routes = index.route(queries, probes=probes)
        expected = index.query(queries, **kw)

    # k only truncates the exact results. Request every local shortlist
    # member to recover the IDs before the per-shard C1 top-k truncation.
    del kw["probes"]
    kw["k"] = kw["rerank_width"]
    candidates = [dict() for _ in queries]
    c1_pages = set()
    count = 0
    for j in range(16):
        selected = np.flatnonzero((routes == j).any(1))
        if not selected.size:
            continue
        shard = c1 / f"c{j:05}"
        ids = np.fromfile(shard / "ids.i64", "<i8")
        order = np.fromfile(shard / "index/original.u64", "<u8")
        physical = np.empty(len(ids), dtype=np.int64)
        physical[order] = np.arange(len(ids))
        with opened(shard, 0, mmap_rows=True) as index:
            local, scores = index.query(queries[selected], **kw)
        assert (local >= 0).all()
        count += local.size
        record_pages(c1_pages, j, physical[local])
        for i, row, d in zip(selected, ids[local], scores):
            for gid, score in zip(row, d):
                assert candidates[i].setdefault(gid, score) == score

    assert count == ref["shortlisted"]
    distinct = sum(map(len, candidates))
    assert distinct == ref["reranked"]
    top = [sorted(union.items(), key=lambda pair: (pair[1], pair[0]))[:10]
           for union in candidates]
    np.testing.assert_array_equal([[i for i, _ in row] for row in top], expected[0])
    np.testing.assert_array_equal([[d for _, d in row] for row in top], expected[1])
    return candidates, c1_pages


def replay(fixture, queries, refs, bits, probes):
    candidates, c1_pages = reconstruct(fixture, queries, refs, bits, probes)
    rows = np.fromiter((gid for union in candidates for gid in union), dtype=np.int64)
    shared_pages = set()
    record_pages(shared_pages, 0, rows)
    emit(stage="pages", bits=bits, probes=probes, page_bytes=mmap.PAGESIZE,
         shortlisted=refs[bits, probes, "shared"]["shortlisted"], reranked=len(rows),
         per_shard=len(c1_pages), shared=len(shared_pages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=Path(".data/ooc-ccnews"))
    parser.add_argument("--checks", type=Path,
                        default=Path(__file__).with_name("ooc_shared_results.jsonl"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions to verify the replay")
    refs = references(list(map(json.loads, args.checks.read_text().splitlines())), shared=True)
    queries = data(args.fixture)[0][300:]
    for b in (4, 8):
        for p in (2, 3):
            replay(args.fixture, queries, refs, b, p)
