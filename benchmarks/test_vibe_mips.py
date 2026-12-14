"""Sanity checks for the paired MIPS study and its aggregate comparisons."""

import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

rinnd = pytest.importorskip("rinnd")
from progressive_vibe import fingerprint
from summarize_mips import compare
from vibe_mips import run


@pytest.mark.skipif(not hasattr(rinnd.RINND, "_replay_mips_search"), reason="needs bench-internals")
def test_entry_sweep_matches_constructor_and_preserves_pairs(tmp_path, capsys):
    rng = np.random.default_rng(101)
    data = rng.standard_normal((401, 24), dtype=np.float32)
    queries = rng.standard_normal((1000, 24), dtype=np.float32)
    path = tmp_path / "tiny-ip.hdf5"
    with h5py.File(path, "w") as f:
        f.attrs["distance"] = "ip"
        f["train"], f["test"] = data, queries
        f["distances"] = np.sort(-(queries @ data.T), axis=1)[:, :100]
    args = SimpleNamespace(dataset=path, sample=64, sample_seed=98, truth_cache=None, learn=False,
                           seeds=[47], jobs=2, runs=2, k=[10], entries=[0, 64])
    run(args)
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(records) == 2
    fresh = rinnd.RINND(data, metric="mips", progressive_build="sq4", quantization="sq8",
                        mips_entry_points=64, n_jobs=2, random_state=47, n_neighbors=30)
    ids, _ = fresh.query_quantized(queries, k=10, candidate_width=20, rerank_width=20, epsilon=.01)
    replay = next(r for s in records[0]["searches"] if s["bits"] == 8
                  for r in s["records"] if r["entries"] == 64)
    assert replay["query_sha256"] == fingerprint(ids)
    table = list(compare(records))
    assert len(table) == 4
    assert all(row["entry_ms"] >= 0 and row["entries"] == 64 for row in table)
    assert {row["build_bits"] for row in table} == {4, 8}
    assert {row["search_bits"] for row in table} == {4, 8}
    with pytest.raises(ValueError, match="duplicate build"):
        list(compare(records * 2))
    with pytest.raises(ValueError, match="unpaired"):
        list(compare(records[:1]))
    with pytest.raises(ValueError, match="unmatched"):
        list(compare([dict(records[0], reference_sha256="other"), records[1]]))
