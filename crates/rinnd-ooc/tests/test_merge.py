"""Bounded B3 merge, including cross-stage integrity and restart."""
import json
import zlib

import numpy as np
import pytest

ooc = pytest.importorskip("rinnd_ooc")


def build(tmp_path, x, ids_only=False, k=9, spill=2, metric="sqeuclidean"):
    part = tmp_path / "partition"
    graphs = tmp_path / "graphs"
    ooc.partition(
        x,
        part,
        metric=metric,
        n_clusters=6,
        spill=spill,
        cap_rows=len(x),
        threads=2,
        ids_only=ids_only,
    )
    ooc.build_shard_graphs(part, graphs, source=x if ids_only else None, n_neighbors=k, threads=2)
    return part, graphs


def compare(root, part, graphs, rows, k):
    # Independent dictionary union. Score ties resolve by global ID.
    candidates = [{} for _ in range(rows)]
    for j in range(6):
        ids = np.fromfile(part / f"shards/c{j:05}.ids.bin", "<i8")
        idx = np.fromfile(graphs / f"c{j:05}.idx.i64", "<i8").reshape(len(ids), k)
        dist = np.fromfile(graphs / f"c{j:05}.dist.f32", "<f4").reshape(len(ids), k)
        for row, i in enumerate(ids):
            for target, d in zip(idx[row], dist[row]):
                if target >= 0:
                    candidates[i][target] = min(d, candidates[i].get(target, np.inf))
    ii = np.fromfile(root / "indices.i64", "<i8").reshape(rows, k)
    dd = np.fromfile(root / "distances.f32", "<f4").reshape(rows, k)
    for row, values in enumerate(candidates):
        expected = sorted((d, j) for j, d in values.items())[:k]
        expected.extend([(np.inf, -1)] * (k - len(expected)))
        assert list(zip(dd[row], ii[row])) == expected
    state = json.loads((root / "manifest.json").read_bytes())["state"]
    assert state["rows_written"] == rows
    assert zlib.crc32(ii) == state["indices_crc32"]
    assert zlib.crc32(dd) == state["distances_crc32"]
    assert state["missing_neighbors"] == int((ii == -1).sum())


@pytest.mark.parametrize(
    "ids_only,spill,k,metric",
    [(False, 1, 31, "euclidean"), (True, 3, 9, "cosine"), (False, 5, 1, "sqeuclidean")],
)
def test_union_without_vectors(tmp_path, ids_only, spill, k, metric):
    x = np.random.default_rng(4).normal(size=(93, 7)).astype("f")
    x[1:7] = x[0]
    part, graphs = build(tmp_path, x, ids_only, k, spill, metric)
    # Neither replica files nor the original input need to be reopened.
    for path in (part / "shards").glob("*.vecs.bin"):
        path.unlink()
    out = tmp_path / "out"
    report = ooc.merge_shard_graphs(
        part, graphs, out, range_rows=17, threads=3, memory_budget_bytes=1 << 20
    )
    assert report["metric"] == metric and report["workspace_bytes"] <= 1 << 20
    assert report["rows_written"] == 93 and report["resumed_rows"] == 0
    assert report["ranges_written"] == report["checkpoints_written"] == 6
    if spill == 1:
        assert report["missing_neighbors"] > 0
    compare(out, part, graphs, len(x), k)


def test_recovery_checks_both_inputs_and_committed_prefixes(tmp_path):
    x = np.random.default_rng(13).normal(size=(257, 13)).astype("f")
    part, graphs = build(tmp_path, x)
    out = tmp_path / "out"

    def pause(rows, total):
        assert total == len(x)
        if rows == 74:
            with pytest.raises(ValueError, match="busy"):
                ooc.merge_shard_graphs(part, graphs, out)
            raise InterruptedError("pause after commit")

    with pytest.raises(InterruptedError, match="pause"):
        ooc.merge_shard_graphs(part, graphs, out, range_rows=37, threads=2, progress=pause)
    state = json.loads((out / "manifest.json").read_bytes())["state"]
    j = next(j for j, c in enumerate(state["cursors"]) if c["rows"] > 0)
    for path in [
        out / "indices.i64",
        out / "distances.f32",
        part / f"shards/c{j:05}.ids.bin",
        graphs / f"c{j:05}.idx.i64",
        graphs / f"c{j:05}.dist.f32",
    ]:
        original = path.read_bytes()
        path.write_bytes(bytes([original[0] ^ 1]) + original[1:])
        with pytest.raises(ValueError, match="checksum"):
            ooc.merge_shard_graphs(part, graphs, out)
        path.write_bytes(original)

    for name in ("indices.i64", "distances.f32"):
        with (out / name).open("ab") as f:
            f.write(b"uncommitted")
    (out / ".manifest.next").write_bytes(b"interrupted")
    result = ooc.merge_shard_graphs(part, graphs, out, range_rows=53, threads=1)
    assert result["resumed_rows"] == 74 and result["rows_written"] == len(x)
    compare(out, part, graphs, len(x), 9)
    original = (out / "manifest.json").read_bytes()
    repeated = ooc.merge_shard_graphs(part, graphs, out, threads=4)
    assert repeated["resumed_rows"] == len(x)
    assert repeated["checkpoints_written"] == repeated["ranges_written"] == 0
    assert (out / "manifest.json").read_bytes() == original
    with (out / "indices.i64").open("ab") as f:
        f.write(b"tail on completed output")
    with pytest.raises(ValueError, match="length"):
        ooc.merge_shard_graphs(part, graphs, out)


def test_incompatible_and_invalid_sources(tmp_path):
    x = np.ones((48, 3), dtype="f")
    part, graphs = build(tmp_path, x)
    out = tmp_path / "out"
    for options in (dict(memory_budget_bytes=1), dict(threads=0), dict(range_rows=0)):
        with pytest.raises(ValueError):
            ooc.merge_shard_graphs(part, graphs, out, **options)
    assert not out.exists()
    ooc.merge_shard_graphs(part, graphs, out)
    compare(out, part, graphs, len(x), 9)
    other, g2 = build(tmp_path / "other", x * 2)
    with pytest.raises(ValueError, match="mismatch"):
        ooc.merge_shard_graphs(other, graphs, tmp_path / "bad")
    with pytest.raises(ValueError, match="changed"):
        ooc.merge_shard_graphs(other, g2, out)
    (graphs / "c00000.idx.i64").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="length"):
        ooc.merge_shard_graphs(part, graphs, tmp_path / "bad")
    path = g2 / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["state"]["shards"][0] = None
    manifest["crc32"] = zlib.crc32(json.dumps(manifest["state"], separators=(",", ":")).encode())
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="incomplete"):
        ooc.merge_shard_graphs(other, g2, tmp_path / "incomplete")
