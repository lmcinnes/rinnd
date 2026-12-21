"""Exercise only the optional, private graph/code benchmark reader."""
import numpy as np
import pytest

ooc = pytest.importorskip("rinnd_ooc")
pytestmark = pytest.mark.skipif(
    not hasattr(ooc.PartitionedIndex, "_open_experiment"),
    reason="requires the bench-cold feature",
)


@pytest.mark.parametrize("bits", [4, 8])
def test_cold_layouts(tmp_path, bits):
    x = np.random.default_rng(474).standard_normal((327, 45), dtype="f")
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    part, graphs, dest = (tmp_path / p for p in ("b1", "b2", "routed"))
    ooc.partition(x, part, n_clusters=4, cap_rows=len(x), spill=2, ids_only=True)
    ooc.build_shard_graphs(part, graphs, source=x, n_neighbors=7)
    info = ooc.prepare_partitions(part, graphs, dest, source=x,
                                  quantization=f"sq{bits}", unit_cosine=True,
                                  row_order="neighbor_chain", shared_row_order="neighbor_chain")
    queries = x[::11]
    with ooc.PartitionedIndex.open(dest, verify=True) as index:
        original = index.query(queries, probes=4, return_stats=True)
    # Construct a synthetic common table. The actual benchmark verifies its
    # global B4 table against all FP32 vectors before using its codes.
    shared = dest / "shared"
    positions = np.fromfile(shared / "physical.u64", "<u8")
    common = None
    directories = []
    for j, n in enumerate(info["cluster_sizes"]):
        if n < 2:
            continue
        shard = dest / f"c{j:05}"
        d = shard / "index"
        directories.append(d)
        ids = np.fromfile(shard / "ids.i64", "<i8")
        order = np.fromfile(d / "original.u64", "<u8")
        slots = positions[ids[order]].astype("<u4")
        slots.tofile(d / "slots.u32")
        assert (d / "neighbors.u32").is_file()
        local = np.fromfile(d / "codes.u8", "u1").reshape(n, -1)
        if common is None:
            common = np.zeros((len(x), local.shape[1]), "u1")
            (shared / "affine.f32").write_bytes((d / "affine.f32").read_bytes())
        common[slots] = local
    common.tofile(shared / "codes.u8")

    def query(compact, layout, mapped):
        with ooc.PartitionedIndex._open_experiment(
            dest, compact=compact, code_layout=layout, mmap_rows=mapped
        ) as index:
            return index.query(queries, probes=4, return_stats=True)

    def identical(a, b):
        for actual, expected in zip(a[:2], b[:2]):
            np.testing.assert_array_equal(actual, expected)
        assert a[2] == b[2]

    identical(query(True, "local", False), original)
    for d in directories:
        common[np.fromfile(d / "slots.u32", "<u4")].tofile(d / "codes.u8")
        (d / "affine.f32").write_bytes((shared / "affine.f32").read_bytes())
    control = query(False, "replicated", True)
    for compact in (False, True):
        identical(query(compact, "shared", False), control)
    slots = np.fromfile(directories[0] / "slots.u32", "<u4")
    slots[0] = len(x)
    slots.tofile(directories[0] / "slots.u32")
    with pytest.raises(ValueError, match="slot"):
        query(False, "shared", True)
    with pytest.raises(ValueError, match="layout"):
        query(False, "invalid", True)
