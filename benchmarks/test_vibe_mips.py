"""Check the VIBE inner-product reader shared by the public benchmarks."""

import h5py
import numpy as np
import pytest

pytest.importorskip("rinnd")
from mips_public import read_split


@pytest.mark.parametrize("chunked", [False, True])
def test_read_split(tmp_path, chunked):
    path = tmp_path / "tiny-ip.hdf5"
    train = np.arange(60, dtype=np.float32).reshape(15, 4)
    queries = train[:2].copy()
    distances = np.sort(-(queries @ train.T), axis=1)
    with h5py.File(path, "w") as f:
        f.attrs["distance"] = "ip"
        f.create_dataset("train", data=train, chunks=True if chunked else None)
        f["test"] = queries
        f["distances"] = distances

    x, q, d = read_split(path)
    assert isinstance(x, np.memmap) == (not chunked)
    np.testing.assert_array_equal(x, train)
    np.testing.assert_array_equal(q, queries)
    np.testing.assert_array_equal(d, distances)


def test_reject_other_metrics(tmp_path):
    path = tmp_path / "other.hdf5"
    with h5py.File(path, "w") as f:
        f.attrs["distance"] = "cosine"
    with pytest.raises(ValueError, match="inner product"):
        read_split(path)
