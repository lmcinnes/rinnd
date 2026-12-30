"""SIMD diagnostics should report the fitted code kernel, including through MIPS."""
import pickle

import numpy as np
import pytest
import rinnd


@pytest.mark.parametrize("metric", ["euclidean", "mips"])
def test_fitted_sq_kernel(metric):
    data = np.random.default_rng(5).standard_normal((500, 37), dtype=np.float32)
    for mode in (None, "sq4", "sq8", "sq4_rotated"):
        if metric == "mips" and mode == "sq4_rotated":
            continue
        idx = rinnd.RINND(
            data, metric=metric, n_jobs=1, quantization=mode, random_state=42
        )
        if mode is None:
            assert "sq_kernel" not in idx.storage_info()
            continue
        kernel = idx.storage_info()["sq_kernel"]
        assert kernel in {"Avx2", "Vnni", "NeonDot", "Portable"}
        if "AVX2" in rinnd.simd_info():
            assert kernel in {"Avx2", "Vnni"}
        restored = pickle.loads(pickle.dumps(idx))
        assert restored.storage_info()["sq_kernel"] == kernel
