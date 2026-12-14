"""Write pickle-format-<N>.pkl: RINND indexes pickled in pickle format N.

test_rinnd.py loads every such file, so each format a rinnd release wrote
stays readable. Run this once, with the rinnd version that introduces a new
format version, and commit the file it writes. Never rewrite the file of an
existing format: it stands for the pickles that format's users already have.

    python tests/data/write_pickle_fixture.py 1
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import scipy.sparse

import rinnd

COSINE = dict(metric="cosine", normalize=True)
INDEXES = {
    "fp32": dict(),
    "sq8": dict(quantization="sq8"),
    "int8_cosine": dict(COSINE, cosine_distance_mode="sq8p", tree_quantization="int8", retain_fp32_data=True),
    "mips": dict(metric="mips"),
    "graph_only": dict(graph_only=True),
    "sparse": dict(metric="cosine"),
}


def main(format_version):
    rng = np.random.default_rng(7)
    data = (rng.standard_normal((150, 3)) @ rng.standard_normal((3, 8))).astype(np.float32)
    data += 0.05 * rng.standard_normal(data.shape).astype(np.float32)
    fixture = {"format": format_version, "rinnd": rinnd.version(), "data": data, "indexes": {}}
    for name, options in INDEXES.items():
        rows = scipy.sparse.csr_matrix(data) if name == "sparse" else data
        index = rinnd.RINND(rows, n_neighbors=8, random_state=42, n_jobs=1, **options)
        graph = None if options.get("metric") == "mips" else index.neighbor_graph
        fixture["indexes"][name] = (index, graph)
    path = Path(__file__).with_name(f"pickle-format-{format_version}.pkl")
    path.write_bytes(pickle.dumps(fixture, protocol=4))
    print(f"wrote {path} ({path.stat().st_size} bytes) with rinnd {rinnd.version()}")


if __name__ == "__main__":
    main(int(sys.argv[1]))
