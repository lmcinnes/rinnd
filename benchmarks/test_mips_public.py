"""Cross-check public MIPS benchmark selection and measurement on a small index."""
import json
from pathlib import Path

import numpy as np
import pytest

rinnd = pytest.importorskip("rinnd")
from mips_public import measure
from mips_public_wide import WIDTHS, bracket, confirm, screen, shortlist
from summarize_mips_public import summarize


@pytest.mark.parametrize("bits", ["sq4", "sq8"])
def test_shortlist_prefixes(bits):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(3100, 24)).astype("f")
    q = rng.normal(size=(5, x.shape[1])).astype("f")
    bound = np.partition(-(q @ x.T), 99)[:, 99]
    idx = rinnd.RINND(x, metric="mips", quantization=bits, n_neighbors=16,
                      n_jobs=1, random_state=42, rerank_precision="float32")
    query = idx.query_one_indices_quantized
    # Compare a single large unreranked list against actual searches at
    # different widths, including widths above the expansion budget.
    estimates = screen(query, x, q, bound, 256)
    points = [(256, w, 0.) for w in WIDTHS[:8]]
    actual = measure(query, q, x, bound, points, runs=2, seed=42, warmup=1)
    np.testing.assert_allclose(estimates[:len(points)], [np.mean(r["hits"]) for r in actual])


def test_shortlist_brackets():
    lo = [90.] * len(WIDTHS)
    hi = [95.] * 4 + [96.] * (len(WIDTHS)-4)
    points = shortlist({256: lo, 512: hi, 1024: hi}, 95.8)
    assert points == [(512, 250, 0.), (512, 300, 0.), (1024, 250, 0.), (1024, 300, 0.)]
    fallback = shortlist({8192: lo, 32768: lo}, 95.8)
    assert {p[0] for p in fallback} == {8192, 32768}
    tuning = [dict(budget=b, width=w, calls=[[b+w]], hits=[h])
              for (b, w, _), h in zip(points, (94, 96, 96, 97))]
    assert confirm(tuning) == [points[1], points[-1], (None, 1200, .01)]
    assert bracket({256: lo, 512: hi, 1024: hi}, confirm(tuning))[-2:] == [
        (256, 100, 0.), (None, 300, .002)]


def test_paired_checks(tmp_path: Path):
    record = dict(budget=128, width=150, epsilon=0., hits=[95]*200,
                  calls=[[12000]*200], cpu=[[101, 101]])
    build = dict(dataset="test", neighbors=30, seed=42, split="tuning",
                 test="hash", jobs=1, graph="graph", tree="tree", learn_rows=100,
                 peak=0, build_s=1., records=[record])
    paths = []
    for arm in ("aware", "sq8"):
        paths.append(tmp_path/arm)
        paths[-1].write_text(json.dumps(dict(build, arm=arm)))
    rows = list(summarize(paths))
    assert len(rows) == 2 and all(row["mean_us"] == 12 for row in rows)
    paths[-1].write_text(json.dumps(dict(build, arm="sq8", tree="different")))
    with pytest.raises(ValueError, match="mismatched tree"):
        list(summarize(paths))
