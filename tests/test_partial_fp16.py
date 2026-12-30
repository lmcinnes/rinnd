"""Membership checks for the opt-in unordered FP16 selection path."""

import numpy as np
import pytest
import rinnd


def make_index(metric="cosine", quantization="sq4_rotated", precision="float16"):
    rng = np.random.default_rng(42)
    data = rng.standard_normal((800, 53), dtype=np.float32)
    # Exact ties in both rankings. ID order breaks ties in index space.
    data[1::2] = data[::2]
    opts = dict(normalize=True, cosine_distance_mode="direct") if metric == "cosine" else {}
    index = rinnd.RINND(
        data,
        n_neighbors=12,
        metric=metric,
        quantization=quantization,
        rerank_precision=precision,
        random_state=7,
        n_jobs=1,
        **opts,
    )
    return index, rng.standard_normal((6, data.shape[1]), dtype=np.float32)


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
@pytest.mark.parametrize("quantization", ["sq4_rotated", "sq4", "sq8"])
def test_partial_matches_ranked_reference(metric, quantization):
    index, queries = make_index(metric, quantization)
    k = 13
    for q in queries:
        for width, cap in [(k, 21), (26, 22), (31, None), (32, 35)]:
            options = dict(candidate_width=width, expansion_budget=cap)
            ranked = index.query_one_indices_quantized
            sq = ranked(q, k=width, rerank_width=0, **options)
            fp = ranked(q, k=width, rerank_width=width, **options)
            assert len(set(sq)) == width and -1 not in sq
            np.testing.assert_array_equal(np.sort(sq), np.sort(fp))
            for keep in (0, 1, 5, 6, 7, k - 1, k):
                locked = set(sq[:keep])
                expected = list(locked) + [i for i in fp if i not in locked][: k - keep]
                actual = index.query_one_indices_quantized_unordered(
                    q, k=k, keep_approximate=keep, **options
                )
                np.testing.assert_array_equal(np.sort(actual), sorted(expected))
            # The same scratch space must still support ordered searches.
            np.testing.assert_array_equal(ranked(q, k=k, rerank_width=width, **options), fp[:k])


def test_partial_short_lists_and_budget_reset():
    index, queries = make_index()
    q = queries[0]
    args = dict(k=13, candidate_width=32, rerank_width=32)
    ordered = index.query_one_indices_quantized(q, **args)
    options = dict(k=300, candidate_width=320, expansion_budget=1)
    short = index.query_one_indices_quantized(q, rerank_width=320, **options)
    assert -1 in short
    for keep in (0, 100, 300):
        actual = index.query_one_indices_quantized_unordered(
            q, keep_approximate=keep, **options
        )
        np.testing.assert_array_equal(np.sort(actual), np.sort(short))
        assert np.all(actual[np.count_nonzero(actual >= 0) :] == -1)
    np.testing.assert_array_equal(ordered, index.query_one_indices_quantized(q, **args))
    default = index.query_one_indices_quantized_unordered(q, k=13, candidate_width=32)
    np.testing.assert_array_equal(np.sort(default), np.sort(ordered))


def test_partial_invalid_requests():
    index, queries = make_index()
    q = queries[0]
    for bad in (
        dict(k=0),
        dict(candidate_width=9),
        dict(keep_approximate=11),
        dict(expansion_budget=0),
    ):
        with pytest.raises(ValueError):
            args = {"k": 10, "candidate_width": 20, **bad}
            index.query_one_indices_quantized_unordered(q, **args)
    with pytest.raises(ValueError):
        index.query_one_indices_quantized_unordered(q[:-1], 10, 20)
    for encoding in (None, "sq4_rotated"):
        other, _ = make_index(quantization=encoding, precision="float32")
        with pytest.raises(ValueError, match="FP16"):
            other.query_one_indices_quantized_unordered(q, 10, 20)
