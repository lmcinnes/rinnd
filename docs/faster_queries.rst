Faster queries with quantization
================================

How can we make queries faster without giving up much accuracy? In the first
tutorial we saw that quantization was the biggest dial RINND has for this. Here
we'll look at it more closely: why it helps, the options it comes with, and how
to choose between them.

We'll use the landmark-dino-768 image embeddings again, with cosine distance.
Along with our usual tools we need the helper from the first tutorial that
counts how many queries per second a search can answer, one query at a time.

.. code-block:: python

    import os
    import time
    from urllib.request import urlretrieve

    import h5py
    import matplotlib.pyplot as plt
    import numpy as np
    import rinnd

    def get_vibe_data(dataset_name):
        filename = f"{dataset_name}.hdf5"
        if not os.path.exists(filename):
            print(f"Dataset {dataset_name} is not cached; downloading now ...")
            urlretrieve(
                "https://huggingface.co/datasets/vector-index-bench/vibe/"
                f"resolve/main/{filename}",
                filename,
            )
        with h5py.File(filename, "r") as hdf5_file:
            train = hdf5_file["train"][:]
            test = hdf5_file["test"][:]
            true_neighbors = hdf5_file["neighbors"][:]
        return train, test, true_neighbors

    def recall(neighbors, true_neighbors):
        k = neighbors.shape[1]
        return np.mean(
            [np.intersect1d(found, true[:k]).size / k for found, true in zip(neighbors, true_neighbors)]
        )

    def queries_per_second(search, queries):
        start = time.perf_counter()
        neighbors = np.array([search(query) for query in queries])
        return len(queries) / (time.perf_counter() - start), neighbors

    train, test, true_neighbors = get_vibe_data("landmark-dino-768-cosine")

A baseline
----------

First let's see what an ordinary index can do. We'll measure the queries per
second and the recall for a range of ``epsilon`` values, and keep the results
so we can plot them later.

.. code-block:: python

    index = rinnd.RINND(train, metric="cosine", normalize=True)
    index.prepare()

    results = {}
    results["float32"] = [
        queries_per_second(lambda q: index.query_one_indices(q, k=10, epsilon=epsilon), test)
        for epsilon in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)
    ]
    for qps, neighbors in results["float32"]:
        print(f"{qps:7.0f} queries/s  recall {recall(neighbors, true_neighbors):.3f}")

.. code-block:: none

      13071 queries/s  recall 0.686
       9344 queries/s  recall 0.816
       6385 queries/s  recall 0.899
       4173 queries/s  recall 0.952
       2710 queries/s  recall 0.978
       1200 queries/s  recall 0.996

Why quantization helps
----------------------

A search spends most of its time computing distances between the query and the
candidates it explores. Each candidate here is a vector of seven hundred and
sixty-eight 32-bit floats, three kilobytes of data, and each distance needs all
of it. Modern CPUs can do the arithmetic far faster than they can fetch three
kilobytes from main memory, so the search mostly waits on memory. Quantization
attacks the waiting: each feature is stored as an 8-bit (``"sq8"``) or 4-bit
(``"sq4"``) code, a quarter or an eighth of the size, and the query is scored
against the codes directly with integer arithmetic, which CPUs with AVX-512 VNNI
instructions are especially fast at.

Distances computed from codes are only approximate, so a quantized search
keeps a wider list of candidates, ``candidate_width`` of them, and once it has
finished, the best ``rerank_width`` of those are *reranked*: their exact
distances to the query are computed from the full precision data, and the
nearest ``k`` returned. The neighbors and distances you get back are therefore
exact for the points returned; the codes only affect which points the search
manages to find.

.. code-block:: python

    sq8_index = rinnd.RINND(train, metric="cosine", normalize=True, quantization="sq8")
    sq4_index = rinnd.RINND(train, metric="cosine", normalize=True, quantization="sq4")

    widths = (20, 30, 40, 60, 80, 120, 160)
    for name, quantized in (("sq8", sq8_index), ("sq4", sq4_index)):
        results[name] = [
            queries_per_second(
                lambda q: quantized.query_one_indices_quantized(
                    q, k=10, epsilon=0.0, candidate_width=width, rerank_width=width
                ),
                test,
            )
            for width in widths
        ]
        print(name)
        for width, (qps, neighbors) in zip(widths, results[name]):
            print(f"  width {width:3}  {qps:7.0f} queries/s  recall {recall(neighbors, true_neighbors):.3f}")

.. code-block:: none

    sq8
      width  20    19048 queries/s  recall 0.816
      width  30    15079 queries/s  recall 0.878
      width  40    12417 queries/s  recall 0.907
      width  60     9125 queries/s  recall 0.942
      width  80     7170 queries/s  recall 0.957
      width 120     5208 queries/s  recall 0.974
      width 160     4087 queries/s  recall 0.982
    sq4
      width  20    23929 queries/s  recall 0.816
      width  30    19085 queries/s  recall 0.876
      width  40    15604 queries/s  recall 0.907
      width  60    11561 queries/s  recall 0.940
      width  80     9131 queries/s  recall 0.957
      width 120     6558 queries/s  recall 0.973
      width 160     5135 queries/s  recall 0.981

Here we search with ``epsilon=0.0`` and control the trade-off with
``candidate_width`` alone, which is generally the most effective way to use a
quantized index. It's easiest to compare the three indexes with a plot of speed
against recall.

.. code-block:: python

    def plot_results(results):
        plt.figure(figsize=(8, 5))
        for name, points in results.items():
            plt.plot(
                [recall(neighbors, true_neighbors) for _, neighbors in points],
                [qps for qps, _ in points],
                "o-",
                label=name,
            )
        plt.xlabel("Recall")
        plt.ylabel("Queries per second (one thread)")
        plt.yscale("log")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.show()

    plot_results(results)

.. image:: images/faster_queries_1.png
   :width: 600
   :alt: faster_queries figure

Up and to the right is better. At any given recall the quantized indexes answer
substantially more queries per second than the float32 one: about twice as many
at 90% recall, for ``sq8``, and more again for the 4-bit codes, which reach the
same recall with the same widths here. The gap narrows as we ask for very high
recall, where all the indexes have to search hard.

Reranking with less memory
--------------------------

Once the search itself is fast, reranking can be a large part of what's left,
since it reads the full vector of every candidate it reranks. Setting
``rerank_precision="float16"`` keeps an extra half precision copy of the data
and reranks from that, halving the memory that reranking reads. The distances
returned are then accurate to about three significant digits.

.. code-block:: python

    half_index = rinnd.RINND(
        train, metric="cosine", normalize=True, quantization="sq4", rerank_precision="float16"
    )
    results["sq4 + float16 rerank"] = [
        queries_per_second(
            lambda q: half_index.query_one_indices_quantized(
                q, k=10, epsilon=0.0, candidate_width=width, rerank_width=width
            ),
            test,
        )
        for width in widths
    ]
    for width, (qps, neighbors) in zip(widths, results["sq4 + float16 rerank"]):
        print(f"width {width:3}  {qps:7.0f} queries/s  recall {recall(neighbors, true_neighbors):.3f}")

.. code-block:: none

    width  20    25035 queries/s  recall 0.816
    width  30    19347 queries/s  recall 0.876
    width  40    16455 queries/s  recall 0.906
    width  60    12449 queries/s  recall 0.940
    width  80     9875 queries/s  recall 0.957
    width 120     7225 queries/s  recall 0.973
    width 160     5672 queries/s  recall 0.981

That's a modest gain, five to ten percent, for an extra copy of the data at two
bytes per feature. It is worth more for higher dimensional data, where
reranking is a larger part of the work.

Searching fewer dimensions
--------------------------

Many embeddings have most of their variance in far fewer directions than they
have features. For data like this we can search with codes of the data
projected onto its top principal components, rather than codes of every
feature, which makes every step of the search cheaper again. Reranking still
uses all the features, so the final distances are unaffected. The
``quantization_dims`` parameter controls this: an integer gives the number of
components to keep, and a number between zero and one keeps enough components to
explain that fraction of the variance.

.. code-block:: python

    pca_index = rinnd.RINND(
        train, metric="cosine", normalize=True, quantization="sq4", quantization_dims=0.9
    )
    results["sq4 + PCA"] = [
        queries_per_second(
            lambda q: pca_index.query_one_indices_quantized(
                q, k=10, epsilon=0.0, candidate_width=width, rerank_width=width
            ),
            test,
        )
        for width in widths
    ]
    for width, (qps, neighbors) in zip(widths, results["sq4 + PCA"]):
        print(f"width {width:3}  {qps:7.0f} queries/s  recall {recall(neighbors, true_neighbors):.3f}")

.. code-block:: none

    width  20    18115 queries/s  recall 0.773
    width  30    16167 queries/s  recall 0.847
    width  40    14000 queries/s  recall 0.886
    width  60    11243 queries/s  recall 0.926
    width  80     9264 queries/s  recall 0.946
    width 120     6926 queries/s  recall 0.968
    width 160     5526 queries/s  recall 0.977

.. code-block:: python

    plot_results(results)

.. image:: images/faster_queries_2.png
   :width: 600
   :alt: faster_queries figure

On this data the projection doesn't pay off: recall is lower at every width,
and the searches are no faster (slower, at the narrower widths). On the plot it
falls below plain ``sq4``, about level with ``sq8``. These image
embeddings spread their variance over many directions, so keeping ninety percent
of it still needs about half of the features, which saves little work, while
the discarded directions cost accuracy. On data whose variance is concentrated in
a few directions (many text embeddings are like this) it can be a real win, so
it's worth checking on your own data.

Searching many queries at once
------------------------------

For a batch of queries there is ``query_quantized()``, which takes the same
``candidate_width`` and ``rerank_width`` arguments, and like ``query()``
spreads a batch of queries over all your cores. With neither width given it
uses the same widths as ``query()``; with only a ``candidate_width`` every
candidate is reranked. ``rerank_width`` can be smaller than ``candidate_width``
if reranking every candidate is more work than you need. With
``rerank_width=0`` nothing is reranked, and the distances you get back are the
approximate ones computed from the codes (on a squared scale), in the order
those approximate distances give.

.. code-block:: python

    neighbors, distances = sq8_index.query_quantized(
        test, k=10, epsilon=0.0, candidate_width=80, rerank_width=40
    )
    print(f"Recall: {recall(neighbors, true_neighbors):.3f}")
    distances[0, :3]

.. code-block:: none

    Recall: 0.957
    array([0.19189298, 0.23327398, 0.2522415 ], dtype=float32)

The plain ``query()`` method works on quantized indexes too, keeping twice ``k``
candidates and reranking them all.

For a single query, ``query_one_indices_quantized()`` returns just the indices
of the neighbors, as we have been using above, and ``query_one_quantized()``
returns the distances as well. The widths follow the same rules in all three
methods: ``candidate_width`` must be at least ``k``, and ``rerank_width``
between ``k`` and ``candidate_width`` (or zero, to skip reranking).

.. code-block:: python

    neighbors, distances = sq8_index.query_one_quantized(
        test[0], k=10, epsilon=0.0, candidate_width=80, rerank_width=40
    )

Experimental rotated SQ4
------------------------

When a few coordinates dominate each vector, four bits per feature may
lose too much information to find good candidates. Try
``quantization="sq4_rotated"`` with normalized cosine or Euclidean search.
It mixes the features with seeded random signs and a normalized
Walsh–Hadamard transform before encoding. Non-power-of-two dimensions
use separate power-of-two blocks, largest first. Each query goes through
the same transform for scoring. Graph construction, search trees and
reranking keep their original coordinates.

.. code-block:: python

    rotated = rinnd.RINND(
        train, metric="cosine", normalize=True, cosine_distance_mode="direct",
        quantization="sq4_rotated", n_neighbors=30, random_state=42,
    )
    ids, distances = rotated.query_one_quantized(
        test[0], k=100, candidate_width=150, rerank_width=150
    )

The signs take four bytes per feature for the index. The packed rows
are the same size as ordinary SQ4. Rotation adds work during encoding
and once per query. Compare recall and time on your data. The transform
does not support maximum inner product or ``quantization_dims``. Load
rotated pickles with a version that supports this mode.

Experimental unordered FP16 reranking
-------------------------------------

For applications that need a set of neighbor IDs, a dense SQ4, rotated SQ4
or SQ8 index with ``rerank_precision="float16"`` can skip some FP16 reads.
This single-query method supports cosine and Euclidean search. Use it
only when the order of the IDs is irrelevant.

.. code-block:: python

    index = rinnd.RINND(
        train, metric="cosine", normalize=True, cosine_distance_mode="direct",
        quantization="sq4_rotated", rerank_precision="float16", n_neighbors=30,
    )
    ids = index.query_one_indices_quantized_unordered(
        test[0], k=100, candidate_width=110, keep_approximate=24, expansion_budget=64
    )

Here the search accepts the 24 best SQ matches and scores the other 86
candidates in FP16 to choose the remaining 76 neighbors. A positive
``keep_approximate`` can change which IDs are returned. Compare the sets
and recall against the default of zero on representative queries. Values
range from zero to ``k``. With ``candidate_width=k`` all candidates already
fit, so there is no FP16 selection work to save. Missing IDs are padded
with -1. Use ``query_one_indices_quantized()`` for nearest-first results.

Limiting graph expansions
-------------------------

For SQ4 and SQ8 on cosine, Euclidean and maximum inner product indexes,
``expansion_budget`` sets a positive upper limit on the number of vertices
expanded per query. Each expansion examines a neighbor list, which can
involve several distance calculations. The limit replaces ``epsilon``
for that call. Omit it to restore the usual stopping rule.

Use this keyword on ``query_quantized``, ``query_one_quantized``,
``query_one_indices_quantized`` or ``query_one_indices_quantized_unordered``
for supported metrics. You can vary it independently of the
shortlist and reranking widths. A very small limit may find fewer than
``k`` neighbors. Missing IDs are padded with ``-1``.

.. code-block:: python

    neighbors, distances = sq8_index.query_one_quantized(
        test[0], k=10, candidate_width=80, rerank_width=40, expansion_budget=50
    )

Maximum inner product search
----------------------------

Quantized indexes built with ``metric="mips"`` have two more options, since
inner product searches are harder to start well and to stop well: the best
matches are often points with large norms, far from the query's leaf of the
search tree.

``mips_entry_points`` gives the index some extra places to start from. It picks
that many points from the periphery of the data when the index is built, and
each search begins from the best of them along with its leaf of the search
tree. A few hundred is a reasonable number to try, and they cost only four
bytes each.

.. code-block:: python

    mips_index = rinnd.RINND(
        train, metric="mips", quantization="sq4", mips_entry_points=256
    )
    neighbors = mips_index.query_one_indices_quantized(
        test[0], k=10, candidate_width=80, rerank_width=80, expansion_budget=200
    )

If you have a sample of the queries the index will see, building with
``query_aware_sq4=True`` and ``query_sample`` fits the 4-bit codes to the
sample, so that the approximate inner products are most accurate in the
directions the queries actually point. Give ``query_neighbors`` too, and the
search graph adapts to the sample as well, as described in
:doc:`query_adaptation`.

The cost in memory
------------------

Quantization doesn't save memory. A quantized index keeps its codes *as well
as* the full precision data, which reranking needs (and the float16 copy, if you
asked for one).

.. code-block:: python

    for name, idx in (
        ("float32", index),
        ("sq8", sq8_index),
        ("sq4", sq4_index),
        ("sq4 + float16 rerank", half_index),
        ("sq4 + PCA", pca_index),
    ):
        print(f"{name:22} {idx.storage_info()['bytes_per_vector']:6.0f} bytes per point")

.. code-block:: none

    float32                  3072 bytes per point
    sq8                      4158 bytes per point
    sq4                      3774 bytes per point
    sq4 + float16 rerank     5310 bytes per point
    sq4 + PCA                3583 bytes per point

Quantization works with euclidean distance, cosine distance (with
``normalize=True``) and maximum inner product search (``metric="mips"``). Where it
applies it is usually the best way to make searches faster, and ``"sq4"`` is a
good place to start.
