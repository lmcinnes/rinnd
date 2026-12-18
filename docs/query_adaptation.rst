When queries don't look like the data
=====================================

Everything we've done so far has quietly assumed that the queries look like the
data: questions searched against other questions, images against other images.
Increasingly, though, that isn't the case. Multimodal models embed text and
images in the same space, so we can search a collection of images with a text
query; retrieval systems embed questions with one model and passages with
another. The queries then come from a different distribution than the data, and
nearest neighbor search gets harder. Let's see how much harder, and what RINND
can do about it.

As usual we'll start with some tools.

.. code-block:: python

    import os
    import time
    from urllib.request import urlretrieve

    import h5py
    import matplotlib.pyplot as plt
    import numpy as np
    import rinnd

    def recall(neighbors, true_neighbors):
        k = neighbors.shape[1]
        return np.mean(
            [np.intersect1d(found, true[:k]).size / k for found, true in zip(neighbors, true_neighbors)]
        )

    def queries_per_second(search, queries):
        start = time.perf_counter()
        neighbors = np.array([search(query) for query in queries])
        return len(queries) / (time.perf_counter() - start), neighbors

VIBE includes several out-of-distribution datasets. We'll use yandex-200, a
million images from the Yandex image search engine, with text queries; images
and text were embedded in the same space by a multimodal model, and are
compared with cosine distance. Besides the test queries, the dataset has a
large *learning* set of further queries, with their true nearest neighbors, so
our download function needs to load those too. It's about two gigabytes.

.. code-block:: python

    def get_vibe_queries_data(dataset_name):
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
            learn = hdf5_file["learn"][:]
            learn_neighbors = hdf5_file["learn_neighbors"][:]
        return train, test, true_neighbors, learn, learn_neighbors

    train, test, true_neighbors, learn, learn_neighbors = get_vibe_queries_data(
        "yandex-200-cosine"
    )
    train.shape, learn.shape

.. code-block:: none

    ((1000000, 200), (1000000, 200))

How hard is it?
---------------

Let's build an ordinary index and see how searches do, over a range of
``epsilon`` values.

.. code-block:: python

    index = rinnd.RINND(train, metric="cosine", normalize=True)
    index.prepare()

    epsilons = (0.0, 0.05, 0.1, 0.15, 0.2)

    def sweep(idx):
        points = []
        for epsilon in epsilons:
            qps, neighbors = queries_per_second(
                lambda q: idx.query_one_indices(q, k=10, epsilon=epsilon), test
            )
            points.append((qps, recall(neighbors, true_neighbors)))
            print(f"epsilon={epsilon:<5} {qps:7.0f} queries/s  recall {points[-1][1]:.3f}")
        return points

    results = {"default": sweep(index)}

.. code-block:: none

    epsilon=0.0     31927 queries/s  recall 0.390
    epsilon=0.05    17254 queries/s  recall 0.627
    epsilon=0.1      7357 queries/s  recall 0.791
    epsilon=0.15     3313 queries/s  recall 0.894
    epsilon=0.2      1687 queries/s  recall 0.955

That's much worse than we're used to. With the default ``epsilon`` the search
finds only about four out of five of the true neighbors, and getting to 95%
needs a far more thorough search, at a fraction of the speed. Why? The
search graph connects images to the images nearest to them, and the search
tree is built from the images too. A text query sits in a different region of
the space than the images it is nearest to (the two kinds of embeddings don't
quite overlap), so the search starts in the wrong place, and has to work harder
to find its way to the right neighborhood.

A denser search graph
---------------------

One thing that can help is a search graph with more long edges, giving the
search more ways to travel across the data. The ``diversify_alpha`` parameter
controls how many edges are pruned from the search graph; the default of 1.0
prunes the most, and larger values keep more.

.. code-block:: python

    dense_index = rinnd.RINND(train, metric="cosine", normalize=True, diversify_alpha=1.2)
    dense_index.prepare()
    results["diversify_alpha=1.2"] = sweep(dense_index)

.. code-block:: none

    epsilon=0.0     21920 queries/s  recall 0.534
    epsilon=0.05    10278 queries/s  recall 0.756
    epsilon=0.1      4476 queries/s  recall 0.884
    epsilon=0.15     2106 queries/s  recall 0.954
    epsilon=0.2      1106 queries/s  recall 0.982

Recall is better at every ``epsilon``, but each search is slower, so it's not
clear how much we've really gained. A better idea is to tell the index what the
queries look like.

Adapting to a sample of queries
-------------------------------

If we have a sample of the kinds of queries the index will see, and the nearest
neighbors of each of them in the data, RINND can adapt the index to them. Two
things change. The search graph gets extra edges between the data points that
are near the same sample queries, so that searches can move between the points a
query is likely to want. And searches start from a tree built from the sample
queries, rather than from the data, so that a new query starts near where
queries like it have found their neighbors before. We pass the sample as
``query_sample`` and the indices of each sample query's nearest neighbors as
``query_neighbors``. Let's use a hundred thousand of the learning queries.

.. code-block:: python

    sample = learn[:100_000]
    sample_neighbors = learn_neighbors[:100_000, :30].astype(np.int32)

    adapted_index = rinnd.RINND(
        train,
        metric="cosine",
        normalize=True,
        query_sample=sample,
        query_neighbors=sample_neighbors,
    )
    results["query sample"] = sweep(adapted_index)

.. code-block:: none

    epsilon=0.0     33020 queries/s  recall 0.539
    epsilon=0.05    15693 queries/s  recall 0.760
    epsilon=0.1      6535 queries/s  recall 0.891
    epsilon=0.15     2909 queries/s  recall 0.957
    epsilon=0.2      1498 queries/s  recall 0.985

That's a real improvement: at every ``epsilon`` the adapted index finds more
of the true neighbors, at very nearly the same speed. A plot of all three makes
the comparison clearer.

.. code-block:: python

    def plot_results(results):
        plt.figure(figsize=(8, 5))
        for name, points in results.items():
            plt.plot([r for _, r in points], [qps for qps, _ in points], "o-", label=name)
        plt.xlabel("Recall")
        plt.ylabel("Queries per second (one thread)")
        plt.yscale("log")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.show()

    plot_results(results)

.. image:: images/query_adaptation_1.png
   :width: 600
   :alt: query_adaptation figure

The adapted index is ahead all the way along. To find 89% of the true neighbors
the default index needs ``epsilon=0.15``, while the adapted index gets there at
``epsilon=0.1``, answering about twice as many queries per second. The denser
graph sits in between.

Where do the sample's neighbors come from?
------------------------------------------

VIBE gives us the exact nearest neighbors of its learning queries, but in
practice you probably won't have those. Computing them exactly, by brute force,
is expensive for a large sample. Fortunately they don't need to be exact: an
ordinary index searched thoroughly (with a large ``epsilon``) finds them well
enough. Let's compute the neighbors of the sample with our first index, and use
those instead.

.. code-block:: python

    found_neighbors, _ = index.query(sample, k=30, epsilon=0.3)
    print(f"Recall of the sample's neighbors: {recall(found_neighbors[:, :10], learn_neighbors[:100_000]):.3f}")

    found_index = rinnd.RINND(
        train,
        metric="cosine",
        normalize=True,
        query_sample=sample,
        query_neighbors=found_neighbors,
    )
    results["query sample (searched neighbors)"] = sweep(found_index)

.. code-block:: none

    Recall of the sample's neighbors: 0.997
    epsilon=0.0     32524 queries/s  recall 0.537
    epsilon=0.05    16000 queries/s  recall 0.760
    epsilon=0.1      6624 queries/s  recall 0.889
    epsilon=0.15     2985 queries/s  recall 0.956
    epsilon=0.2      1501 queries/s  recall 0.984

The index built with approximate neighbors does just about as well as the one
built with exact neighbors. So, if you have (or can collect) a sample of real
queries, the recipe is: build an ordinary index, search it thoroughly for the
sample's nearest neighbors, and build the index you'll use with
``query_sample`` and ``query_neighbors``. The sample is only used to build the
index, so the queries you search with later don't need to be in it.

A few more points are worth knowing. A larger sample generally helps more, up
to a point, and the sample should look like the real queries; if the queries
*do* look like the data there is little to gain. Query samples work with
quantized indexes and with maximum inner product search (``metric="mips"``) too.
