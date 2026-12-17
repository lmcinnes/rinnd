How to use RINND
================

RINND is a library for fast approximate nearest neighbor search. Given a set of
data points, it builds an index that can quickly find the points nearest to any
new query point. Along the way it builds an approximate k-nearest neighbor
graph of the data itself, which is useful in its own right (we'll come back to
that in a later tutorial). Let's walk through how to use RINND for approximate
nearest neighbor search, and how to trade accuracy against speed.

First let's load the library, and some tools to fetch and load data.

.. code-block:: python

    import os
    import time
    from contextlib import contextmanager
    from urllib.request import urlretrieve

    import h5py
    import numpy as np
    import rinnd

The `VIBE <https://github.com/vector-index-bench/vibe>`_ benchmark (Vector
Index Benchmark for Embeddings, by Jääsaari, Hyvönen, Ceccarello, Roos and
Aumüller) provides a collection of datasets of modern embedding vectors, for
benchmarking approximate nearest neighbor search. Each dataset comes split into
training data to index and test queries, along with the exact nearest neighbors
of each query. That is exactly what we need to see how well an approximate
search is doing. Let's write a short function to download a dataset (if we
haven't already) and load it.

.. code-block:: python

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

We'll start with the yahoo-minilm-384 dataset: questions and answers from Yahoo
Answers, embedded with the MiniLM sentence transformer model. It is about a
gigabyte, so the download may take a little while.

.. code-block:: python

    train, test, true_neighbors = get_vibe_data("yahoo-minilm-384-normalized")
    train.shape, test.shape

.. code-block:: none

    ((677305, 384), (1000, 384))

That's over six-hundred thousand sentence embeddings, each a vector of three
hundred and eighty-four numbers, and a thousand test queries. These
embeddings all have length one (they are "normalized"), which means the nearest
neighbors by euclidean distance are also the nearest by cosine distance, so we
can simply use RINND's default euclidean distance. We'll see how to use other
distances in the next tutorial.

Since we'll be timing things, it is useful to have a little helper to tell us
how long a block of code took.

.. code-block:: python

    @contextmanager
    def timer():
        start = time.perf_counter()
        yield
        print(f"Wall time: {time.perf_counter() - start:.2f} s")

All the timings below were run on eight cores of an Intel Xeon Platinum 8370C;
your machine will give different numbers, but the comparisons between them
should look much the same.

Building an index
-----------------

To build a search index we hand the training data to the ``RINND`` class.

.. code-block:: python

    with timer():
        index = rinnd.RINND(train)

.. code-block:: none

    Wall time: 24.07 s

That takes a little while, so what did we get for our time? Most of that work
went into building an approximate k-nearest neighbor graph of the training data:
a list, for every point, of the thirty (by default) other points closest to it.
That graph is the foundation that searching for the nearest neighbors of new
points is built on. This is a surprisingly common problem -- "find the other
things that look like this" -- that crops up everywhere from recommendation
systems, to classification (with k-nearest neighbor classifiers), to retrieval
augmented generation, where we want the passages of text most relevant to a
question.

Let's query the index for the ten nearest neighbors of the first ten test
queries.

.. code-block:: python

    with timer():
        neighbors, distances = index.query(test[:10], k=10)

.. code-block:: none

    Wall time: 2.79 s

That was slower than we might have hoped for ten queries! The first time an
index is queried it has to build some extra structures for searching: a
pruned, more search friendly version of the graph, and a tree that tells a
search where to start. Not every use of RINND needs these (if all you want is the
k-nearest neighbor graph you don't), so they aren't built until they are needed.
Now that they exist, how long does it take to query the full test set?

.. code-block:: python

    with timer():
        neighbors, distances = index.query(test, k=10)

.. code-block:: none

    Wall time: 0.03 s

That's more like it. If you know you will be querying an index you can build
the search structures ahead of time with the ``prepare()`` method, so that the
first query doesn't pay for them. ``query()`` returns two arrays, the indices of
each query's nearest neighbors in the training data, and the distances to them,
both ordered from nearest to farthest.

.. code-block:: python

    neighbors[0], distances[0]

.. code-block:: none

    (array([561247, 289016, 354426, 622513, 236226, 400838, 621979, 620501,
           644607, 164053], dtype=int32), array([0.7368692 , 0.8273306 , 0.8402356 , 0.8417692 , 0.84330535,
           0.85968757, 0.87515664, 0.8785338 , 0.88199157, 0.8832706 ],
          dtype=float32))

How accurate is it?
-------------------

So far so good, but we did say *approximate* nearest neighbors. Being fast
doesn't matter if the results are wrong, so how good are the neighbors we got?
Fortunately the dataset comes with the true nearest neighbors of every test
query, so we can check. We'll measure *recall*: the fraction of the true ten
nearest neighbors of a query that the search found.

.. code-block:: python

    def recall_per_query(neighbors, true_neighbors):
        k = neighbors.shape[1]
        return np.array(
            [
                np.intersect1d(found, true[:k]).size / k
                for found, true in zip(neighbors, true_neighbors)
            ]
        )

    recall = recall_per_query(neighbors, true_neighbors)
    print(f"Average recall: {recall.mean():.3f}")

.. code-block:: none

    Average recall: 0.911

On average we found about nine of each query's ten nearest neighbors. Let's look
at the distribution over queries.

.. code-block:: python

    import matplotlib.pyplot as plt

    def plot_recall(recall, title):
        plt.figure(figsize=(8, 4))
        plt.hist(recall, bins=np.linspace(-0.05, 1.05, 12), rwidth=0.9)
        plt.title(f"{title} (average recall {recall.mean():.3f})")
        plt.xlabel("Recall")
        plt.ylabel("Number of queries")
        plt.show()

    plot_recall(recall, "Default search")

.. image:: images/how_to_use_rinnd_1.png
   :width: 600
   :alt: how_to_use_rinnd figure

More than half of the queries get all ten neighbors right, and most of the rest
are missing just one or two. In those cases the search very likely found the
eleventh or twelfth nearest neighbor instead, which are almost as close. There
is a small tail of queries that did much worse, though. How can we do better if
we need to?

Trading speed for accuracy
--------------------------

Since a thousand queries take very little time when they are spread over
several cores, it's easier to see how fast a search is by doing what a search
service would do: answering queries one at a time, and counting how many we can
answer per second. The ``query_one_indices()`` method searches for a single
query and returns just the neighbor indices, with as little overhead as
possible.

.. code-block:: python

    def queries_per_second(search, queries):
        start = time.perf_counter()
        neighbors = np.array([search(query) for query in queries])
        return len(queries) / (time.perf_counter() - start), neighbors

The search follows the edges of the graph, moving towards the query and keeping
track of the best candidates it has found. The ``epsilon`` parameter controls
how far past the worst of its current best candidates the search is willing to
explore before giving up: larger values make for a more thorough (and slower)
search. The default is ``0.1``. Let's try a few values.

.. code-block:: python

    for epsilon in (0.0, 0.05, 0.1, 0.15, 0.2):
        qps, neighbors = queries_per_second(
            lambda query: index.query_one_indices(query, k=10, epsilon=epsilon), test
        )
        recall = recall_per_query(neighbors, true_neighbors)
        print(f"epsilon={epsilon:<5} {qps:7.0f} queries/s  recall {recall.mean():.3f}")

.. code-block:: none

    epsilon=0.0     21925 queries/s  recall 0.670
    epsilon=0.05    15463 queries/s  recall 0.822
    epsilon=0.1     10306 queries/s  recall 0.911
    epsilon=0.15     6514 queries/s  recall 0.964
    epsilon=0.2      3932 queries/s  recall 0.984

There is our trade-off: no backtracking at all (``epsilon=0.0``) is fast but
only finds about two thirds of the true neighbors, while ``epsilon=0.2`` finds
almost all of them, at less than half the speed of the default.

Quantization: the biggest dial
------------------------------

Most of the time spent searching goes into computing distances between the
query and candidate points, and for high dimensional data most of *that* time
isn't the arithmetic, it's waiting for each candidate's vector to arrive from
memory. *Quantization* tackles this by storing a compact code for each point:
8 bits per feature with ``quantization="sq8"``, or 4 bits with
``quantization="sq4"``, instead of the 32 bits of a float. The search runs
on the codes, and since distances computed from codes are only approximate it
keeps a wider list of candidates; the best of those are then *reranked* with
their exact distances.

.. code-block:: python

    with timer():
        sq8_index = rinnd.RINND(train, quantization="sq8")

.. code-block:: none

    Wall time: 26.85 s

Quantized indexes are prepared as part of the build, so that time includes the
search structures. With quantization the most useful control is the
``candidate_width``, the number of candidates the search keeps track of; the
``rerank_width`` says how many of them get reranked, and we'll rerank them all.

.. code-block:: python

    for width in (30, 40, 60, 80, 120):
        qps, neighbors = queries_per_second(
            lambda query: sq8_index.query_one_indices_quantized(
                query, k=10, epsilon=0.0, candidate_width=width, rerank_width=width
            ),
            test,
        )
        recall = recall_per_query(neighbors, true_neighbors)
        print(f"candidate_width={width:<4} {qps:7.0f} queries/s  recall {recall.mean():.3f}")

.. code-block:: none

    candidate_width=30     23193 queries/s  recall 0.868
    candidate_width=40     18991 queries/s  recall 0.900
    candidate_width=60     14354 queries/s  recall 0.935
    candidate_width=80     11343 queries/s  recall 0.954
    candidate_width=120     8189 queries/s  recall 0.969

That's a big improvement: at about 90% recall the quantized index answers
nearly twice as many queries per second as before, and it stays well ahead as
we ask for more accuracy. With 4-bit codes each step of the search is cheaper
still.

.. code-block:: python

    sq4_index = rinnd.RINND(train, quantization="sq4")
    for width in (30, 40, 60, 80, 120):
        qps, neighbors = queries_per_second(
            lambda query: sq4_index.query_one_indices_quantized(
                query, k=10, epsilon=0.0, candidate_width=width, rerank_width=width
            ),
            test,
        )
        recall = recall_per_query(neighbors, true_neighbors)
        print(f"candidate_width={width:<4} {qps:7.0f} queries/s  recall {recall.mean():.3f}")

.. code-block:: none

    candidate_width=30     26885 queries/s  recall 0.864
    candidate_width=40     22303 queries/s  recall 0.900
    candidate_width=60     16850 queries/s  recall 0.938
    candidate_width=80     13394 queries/s  recall 0.955
    candidate_width=120     9666 queries/s  recall 0.970

The 4-bit codes are coarser, but the larger candidate widths make up for it,
and at any given recall ``sq4`` is faster again. So why not always quantize?
One reason is memory: reranking needs the full precision data, so a quantized
index keeps the codes *as well as* the data.

.. code-block:: python

    for name, idx in (("float32", index), ("sq8", sq8_index), ("sq4", sq4_index)):
        print(f"{name:8} {idx.storage_info()['bytes_per_vector']:6.0f} bytes per point")

.. code-block:: none

    float32    1536 bytes per point
    sq8        2142 bytes per point
    sq4        1950 bytes per point

Quantization makes queries faster, not indexes smaller. The other reason is
that it only supports euclidean distance, cosine distance and maximum inner
product search. For data like this, where it applies, it is the first thing we
suggest trying when you need faster searches. There's more on quantization,
including its other options, in a later tutorial.

Index parameters
----------------

The parameters of the search are not the only dials; we can also change the
index itself. The most important parameter is ``n_neighbors``, the number of
neighbors of each point in the k-nearest neighbor graph (and so the number of
edges a search can follow out of each point). The default is 30. A larger value
makes a better connected graph, which gives more accurate searches, at the cost
of a longer build and a little more work per search step.

.. code-block:: python

    with timer():
        big_index = rinnd.RINND(train, n_neighbors=60)
        big_index.prepare()

    for epsilon in (0.0, 0.05, 0.1):
        qps, neighbors = queries_per_second(
            lambda query: big_index.query_one_indices(query, k=10, epsilon=epsilon), test
        )
        recall = recall_per_query(neighbors, true_neighbors)
        print(f"epsilon={epsilon:<5} {qps:7.0f} queries/s  recall {recall.mean():.3f}")

.. code-block:: none

    Wall time: 67.21 s
    epsilon=0.0     17733 queries/s  recall 0.753
    epsilon=0.05    12347 queries/s  recall 0.879
    epsilon=0.1      7926 queries/s  recall 0.950

The larger graph took nearly three times as long to build, but compare these
with the searches of the default index: at every ``epsilon`` the recall is
noticeably better (95% instead of 91% at the default), for somewhat less speed. The search graph is a pruned version of the k-nearest
neighbor graph, and two more parameters control that pruning.
``pruning_degree_multiplier`` caps the number of edges of each point in the
search graph at that multiple of ``n_neighbors`` (the default is 1.5), and
``diversify_alpha`` controls how aggressively edges that point in nearly the
same direction as a shorter edge get removed. The default of 1.0 prunes the
most; larger values keep more long edges, which can help searches that have a
long way to go.

.. code-block:: python

    dense_index = rinnd.RINND(train, pruning_degree_multiplier=3.0, diversify_alpha=1.2)
    dense_index.prepare()

    for epsilon in (0.0, 0.05, 0.1):
        qps, neighbors = queries_per_second(
            lambda query: dense_index.query_one_indices(query, k=10, epsilon=epsilon), test
        )
        recall = recall_per_query(neighbors, true_neighbors)
        print(f"epsilon={epsilon:<5} {qps:7.0f} queries/s  recall {recall.mean():.3f}")

.. code-block:: none

    epsilon=0.0     13030 queries/s  recall 0.836
    epsilon=0.05     8611 queries/s  recall 0.925
    epsilon=0.1      5562 queries/s  recall 0.966

The denser search graph gives better recall at every ``epsilon``, most of all
for the least thorough searches, but each search is slower too. If we compare
at equal recall rather than equal ``epsilon`` (85% to 92% recall, say) the
denser graph does about as well as the default one on this data: we've mostly
moved along the same trade-off curve. That isn't always the case, and a denser
graph can really pay off when queries look quite different from the data, as
we'll see in a later tutorial. In practice it is worth trying a few values of
``n_neighbors`` for your data, and then using ``epsilon`` or the
``candidate_width`` to pick a point on the speed and accuracy curve.

A few practicalities
--------------------

Two more parameters are worth knowing about. RINND uses all of your CPU cores
by default (or as many as the ``RAYON_NUM_THREADS`` environment variable
allows); to limit an index to a given number of threads, for its build,
preparation and queries, set ``n_jobs``. With two threads instead of eight the
build takes a good deal longer.

.. code-block:: python

    with timer():
        rinnd.RINND(train, n_jobs=2)

.. code-block:: none

    Wall time: 59.30 s

Building the index uses randomness (to build the random projection trees that
give the graph its starting point), so two builds will give slightly different
results. Set ``random_state`` to get the same index every time.

.. code-block:: python

    first = rinnd.RINND(train[:100_000], random_state=42)
    second = rinnd.RINND(train[:100_000], random_state=42)
    np.array_equal(first.neighbor_graph[0], second.neighbor_graph[0])

.. code-block:: none

    True

That ``neighbor_graph`` attribute is the approximate k-nearest neighbor graph we
mentioned at the start: an array of the indices of the nearest neighbors of
every training point, and an array of the distances to them. It is useful for
much more than searching, as we'll see in a later tutorial.
