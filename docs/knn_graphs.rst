Building k-nearest neighbor graphs
==================================

So far we've used RINND to search for the nearest neighbors of new query points.
Often, though, what we want is the nearest neighbors of the points we already
have: the k-nearest neighbor graph of the data. Dimension reduction with UMAP or
t-SNE, density based clustering with HDBSCAN, spectral methods, and many kinds
of outlier detection all start from this graph. Building it is exactly what
RINND does first, whenever it creates an index, so let's look at how to get it,
and how to get it as quickly as possible.

As usual we'll need some tools, and some data. We'll use the landmark-dino-768
dataset from the previous tutorial: about seven-hundred and sixty thousand image
embeddings, each with seven hundred and sixty-eight features, compared with
cosine distance.

.. code-block:: python

    import os
    import time
    from contextlib import contextmanager
    from urllib.request import urlretrieve

    import h5py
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

    @contextmanager
    def timer():
        start = time.perf_counter()
        yield
        print(f"Wall time: {time.perf_counter() - start:.2f} s")

    data, _, _ = get_vibe_data("landmark-dino-768-cosine")
    data.shape

.. code-block:: none

    (760757, 768)

Getting the graph
-----------------

If all we want is the graph, we can tell RINND so with ``graph_only=True``. It
then skips everything that is only needed for searching. Since we are using
cosine distance we also normalize the data, as we saw in the previous tutorial.
We'll ask for the fifteen nearest neighbors of each point, a common choice for
UMAP.

.. code-block:: python

    with timer():
        graph_index = rinnd.RINND(
            data, metric="cosine", normalize=True, n_neighbors=15, graph_only=True
        )

.. code-block:: none

    Wall time: 13.35 s

The graph is available as ``neighbor_graph``: an array with the indices of each
point's nearest neighbors, nearest first, and an array of the distances to them.

.. code-block:: python

    indices, distances = graph_index.neighbor_graph
    indices.shape, indices[0], distances[0]

.. code-block:: none

    ((760757, 15), array([144476, 310656, 502255,   6281, 264759, 742654,  41419, 354293,
           536663, 754520,  93312,  46438, 522748,  53838, 324636],
          dtype=int32), array([0.18195903, 0.24389046, 0.26746058, 0.26767975, 0.27102637,
           0.28020895, 0.28193521, 0.28516012, 0.28620338, 0.28721   ,
           0.29117548, 0.29387224, 0.2946288 , 0.29531342, 0.29844546],
          dtype=float32))

Note that a point isn't included in its own list of neighbors. (PyNNDescent
includes each point as its own first neighbor; see :doc:`coming_from_pynndescent`
if you need the graph in that form.)

How good is the graph?
----------------------

The graph is approximate, so how close is it to the true k-nearest neighbor
graph? Computing the exact graph of all the data would take a long time, but we
can compute the exact nearest neighbors of a random sample of a thousand points
by brute force, and compare. Since the data is normalized, cosine distance is
one minus the dot product, so matrix products give us all the distances we
need; we work through the sample a hundred points at a time to keep the memory
needed down.

.. code-block:: python

    unit_data = data / np.linalg.norm(data, axis=1, keepdims=True)
    sample = np.random.default_rng(42).choice(data.shape[0], 1000, replace=False)
    true_graph = []
    for chunk in np.array_split(sample, 10):
        chunk_distances = 1.0 - unit_data[chunk] @ unit_data.T
        chunk_distances[np.arange(len(chunk)), chunk] = np.inf  # exclude the points themselves
        true_graph.append(np.argpartition(chunk_distances, 15, axis=1)[:, :15])
    true_graph = np.vstack(true_graph)

    def graph_recall(indices):
        return np.mean(
            [np.intersect1d(found, true).size / 15 for found, true in zip(indices[sample], true_graph)]
        )

    print(f"Graph recall: {graph_recall(indices):.3f}")

.. code-block:: none

    Graph recall: 0.919

More than nine in ten of the neighbors in the graph are true nearest neighbors,
and the ones that aren't are, almost certainly, very nearly as close as the
ones they replaced. We'll see how to get a more accurate graph below.

Where did the time go?
----------------------

The ``build_stats`` attribute records how long each phase of the build took.

.. code-block:: python

    stats = graph_index.build_stats
    phases = {
        "random projection forest": stats["forest_seconds"],
        "encoding 8-bit codes": stats["code_seconds"],
        "leaf initialization": stats["leaf_initialization_seconds"],
        "descent iterations": sum(stats["candidate_seconds"]) + sum(stats["update_seconds"]),
        "exact re-scoring": stats["rescore_seconds"],
        "total": stats["total_seconds"],
    }
    for phase, seconds in phases.items():
        print(f"{phase:26} {seconds:6.2f} s")
    print("iterations on codes:", stats["approximate_iterations"])
    print("updates per iteration:", stats["updates"])

.. code-block:: none

    random projection forest     1.33 s
    encoding 8-bit codes         0.34 s
    leaf initialization          2.15 s
    descent iterations           8.23 s
    exact re-scoring             0.95 s
    total                       13.20 s
    iterations on codes: 8
    updates per iteration: [7088203, 6522813, 2342942, 769898, 232640, 70343, 22895, 7782, 1887]

There are a few phases. The random projection forest groups nearby points into
leaves, and the leaf initialization compares every pair of points in each leaf
to get a starting graph. Nearest neighbor descent then refines the graph, and
that is where most of the time goes: each iteration compares neighbors of
neighbors, and we can see the number of graph updates in each iteration fall
away as the graph converges.

The other entries are for a *progressive* build. For high dimensional data most
of the build goes into computing distances, and in the early phases the graph
only needs to be roughly right. So with euclidean distance, or cosine distance
with ``normalize=True``, RINND encodes the
data as 8-bit codes, runs the leaf initialization and the first few iterations
on the codes, re-scores every neighbor with its exact distance, and then
finishes with a few iterations on the full precision data. How much difference
does that make? We can turn it off with ``progressive_build=False``.

.. code-block:: python

    with timer():
        exact_index = rinnd.RINND(
            data,
            metric="cosine",
            normalize=True,
            n_neighbors=15,
            graph_only=True,
            progressive_build=False,
        )
    print(f"Graph recall: {graph_recall(exact_index.neighbor_graph[0]):.3f}")

.. code-block:: none

    Wall time: 17.52 s
    Graph recall: 0.892

Doing everything with exact distances takes about a third longer, and the graph
is actually a little *less* accurate. That's because the progressive build
keeps a somewhat wider graph while it works with the codes, which more than
makes up for the approximate distances. Progressive builds are the default
whatever the number of features; the codes and the wider graph take some extra
memory while the build runs, which ``progressive_build=False`` avoids.

Saving memory
-------------

A searchable index has to keep a copy of the data, along with the search
structures. A graph only index keeps nothing but the graph. The
``storage_info()`` method tells us how much memory an index is holding onto.

.. code-block:: python

    search_index = rinnd.RINND(data, metric="cosine", normalize=True, n_neighbors=15)
    search_index.prepare()
    for name, idx in (("graph only", graph_index), ("searchable", search_index)):
        megabytes = idx.storage_info()["allocated_bytes"] / 1e6
        print(f"{name:12} {megabytes:8.1f} MB")

.. code-block:: none

    graph only       91.3 MB
    searchable     2337.0 MB

Twenty-five times less memory! For large datasets that difference can matter a
great deal, so if you don't need to search, use ``graph_only=True``. The two
kinds of index can give slightly different graphs for the same parameters,
since a graph only build of data with fewer than 512 features samples its
candidates on a faster schedule (see below).

Larger graphs
-------------

The ``n_neighbors`` parameter sets the size of the graph. Larger graphs take
longer to build, but since nearest neighbor descent has more neighbors of
neighbors to work with, they are also more accurate. If you need a graph with
fifteen neighbors that is as accurate as possible, it can be worth building a
larger graph and keeping just the first fifteen columns.

.. code-block:: python

    with timer():
        big_index = rinnd.RINND(
            data, metric="cosine", normalize=True, n_neighbors=30, graph_only=True
        )
    big_indices = big_index.neighbor_graph[0][:, :15]
    print(f"Graph recall: {graph_recall(big_indices):.3f}")

.. code-block:: none

    Wall time: 28.09 s
    Graph recall: 0.985

Tuning the build
----------------

The defaults are a good choice for most data, but there are a few more dials
if building graphs is where your time goes. Each of them trades build time
against graph accuracy differently on different data, so measure the recall of
the graph, as we did above, before adopting one.

``progressive_build`` chooses the codes used for the early phases of the build:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``progressive_build``
     - The early phases of the build use
   * - ``None`` or ``"auto"``
     - 8-bit codes with euclidean distance and normalized cosine distance (and
       with ``metric="mips"`` from 512 features up)
   * - ``True`` or ``"sq8"``
     - 8-bit codes
   * - ``"sq4"``
     - 4-bit codes, two features to a byte (experimental)
   * - ``False``
     - the full precision data throughout

Whichever you choose, the distances in the finished graph are exact. The 4-bit
codes make the early iterations cheaper still, at some cost in accuracy:

.. code-block:: python

    with timer():
        sq4_build = rinnd.RINND(
            data,
            metric="cosine",
            normalize=True,
            n_neighbors=15,
            graph_only=True,
            progressive_build="sq4",
        )
    print(f"Graph recall: {graph_recall(sq4_build.neighbor_graph[0]):.3f}")

Ordinarily a neighbor that the candidate sampler passes over in one iteration
gets another chance in the next. For data with fewer than 512 features, graph
only builds instead give each new neighbor a single chance in the first two
iterations, when there are far more new neighbors than can usefully be
compared, and then decide from the number of graph updates how much more
refinement the graph needs. Searchable indexes keep the ordinary schedule;
``adaptive_handoff=True`` opts them in, and ``adaptive_handoff=False`` (or
``initial_single_pass_rounds=0`` for a 4-bit build) opts a graph only build
out.

``degree_weighting=True`` makes the sampler favor candidates that few other
points have nominated, which spreads the comparisons more evenly over the data.
For graph only builds it generally gives a more accurate graph for a little
more build time; check query recall before using it for a searchable index.
``candidate_cap_multiplier`` (1.5 by default, as in PyNNDescent) limits how
often the most frequently nominated points are sampled, which avoids repeating
much the same comparisons; 0 turns the limit off. Combined with
``single_pass_candidates=True`` it can cost a good deal of accuracy on some
data.

``build_stats`` records which of these a build used, under
``"progressive_bits"``, ``"adaptive_handoff"``, ``"initial_single_pass_rounds"``
and ``"degree_weighting"``. The measurements behind these options, and the
remaining details, are in the project's
`NOTES.md <https://github.com/lmcinnes/rinnd/blob/main/NOTES.md#progressive-builds>`_.

Finally, as with any index, ``n_jobs`` sets the number of threads used to build
the graph, and ``random_state`` makes the result reproducible (for a given
number of threads).
