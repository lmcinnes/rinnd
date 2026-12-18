RINND with different metrics
============================

In the first tutorial we looked at how to build an index with RINND and search
it. Implicit in all of that was the measure of distance used to decide which
points count as the "nearest" neighbors. By default RINND uses euclidean
distance, because that is what people generally expect when they talk about
distance, and for the normalized embeddings we used it gave exactly the right
answers. It isn't always the right choice, though. Let's look at how to use
RINND with other distances.

We'll need the same tools as before, including our function to fetch VIBE
datasets, and a function to measure recall.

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

    def recall(neighbors, true_neighbors):
        k = neighbors.shape[1]
        return np.mean(
            [np.intersect1d(found, true[:k]).size / k for found, true in zip(neighbors, true_neighbors)]
        )

    @contextmanager
    def timer():
        start = time.perf_counter()
        yield
        print(f"Wall time: {time.perf_counter() - start:.2f} s")

Which distances are available?
------------------------------

RINND keeps a dictionary of the distances it knows about, by name.

.. code-block:: python

    from pprint import pprint

    pprint(list(rinnd.named_distances), compact=True)

.. code-block:: none

    ['euclidean', 'l2', 'sqeuclidean', 'squared_euclidean', 'manhattan', 'taxicab',
     'l1', 'chebyshev', 'linfinity', 'linfty', 'linf', 'canberra', 'braycurtis',
     'cosine', 'inner_product', 'ip', 'dot', 'correlation', 'true_angular', 'tsss',
     'hamming', 'jaccard', 'dice', 'matching', 'kulsinski', 'rogerstanimoto',
     'russellrao', 'sokalsneath', 'sokalmichener', 'yule', 'hellinger',
     'jensen_shannon', 'jensen-shannon', 'symmetric_kl', 'symmetric-kl',
     'symmetric_kullback_liebler']

Several distances have more than one name (``"l1"``, ``"manhattan"`` and
``"taxicab"`` are all the same thing, for instance). Any of these names can be
passed as the ``metric`` of an index, as can ``"mips"``, for maximum inner
product search, which we'll come to below. Unlike PyNNDescent, RINND can't use
custom distance functions written in Python.

Cosine distance
---------------

Embeddings from neural networks are usually compared by the *angle* between
them, with cosine distance, rather than by euclidean distance. Let's take the
landmark-dino-768 dataset from VIBE: images of landmarks around the world,
embedded with the DINOv2 vision model. It's a little over two gigabytes to
download.

.. code-block:: python

    train, test, true_neighbors = get_vibe_data("landmark-dino-768-cosine")
    train.shape, np.linalg.norm(train[:5], axis=1)

.. code-block:: none

    ((760757, 768), array([65.01064 , 67.6152  , 66.61637 , 65.727425, 66.97737 ],
          dtype=float32))

Unlike the embeddings of the first tutorial, these vectors don't all have the
same length, and the true neighbors that VIBE provides are the nearest by
cosine distance. What if we just used the default euclidean distance anyway?

.. code-block:: python

    with timer():
        euclidean_index = rinnd.RINND(train)
        euclidean_index.prepare()

    neighbors, distances = euclidean_index.query(test, k=10)
    print(f"Recall: {recall(neighbors, true_neighbors):.3f}")

.. code-block:: none

    Wall time: 32.78 s
    Recall: 0.883

Not terrible, but we're finding the nearest neighbors by the wrong measure, and
part of what we lose is down to that rather than the search. Let's use cosine
distance instead. For cosine distance you should almost always also pass
``normalize=True``: RINND then scales every point (and every query) to unit
length when it builds the index, after which cosine distances can be computed
with a single dot product.

.. code-block:: python

    with timer():
        cosine_index = rinnd.RINND(train, metric="cosine", normalize=True)
        cosine_index.prepare()

    neighbors, distances = cosine_index.query(test, k=10)
    print(f"Recall: {recall(neighbors, true_neighbors):.3f}")

.. code-block:: none

    Wall time: 32.28 s
    Recall: 0.899

That's better, for the same build time. Normalizing doesn't change the
distances, so why make it optional at all? Without it every cosine distance has
to compute the lengths of both vectors as well as their dot product, and
several of RINND's fastest code paths aren't available. To see how much that
matters, let's compare the build times on the first hundred thousand points.

.. code-block:: python

    with timer():
        rinnd.RINND(train[:100_000], metric="cosine", normalize=True)
    with timer():
        rinnd.RINND(train[:100_000], metric="cosine")

.. code-block:: none

    Wall time: 3.06 s
    Wall time: 38.51 s

Normalizing pays for itself many times over. It is also required to use
quantization, or progressive builds, with cosine distance.

If your data has already been normalized (as VIBE's "normalized" datasets have)
you can tell RINND so with ``input_normalized=True``, to save it the work of
normalizing the data again. Queries are still normalized, so they can have any
length.

.. code-block:: python

    unit_train = train / np.linalg.norm(train, axis=1, keepdims=True)
    unit_index = rinnd.RINND(unit_train, metric="cosine", normalize=True, input_normalized=True)
    neighbors, distances = unit_index.query(test, k=10)
    print(f"Recall: {recall(neighbors, true_neighbors):.3f}")

.. code-block:: none

    Recall: 0.900

Inner products
--------------

Sometimes it is the *size* of the dot product that matters, not the angle.
Many recommendation models, for instance, score items by the inner product of a
user vector with an item vector, and longer item vectors score higher. We want
the items with the *largest* inner product with the query: maximum inner product
search. The yi-128 dataset from VIBE is an example of this kind of problem: its
vectors are keys and queries from the attention layers of the Yi language model,
and the true neighbors are those with the largest inner product. It is a
smaller download, about two hundred and seventy megabytes.

.. code-block:: python

    train, test, true_neighbors = get_vibe_data("yi-128-ip")
    train.shape, np.linalg.norm(train[:5], axis=1)

.. code-block:: none

    ((187843, 128), array([19.145456, 19.722872, 20.986423, 17.106092, 19.971148],
          dtype=float32))

RINND has an ``"inner_product"`` distance, which is the negative of the dot
product, so that smaller is better. Let's try it.

.. code-block:: python

    ip_index = rinnd.RINND(train, metric="inner_product")
    neighbors, distances = ip_index.query(test, k=10)
    print(f"Recall: {recall(neighbors, true_neighbors):.3f}")

.. code-block:: none

    Recall: 0.098

That is terrible! What went wrong? Nearest neighbor descent relies on the idea
that a neighbor of a neighbor is likely to be a neighbor too, and the search
relies on being able to move steadily closer to the query. The negative inner
product isn't a true distance -- a point isn't even its own nearest neighbor,
since a longer vector in the same direction has a larger inner product -- and
neither idea holds up. Instead use ``metric="mips"``. This adds an extra
feature to each point, chosen so that every point has the same length, and adds
a zero to each query; the nearest neighbors of the query by euclidean distance
are then exactly the points with the largest inner product with it.

.. code-block:: python

    mips_index = rinnd.RINND(train, metric="mips")
    neighbors, distances = mips_index.query(test, k=10)
    print(f"Recall: {recall(neighbors, true_neighbors):.3f}")
    distances[0, :3]

.. code-block:: none

    Recall: 1.000
    array([-27.454865, -23.422638, -23.28061 ], dtype=float32)

Now we find all of the true neighbors. Note that the distances returned are the
*negative* inner products, so they still come smallest first. A ``"mips"``
index supports quantization too, but has no ``neighbor_graph``, since its graph
is of the augmented points.

The ``"dot"`` distance, one minus the dot product, is a different thing again:
it is cosine distance, but only if the data is already normalized. Unlike
PyNNDescent, RINND doesn't normalize the data for ``"dot"``, so for most uses
``metric="cosine"`` with ``normalize=True`` (and ``input_normalized=True`` if
the data is already normalized) is the simpler and safer choice.

Other kinds of data
-------------------

The remaining distances are for other kinds of data. For binary data (vectors
of zeros and ones, stored as floats) there are hamming, jaccard, dice and
others; for probability distributions (non-negative vectors that sum to one)
there are hellinger, jensen-shannon and symmetric KL divergence. Let's check a
couple of them against exact nearest neighbors computed by brute force with
scipy, using some random data.

.. code-block:: python

    from scipy.spatial.distance import cdist

    rng = np.random.default_rng(42)
    binary_data = (rng.random((20_000, 256)) < 0.1).astype(np.float32)
    binary_index = rinnd.RINND(binary_data, metric="jaccard", random_state=42)
    exact = np.argsort(cdist(binary_data[:100], binary_data, metric="jaccard"), axis=1)[:, :10]

    for epsilon in (0.1, 0.4):
        neighbors, distances = binary_index.query(binary_data[:100], k=10, epsilon=epsilon)
        print(f"epsilon={epsilon}: Jaccard recall {recall(neighbors, exact):.3f}")

.. code-block:: none

    epsilon=0.1: Jaccard recall 0.738
    epsilon=0.4: Jaccard recall 0.927

Random data like this is a hard case for any approximate nearest neighbor
search: it has no structure to exploit, so every point is about as far from
everything else as every other point. The default search only finds about
three-quarters of the true neighbors, but a more thorough search does much
better. Real binary data, such as molecular fingerprints, usually has a lot
more structure than this.

.. code-block:: none

    Jaccard recall: 0.738

.. code-block:: python

    distributions = rng.dirichlet(np.full(64, 0.5), size=20_000).astype(np.float32)
    hellinger_index = rinnd.RINND(distributions, metric="hellinger", random_state=42)
    neighbors, distances = hellinger_index.query(distributions[:100], k=10)

    exact_distances = cdist(np.sqrt(distributions[:100]), np.sqrt(distributions))
    exact = np.argsort(exact_distances, axis=1)[:, :10]
    print(f"Hellinger recall: {recall(neighbors, exact):.3f}")

.. code-block:: none

    Hellinger recall: 0.944

Hellinger distance is, up to a constant factor, the euclidean distance between
the square roots of the distributions, which is how we computed the exact
neighbors. The full list of distances, grouped by the kind of data they suit,
is on the :doc:`front page <index>`.
