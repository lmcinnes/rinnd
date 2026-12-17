Working with sparse data
========================

Not all data comes as a dense array. Bag-of-words and TF-IDF representations of
text, user by item interaction matrices, and one-hot encoded categorical data
all have a great many features, of which each point uses only a handful. Such
data is stored as a sparse matrix, which keeps just the nonzero entries, and
converting it to a dense array would often need more memory than you have.
RINND can index sparse data directly. Let's see how.

Building an index
-----------------

We'll make some data shaped like a collection of documents: twenty thousand
of them, over a vocabulary of fifty thousand words. Each document has sixty
words, half of them common words that turn up everywhere, and half drawn from
the vocabulary of one of a hundred topics. We count the words, and weight the
counts with TF-IDF, as is usual for text.

.. code-block:: python

    import numpy as np
    import scipy.sparse
    import rinnd
    from sklearn.feature_extraction.text import TfidfTransformer

    rng = np.random.default_rng(42)
    n_documents, n_words, n_topics, length = 20_000, 50_000, 100, 60

    vocabularies = rng.integers(0, n_words, size=(n_topics, 1000))
    topics = rng.integers(0, n_topics, size=n_documents)
    topic_words = vocabularies[
        topics[:, None], rng.integers(0, 1000, size=(n_documents, length // 2))
    ]
    common_words = np.minimum(rng.zipf(1.3, size=(n_documents, length // 2)), n_words) - 1
    words = np.hstack([topic_words, common_words])

    counts = scipy.sparse.csr_matrix(
        (
            np.ones(words.size, dtype=np.float32),
            (np.repeat(np.arange(n_documents), length), words.ravel()),
        ),
        shape=(n_documents, n_words),
    )
    data = TfidfTransformer().fit_transform(counts).astype(np.float32)
    data

.. code-block:: none

    <Compressed Sparse Row sparse matrix of dtype 'float32'
    	with 951444 stored elements and shape (20000, 50000)>

Stored densely this would take four gigabytes; as a sparse matrix it takes
about eight megabytes. Handing it to RINND is no different from handing over a
dense array. Cosine distance is the usual choice for data like this.

.. code-block:: python

    index = rinnd.RINND(data, metric="cosine", n_neighbors=15)

Any scipy sparse matrix or array will do (CSR, CSC, COO and so on), with any
numeric type. RINND makes its own copy in the form it needs, so your matrix is
left exactly as it was. Scipy is only needed if you use sparse data; RINND
doesn't otherwise depend on it.

Queries can be sparse too, and the results look just as they do for a dense
index. Let's search for the neighbors of the first five documents.

.. code-block:: python

    indices, distances = index.query(data[:5], k=5)
    indices

.. code-block:: none

    array([[    0, 14351, 15969,  6180,  8695],
           [    1,   585,  9261,   333,  5441],
           [    2, 18292,  8266,  1464, 10847],
           [    3,  8063,  3412,  7582,  7352],
           [    4, 13184, 16358, 17484,   112]], dtype=int32)

Each row is its own nearest neighbor, as we'd hope. The k-nearest neighbor
graph is available in the usual way, and ``graph_only=True`` builds nothing
else. Do the neighbors make sense? We know which topic each document came
from, so we can check how often a document's neighbors share its topic.

.. code-block:: python

    graph_indices, graph_distances = index.neighbor_graph
    np.mean(topics[graph_indices] == topics[:, None])

.. code-block:: none

    np.float64(0.9750133333333333)

Nearly all of them do.

A sparse index will also accept dense queries, converting them for you. The
reverse isn't true: a dense index raises a ``TypeError`` if you give it sparse
queries.

Are the distances the same?
---------------------------

Yes. A sparse index computes the same distances as a dense index would on the
same data written out in full. We can check on a smaller dataset that we can
afford to convert, computing the cosine distances between each point and its
neighbors in the graph from the dense array.

.. code-block:: python

    small = scipy.sparse.random(
        2000, 500, density=0.05, format="csr", dtype=np.float32, random_state=rng
    )
    small_index = rinnd.RINND(small, metric="cosine", n_neighbors=10)
    neighbors, sparse_distances = small_index.neighbor_graph

    dense = small.toarray()
    unit = dense / np.linalg.norm(dense, axis=1, keepdims=True)
    dense_distances = 1.0 - np.einsum("ij,ikj->ik", unit, unit[neighbors])
    np.allclose(sparse_distances, dense_distances, atol=1e-5)

.. code-block:: none

    True

What sparse indexes support
---------------------------

Most of RINND's distances work with sparse data:

* euclidean (or l2), sqeuclidean, manhattan and chebyshev
* canberra and braycurtis
* cosine, correlation and inner_product
* hellinger, jensen-shannon and symmetric-kl
* the distances for binary data: hamming, jaccard, matching, dice, kulsinski,
  rogerstanimoto, russellrao, sokalmichener, sokalsneath and yule

Any other ``metric`` raises a ``ValueError``. The binary distances treat every
nonzero entry as set.

The parameters that shape the graph and the search all work as usual:
``n_neighbors``, ``n_trees``, ``leaf_size``, ``max_candidates``, ``n_iters``,
``delta``, ``pruning_degree_multiplier``, ``diversify_alpha``,
``search_tree_leaf_size``, ``random_state`` and ``n_jobs``, as does
``graph_only``. Sparse indexes can be pickled too (see :doc:`saving_indexes`).

Some of RINND's features need the data laid out densely, and aren't available
for sparse data: quantization, ``normalize``, query samples and progressive
builds. Asking for one of them raises a ``ValueError``.

How sparse searches differ
--------------------------

Sparse indexes follow PyNNDescent's treatment of sparse data closely, which
leads to a couple of differences from dense indexes that are worth knowing
about.

The ``epsilon`` of a query is interpreted a little differently. A sparse
search keeps exploring while candidates are within ``(1 + epsilon)`` times the
distance of the current k-th best, where a dense search measures its margin
from the closest point found. The effect is the same, in that larger values
search harder, but the same ``epsilon`` won't give the same recall for sparse
and dense data, so tune it separately.

The search tree's leaves hold 30 points by default (as in PyNNDescent), rather
than the 48 of dense indexes.

Finally, if your data falls into groups that share no features at all, a
query can occasionally start its search in the wrong group. The random
projection trees split the data with hyperplanes between pairs of points, and
a row that shares no features with either point lies exactly on the
hyperplane, so the tree has to pick a side for it at random. PyNNDescent
behaves the same way. A larger ``epsilon`` or ``n_neighbors`` helps.
