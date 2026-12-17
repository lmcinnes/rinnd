Coming from PyNNDescent
=======================

RINND began life as a port of `PyNNDescent <https://pynndescent.readthedocs.io>`_
to Rust, and it implements the same algorithms: an approximate k-nearest neighbor
graph built by nearest neighbor descent, initialized from random projection
trees, then pruned into a search graph that queries explore greedily. If you
already use PyNNDescent most of what you know carries straight over, and
switching is often just a matter of changing an import. This page covers what
stays the same, what is different, and what RINND doesn't (yet) do.

What stays the same
-------------------

The ``RINND`` class plays the role of PyNNDescent's ``NNDescent``: you hand it
your data and it builds the index; ``query()`` finds the nearest neighbors of
new points; ``prepare()`` builds the search structures ahead of time; and
``neighbor_graph`` gives you the k-nearest neighbor graph of the data.

.. code-block:: python

    # PyNNDescent
    from pynndescent import NNDescent
    index = NNDescent(data, metric="euclidean", n_neighbors=30)
    indices, distances = index.query(queries, k=10, epsilon=0.1)

    # RINND
    from rinnd import RINND
    index = RINND(data, metric="euclidean", n_neighbors=30)
    indices, distances = index.query(queries, k=10, epsilon=0.1)

Most parameters keep their names and meanings:

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - PyNNDescent
     - RINND
     - Notes
   * - ``NNDescent(data, ...)``
     - ``RINND(data, ...)``
     - ``data`` is a dense float32 array or a scipy sparse matrix.
   * - ``metric``
     - ``metric``
     - Named distances only; see below.
   * - ``n_neighbors``, ``n_trees``, ``leaf_size``, ``max_candidates``,
       ``n_iters``, ``delta``
     - the same
     - The same meanings; most of the defaults match PyNNDescent's.
   * - ``pruning_degree_multiplier``, ``diversify_alpha``
     - the same
     - ``diversify_alpha`` must be at least 1.
   * - ``diversify_prob``
     - ``diversify_prob``
     - Accepted, but prefer ``diversify_alpha``; see below.
   * - ``search_tree_leaf_size``
     - ``search_tree_leaf_size``
     - RINND uses a single search tree; the default is 48 for dense data
       (PyNNDescent's is 30).
   * - ``random_state``
     - ``random_state``
     - An integer seed (or ``None``).
   * - ``n_jobs``, ``verbose``
     - the same
     - ``n_jobs=-1`` uses all cores.
   * - ``quantization``, ``quantization_dims``, ``rerank_precision``
     - the same
     - RINND supports ``"sq8"`` and ``"sq4"`` quantization.
   * - ``progressive_build``
     - ``progressive_build``
     - The same ``"auto"``, ``True`` and ``False``, and ``"sq4"``. RINND's
       ``"auto"`` uses it at any number of features.
   * - ``query(q, k, epsilon)``
     - ``query(q, k, epsilon)``
     - Always returns indices and distances.
   * - ``query(q, ..., candidate_width, rerank_width)``
     - ``query_quantized(q, ..., candidate_width, rerank_width)``
     - See below.
   * - ``query_indices(q, ...)``
     - ``query_one_indices(q, ...)``
     - RINND's version takes a single query point.
   * - ``prepare(query_sample=..., query_neighbors=...)``
     - ``RINND(data, query_sample=..., query_neighbors=...)``
     - The query sample is given when the index is built.

Sparse data and pickling work as they do in PyNNDescent: ``data`` can be a
scipy sparse matrix (see :doc:`sparse_data`), and indexes can be saved and
loaded with ``pickle`` (see :doc:`saving_indexes`). As in PyNNDescent, the
parameters an index was built with are available as attributes, such as
``index.n_neighbors`` and ``index.metric``.

What is different
-----------------

The k-nearest neighbor graph doesn't include the points themselves
    PyNNDescent's ``neighbor_graph`` lists each point as its own nearest
    neighbor, at distance zero, followed by its ``n_neighbors - 1`` nearest
    other points. RINND's lists the ``n_neighbors`` nearest *other* points. If
    you pass the graph to code that expects the PyNNDescent layout, with each
    point first, prepend the points themselves:

    .. code-block:: python

        indices, distances = index.neighbor_graph
        n = indices.shape[0]
        indices = np.hstack([np.arange(n, dtype=indices.dtype)[:, None], indices])
        distances = np.hstack([np.zeros((n, 1), dtype=distances.dtype), distances])

    (and build with ``n_neighbors`` one smaller if you want the same total
    number of columns).

Distances are given by name
    ``metric`` must be one of the names in ``rinnd.named_distances`` (or
    ``"mips"``). RINND covers the commonly used distances of PyNNDescent, but
    it can't use custom distance functions, and has no ``metric_kwds``, so
    distances with parameters, such as minkowski or mahalanobis, aren't
    available.

Quantized searches have their own method
    With PyNNDescent you pass ``candidate_width`` and ``rerank_width`` to
    ``query()``. With RINND you call ``query_quantized()`` (or
    ``query_one_indices_quantized()`` for a single query). Note that
    ``query_quantized()`` only reranks with exact distances if you give it a
    ``rerank_width``; ``query()`` on a quantized index always reranks.

Query samples are given at build time
    PyNNDescent adapts an index to a sample of its queries in ``prepare()``;
    RINND takes ``query_sample`` and ``query_neighbors`` as arguments to the
    constructor.

``diversify_prob`` is kept for compatibility
    It works as in PyNNDescent, keeping some of the edges that diversification
    would prune, but the random choices it makes aren't controlled by
    ``random_state``. ``diversify_alpha`` keeps more edges deterministically,
    and is the better choice.

Results are close, not identical
    RINND makes different random choices than PyNNDescent, and has a number of
    refinements of its own, so the same parameters on the same data give
    graphs and query results of very similar quality, but not the same
    graphs.

What RINND doesn't do
---------------------

Some of PyNNDescent's features aren't available in RINND:

* Custom distance functions, and distances with parameters (``metric_kwds``).
* The scikit-learn ``PyNNDescentTransformer``.
* Updating an index with new data (``update()``).
* Quantization other than ``"sq8"`` and ``"sq4"`` (PyNNDescent also has
  ``"int8"``, ``"binary"``, ``"uint8"`` and ``"uint4"``).
* Initializing from an existing graph (``init_graph``), and the ``low_memory``,
  ``compressed`` and ``tree_init`` options.

If you need one of these, PyNNDescent remains a good choice. Otherwise RINND
gives you much the same results, searched several times faster; see the
:doc:`performance` page for the details.
