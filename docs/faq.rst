Frequently Asked Questions
==========================

What kind of data can RINND index?
----------------------------------

Dense two dimensional numpy arrays of 32-bit floats (``float32``), one row per
point, and scipy sparse matrices. Dense arrays of other types, including
``float64``, raise a ``TypeError``, so convert them first:

.. code-block:: python

    index = rinnd.RINND(data.astype(np.float32))

The same goes for queries. Sparse matrices of any format and type are
converted for you; see :doc:`sparse_data` for what sparse indexes support.

Why is the first query so slow?
-------------------------------

The first query builds the structures used for searching (the search graph and
search tree) if they haven't been built yet. Call ``prepare()`` after building
the index to do that work up front, for instance before you start timing
queries or serving requests. Indexes with quantization are prepared as part of
the build.

How much memory does an index use?
----------------------------------

RINND copies your data when it builds an index, so you can free or modify the
original array afterwards. A searchable index keeps the data (four bytes per
feature per point) plus the search graph; ``storage_info()`` gives the details.
Quantized indexes keep their codes *as well as* the full precision data, which
is needed to rerank candidates, so they use somewhat more memory, not less.

If you only need the k-nearest neighbor graph, build with ``graph_only=True``:
RINND then keeps just the graph, and none of the data.

How do I control the number of threads?
---------------------------------------

Pass ``n_jobs`` to use a given number of threads for an index's build,
preparation and queries (``n_jobs=-1`` uses all cores). Otherwise RINND uses a
global pool of threads, one per core by default, whose size you can set with
the ``RAYON_NUM_THREADS`` environment variable before importing ``rinnd``. If you
are running RINND alongside other multithreaded code, or in several processes
at once, limiting the threads avoids them competing for the same cores.

Batches of queries to an ordinary index are spread over the threads; quantized
indexes currently answer the queries of a batch one at a time, on a single
thread.

How do I get reproducible results?
----------------------------------

Set ``random_state`` to an integer. Builds with the same data, parameters,
``random_state`` *and number of threads* give identical indexes, and identical
query results. Changing the number of threads changes the order in which some
work is done, so the graph will be of the same quality but not exactly the
same.

How can I get more accurate results?
------------------------------------

Roughly in order of cost:

1. Search harder: increase ``epsilon`` in ``query()``, or the
   ``candidate_width`` in ``query_quantized()``.
2. Use a larger ``n_neighbors`` when building the index.
3. Keep more edges in the search graph, with a larger
   ``pruning_degree_multiplier`` or a ``diversify_alpha`` above 1.
4. If your queries look different from your data (text queries against image
   embeddings, for example), give the index a sample of queries with
   ``query_sample`` and ``query_neighbors``.

How do I know my CPU's SIMD instructions are being used?
--------------------------------------------------------

``rinnd.simd_info()`` lists the instruction sets RINND found on your CPU, and
RINND picks the fastest available distance code when it runs (AVX2 and AVX-512
on x86-64, NEON on ARM). The wheels on PyPI are built to run on any CPU of
their architecture, though, and building RINND from source
for your own CPU (see :ref:`installing-from-source`) lets the compiler use your
CPU's instructions everywhere, not just in the distance code, which can make it
a little faster still.

Can I save an index?
--------------------

Yes, with ``pickle``:

.. code-block:: python

    import pickle

    with open("index.pkl", "wb") as f:
        pickle.dump(index, f)

A loaded index answers queries straight away, without rebuilding anything.
See :doc:`saving_indexes` for the details. If all you need is the k-nearest
neighbor graph you can also save the arrays from ``neighbor_graph`` with
``numpy.save``.

What about the other build parameters?
--------------------------------------

``n_trees``, ``leaf_size``, ``max_candidates``, ``n_iters`` and ``delta``
control the details of building the k-nearest neighbor graph: the number and
leaf size of the random projection trees used to initialize it, how many
candidates each nearest neighbor descent iteration considers, and when the
iterations stop. The defaults work well, and you will rarely need to change
them.
