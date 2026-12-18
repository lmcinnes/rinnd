Saving and loading indexes
==========================

Building an index for a large dataset can take a while, and you won't want to
do it every time your program starts. RINND indexes work with Python's
``pickle`` module, so you can build an index once, save it to a file, and load
it wherever and whenever you need it.

Pickling an index
-----------------

Let's build a small index to work with.

.. code-block:: python

    import copy
    import pickle

    import numpy as np
    import rinnd

    rng = np.random.default_rng(42)
    data = rng.normal(size=(50_000, 64)).astype(np.float32)
    queries = rng.normal(size=(100, 64)).astype(np.float32)

    index = rinnd.RINND(data, n_neighbors=15, random_state=42)

Saving it is just a matter of pickling it to a file, and loading it of
unpickling it again.

.. code-block:: python

    with open("index.pkl", "wb") as f:
        pickle.dump(index, f)

    with open("index.pkl", "rb") as f:
        loaded = pickle.load(f)

The pickle holds the data and everything needed for searching, so the loaded
index doesn't have to rebuild anything: it can answer queries straight away,
and it gives exactly the results the original would.

.. code-block:: python

    indices, distances = index.query(queries, k=10)
    loaded_indices, loaded_distances = loaded.query(queries, k=10)
    np.array_equal(indices, loaded_indices), np.array_equal(distances, loaded_distances)

.. code-block:: none

    (True, True)

Pickling an index prepares it for searching first (see ``prepare()``), if that
hasn't happened yet, so that the work isn't repeated every time the index is
loaded.

.. code-block:: python

    loaded.is_prepared

.. code-block:: none

    True

Every kind of index can be pickled: quantized indexes, ``metric="mips"``
indexes, indexes adapted to a query sample, indexes of sparse data, and
``graph_only`` indexes (which keep their graph, and still can't be queried).
``copy.deepcopy`` works too.

.. code-block:: python

    duplicate = copy.deepcopy(index)
    np.array_equal(duplicate.query(queries, k=10)[0], indices)

.. code-block:: none

    True

What the pickle remembers
-------------------------

Besides the data and the search structures, an index remembers the arguments
it was built with, and these are available as attributes, as they are in
PyNNDescent. A loaded index has them too, which is handy when you've forgotten
how an index you saved last month was built.

.. code-block:: python

    loaded.metric, loaded.n_neighbors, loaded.n_trees, loaded.random_state

.. code-block:: none

    ('euclidean', 15, 9, 42)

Where you left ``n_trees`` or ``n_iters`` to their defaults, the attribute holds
the value the build actually used. The thread setting (``n_jobs``) is saved as
well.

Moving between machines and versions
------------------------------------

A pickled index isn't tied to the machine that made it. RINND chooses its
distance code for the CPU it finds itself on when an index is loaded, so you
can build an index on a large x86 server and load it on an ARM laptop.

Pickles are also designed to keep working as RINND changes. Newer releases of
RINND read the pickles of older ones, filling in defaults for anything that
has been added since. If a change ever makes that impossible, loading an old
pickle raises an error that names the version of RINND that wrote it, and the
index will need to be rebuilt. As with any pickle, only load files that you
trust.

A note on memory
----------------

Pickling copies the whole index into a single ``bytes`` object before it is
written out, so for a moment you need about twice the memory the index itself
takes. For a very large index, make sure there is room. If all you need to keep
is the k-nearest neighbor graph, saving the two arrays of ``neighbor_graph``
with ``numpy.save`` is a lighter alternative.
