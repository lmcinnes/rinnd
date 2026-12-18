.. image:: rinnd_logo.png
  :width: 600
  :align: center
  :alt: RINND Logo

RINND: Rust Implementation of Nearest Neighbor Descent
======================================================

RINND is a library for fast approximate nearest neighbor search, written in Rust
with a Python interface. It builds approximate k-nearest neighbor graphs, and
search indexes for finding the nearest neighbors of new points, using Nearest
Neighbor Descent, as described in the paper:

Dong, Wei, Charikar Moses, and Kai Li.
*"Efficient k-nearest neighbor graph construction for generic similarity
measures."*
Proceedings of the 20th international conference on World wide web. ACM, 2011.

RINND is a port of `PyNNDescent <https://pynndescent.readthedocs.io>`_, and
follows its approach closely: random projection trees to initialize the graph,
nearest neighbor descent to refine it, and a diversified graph and search tree
for searching. It adds quantized searches with 8-bit and 4-bit codes, progressive
builds that use 8-bit codes for the early stages of high dimensional builds, and
indexes that adapt to a sample of the queries they will see.

Why use RINND?
--------------

RINND provides fast approximate nearest neighbor search. At the same accuracy it
answers several times as many queries per second as PyNNDescent, and it builds
indexes in about the same time. It is compiled ahead of time, with hand-tuned
SIMD distance computations, so there is no waiting for code to compile, and the
first index you build is as fast as the hundredth.

.. image:: images/performance_queries.png
    :width: 700
    :alt: Queries per second against recall for RINND and PyNNDescent on four VIBE datasets

See the :doc:`performance` page for the details of these benchmarks.

It is easy to use: hand it a numpy array, and query it with another.

.. code-block:: python

    import rinnd

    index = rinnd.RINND(data)
    neighbors, distances = index.query(queries, k=10)

It also supports a good selection of distances out of the box 
(note that many of these are slower than the heavily optimized SIMD 
distances for euclidean, cosine, dot and mips):

**Minkowski style metrics**

- euclidean (l2)
- sqeuclidean (squared_euclidean)
- manhattan (l1, taxicab)
- chebyshev (linfinity, linf)

**Miscellaneous spatial metrics**

- canberra
- braycurtis

**Angular and correlation metrics**

- cosine
- dot
- inner_product (ip)
- mips (maximum inner product search on unnormalized data)
- correlation
- true_angular
- tsss

**Probability metrics**

- hellinger
- jensen_shannon
- symmetric_kl

**Metrics for binary data**

- hamming
- jaccard
- dice
- matching
- kulsinski
- rogerstanimoto
- russellrao
- sokalmichener
- sokalsneath
- yule

Installing
----------

RINND requires Python 3.11 or later, and numpy. The easiest way to install it is
with pip:

.. code-block:: bash

    pip install rinnd

Wheels are available for Linux, macOS and Windows. On other platforms pip builds RINND
from source, which needs a Rust toolchain (from `rustup <https://rustup.rs>`_).

.. _installing-from-source:

Building for your CPU
~~~~~~~~~~~~~~~~~~~~~

The wheels on PyPI are built to run on any CPU of their architecture (on x86-64
RINND detects AVX2 and AVX-512 support when it runs, and uses them for its
distance computations; on ARM it uses NEON). For
the last bit of speed you can instead compile RINND from source for your own
CPU, so that the compiler can use every instruction your CPU has throughout.
You'll need a Rust toolchain (from `rustup <https://rustup.rs>`_); then

.. code-block:: bash

    RUSTFLAGS="-C target-cpu=native" pip install --no-binary rinnd rinnd

The ``--no-binary rinnd`` option makes pip build RINND from its source
distribution rather than installing a wheel, and ``RUSTFLAGS`` tells the Rust
compiler to target the CPU it is running on. The resulting build only runs on
CPUs that support the same instructions, so don't copy it to other machines.
You can check which instruction sets RINND found with ``rinnd.simd_info()``.

.. toctree::
   :maxdepth: 2
   :caption: User Guide / Tutorial:

   how_to_use_rinnd
   rinnd_metrics
   knn_graphs
   faster_queries
   query_adaptation
   sparse_data
   saving_indexes

.. toctree::
   :maxdepth: 2
   :caption: Background

   how_rinnd_works
   performance
   coming_from_pynndescent
   faq

.. toctree::
   :caption: API Reference:

   api

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
