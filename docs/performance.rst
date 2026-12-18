Performance
===========

How fast is RINND? Since RINND is a port of PyNNDescent, the natural question is
how it compares with PyNNDescent, so that's what we'll look at here: how long
each takes to build an index, and how many queries each can answer at a given
level of accuracy.

As with any benchmarks, these results reflect a particular choice of datasets
and hardware. Different data and different hardware will give somewhat
different numbers, and we'll see that the comparison varies a good deal from
dataset to dataset. Still, the overall picture is clear: RINND builds indexes
about as fast as PyNNDescent, and searches them several times faster.

The benchmarks
--------------

We used four datasets from the `VIBE <https://github.com/vector-index-bench/vibe>`_
benchmark, all modern embedding vectors of various sizes and kinds:

.. list-table::
   :header-rows: 1

   * - Dataset
     - Points
     - Features
     - Distance
     - Description
   * - yahoo-minilm-384
     - 677,305
     - 384
     - cosine
     - Yahoo Answers text, MiniLM embeddings
   * - imagenet-clip-512
     - 1,281,167
     - 512
     - cosine
     - ImageNet images, CLIP embeddings
   * - landmark-dino-768
     - 760,757
     - 768
     - cosine
     - Landmark images, DINOv2 embeddings
   * - yandex-200
     - 1,000,000
     - 200
     - cosine
     - Images searched with text queries, multimodal embeddings

The first three have queries of the same kind as the data; yandex-200 is
*out of distribution*, with text queries against image embeddings, which is a
much harder search problem. Each dataset comes with a thousand test queries and
their exact ten nearest neighbors, so we can measure recall@10: the fraction of
each query's ten true nearest neighbors that a search finds.

We compared RINND 0.5 with PyNNDescent 0.8.0, in the same Python 3.14
environment with numpy 2.5 and numba 0.68. Both used their default parameters
(30 neighbors per point), with cosine distance (normalized data, for RINND) or,
for datasets that are already normalized, the equivalent euclidean distance.
The benchmarks ran on eight cores of an Intel Xeon Platinum 8370C, with eight
threads for both libraries. PyNNDescent compiles its code with numba the first
time it is used, so we compiled everything with a small warm-up run before
timing anything; in a fresh Python session PyNNDescent's first build also
includes that compile time, and RINND's doesn't.

The benchmark script is ``benchmarks/performance_page.py`` in the RINND
repository, and the results it produced are in
``benchmarks/performance_page_results.jsonl``.

Building an index
-----------------

The time to build an index has two parts: constructing the index (mostly
building the k-nearest neighbor graph) and preparing it for searching, which
both libraries do either explicitly with ``prepare()``, or with the first query.

.. image:: images/performance_build.png
   :width: 700
   :alt: Build and prepare times of RINND and PyNNDescent on four datasets

On three of the four datasets the two libraries build indexes in much the same
time. On yahoo-minilm-384 RINND is quite a bit faster, largely because its
``prepare()`` step is: it builds the search graph and search tree in under 3
seconds, against more than 13 for PyNNDescent. imagenet-clip-512 is the
exception, where RINND takes over fifty seconds to PyNNDescent's thirty. The
imagenet data is stored sorted by class, so that similar points have nearby
indices, and RINND's current way of spreading graph updates over threads
balances that kind of data poorly. Shuffling the rows before indexing helps
(with the rows in a random order RINND built this index in 41 seconds), and
better load balancing for such data is being worked on. PyNNDescent 0.8 also
includes some build optimizations that RINND has yet to adopt by default.

Searching
---------

The plots below show the number of queries per second each library can answer,
against recall, for searches with ``epsilon`` from 0.0 to 0.3. Queries were
searched as a batch, spread over the eight threads. Up and to the right is
better; note the logarithmic scale.

.. image:: images/performance_queries.png
   :width: 700
   :alt: Queries per second against recall for RINND and PyNNDescent on four datasets

RINND is faster at every level of recall, on every dataset. At about 90% recall
it answers roughly 1.6 times as many queries per second as PyNNDescent on
imagenet-clip-512, and about three times as many on the others; at 99% recall
it is between three and five times as fast. The gap is widest on the
out-of-distribution yandex-200 queries, where searches have to work the hardest.

Both libraries can also search with quantized ``"sq4"`` codes. Here RINND is
ahead by a smaller margin, 10% to 30% more queries per second at the same
recall, with an important caveat: when these measurements were made RINND
answered a batch of queries to a quantized index one at a time, on a single
thread, so that comparison is of one RINND thread against PyNNDescent's eight.
Quantized batches are now searched in parallel. Answering queries
one at a time, as a search service would, quantization makes RINND's searches
about twice as fast (see :doc:`faster_queries`).

Summary
-------

RINND builds indexes in about the same time as PyNNDescent (except, for now, on
data stored in a meaningful order), with much faster preparation for searching
on some datasets, and no compilation on first use. Its searches are substantially
faster: several times faster at the high levels of recall most applications
need.
