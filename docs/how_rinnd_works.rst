How RINND works
===============

RINND uses the same algorithms as PyNNDescent, and PyNNDescent's
`How PyNNDescent works <https://pynndescent.readthedocs.io/en/latest/how_pynndescent_works.html>`_
page explains them in detail, with pictures. Here we give a short tour of the
steps RINND goes through, and point out where it does things a little
differently.

Building the k-nearest neighbor graph
-------------------------------------

Creating a ``RINND`` index first builds an approximate k-nearest neighbor graph
of the data, in three steps.

**Random projection trees.** A random projection tree repeatedly splits the data
in two with a randomly chosen hyperplane, until each piece (a *leaf*) holds only
a few dozen points. Points that end up in the same leaf tend to be close to each
other. RINND builds a small forest of these trees, all at once and level by
level, which keeps the work parallel and cache friendly. In a progressive
build (see below) the splits are computed with the build's 8-bit codes of the
data, which is much faster and makes little difference to the leaves.

**The leaf join.** Every pair of points in each leaf gets compared, and each
point's closest few become its initial neighbors. This gives a rough, but not
bad, starting graph.

**Nearest neighbor descent.** The key idea of nearest neighbor descent, due to
Dong, Charikar and Li, is that a neighbor of a neighbor is likely to be a
neighbor too. Each iteration takes, for every point, a sample of its neighbors
(including the points that have it as a neighbor) and compares them with each
other, updating any graph entries that find a closer neighbor. Only pairs
involving neighbors that are *new* since the last iteration are compared, so
the iterations get cheaper as the graph settles down, and the process stops once
an iteration changes very little.

With euclidean or (normalized) cosine distance RINND makes a *progressive*
build: the leaf
join and the first few iterations use 8-bit codes of the data, with a slightly
wider graph to allow for the approximate distances. Once that graph has
settled, every neighbor is re-scored with exact distances, and the last
iterations run on the full precision data. The resulting graph is about as
accurate as a build that used exact distances throughout, in much less time.

Building the search index
-------------------------

Preparing an index for searching (with ``prepare()``, or on the first query)
adds two more structures.

**The search graph.** A k-nearest neighbor graph is a good map of the data, but
not the best map for searching. Following PyNNDescent, RINND *diversifies* it:
an edge from a point to a neighbor is dropped if another, closer neighbor of the
point is closer still to that neighbor, since a search can get there by way of
the closer point. The reverse of each edge is then added, so searches can move
in both directions, and each point keeps at most ``pruning_degree_multiplier *
n_neighbors`` of its shortest edges.

**The search tree.** A search starts from a handful of points near the query,
found with a tree. RINND builds this tree from the k-nearest neighbor graph, as
PyNNDescent does, splitting each node of the tree with the hyperplane between
two of its *hub* points, the points that appear in the most neighbor lists.
Unlike PyNNDescent, RINND never pairs two identical hubs, and a point lying
exactly on a hyperplane goes to the side a search would send it, so a query for
any indexed point, duplicates included, starts in that point's leaf. The
points are then renumbered in the order of the tree's leaves, so that points
near each other in the data are near each other in memory too.

Searching
---------

A search keeps a list of the best candidates it has found so far, starting
from the points in the query's leaf of the search tree. It repeatedly takes the
closest candidate it hasn't yet explored and computes the distances from the
query to that candidate's neighbors in the search graph, adding any that are
close enough to the list. "Close enough" means not much farther than the
current k-th best candidate: within a margin of it that grows with ``epsilon``.
That is why larger values of ``epsilon`` make for more thorough searches. When there is nothing close enough
left to explore, the search stops and returns its ``k`` best candidates.

With quantization the search runs the same way, but computes distances from
8-bit or 4-bit codes of the data, keeping ``candidate_width`` candidates. The
best of these are then reranked with their exact distances.

What Rust brings
----------------

PyNNDescent compiles its routines with numba the first time they are used.
RINND is compiled ahead of time, so there is no wait for compilation, and the
first index you build is as fast as the rest. Being written in Rust also makes it
easier to hand-tune the parts that matter most: distance computations use SIMD
instructions (AVX2 and AVX-512 on x86 processors, including AVX-512 VNNI integer
instructions for quantized data where available, and NEON on ARM processors),
often computing a query's
distance to four points at once; graph updates are applied in parallel without
locks, with each thread responsible for its own set of points; and the memory
layout of the graphs and data is arranged so that the parts used together are
stored together.
