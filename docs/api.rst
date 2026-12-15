RINND API Guide
===============

RINND has a single class, :class:`~rinnd.RINND`, which builds an approximate
k-nearest neighbor graph of your data and searches it for the nearest neighbors
of new points.

RINND
-----

.. autoclass:: rinnd.RINND(data, metric='euclidean', n_neighbors=30, n_trees=None, leaf_size=None, max_candidates=None, n_iters=None, delta=0.001, random_state=None, pruning_degree_multiplier=1.5, diversify_alpha=1.0, verbose=False, normalize=False, input_normalized=False, graph_only=False, n_jobs=None, quantization=None, quantization_dims=None, rerank_precision='float32', quantization_clip=None, query_sample=None, query_neighbors=None, progressive_build=None, search_tree_leaf_size=None, diversify_prob=1.0)
   :members: query, query_quantized, query_one, query_one_indices,
             query_one_indices_quantized, prepare, is_prepared, neighbor_graph,
             search_graph, build_stats, storage_info

Module contents
---------------

.. data:: rinnd.named_distances

   A dict whose keys are the names of the distances that can be passed as the
   ``metric`` of :class:`~rinnd.RINND` (along with ``"mips"``, for maximum inner
   product search). Several distances have more than one name, such as
   ``"euclidean"`` and ``"l2"``.

.. autofunction:: rinnd.version

.. autofunction:: rinnd.simd_info
