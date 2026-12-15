"""Sparse k-NN at openTSNE's parameters: rinnd (sparse and dense) vs pynndescent.

openTSNE at perplexity 30 needs 90 neighbours: it builds a 15-neighbour graph
with ``n_trees = 5 + round(sqrt(n) / 20)``, ``n_iters = max(5, round(log2 n))``
and ``max_candidates = 60``, then queries every point for 91 neighbours at
epsilon 0.1 and drops each point itself. pynndescent keeps 15 neighbours
internally and reports the point itself in place of the furthest; rinnd's
graph excludes the point itself, so rinnd also builds 15 and the first 14 are
kept, which gives both libraries the same heap width, forest leaf size and
search graph.

Recall@90 is measured on a sample of points against exact neighbours,
computed in blocks of at most ~200 MB: a returned neighbour is a hit when its
exact distance is at most the exact 90th-neighbour distance (so ties count).
pynndescent runs once on a small slice of the data first, so that numba's
compilation (reported as ``first_call_seconds``) is not in its timing.

Usage::

    python benchmarks/sparse_vs_pynndescent.py DATASET [--methods ...] [--repeats N]

with DATASET one of ``mnist`` (euclidean, MNIST 70k as CSR; needs
``--mnist PATH`` to an .npz with ``X`` and ``Q``), ``newsgroups`` (cosine,
20 Newsgroups TF-IDF via scikit-learn) or ``powerlaw-cosine`` /
``powerlaw-euclidean`` (a synthetic sparse count matrix). Results are
printed as JSON lines.
"""

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp

THREADS = 8
SAMPLE = 2000
K = 90
BLOCK_BYTES = 200e6


def load_average():
    return round(os.getloadavg()[0], 2)


def powerlaw_counts(n_rows=200_000, n_cols=20_000, n_types=60, mean_nnz=150, seed=0):
    """A synthetic single-cell-like count matrix: each row is a cell of one of
    `n_types` types; gene popularity follows a power law, each type boosts its
    own set of genes, library sizes are log-normal, values are log1p counts."""
    rng = np.random.default_rng(seed)
    base = 1.0 / np.arange(1, n_cols + 1) ** 1.1
    base = base[rng.permutation(n_cols)]
    profiles = []
    for _ in range(n_types):
        boost = np.ones(n_cols)
        boosted = rng.choice(n_cols, 300, replace=False)
        boost[boosted] = rng.lognormal(2.0, 1.0, 300)
        p = base * boost
        profiles.append(np.cumsum(p / p.sum()))
    types = rng.integers(0, n_types, n_rows)
    sizes = np.maximum(5, rng.lognormal(np.log(mean_nnz * 1.3), 0.5, n_rows).astype(int))
    indptr = np.zeros(n_rows + 1, np.int64)
    indices, values = [], []
    for i in range(n_rows):
        genes = np.searchsorted(profiles[types[i]], rng.random(sizes[i]))
        genes, counts = np.unique(np.minimum(genes, n_cols - 1), return_counts=True)
        indices.append(genes.astype(np.int32))
        values.append(np.log1p(counts).astype(np.float32))
        indptr[i + 1] = indptr[i] + len(genes)
    return sp.csr_matrix((np.concatenate(values), np.concatenate(indices), indptr), shape=(n_rows, n_cols))


def load(name, mnist_path):
    if name == "mnist":
        z = np.load(mnist_path)
        return sp.csr_matrix(np.vstack([z["X"], z["Q"]]).astype(np.float32)), "euclidean"
    if name == "newsgroups":
        from sklearn.datasets import fetch_20newsgroups_vectorized

        return fetch_20newsgroups_vectorized(subset="all").data.astype(np.float32).tocsr(), "cosine"
    if name.startswith("powerlaw-"):
        return powerlaw_counts(), name.split("-", 1)[1]
    raise ValueError(name)


def exact_neighbour_distances(data, sample, metric):
    """Sorted exact distances from each sampled point to every other point
    (itself excluded), the first K + 1 columns, computed in blocks."""
    data = data.astype(np.float64).tocsr()
    n = data.shape[0]
    norms = np.asarray(data.multiply(data).sum(axis=1)).ravel()
    rows_per_block = max(1, int(BLOCK_BYTES // (8 * n)))
    out = np.empty((len(sample), K + 1))
    for start in range(0, len(sample), rows_per_block):
        block = sample[start : start + rows_per_block]
        dots = (data[block] @ data.T).toarray()
        if metric == "euclidean":
            d = np.sqrt(np.maximum(norms[block, None] + norms[None, :] - 2 * dots, 0))
        else:
            denom = np.sqrt(norms[block, None] * norms[None, :])
            with np.errstate(invalid="ignore", divide="ignore"):
                d = np.where(denom > 0, 1 - dots / denom, 1.0)
            d = np.minimum(d, 1.0)  # rinnd's cosine convention
        d[np.arange(len(block)), block] = np.inf
        out[start : start + len(block)] = np.partition(d, K, axis=1)[:, : K + 1]
        out[start : start + len(block)].sort(axis=1)
    return out


def exact_distance_to(data, i, js, metric):
    a = data[i].toarray().astype(np.float64)[0]
    b = data[js].toarray().astype(np.float64)
    if metric == "euclidean":
        return np.sqrt(((b - a) ** 2).sum(axis=1))
    denom = np.linalg.norm(a) * np.linalg.norm(b, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.minimum(np.where(denom > 0, 1 - b @ a / denom, 1.0), 1.0)


def exclude_self(indices):
    """openTSNE's _exclude_self: drop each point itself, else the last column."""
    n = indices.shape[0]
    out = np.empty((n, indices.shape[1] - 1), indices.dtype)
    for i in range(n):
        row = indices[i]
        where = np.flatnonzero(row == i)
        out[i] = np.delete(row, where[0]) if len(where) else row[:-1]
    return out


def recall(data, indices, sample, exact, metric):
    found = exclude_self(indices[sample])
    kth = exact[:, K - 1]
    hits = 0
    for row, i in enumerate(sample):
        js = found[row][found[row] >= 0]
        d = exact_distance_to(data, i, js, metric)
        hits += np.sum(d <= kth[row] * (1 + 1e-5) + 1e-6)
    return hits / (len(sample) * K)


def graph_recall(data, graph, sample, exact, metric, k=14):
    """Recall@k of the k-NN graph (each point itself excluded) on the sample."""
    hits = 0
    for row, i in enumerate(sample):
        js = graph[i][(graph[i] >= 0) & (graph[i] != i)][:k]
        d = exact_distance_to(data, i, js, metric)
        hits += np.sum(d <= exact[row, k - 1] * (1 + 1e-5) + 1e-6)
    return hits / (len(sample) * k)


def openTSNE_params(n):
    return dict(
        n_trees=5 + int(round(n**0.5 / 20)),
        n_iters=max(5, int(round(np.log2(n)))),
        max_candidates=60,
    )


def run_rinnd(data, metric, dense, epsilons):
    """Build once, then query at each epsilon: yields (epsilon, indices,
    build seconds, query seconds)."""
    import rinnd

    x = data.toarray() if dense else data
    started = time.perf_counter()
    index = rinnd.RINND(x, metric=metric, n_neighbors=15, random_state=42, n_jobs=THREADS, **openTSNE_params(data.shape[0]))
    index.prepare()
    build = time.perf_counter() - started
    graph = index.neighbor_graph[0][:, :14]
    for epsilon in epsilons:
        started = time.perf_counter()
        indices, _ = index.query(x, k=K + 1, epsilon=epsilon)
        yield epsilon, indices, graph, build, time.perf_counter() - started


def run_pynndescent(data, metric, epsilons):
    import pynndescent

    started = time.perf_counter()
    index = pynndescent.NNDescent(
        data, metric=metric, n_neighbors=15, random_state=42, n_jobs=THREADS, **openTSNE_params(data.shape[0])
    )
    graph = index.neighbor_graph[0]
    build = time.perf_counter() - started
    for epsilon in epsilons:
        started = time.perf_counter()
        indices, _ = index.query(data, k=K + 1, epsilon=epsilon)
        yield epsilon, indices, graph, build, time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    parser.add_argument("--methods", nargs="+", default=["rinnd-sparse", "pynndescent"])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.1], help="rinnd query epsilons")
    parser.add_argument("--pynndescent-epsilons", type=float, nargs="+", default=[0.1])
    parser.add_argument("--mnist", default=os.path.expanduser("~/Dev/openTSNE/experiments/knn_libs/data/mnist.npz"))
    args = parser.parse_args()

    os.environ.setdefault("NUMBA_NUM_THREADS", str(THREADS))
    data, metric = load(args.dataset, args.mnist)
    n = data.shape[0]
    print(json.dumps(dict(dataset=args.dataset, metric=metric, shape=list(data.shape), nnz=int(data.nnz))), flush=True)
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(n, SAMPLE, replace=False))
    started = time.perf_counter()
    exact = exact_neighbour_distances(data, sample, metric)
    print(json.dumps(dict(exact_seconds=round(time.perf_counter() - started, 1))), flush=True)

    if "pynndescent" in args.methods:
        started = time.perf_counter()
        list(run_pynndescent(data[:2000], metric, [0.1]))
        print(json.dumps(dict(method="pynndescent", first_call_seconds=round(time.perf_counter() - started, 2))), flush=True)

    for repeat in range(args.repeats):
        for method in args.methods:
            load_before = load_average()
            if method == "pynndescent":
                runs = run_pynndescent(data, metric, args.pynndescent_epsilons)
            else:
                runs = run_rinnd(data, metric, method == "rinnd-dense", args.epsilons)
            for epsilon, indices, graph, build, query in runs:
                result = dict(
                    dataset=args.dataset,
                    method=method,
                    repeat=repeat,
                    epsilon=epsilon,
                    build_seconds=round(build, 2),
                    query_seconds=round(query, 2),
                    total_seconds=round(build + query, 2),
                    recall_at_90=round(float(recall(data, indices, sample, exact, metric)), 4),
                    graph_recall_at_14=round(float(graph_recall(data, graph, sample, exact, metric)), 4),
                    missing=int(np.sum(indices < 0)),
                    load_before=load_before,
                    load_after=load_average(),
                )
                print(json.dumps(result), flush=True)
                load_before = load_average()


if __name__ == "__main__":
    main()
