<p align="center">
  <img src="https://raw.githubusercontent.com/lmcinnes/rinnd/main/docs/rinnd_logo.png" width="600" alt="RINND Logo">
</p>

# RINND

RINND (Rust Implementation of Nearest Neighbor Descent) is a library for fast
approximate nearest neighbor search, written in Rust with a Python interface. It
provides an implementation of Nearest Neighbor Descent for k-neighbor-graph
construction and approximate nearest neighbor search, as per the paper:

Dong, Wei, Charikar Moses, and Kai Li.
*"Efficient k-nearest neighbor graph construction for generic similarity
measures."*
Proceedings of the 20th international conference on World wide web. ACM, 2011.

RINND is an AI enabled port and optimization of
[PyNNDescent](https://github.com/lmcinnes/pynndescent), designed to take
advantage of the benefits that a compiled Rust backend can offer. Like
PyNNDescent it initializes the graph with random projection trees, and
diversifies it for searching, pruning the longest edges of triangles in the
graph. It adds quantized searches with 8-bit and 4-bit codes, progressive builds
that use 8-bit codes for the early stages of high dimensional builds, and
indexes that adapt to a sample of the queries they will see.

The experimental [out-of-core module, `rinnd.ooc`](https://github.com/lmcinnes/rinnd/blob/main/crates/rinnd-ooc/README.md)
(the `rinnd-ooc` crate) supports resumable out-of-core builds, PyNNDescent graph import and
[distributed builds with Dask or Ray](https://github.com/lmcinnes/rinnd/blob/main/crates/rinnd-ooc/README.md#build-from-dask-or-ray).
It accepts local FP32 data and [Zarr, HDF5, Arrow, Parquet and Lance inputs](https://github.com/lmcinnes/rinnd/blob/main/crates/rinnd-ooc/README.md#stage-a-local-row-source).

Search a global graph with SQ4, SQ8 or [product quantization](https://github.com/lmcinnes/rinnd/blob/main/crates/rinnd-ooc/README.md#product-quantization)
and optional [paged 64-bit neighbors](https://github.com/lmcinnes/rinnd/blob/main/crates/rinnd-ooc/README.md#paged-global-csr).
Alternatively, [search the shards directly](https://github.com/lmcinnes/rinnd/blob/main/crates/rinnd-ooc/README.md#search-retained-shards)
and skip the global merge. Both paths support concurrent FP32 reranking,
lazy opening and [service prewarming](https://github.com/lmcinnes/rinnd/blob/main/crates/rinnd-ooc/README.md#prewarm-search-files).
See the [CCNews benchmarks](https://github.com/lmcinnes/rinnd/blob/main/benchmarks/README.md#out-of-core-search-on-ccnews)
for recall, latency and memory tradeoffs.

## Why use RINND?

RINND provides fast approximate nearest neighbor queries. On modern embedding
datasets from the [VIBE](https://github.com/vector-index-bench/vibe) benchmark it
answers several times as many queries per second as PyNNDescent at the same
accuracy, and builds indexes in about the same time:

<p align="center">
  <img src="https://raw.githubusercontent.com/lmcinnes/rinnd/main/docs/images/performance_queries.png" width="800" alt="Queries per second against recall for RINND and PyNNDescent on four VIBE datasets">
</p>

It is compiled ahead of time, with hand-tuned SIMD distance computations (AVX2
and AVX-512 on x86-64, NEON on AArch64, chosen at run time), so there is no
waiting for code to compile. It supports a wide variety of distance metrics:

**Minkowski style metrics**

- euclidean
- sqeuclidean
- manhattan
- chebyshev

**Miscellaneous spatial metrics**

- canberra
- braycurtis

**Angular and correlation metrics**

- cosine
- dot
- inner_product
- mips (maximum inner product search on unnormalized data)
- correlation
- tsss
- true_angular

**Probability metrics**

- hellinger
- jensen_shannon
- symmetric_kl

**Metrics for binary data**

- hamming
- jaccard
- dice
- matching
- russellrao
- kulsinski
- rogerstanimoto
- sokalmichener
- sokalsneath
- yule

## How to use RINND

RINND aims to have a very simple interface. In practice there are only two
operations: index construction, and querying an index for nearest neighbors.

To build a new search index on some training data `data` (a numpy array of
`float32`) you can do something like

```python
from rinnd import RINND
index = RINND(data)
```

To search the index for the 15 nearest neighbors of a test data set
`query_data` you can do something like

```python
indices, distances = index.query(query_data, k=15)
```

and that is pretty much all there is to it. If all you need is the approximate
k-nearest neighbor graph of the data itself, it is available as
`index.neighbor_graph`, and `RINND(data, graph_only=True)` builds just the graph.

For faster searches, build the index with quantization:

```python
index = RINND(data, quantization="sq4")
indices, distances = index.query_quantized(query_data, k=15, candidate_width=60, rerank_width=60)
```

If the queries come from a different distribution than the data (text queries
against image embeddings, for example) and you have a sample of them, along with
the indices of their nearest neighbors in `data`, the index can adapt to them:

```python
index = RINND(data, query_sample=sample_queries, query_neighbors=sample_neighbors)
```

The data can also be a scipy sparse matrix, and an index can be saved and
loaded with `pickle`:

```python
import pickle
import scipy.sparse

sparse_data = scipy.sparse.random(10000, 50000, density=0.001, format="csr")
index = RINND(sparse_data, metric="cosine")
index = pickle.loads(pickle.dumps(index))
```

You can find much more in the [documentation](https://rinnd.readthedocs.io), including tutorials on
distances, building k-nearest neighbor graphs, quantization,
out-of-distribution queries, sparse data and saving indexes, and a guide for
those coming from PyNNDescent.

## Installing

RINND requires Python 3.11 or later and numpy. The easiest way to install it is
via pip:

```bash
pip install rinnd
```

Wheels are available for Linux, macOS and Windows; on other platforms pip builds RINND
from source, which needs a Rust toolchain (from [rustup](https://rustup.rs)). To
compile RINND for your own CPU, so that the compiler can use every instruction it
supports:

```bash
RUSTFLAGS="-C target-cpu=native" pip install --no-binary rinnd rinnd
```

To build and install from a checkout of this repository:

```bash
git clone https://github.com/lmcinnes/rinnd
cd rinnd
pip install ./crates/rinnd
```

## Using RINND from Rust

The core library is available as the `rinnd-core` crate:

```toml
[dependencies]
rinnd-core = "0.5.4"
```

```rust
use rinnd_core::index::NNDescentBuilder;

let data: Vec<f32> = /* your data, n_points * dim values */;
let index = NNDescentBuilder::new(&data, n_points, dim)
    .n_neighbors(15)
    .build_euclidean();

let (indices, distances) = index.query(&query_data, n_queries, k, epsilon);
```

## Help and Support

This project is still young. Please
[open an issue](https://github.com/lmcinnes/rinnd/issues/new) and I will try to
provide any help and guidance that I can. Please also check the docstrings,
which describe the parameters.

Notes on building and testing RINND, the Cargo features behind its default
optimizations, and the details of its options are in [NOTES.md](https://github.com/lmcinnes/rinnd/blob/main/NOTES.md); the
benchmarks behind its design decisions are in
[benchmarks/README.md](https://github.com/lmcinnes/rinnd/blob/main/benchmarks/README.md).

## License

The rinnd package is 2-clause BSD licensed. See [LICENSE](https://github.com/lmcinnes/rinnd/blob/main/LICENSE) for details.

## Contributing

Contributions are more than welcome! Everything from code to examples and
documentation is *equally valuable*, so please don't feel you can't contribute.
To contribute please fork the project, make your changes, and submit a pull
request. We will do our best to work through any issues with you and get your
code merged into the main branch.
