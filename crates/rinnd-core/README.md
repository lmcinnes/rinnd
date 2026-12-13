# rinnd-core

High-performance Rust implementation of the
[NN-Descent](https://dl.acm.org/doi/10.1145/1963405.1963487) algorithm for
approximate k-nearest neighbor graph construction and search, ported from
[PyNNDescent](https://github.com/lmcinnes/pynndescent).

- Random projection tree initialization
- 30+ distance metrics
- Optional parallelism via Rayon (`rayon` feature, on by default)

This is a pre-release; the API may change. See the
[repository](https://github.com/lmcinnes/rinnd) for details and benchmarks.

Licensed under BSD-2-Clause.
