//! Sparse (CSR) input: storage, distances, random projection and hub search
//! trees, and the sparse NN-descent index.
//!
//! The dense core is built around contiguous `f32` rows (SIMD kernels,
//! 8-bit codes, tiled leaves), so sparse data takes a separate path that
//! reuses NN-descent's local join and update machinery, the search graph
//! construction, and greedy search through distance callbacks.

pub mod csr;
pub mod distance;
pub mod hub_tree;
pub mod index;
pub mod tree;

pub use csr::{CsrError, CsrIndex, CsrMatrix, SparseRow};
pub use distance::{RowAux, SparseDistance};
pub use hub_tree::build_sparse_hub_tree;
pub use index::{SparseNNDescentBuilder, SparseNNDescentIndex};
pub use tree::{build_sparse_forest, build_sparse_tree, SparseFlatTree};
