//! Build an immutable scalar or product-quantized index from local FP32 rows or import a
//! completed PyNNDescent graph. Native stages can be run separately or resumed.
//!
//! Graph, routing tree, ID map and traversal codes are memory mapped by default.
//! Native global indexes can page the 64-bit neighbors through a shared cache.
//! Reranking uses positioned reads or an optional mapping of the FP32 rows.
//! Keep input files immutable during builds, and index files immutable for
//! the lifetime of any open index. Use a new directory for every generation.

mod graph;
mod import;
mod partition;
mod prepare;
#[cfg(feature = "python")]
pub mod python;
mod quantize;
mod rerank;
mod search;
mod staging;
mod storage;

use rinnd_core::distance::{DirectNormalizedCosine, Distance, SquaredEuclidean};
use serde::{Deserialize, Serialize};
use std::io;

pub use import::{import_pynndescent, ImportOptions};
pub use partition::shards::routed::{
    prepare_partitions, prepare_partitions_with_layout, prepare_partitions_with_progress,
    prepare_partitions_with_store, PartitionCodeStore, PartitionLayout, PartitionRowStore,
    PartitionedIndex, PartitionedInfo, PartitionedStats,
};
pub use partition::{
    build_shard_graphs, build_shard_graphs_with_progress, merge_shard_graphs,
    merge_shard_graphs_with_progress, partition, partition_ids_only, MergeInfo, MergeOptions,
    PartitionInfo, PartitionOptions, PartitionSource, ShardBuildEvent, ShardBuildInfo,
    ShardBuildOptions, ShardGraphInfo,
};
pub use prepare::{
    build, prepare_index, prepare_index_with_progress, BuildOptions, PreparationEstimate,
    PrepareOptions, PrepareProgress, PrepareSource, RowOrder,
};
#[cfg(feature = "bench-traversal")]
#[doc(hidden)]
pub use search::benchmark::{TraversalBench, TraversalMode};
#[cfg(feature = "bench-cache")]
#[doc(hidden)]
pub use search::BenchmarkReader;
pub use search::{
    GlobalIndex, GraphCacheStats, OpenOptions, ProfiledQuery, SearchOptions, Searcher,
};
pub use staging::{RowStager, StagedRows};
pub use storage::{IndexInfo, Prewarm, PrewarmReport, PrewarmStatus};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Quantization {
    Sq4,
    Sq8,
    /// One byte per subspace. These modes use 32, 64 or 96 subspaces.
    Pq32,
    Pq64,
    Pq96,
}

impl Quantization {
    fn parts(self) -> Option<usize> {
        match self {
            Self::Pq32 => Some(32),
            Self::Pq64 => Some(64),
            Self::Pq96 => Some(96),
            Self::Sq4 | Self::Sq8 => None,
        }
    }

    fn stride(self, dim: usize) -> usize {
        if let Some(parts) = self.parts() {
            return parts;
        }
        let bytes = if self == Self::Sq4 {
            dim.div_ceil(2)
        } else {
            dim
        };
        bytes.next_multiple_of(64)
    }

    fn width(self, dim: usize) -> usize {
        self.stride(dim) * if self == Self::Sq4 { 2 } else { 1 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Metric {
    #[serde(alias = "l2")]
    Euclidean,
    #[serde(rename = "sqeuclidean")]
    SquaredEuclidean,
    Cosine,
}

impl Metric {
    // The graph and quantizer use squared L2 even for public Euclidean.
    fn distance(self, x: &[f32], y: &[f32]) -> f32 {
        match self {
            Self::Cosine => DirectNormalizedCosine.distance(x, y),
            _ => SquaredEuclidean.distance(x, y),
        }
    }

    fn public(self, distance: f32) -> f32 {
        if self == Self::Euclidean {
            distance.sqrt()
        } else {
            distance
        }
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn require(ok: bool, message: &str) -> io::Result<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid(message))
    }
}

fn check_shape(n: usize, dim: usize, k: usize) -> io::Result<()> {
    require(
        n < i32::MAX as usize,
        "too many rows for PyNNDescent import",
    )?;
    check_native_shape(n, dim, k)
}

fn check_native_shape(n: usize, dim: usize, k: usize) -> io::Result<()> {
    require(
        cfg!(all(target_endian = "little", target_pointer_width = "64")),
        "rinnd-ooc requires a little-endian 64-bit host",
    )?;
    // The largest possible absolute SQ8 dot product fits in i32.
    require(
        k > 0 && k < n && (1..=65536).contains(&dim),
        "unsupported row count, dimension or graph width",
    )?;
    require(
        n <= (isize::MAX as usize - storage::ROW_ALIGNMENT) / (4 * dim)
            && n <= isize::MAX as usize / 16 / k
            && n <= isize::MAX as usize / Quantization::Sq8.stride(dim),
        "graph exceeds addressable file size",
    )
}

fn norm(row: &[f32]) -> io::Result<f64> {
    let sum: f64 = row.iter().map(|&x| f64::from(x).powi(2)).sum();
    require(sum.is_finite(), "nonfinite vector")?;
    Ok(sum.sqrt())
}

fn check_unit(row: &[f32]) -> io::Result<()> {
    require(
        (norm(row)? - 1.).abs() <= 2e-5,
        "expected unit length vectors",
    )
}
