//! Distance trait definitions.

/// Core trait for distance computation between vectors.
///
/// Implementations should be thread-safe (Send + Sync) to support
/// parallel computation.
pub trait Distance<T>: Send + Sync + Clone {
    const USE_DISTANCE_FOUR: bool = false;

    /// Optional exact local join. Score four queries against each target,
    /// writing out[target][query] with the same bits as individual calls.
    /// All rows have equal length, at most 512. Metrics opt in explicitly
    /// because a code approximation need not identify the exact distance.
    #[doc(hidden)]
    const JOIN_STRIP: Option<fn([&[T]; 4], &[&[T]], &mut [[f32; 4]])> = None;

    /// Compute the distance between two vectors.
    ///
    /// # Arguments
    /// * `a` - First vector
    /// * `b` - Second vector
    ///
    /// # Returns
    /// The distance as a f32. Lower values indicate more similarity.
    fn distance(&self, a: &[T], b: &[T]) -> f32;

    fn distance_four(&self, query: &[T], candidates: [&[T]; 4]) -> [f32; 4] {
        candidates.map(|candidate| self.distance(query, candidate))
    }

    /// Distances for all pairs `i < j` of `rows`, written to `out[i * rows.len() + j]`,
    /// bit-identical to `distance(rows[i], rows[j])`. Returns false if no block kernel applies.
    fn distance_upper(&self, _rows: &[&[T]], _out: &mut [f32]) -> bool {
        false
    }

    /// Compute distances from one query to multiple data points.
    ///
    /// Default implementation calls `distance` in a loop.
    /// Override for SIMD-optimized batch computation.
    fn distance_batch(&self, query: &[T], data: &[T], dim: usize, results: &mut [f32]) {
        let n = results.len();
        for i in 0..n {
            let start = i * dim;
            let end = start + dim;
            results[i] = self.distance(query, &data[start..end]);
        }
    }

    /// Whether this distance requires a correction for final output.
    ///
    /// For example, squared Euclidean needs sqrt applied to get true Euclidean.
    fn needs_correction(&self) -> bool {
        false
    }

    /// Apply distance correction.
    ///
    /// Default is identity. Override for metrics like squared Euclidean.
    fn correct(&self, d: f32) -> f32 {
        d
    }

    /// Get the name of this distance metric.
    fn name(&self) -> &'static str;

    /// The distance affine codes approximate for building a k-NN graph
    /// progressively (see `nndescent::progressive`): codes order pairs like this
    /// distance does, or `None` if they cannot.
    fn build_code_kind(&self) -> Option<super::affine::AffineKind> {
        None
    }
}

/// Marker trait for distances that have a squared form.
///
/// This enables optimizations where we can skip the final sqrt
/// during search and only apply it to results.
pub trait HasSquaredForm: Distance<f32> {
    /// The squared form of this distance.
    type Squared: Distance<f32>;

    /// Get the squared form of this distance.
    fn squared(&self) -> Self::Squared;

    /// Get the correction function to convert squared distance to true distance.
    fn correction_fn() -> fn(f32) -> f32 {
        |d| d.sqrt()
    }
}
