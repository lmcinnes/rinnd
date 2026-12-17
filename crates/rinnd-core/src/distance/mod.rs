//! Distance functions and traits for nearest neighbor computation.
//!
//! This module provides:
//! - The `Distance` trait for distance computation
//! - Scalar implementations of common distance functions
//! - SIMD-optimized variants (AVX2+FMA where available)
//!
//! # Distance Categories
//!
//! ## Minkowski-family (SIMD-optimized)
//! - Euclidean (L2), Squared Euclidean, Manhattan (L1), Chebyshev (L∞), Minkowski (Lp)
//! - Canberra, Bray-Curtis
//!
//! ## Angular / similarity
//! - Cosine, Correlation, True Angular, TS-SS
//! - Inner Product (Dot)
//!
//! ## Binary / set-based
//! - Hamming, Jaccard, Dice, Matching, Kulsinski
//! - Rogers-Tanimoto, Sokal-Michener, Sokal-Sneath, Russell-Rao, Yule
//! - Bit-packed: BitHamming, BitJaccard (u8 arrays)
//!
//! ## Probability distribution
//! - Hellinger, Jensen-Shannon, Symmetric KL
//!
//! ## Proxy / alternative (fast approximations for graph construction)
//! - AlternativeCosine, AlternativeDot, AlternativeInnerProduct
//! - AlternativeHellinger, AlternativeJaccard
//! - ProxyInnerProduct, ProxyJensenShannon, ProxySymmetricKL
//! - ProxyKantorovich, ProxyWasserstein1D, ProxyCircularKantorovich
//!
//! ## Quantized (float × quantized uint8/uint4, AVX2 gather)
//! - Squared Euclidean, Alternative Cosine, Alternative Dot

mod alternatives;
mod angular;
mod binary;
mod cosine;
pub mod affine;
pub mod int_dot;
mod euclidean;
mod hellinger;
mod inner_product;
mod minkowski;
pub mod quantized;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod strip;
#[cfg(feature = "tiled-leaves")]
mod tile;
mod traits;

pub use cosine::Cosine;
pub use euclidean::{Euclidean, SquaredEuclidean};
pub use inner_product::{Dot, InnerProduct};
pub use traits::{Distance, HasSquaredForm};

// Minkowski family
pub use minkowski::{BrayCurtis, Canberra, Chebyshev, Manhattan, Minkowski};

// Binary/set distances
pub use binary::{
    correct_alternative_jaccard, AlternativeJaccard, BitHamming, BitJaccard, Dice, Hamming,
    Jaccard, Kulsinski, Matching, RogersTanimoto, RussellRao, SokalMichener, SokalSneath, Yule,
};

// Alternative/proxy distances
pub use alternatives::{
    correct_alternative_cosine, correct_alternative_inner_product, true_angular_from_alt_cosine,
    AlternativeCosine, AlternativeDot, AlternativeInnerProduct, DirectNormalizedCosine,
    ProxyInnerProduct,
};

// Hellinger and distribution distances
pub use hellinger::{
    correct_alternative_hellinger, AlternativeHellinger, Hellinger, JensenShannon,
    ProxyCircularKantorovich, ProxyJensenShannon, ProxyKantorovich, ProxySymmetricKL,
    ProxyWasserstein1D, SymmetricKL,
};

// Angular/special distances
pub use angular::{Correlation, TrueAngular, TSSS};

/// Fast distance alternatives mapping.
///
/// For some distances, we can use a faster proxy during computation
/// and apply a correction at the end. For example, squared Euclidean
/// can be used instead of Euclidean during search, with sqrt applied
/// only to final results.
pub struct FastDistanceAlternatives;

impl FastDistanceAlternatives {
    pub fn euclidean() -> (SquaredEuclidean, fn(f32) -> f32) {
        (SquaredEuclidean, |d| d.sqrt())
    }

    pub fn cosine() -> (AlternativeCosine, fn(f32) -> f32) {
        (AlternativeCosine, correct_alternative_cosine)
    }

    pub fn dot() -> (AlternativeDot, fn(f32) -> f32) {
        (AlternativeDot, correct_alternative_cosine)
    }

    pub fn inner_product() -> (AlternativeInnerProduct, fn(f32) -> f32) {
        (AlternativeInnerProduct, correct_alternative_inner_product)
    }

    pub fn true_angular() -> (AlternativeCosine, fn(f32) -> f32) {
        (AlternativeCosine, true_angular_from_alt_cosine)
    }

    pub fn hellinger() -> (AlternativeHellinger, fn(f32) -> f32) {
        (AlternativeHellinger, correct_alternative_hellinger)
    }

    pub fn jaccard() -> (AlternativeJaccard, fn(f32) -> f32) {
        (AlternativeJaccard, correct_alternative_jaccard)
    }
}

/// Available metrics as an enum for runtime selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    // Minkowski family
    Euclidean,
    L2,
    SquaredEuclidean,
    Manhattan,
    Chebyshev,
    Canberra,
    BrayCurtis,
    // Angular / similarity
    Cosine,
    InnerProduct,
    Dot,
    Correlation,
    TrueAngular,
    TSSS,
    // Binary / set
    Hamming,
    Jaccard,
    Dice,
    Matching,
    Kulsinski,
    RogersTanimoto,
    RussellRao,
    SokalMichener,
    SokalSneath,
    Yule,
    // Distribution
    Hellinger,
    JensenShannon,
    SymmetricKL,
}

impl Metric {
    /// Whether random projection and hub trees for this metric split by angle:
    /// pynndescent's angular-tree metrics (cosine, dot, correlation, dice,
    /// jaccard, hellinger and hamming). Others, including inner_product,
    /// true_angular and tsss, use euclidean trees, as in pynndescent.
    pub fn angular_trees(self) -> bool {
        matches!(
            self,
            Metric::Cosine
                | Metric::Dot
                | Metric::Correlation
                | Metric::Dice
                | Metric::Jaccard
                | Metric::Hellinger
                | Metric::Hamming
        )
    }

    /// Names accepted for runtime metric selection, including aliases.
    pub const NAMED_DISTANCES: &'static [(&'static str, Metric)] = &[
        ("euclidean", Metric::Euclidean),
        ("l2", Metric::Euclidean),
        ("sqeuclidean", Metric::SquaredEuclidean),
        ("squared_euclidean", Metric::SquaredEuclidean),
        ("manhattan", Metric::Manhattan),
        ("taxicab", Metric::Manhattan),
        ("l1", Metric::Manhattan),
        ("chebyshev", Metric::Chebyshev),
        ("linfinity", Metric::Chebyshev),
        ("linfty", Metric::Chebyshev),
        ("linf", Metric::Chebyshev),
        ("canberra", Metric::Canberra),
        ("braycurtis", Metric::BrayCurtis),
        ("cosine", Metric::Cosine),
        ("inner_product", Metric::InnerProduct),
        ("ip", Metric::InnerProduct),
        ("dot", Metric::Dot),
        ("correlation", Metric::Correlation),
        ("true_angular", Metric::TrueAngular),
        ("tsss", Metric::TSSS),
        ("hamming", Metric::Hamming),
        ("jaccard", Metric::Jaccard),
        ("dice", Metric::Dice),
        ("matching", Metric::Matching),
        ("kulsinski", Metric::Kulsinski),
        ("rogerstanimoto", Metric::RogersTanimoto),
        ("russellrao", Metric::RussellRao),
        ("sokalsneath", Metric::SokalSneath),
        ("sokalmichener", Metric::SokalMichener),
        ("yule", Metric::Yule),
        ("hellinger", Metric::Hellinger),
        ("jensen_shannon", Metric::JensenShannon),
        ("jensen-shannon", Metric::JensenShannon),
        ("symmetric_kl", Metric::SymmetricKL),
        ("symmetric-kl", Metric::SymmetricKL),
        ("symmetric_kullback_liebler", Metric::SymmetricKL),
    ];

    /// Compute distance between two vectors using this metric.
    pub fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
        match self {
            Metric::Euclidean | Metric::L2 => Euclidean.distance(a, b),
            Metric::SquaredEuclidean => SquaredEuclidean.distance(a, b),
            Metric::Manhattan => Manhattan.distance(a, b),
            Metric::Chebyshev => Chebyshev.distance(a, b),
            Metric::Canberra => Canberra.distance(a, b),
            Metric::BrayCurtis => BrayCurtis.distance(a, b),
            Metric::Cosine => Cosine.distance(a, b),
            Metric::InnerProduct => InnerProduct.distance(a, b),
            Metric::Dot => Dot.distance(a, b),
            Metric::Correlation => Correlation.distance(a, b),
            Metric::TrueAngular => TrueAngular.distance(a, b),
            Metric::TSSS => TSSS.distance(a, b),
            Metric::Hamming => Hamming.distance(a, b),
            Metric::Jaccard => Jaccard.distance(a, b),
            Metric::Dice => Dice.distance(a, b),
            Metric::Matching => Matching.distance(a, b),
            Metric::Kulsinski => Kulsinski.distance(a, b),
            Metric::RogersTanimoto => RogersTanimoto.distance(a, b),
            Metric::RussellRao => RussellRao.distance(a, b),
            Metric::SokalMichener => SokalMichener.distance(a, b),
            Metric::SokalSneath => SokalSneath.distance(a, b),
            Metric::Yule => Yule.distance(a, b),
            Metric::Hellinger => Hellinger.distance(a, b),
            Metric::JensenShannon => JensenShannon.distance(a, b),
            Metric::SymmetricKL => SymmetricKL.distance(a, b),
        }
    }

    /// Check if this metric has a fast alternative for graph construction.
    pub fn has_fast_alternative(&self) -> bool {
        matches!(
            self,
            Metric::Euclidean
                | Metric::L2
                | Metric::Cosine
                | Metric::Dot
                | Metric::InnerProduct
                | Metric::TrueAngular
                | Metric::Hellinger
                | Metric::Jaccard
        )
    }

    /// Get the correction function for fast alternative (if any).
    pub fn correction(&self) -> Option<fn(f32) -> f32> {
        match self {
            Metric::Euclidean | Metric::L2 => Some(|d: f32| d.sqrt()),
            Metric::Cosine | Metric::Dot => Some(correct_alternative_cosine),
            Metric::InnerProduct => Some(correct_alternative_inner_product),
            Metric::TrueAngular => Some(true_angular_from_alt_cosine),
            Metric::Hellinger => Some(correct_alternative_hellinger),
            Metric::Jaccard => Some(correct_alternative_jaccard),
            _ => None,
        }
    }

    /// Parse metric from string (case-insensitive, supports PyNND aliases).
    pub fn from_str(s: &str) -> Option<Self> {
        Self::NAMED_DISTANCES
            .iter()
            .find_map(|(name, metric)| name.eq_ignore_ascii_case(s).then_some(*metric))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_follow_pynndescent() {
        // max(5, round(log2 n)): 70000 has log2 16.1 (ceil would give 17).
        assert_eq!(crate::index::NNDescentBuilder::default_n_iters(70_000), 16);
        assert_eq!(crate::index::NNDescentBuilder::default_n_iters(100_000), 17);
        assert_eq!(crate::index::NNDescentBuilder::default_n_iters(10), 5);
        let angular: Vec<&str> = Metric::NAMED_DISTANCES
            .iter()
            .filter(|(_, metric)| metric.angular_trees())
            .map(|&(name, _)| name)
            .collect();
        for name in ["cosine", "dot", "correlation", "dice", "jaccard", "hellinger", "hamming"] {
            assert!(angular.contains(&name), "{name}");
        }
        for metric in [Metric::Euclidean, Metric::InnerProduct, Metric::TrueAngular, Metric::TSSS, Metric::Manhattan] {
            assert!(!metric.angular_trees(), "{metric:?}");
        }
    }

    fn assert_four_matches_individual<D: Distance<f32>>(distance: D) {
        for dim in (0..40).chain([63, 64, 65, 100, 127, 128, 129, 256, 784, 1024]) {
            let query: Vec<f32> = (0..dim).map(|offset| (offset as f32 * 0.37).sin()).collect();
            let other: Vec<f32> = (0..dim).map(|offset| (offset as f32 * 0.19).cos()).collect();
            let opposite: Vec<f32> = query.iter().map(|value| -value).collect();
            let zero = vec![0.0; dim];
            let candidates = [query.as_slice(), other.as_slice(), opposite.as_slice(), zero.as_slice()];
            for input in [query.as_slice(), zero.as_slice()] {
                let actual = distance.distance_four(input, candidates);
                let expected = candidates.map(|candidate| distance.distance(input, candidate));
                assert_eq!(actual.map(f32::to_bits), expected.map(f32::to_bits), "{} dim={dim}", distance.name());
            }
        }
    }

    #[test]
    fn batched_metric_bits_match() {
        assert_four_matches_individual(Cosine);
        assert_four_matches_individual(InnerProduct);
        assert_four_matches_individual(Dot);
        assert_four_matches_individual(AlternativeDot);
        assert_four_matches_individual(DirectNormalizedCosine);
        assert_four_matches_individual(Euclidean);
    }

    #[test]
    fn test_metric_from_str() {
        assert_eq!(Metric::from_str("euclidean"), Some(Metric::Euclidean));
        assert_eq!(Metric::from_str("l2"), Some(Metric::Euclidean));
        assert_eq!(Metric::from_str("cosine"), Some(Metric::Cosine));
        assert_eq!(Metric::from_str("dot"), Some(Metric::Dot));
        assert_eq!(Metric::from_str("manhattan"), Some(Metric::Manhattan));
        assert_eq!(Metric::from_str("taxicab"), Some(Metric::Manhattan));
        assert_eq!(Metric::from_str("l1"), Some(Metric::Manhattan));
        assert_eq!(Metric::from_str("chebyshev"), Some(Metric::Chebyshev));
        assert_eq!(Metric::from_str("hellinger"), Some(Metric::Hellinger));
        assert_eq!(Metric::from_str("jaccard"), Some(Metric::Jaccard));
        assert_eq!(
            Metric::from_str("jensen-shannon"),
            Some(Metric::JensenShannon)
        );
        assert_eq!(Metric::from_str("symmetric_kl"), Some(Metric::SymmetricKL));
        assert_eq!(Metric::from_str("unknown"), None);
    }

    #[test]
    fn test_metric_distance() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 1.0, 0.0];

        // Euclidean distance should be sqrt(2)
        let d = Metric::Euclidean.distance(&a, &b);
        assert!((d - std::f32::consts::SQRT_2).abs() < 1e-6);

        // Squared Euclidean should be 2
        let d = Metric::SquaredEuclidean.distance(&a, &b);
        assert!((d - 2.0).abs() < 1e-6);
    }
}
