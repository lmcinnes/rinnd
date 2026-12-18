//! Distances between sparse rows.
//!
//! Each kernel computes what its dense counterpart in [`crate::distance`]
//! computes on the densified rows, with the same conventions: which values
//! binary metrics count as set (any nonzero), zero rows (e.g. the alternative
//! cosine of a zero and a nonzero row is `f32::MAX`, reported as cosine
//! distance 1), and the proxy distances searched by (alternative cosine and
//! inner product, squared euclidean). Kernels walk the sorted column indices
//! of both rows (a merge); dot-product based ones only need the shared
//! columns and use per-row sums kept in [`RowAux`]. Results agree with the
//! dense kernels up to float summation order.

use super::csr::SparseRow;

const FLOAT32_MAX: f32 = f32::MAX;
/// The smoothing the dense distribution kernels add to every column.
const FLOAT32_EPS: f32 = f32::EPSILON;

/// Per-row sums some kernels need, computed once per row.
///
/// The `f32` sums add the values in column order, as the dense kernels do
/// (adding the zeros between them changes nothing), so kernels built on them
/// round as the dense ones; correlation uses the `f64` sums.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RowAux {
    /// Sum of the row's values.
    pub sum: f32,
    /// Sum of the squared values.
    pub sumsq: f32,
    /// Sum of the values in `f64`.
    pub sum64: f64,
    /// Sum of the squared values in `f64`.
    pub sumsq64: f64,
}

impl RowAux {
    pub fn of(row: SparseRow<'_>) -> Self {
        let mut aux = RowAux::default();
        for &v in row.values {
            aux.sum += v;
            aux.sumsq += v * v;
            aux.sum64 += v as f64;
            aux.sumsq64 += v as f64 * v as f64;
        }
        aux
    }
}

/// A distance between sparse rows of `n_cols` columns.
pub trait SparseDistance: Send + Sync + Clone + core::fmt::Debug + 'static {
    /// The distance for rows of `n_cols` columns.
    fn new(n_cols: usize) -> Self;

    /// The distance between rows `a` and `b`, with their [`RowAux`].
    fn distance(&self, a: SparseRow<'_>, a_aux: &RowAux, b: SparseRow<'_>, b_aux: &RowAux) -> f32;

    fn name(&self) -> &'static str;
}

/// Walk the union of both rows' columns in order, calling `term(x, y)` with
/// each column's two values (0 for a row that lacks the column).
#[inline(always)]
fn merge(a: SparseRow<'_>, b: SparseRow<'_>, mut term: impl FnMut(f32, f32)) {
    let (ai, av, bi, bv) = (a.indices, a.values, b.indices, b.values);
    let (mut i, mut j) = (0, 0);
    while i < ai.len() && j < bi.len() {
        let (x, y) = (ai[i], bi[j]);
        if x == y {
            term(av[i], bv[j]);
            i += 1;
            j += 1;
        } else if x < y {
            term(av[i], 0.0);
            i += 1;
        } else {
            term(0.0, bv[j]);
            j += 1;
        }
    }
    for &x in &av[i..] {
        term(x, 0.0);
    }
    for &y in &bv[j..] {
        term(0.0, y);
    }
}

/// Call `both(x, y)` for the columns the rows share.
#[inline(always)]
fn intersect(a: SparseRow<'_>, b: SparseRow<'_>, mut both: impl FnMut(f32, f32)) {
    let (ai, av, bi, bv) = (a.indices, a.values, b.indices, b.values);
    let (mut i, mut j) = (0, 0);
    while i < ai.len() && j < bi.len() {
        let (x, y) = (ai[i], bi[j]);
        if x == y {
            both(av[i], bv[j]);
            i += 1;
            j += 1;
        } else if x < y {
            i += 1;
        } else {
            j += 1;
        }
    }
}

/// The number of shared columns.
#[inline(always)]
fn shared(a: SparseRow<'_>, b: SparseRow<'_>) -> f32 {
    let mut count = 0u32;
    intersect(a, b, |_, _| count += 1);
    count as f32
}

/// The dot product (over shared columns).
#[inline(always)]
fn dot(a: SparseRow<'_>, b: SparseRow<'_>) -> f32 {
    let mut sum = 0.0f32;
    intersect(a, b, |x, y| sum += x * y);
    sum
}

macro_rules! unit_distance {
    ($(#[$doc:meta])* $name:ident, $label:expr, |$s:ident, $a:ident, $aa:ident, $b:ident, $ba:ident| $body:expr) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        pub struct $name {
            /// Number of columns, as `f32`.
            pub n: f32,
        }

        impl SparseDistance for $name {
            fn new(n_cols: usize) -> Self {
                Self { n: n_cols as f32 }
            }

            #[inline]
            #[allow(unused_variables)]
            fn distance(&self, $a: SparseRow<'_>, $aa: &RowAux, $b: SparseRow<'_>, $ba: &RowAux) -> f32 {
                let $s = self;
                $body
            }

            fn name(&self) -> &'static str {
                $label
            }
        }
    };
}

unit_distance!(
    /// Squared euclidean distance (euclidean before its square root).
    SparseSquaredEuclidean, "squared_euclidean", |s, a, aa, b, ba| {
        let mut sum = 0.0f32;
        merge(a, b, |x, y| sum += (x - y) * (x - y));
        sum
    }
);

unit_distance!(
    /// Manhattan (L1) distance.
    SparseManhattan, "manhattan", |s, a, aa, b, ba| {
        let mut sum = 0.0f32;
        merge(a, b, |x, y| sum += (x - y).abs());
        sum
    }
);

unit_distance!(
    /// Chebyshev (L-infinity) distance.
    SparseChebyshev, "chebyshev", |s, a, aa, b, ba| {
        let mut result = 0.0f32;
        merge(a, b, |x, y| {
            let d = (x - y).abs();
            if d > result {
                result = d;
            }
        });
        result
    }
);

unit_distance!(
    /// Canberra distance; columns where both rows are zero contribute nothing.
    SparseCanberra, "canberra", |s, a, aa, b, ba| {
        let mut sum = 0.0f32;
        merge(a, b, |x, y| {
            let denom = x.abs() + y.abs();
            if denom > 0.0 {
                sum += (x - y).abs() / denom;
            }
        });
        sum
    }
);

unit_distance!(
    /// Bray-Curtis distance; 0 when both rows are zero.
    SparseBrayCurtis, "braycurtis", |s, a, aa, b, ba| {
        let mut numer = 0.0f32;
        let mut denom = 0.0f32;
        merge(a, b, |x, y| {
            numer += (x - y).abs();
            denom += (x + y).abs();
        });
        if denom > 0.0 {
            numer / denom
        } else {
            0.0
        }
    }
);

unit_distance!(
    /// Alternative cosine, `log2(|a||b| / a.b)`, searched by for cosine and
    /// reported through [`crate::distance::correct_alternative_cosine`]: 0
    /// for two zero rows, `f32::MAX` (cosine distance 1) when one row is zero
    /// or the rows are not positively correlated.
    SparseAlternativeCosine, "alternative_cosine", |s, a, aa, b, ba| {
        let (norm_a, norm_b) = (aa.sumsq, ba.sumsq);
        if norm_a == 0.0 && norm_b == 0.0 {
            return 0.0;
        }
        if norm_a == 0.0 || norm_b == 0.0 {
            return FLOAT32_MAX;
        }
        let d = dot(a, b);
        if d <= 0.0 {
            FLOAT32_MAX
        } else {
            ((norm_a * norm_b).sqrt() / d).log2()
        }
    }
);

unit_distance!(
    /// Alternative inner product, `1 / a.b` (`f32::MAX` unless positive),
    /// reported through [`crate::distance::correct_alternative_inner_product`].
    SparseAlternativeInnerProduct, "alternative_inner_product", |s, a, aa, b, ba| {
        let d = dot(a, b);
        if d <= 0.0 {
            FLOAT32_MAX
        } else {
            1.0 / d
        }
    }
);

unit_distance!(
    /// Correlation distance, from the shared columns' dot product and each
    /// row's sum and sum of squares (in `f64`): 0 when both rows are
    /// constant, 1 when exactly one is.
    SparseCorrelation, "correlation", |s, a, aa, b, ba| {
        if s.n == 0.0 {
            return 0.0;
        }
        let n = s.n as f64;
        let (mu_a, mu_b) = (aa.sum64 / n, ba.sum64 / n);
        let mut shared_dot = 0.0f64;
        intersect(a, b, |x, y| shared_dot += x as f64 * y as f64);
        let dot = shared_dot - n * mu_a * mu_b;
        let norm_a = (aa.sumsq64 - n * mu_a * mu_a).max(0.0);
        let norm_b = (ba.sumsq64 - n * mu_b * mu_b).max(0.0);
        if norm_a == 0.0 && norm_b == 0.0 {
            0.0
        } else if dot == 0.0 || norm_a == 0.0 || norm_b == 0.0 {
            1.0
        } else {
            (1.0 - dot / (norm_a * norm_b).sqrt()) as f32
        }
    }
);

unit_distance!(
    /// Hellinger distance over the rows' L1 normalizations: 0 for two zero
    /// rows, 1 when one is zero.
    SparseHellinger, "hellinger", |s, a, aa, b, ba| {
        let (l1_a, l1_b) = (aa.sum, ba.sum);
        if l1_a == 0.0 && l1_b == 0.0 {
            return 0.0;
        }
        if l1_a == 0.0 || l1_b == 0.0 {
            return 1.0;
        }
        let mut bc = 0.0f32;
        intersect(a, b, |x, y| bc += (x * y).sqrt());
        (1.0 - bc / (l1_a * l1_b).sqrt()).max(0.0).sqrt()
    }
);

/// The L1 totals of two rows with `FLOAT32_EPS` added to each of `n` columns.
#[inline(always)]
fn smoothed_totals(aa: &RowAux, ba: &RowAux, n: f32) -> (f32, f32) {
    let eps_total = FLOAT32_EPS * n;
    (aa.sum + eps_total, ba.sum + eps_total)
}

unit_distance!(
    /// Jensen-Shannon divergence of the rows' smoothed L1 normalizations
    /// (`FLOAT32_EPS` added to every column, as the dense kernel does).
    SparseJensenShannon, "jensen_shannon", |s, a, aa, b, ba| {
        let (l1_a, l1_b) = smoothed_totals(aa, ba, s.n);
        let term = |x: f32, y: f32| {
            let px = (x + FLOAT32_EPS) / l1_a;
            let py = (y + FLOAT32_EPS) / l1_b;
            let m = 0.5 * (px + py);
            0.5 * (px * (px / m).ln() + py * (py / m).ln())
        };
        let mut result = 0.0f32;
        let mut union = 0usize;
        merge(a, b, |x, y| {
            result += term(x, y);
            union += 1;
        });
        let empty = s.n - union as f32;
        if empty > 0.0 {
            result += empty * term(0.0, 0.0);
        }
        result
    }
);

unit_distance!(
    /// Symmetric Kullback-Leibler divergence of the rows' smoothed L1
    /// normalizations (as [`SparseJensenShannon`]).
    SparseSymmetricKL, "symmetric_kl", |s, a, aa, b, ba| {
        let (l1_a, l1_b) = smoothed_totals(aa, ba, s.n);
        let term = |x: f32, y: f32| {
            let px = (x + FLOAT32_EPS) / l1_a;
            let py = (y + FLOAT32_EPS) / l1_b;
            px * (px / py).ln() + py * (py / px).ln()
        };
        let mut result = 0.0f32;
        let mut union = 0usize;
        merge(a, b, |x, y| {
            result += term(x, y);
            union += 1;
        });
        let empty = s.n - union as f32;
        if empty > 0.0 {
            result += empty * term(0.0, 0.0);
        }
        result
    }
);

unit_distance!(
    /// Hamming distance: the fraction of columns whose values differ.
    SparseHamming, "hamming", |s, a, aa, b, ba| {
        if s.n == 0.0 {
            return 0.0;
        }
        let mut shared_count = 0u32;
        let mut shared_equal = 0u32;
        intersect(a, b, |x, y| {
            shared_count += 1;
            shared_equal += (x == y) as u32;
        });
        let differ = (a.nnz() + b.nnz()) as u32 - 2 * shared_count + (shared_count - shared_equal);
        differ as f32 / s.n
    }
);

/// `(set in both, set in exactly one)` column counts of two rows: every
/// stored value is nonzero, so a stored column is set.
#[inline(always)]
fn set_counts(a: SparseRow<'_>, b: SparseRow<'_>) -> (f32, f32) {
    let tt = shared(a, b);
    (tt, (a.nnz() + b.nnz()) as f32 - 2.0 * tt)
}

unit_distance!(
    /// Jaccard distance of the rows' nonzero columns; 0 for two zero rows.
    SparseJaccard, "jaccard", |s, a, aa, b, ba| {
        let (tt, ne) = set_counts(a, b);
        let non_zero = tt + ne;
        if non_zero == 0.0 {
            0.0
        } else {
            (non_zero - tt) / non_zero
        }
    }
);

unit_distance!(
    /// Matching distance: the fraction of columns set in exactly one row.
    SparseMatching, "matching", |s, a, aa, b, ba| {
        if s.n == 0.0 {
            return 0.0;
        }
        set_counts(a, b).1 / s.n
    }
);

unit_distance!(
    /// Dice distance; 0 when no column is set in exactly one row.
    SparseDice, "dice", |s, a, aa, b, ba| {
        let (tt, ne) = set_counts(a, b);
        if ne == 0.0 {
            0.0
        } else {
            ne / (2.0 * tt + ne)
        }
    }
);

unit_distance!(
    /// Kulsinski distance (rinnd's dense form); 0 when no column is set in
    /// exactly one row.
    SparseKulsinski, "kulsinski", |s, a, aa, b, ba| {
        let (tt, ne) = set_counts(a, b);
        if ne == 0.0 {
            0.0
        } else {
            (ne - tt + s.n) / (ne + s.n)
        }
    }
);

unit_distance!(
    /// Rogers-Tanimoto distance.
    SparseRogersTanimoto, "rogerstanimoto", |s, a, aa, b, ba| {
        let ne = set_counts(a, b).1;
        (2.0 * ne) / (s.n + ne)
    }
);

unit_distance!(
    /// Sokal-Michener distance (equal to Rogers-Tanimoto).
    SparseSokalMichener, "sokalmichener", |s, a, aa, b, ba| {
        let ne = set_counts(a, b).1;
        (2.0 * ne) / (s.n + ne)
    }
);

unit_distance!(
    /// Russell-Rao distance.
    SparseRussellRao, "russellrao", |s, a, aa, b, ba| {
        if s.n == 0.0 {
            return 0.0;
        }
        (s.n - shared(a, b)) / s.n
    }
);

unit_distance!(
    /// Sokal-Sneath distance; 0 when no column is set in exactly one row.
    SparseSokalSneath, "sokalsneath", |s, a, aa, b, ba| {
        let (tt, ne) = set_counts(a, b);
        if ne == 0.0 {
            0.0
        } else {
            ne / (0.5 * tt + ne)
        }
    }
);

unit_distance!(
    /// Yule distance (rinnd's dense form); 0 unless each row has a column
    /// the other lacks.
    SparseYule, "yule", |s, a, aa, b, ba| {
        let tt = shared(a, b);
        let tf = a.nnz() as f32 - tt;
        let ft = b.nnz() as f32 - tt;
        let ff = s.n - tt - tf - ft;
        if tf == 0.0 || ft == 0.0 {
            0.0
        } else {
            (2.0 * tf * ft) / (tt * ff + tf * ft)
        }
    }
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::{
        AlternativeCosine, AlternativeInnerProduct, BrayCurtis, Canberra, Chebyshev, Correlation, Dice,
        Distance, Hamming, Hellinger, Jaccard, JensenShannon, Kulsinski, Manhattan, Matching,
        RogersTanimoto, RussellRao, SokalMichener, SokalSneath, SquaredEuclidean, SymmetricKL, Yule,
    };
    use crate::rng::FastRng;
    use crate::sparse::CsrMatrix;

    /// Rows covering the edge cases: empty rows, identical rows, rows with no
    /// shared columns, negative values, binary rows and random sparse rows.
    fn fixture(n_cols: usize, nonnegative: bool) -> CsrMatrix {
        let mut rng = FastRng::new(7);
        let mut rows: Vec<Vec<f32>> = vec![
            vec![0.0; n_cols],
            vec![0.0; n_cols],
        ];
        let mut a = vec![0.0; n_cols];
        a[1 % n_cols] = 2.0;
        a[3 % n_cols] = 1.0;
        let mut b = vec![0.0; n_cols];
        b[0] = 1.5;
        b[5 % n_cols] = 0.5;
        rows.push(a.clone());
        rows.push(a);
        rows.push(b);
        let mut binary = vec![0.0; n_cols];
        for c in (0..n_cols).step_by(3) {
            binary[c] = 1.0;
        }
        rows.push(binary);
        for density in [0.05f32, 0.2, 0.6, 1.0] {
            for _ in 0..4 {
                let row: Vec<f32> = (0..n_cols)
                    .map(|_| {
                        if rng.next_float() < density {
                            let v = rng.next_float() * 4.0 + 0.01;
                            if !nonnegative && rng.next_bool() {
                                -v
                            } else {
                                v
                            }
                        } else {
                            0.0
                        }
                    })
                    .collect();
                rows.push(row);
            }
        }
        let n_rows = rows.len();
        CsrMatrix::from_dense(&rows.concat(), n_rows, n_cols)
    }

    fn close(sparse: f32, dense: f32, tolerance: f32) -> bool {
        if sparse == dense || (sparse.is_nan() && dense.is_nan()) {
            return true;
        }
        (sparse - dense).abs() <= tolerance * (1.0 + dense.abs())
    }

    fn check<S: SparseDistance, D: Distance<f32>>(dense: D, nonnegative: bool, tolerance: f32) {
        for n_cols in [1usize, 7, 64] {
            let m = fixture(n_cols, nonnegative);
            let sparse = S::new(n_cols);
            let rows = m.to_dense();
            let aux: Vec<RowAux> = (0..m.n_rows()).map(|i| RowAux::of(m.row(i))).collect();
            for i in 0..m.n_rows() {
                for j in 0..m.n_rows() {
                    let expected = dense.distance(&rows[i * n_cols..(i + 1) * n_cols], &rows[j * n_cols..(j + 1) * n_cols]);
                    let found = sparse.distance(m.row(i), &aux[i], m.row(j), &aux[j]);
                    assert!(
                        close(found, expected, tolerance),
                        "{}: rows {i}, {j} of {n_cols} columns: sparse {found}, dense {expected}",
                        sparse.name()
                    );
                }
            }
        }
    }

    #[test]
    fn real_valued_kernels_match_dense() {
        check::<SparseSquaredEuclidean, _>(SquaredEuclidean, false, 1e-5);
        check::<SparseManhattan, _>(Manhattan, false, 1e-5);
        check::<SparseChebyshev, _>(Chebyshev, false, 0.0);
        check::<SparseCanberra, _>(Canberra, false, 1e-5);
        check::<SparseBrayCurtis, _>(BrayCurtis, false, 1e-5);
        check::<SparseAlternativeCosine, _>(AlternativeCosine, false, 1e-4);
        check::<SparseAlternativeInnerProduct, _>(AlternativeInnerProduct, false, 1e-4);
        check::<SparseCorrelation, _>(Correlation, false, 1e-4);
    }

    #[test]
    fn distribution_kernels_match_dense() {
        check::<SparseHellinger, _>(Hellinger, true, 1e-5);
        check::<SparseJensenShannon, _>(JensenShannon, true, 1e-4);
        check::<SparseSymmetricKL, _>(SymmetricKL, true, 1e-4);
    }

    #[test]
    fn binary_kernels_match_dense() {
        check::<SparseHamming, _>(Hamming, false, 1e-6);
        check::<SparseJaccard, _>(Jaccard, false, 1e-6);
        check::<SparseMatching, _>(Matching, false, 1e-6);
        check::<SparseDice, _>(Dice, false, 1e-6);
        check::<SparseKulsinski, _>(Kulsinski, false, 1e-6);
        check::<SparseRogersTanimoto, _>(RogersTanimoto, false, 1e-6);
        check::<SparseSokalMichener, _>(SokalMichener, false, 1e-6);
        check::<SparseRussellRao, _>(RussellRao, false, 1e-6);
        check::<SparseSokalSneath, _>(SokalSneath, false, 1e-6);
        check::<SparseYule, _>(Yule, false, 1e-6);
    }
}
