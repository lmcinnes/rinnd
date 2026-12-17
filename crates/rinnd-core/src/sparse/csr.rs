//! Compressed sparse row (CSR) storage for sparse data.
//!
//! A [`CsrMatrix`] is canonical: column indices strictly increase within each
//! row and no stored value is zero. [`CsrMatrix::from_parts`] canonicalizes
//! arbitrary CSR input (unsorted or duplicate column indices, explicit zeros)
//! as scipy's `sum_duplicates` followed by `eliminate_zeros` would.

use rayon::prelude::*;

/// An integer type usable for CSR `indptr` and `indices` input arrays.
pub trait CsrIndex: Copy + Send + Sync {
    fn to_i64(self) -> i64;
}

macro_rules! impl_csr_index {
    ($($t:ty),*) => {$(
        impl CsrIndex for $t {
            #[inline(always)]
            fn to_i64(self) -> i64 {
                self as i64
            }
        }
    )*};
}
impl_csr_index!(i32, i64, u32, u64, usize);

/// Why CSR input was rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CsrError {
    /// `indptr` does not have `n_rows + 1` entries.
    IndptrLength { expected: usize, found: usize },
    /// `indptr` does not start at zero, decreases, or ends past the data.
    IndptrInvalid,
    /// `indices` and `values` differ in length.
    LengthMismatch { indices: usize, values: usize },
    /// A column index is negative or not below the number of columns.
    ColumnOutOfRange { column: i64, n_cols: usize },
    /// More columns than a `u32` column index can address.
    TooManyColumns(usize),
}

impl core::fmt::Display for CsrError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            CsrError::IndptrLength { expected, found } => {
                write!(f, "indptr must have {expected} entries (n_rows + 1), found {found}")
            }
            CsrError::IndptrInvalid => {
                write!(f, "indptr must start at 0, never decrease, and end at the number of stored values")
            }
            CsrError::LengthMismatch { indices, values } => {
                write!(f, "indices ({indices}) and data ({values}) must have the same length")
            }
            CsrError::ColumnOutOfRange { column, n_cols } => {
                write!(f, "column index {column} is out of range for {n_cols} columns")
            }
            CsrError::TooManyColumns(n_cols) => {
                write!(f, "{n_cols} columns exceed the supported maximum of {}", u32::MAX)
            }
        }
    }
}

impl std::error::Error for CsrError {}

/// One row of a [`CsrMatrix`]: its sorted column indices and nonzero values.
#[derive(Clone, Copy, Debug)]
pub struct SparseRow<'a> {
    pub indices: &'a [u32],
    pub values: &'a [f32],
}

impl<'a> SparseRow<'a> {
    #[inline(always)]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }
}

/// A canonical CSR matrix of `f32` values.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CsrMatrix {
    /// Row `i` holds entries `indptr[i]..indptr[i + 1]`; `n_rows + 1` entries.
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_le"))]
    pub indptr: Vec<u64>,
    /// Column of each entry, strictly increasing within a row.
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_le"))]
    pub indices: Vec<u32>,
    /// Value of each entry, never zero.
    #[cfg_attr(feature = "serde", serde(with = "crate::serde_le"))]
    pub values: Vec<f32>,
    /// Number of columns.
    pub n_cols: usize,
}

/// Rows at most this long are sorted by insertion sort.
const INSERTION_SORT_MAX: usize = 32;

impl CsrMatrix {
    /// An empty matrix with `n_cols` columns and no rows.
    pub fn empty(n_cols: usize) -> Self {
        Self { indptr: vec![0], indices: Vec::new(), values: Vec::new(), n_cols }
    }

    #[inline(always)]
    pub fn n_rows(&self) -> usize {
        self.indptr.len() - 1
    }

    #[inline(always)]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    #[inline(always)]
    pub fn row(&self, i: usize) -> SparseRow<'_> {
        let (start, end) = (self.indptr[i] as usize, self.indptr[i + 1] as usize);
        SparseRow { indices: &self.indices[start..end], values: &self.values[start..end] }
    }

    /// Check the invariants of a canonical matrix (for loaded data).
    pub fn validate(&self) -> Result<(), CsrError> {
        if self.indptr.is_empty() || self.indptr[0] != 0 {
            return Err(CsrError::IndptrInvalid);
        }
        if *self.indptr.last().unwrap() as usize != self.indices.len() {
            return Err(CsrError::IndptrInvalid);
        }
        if self.indices.len() != self.values.len() {
            return Err(CsrError::LengthMismatch { indices: self.indices.len(), values: self.values.len() });
        }
        if self.n_cols > u32::MAX as usize {
            return Err(CsrError::TooManyColumns(self.n_cols));
        }
        for i in 0..self.n_rows() {
            if self.indptr[i + 1] < self.indptr[i] || self.indptr[i + 1] as usize > self.indices.len() {
                return Err(CsrError::IndptrInvalid);
            }
            let row = self.row(i);
            if !row_is_canonical(row.indices, row.values) {
                return Err(CsrError::IndptrInvalid);
            }
            if let Some(&last) = row.indices.last() {
                if last as usize >= self.n_cols {
                    return Err(CsrError::ColumnOutOfRange { column: last as i64, n_cols: self.n_cols });
                }
            }
        }
        Ok(())
    }

    /// Canonicalize CSR input: within each row, sort column indices, sum the
    /// values of duplicate indices, and drop entries that are (or sum to)
    /// zero. The inputs are only read.
    pub fn from_parts<P: CsrIndex, I: CsrIndex>(
        n_rows: usize,
        n_cols: usize,
        indptr: &[P],
        indices: &[I],
        values: &[f32],
    ) -> Result<Self, CsrError> {
        if n_cols > u32::MAX as usize {
            return Err(CsrError::TooManyColumns(n_cols));
        }
        if indptr.len() != n_rows + 1 {
            return Err(CsrError::IndptrLength { expected: n_rows + 1, found: indptr.len() });
        }
        if indices.len() != values.len() {
            return Err(CsrError::LengthMismatch { indices: indices.len(), values: values.len() });
        }
        // scipy allows indptr[0] != 0 only for views; require a proper start.
        if indptr[0].to_i64() != 0 || indptr[n_rows].to_i64() as u64 > indices.len() as u64 {
            return Err(CsrError::IndptrInvalid);
        }
        if indptr.windows(2).any(|w| w[1].to_i64() < w[0].to_i64()) {
            return Err(CsrError::IndptrInvalid);
        }
        if let Some(bad) = indices.par_iter().find_any(|&&c| {
            let c = c.to_i64();
            c < 0 || c as u64 >= n_cols as u64
        }) {
            return Err(CsrError::ColumnOutOfRange { column: bad.to_i64(), n_cols });
        }

        let range = |i: usize| (indptr[i].to_i64() as usize, indptr[i + 1].to_i64() as usize);
        let canonical = (0..n_rows).into_par_iter().all(|i| {
            let (start, end) = range(i);
            let (row_indices, row_values) = (&indices[start..end], &values[start..end]);
            row_values.iter().all(|&v| v != 0.0)
                && row_indices.windows(2).all(|w| w[0].to_i64() < w[1].to_i64())
        });
        if canonical {
            let nnz = indptr[n_rows].to_i64() as usize;
            return Ok(Self {
                indptr: indptr.iter().map(|&p| p.to_i64() as u64).collect(),
                indices: indices[..nnz].par_iter().map(|&c| c.to_i64() as u32).collect(),
                values: values[..nnz].to_vec(),
                n_cols,
            });
        }

        let rows: Vec<(Vec<u32>, Vec<f32>)> = (0..n_rows)
            .into_par_iter()
            .map(|i| {
                let (start, end) = range(i);
                canonical_row(&indices[start..end], &values[start..end])
            })
            .collect();
        let nnz: usize = rows.iter().map(|(i, _)| i.len()).sum();
        let mut out = Self {
            indptr: Vec::with_capacity(n_rows + 1),
            indices: Vec::with_capacity(nnz),
            values: Vec::with_capacity(nnz),
            n_cols,
        };
        out.indptr.push(0);
        for (row_indices, row_values) in rows {
            out.indices.extend_from_slice(&row_indices);
            out.values.extend_from_slice(&row_values);
            out.indptr.push(out.indices.len() as u64);
        }
        Ok(out)
    }

    /// The CSR form of a dense row-major `n_rows x n_cols` array.
    pub fn from_dense(data: &[f32], n_rows: usize, n_cols: usize) -> Self {
        assert_eq!(data.len(), n_rows * n_cols, "dense data has the wrong shape");
        assert!(n_cols <= u32::MAX as usize, "too many columns");
        let mut out = Self { indptr: Vec::with_capacity(n_rows + 1), indices: Vec::new(), values: Vec::new(), n_cols };
        out.indptr.push(0);
        for row in data.chunks_exact(n_cols.max(1)).take(n_rows) {
            for (column, &value) in row.iter().enumerate() {
                if value != 0.0 {
                    out.indices.push(column as u32);
                    out.values.push(value);
                }
            }
            out.indptr.push(out.indices.len() as u64);
        }
        // Zero columns: every row is empty.
        while out.indptr.len() < n_rows + 1 {
            out.indptr.push(0);
        }
        out
    }

    /// The dense row-major form (for tests and small data).
    pub fn to_dense(&self) -> Vec<f32> {
        let mut out = vec![0.0; self.n_rows() * self.n_cols];
        for i in 0..self.n_rows() {
            let row = self.row(i);
            for (&c, &v) in row.indices.iter().zip(row.values) {
                out[i * self.n_cols + c as usize] = v;
            }
        }
        out
    }

    /// The rows of this matrix in the order `order` (row `j` of the result is
    /// row `order[j]` of this one).
    pub fn select_rows(&self, order: &[usize]) -> Self {
        let mut out = Self {
            indptr: Vec::with_capacity(order.len() + 1),
            indices: Vec::with_capacity(self.nnz()),
            values: Vec::with_capacity(self.nnz()),
            n_cols: self.n_cols,
        };
        out.indptr.push(0);
        for &i in order {
            let row = self.row(i);
            out.indices.extend_from_slice(row.indices);
            out.values.extend_from_slice(row.values);
            out.indptr.push(out.indices.len() as u64);
        }
        out
    }
}

fn row_is_canonical(indices: &[u32], values: &[f32]) -> bool {
    values.iter().all(|&v| v != 0.0) && indices.windows(2).all(|w| w[0] < w[1])
}

/// Sort one row by column, sum duplicates, and drop zeros. Sums run in input
/// order within each column (a stable sort), as scipy's `sum_duplicates`.
fn canonical_row<I: CsrIndex>(indices: &[I], values: &[f32]) -> (Vec<u32>, Vec<f32>) {
    let mut entries: Vec<(u32, f32)> =
        indices.iter().zip(values).map(|(&c, &v)| (c.to_i64() as u32, v)).collect();
    if entries.len() <= INSERTION_SORT_MAX {
        for i in 1..entries.len() {
            let mut j = i;
            while j > 0 && entries[j - 1].0 > entries[j].0 {
                entries.swap(j - 1, j);
                j -= 1;
            }
        }
    } else {
        entries.sort_by_key(|&(c, _)| c);
    }
    let mut out_indices = Vec::with_capacity(entries.len());
    let mut out_values = Vec::with_capacity(entries.len());
    let mut position = 0;
    while position < entries.len() {
        let column = entries[position].0;
        let mut sum = entries[position].1;
        position += 1;
        while position < entries.len() && entries[position].0 == column {
            sum += entries[position].1;
            position += 1;
        }
        if sum != 0.0 {
            out_indices.push(column);
            out_values.push(sum);
        }
    }
    (out_indices, out_values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_input_is_copied() {
        let m = CsrMatrix::from_parts(2, 4, &[0i32, 2, 3], &[0i32, 3, 1], &[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(m.indptr, vec![0, 2, 3]);
        assert_eq!(m.indices, vec![0, 3, 1]);
        assert_eq!(m.values, vec![1.0, 2.0, 3.0]);
        m.validate().unwrap();
    }

    #[test]
    fn unsorted_duplicates_and_zeros_are_canonicalized() {
        // Row 0: (3, 1), (0, 2), (3, 4), (1, 0) -> (0, 2), (3, 5)
        // Row 1: (2, 1), (2, -1) -> empty
        // Row 2: empty
        // Row 3: (1, 0.5), (0, 0.25) -> (0, 0.25), (1, 0.5)
        let indptr = [0i64, 4, 6, 6, 8];
        let indices = [3i64, 0, 3, 1, 2, 2, 1, 0];
        let values = [1.0, 2.0, 4.0, 0.0, 1.0, -1.0, 0.5, 0.25];
        let m = CsrMatrix::from_parts(4, 4, &indptr, &indices, &values).unwrap();
        assert_eq!(m.indptr, vec![0, 2, 2, 2, 4]);
        assert_eq!(m.indices, vec![0, 3, 0, 1]);
        assert_eq!(m.values, vec![2.0, 5.0, 0.25, 0.5]);
        m.validate().unwrap();
        let dense = m.to_dense();
        assert_eq!(CsrMatrix::from_dense(&dense, 4, 4), m);
    }

    #[test]
    fn long_unsorted_rows_use_the_stable_sort() {
        let n = 100usize;
        let indices: Vec<i32> = (0..n as i32).rev().chain(0..n as i32).collect();
        let values: Vec<f32> = (0..2 * n).map(|i| i as f32 + 1.0).collect();
        let m = CsrMatrix::from_parts(1, n, &[0usize, 2 * n], &indices, &values).unwrap();
        assert_eq!(m.indices, (0..n as u32).collect::<Vec<_>>());
        for c in 0..n {
            // Column c appears at position n-1-c and at n+c.
            assert_eq!(m.values[c], (n - 1 - c) as f32 + 1.0 + (n + c) as f32 + 1.0);
        }
    }

    #[test]
    fn invalid_input_is_rejected() {
        assert_eq!(
            CsrMatrix::from_parts(1, 3, &[0i32, 1], &[3i32], &[1.0]),
            Err(CsrError::ColumnOutOfRange { column: 3, n_cols: 3 })
        );
        assert_eq!(
            CsrMatrix::from_parts(1, 3, &[0i32, 1], &[-1i32], &[1.0]),
            Err(CsrError::ColumnOutOfRange { column: -1, n_cols: 3 })
        );
        assert!(matches!(
            CsrMatrix::from_parts(2, 3, &[0i32, 1], &[0i32], &[1.0]),
            Err(CsrError::IndptrLength { .. })
        ));
        assert_eq!(
            CsrMatrix::from_parts(2, 3, &[0i32, 1, 0], &[0i32], &[1.0]),
            Err(CsrError::IndptrInvalid)
        );
        assert_eq!(
            CsrMatrix::from_parts(1, 3, &[0i32, 2], &[0i32], &[1.0]),
            Err(CsrError::IndptrInvalid)
        );
        assert_eq!(
            CsrMatrix::from_parts(1, 3, &[0i32, 1], &[0i32], &[1.0, 2.0]),
            Err(CsrError::LengthMismatch { indices: 1, values: 2 })
        );
    }

    #[test]
    fn select_rows_permutes() {
        let m = CsrMatrix::from_dense(&[1.0, 0.0, 0.0, 2.0, 0.0, 0.0], 3, 2);
        let p = m.select_rows(&[2, 0, 1]);
        assert_eq!(p.to_dense(), vec![0.0, 0.0, 1.0, 0.0, 0.0, 2.0]);
    }
}
