//! Column-major dense linear algebra with ARM64 NEON SIMD acceleration,
//! zero-allocation hot-loop solvers, Cholesky, discrete Lyapunov doubling,
//! and Francis double-shift QR eigenvalue computation.

use std::fmt;

/// Errors returned by linear algebra routines.
#[derive(Debug, Clone, PartialEq)]
pub enum LinAlgError {
    SingularMatrix { pivot_index: usize, pivot_abs: f64 },
    NotPositiveDefinite { index: usize, value: f64 },
    DimensionMismatch { expected: String, got: String },
    ConvergenceFailure { method: &'static str, residual: f64 },
}

impl fmt::Display for LinAlgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SingularMatrix {
                pivot_index,
                pivot_abs,
            } => write!(
                f,
                "singular or near-singular matrix at pivot {} (|piv| = {:e})",
                pivot_index, pivot_abs
            ),
            Self::NotPositiveDefinite { index, value } => write!(
                f,
                "matrix is not positive definite at index {} (diag = {:e})",
                index, value
            ),
            Self::DimensionMismatch { expected, got } => {
                write!(f, "dimension mismatch: expected {}, got {}", expected, got)
            }
            Self::ConvergenceFailure { method, residual } => {
                write!(f, "{} did not converge (residual = {:e})", method, residual)
            }
        }
    }
}

impl std::error::Error for LinAlgError {}

/// Dense column-major matrix (`data[col * nrows + row]`).
#[derive(Debug, Clone, PartialEq)]
pub struct ColMat {
    pub nrows: usize,
    pub ncols: usize,
    pub data: Vec<f64>,
}

impl ColMat {
    #[inline]
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            data: vec![0.0; nrows * ncols],
        }
    }

    #[inline]
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.set(i, i, 1.0);
        }
        m
    }

    /// Construct from row-major slice (`row_major[r * ncols + c]`).
    pub fn from_row_major(nrows: usize, ncols: usize, row_major: &[f64]) -> Self {
        assert_eq!(
            row_major.len(),
            nrows * ncols,
            "row_major slice length mismatch"
        );
        let mut m = Self::zeros(nrows, ncols);
        for r in 0..nrows {
            for c in 0..ncols {
                m.data[c * nrows + r] = row_major[r * ncols + c];
            }
        }
        m
    }

    /// Construct directly from column-major slice.
    pub fn from_col_major(nrows: usize, ncols: usize, col_major: Vec<f64>) -> Self {
        assert_eq!(
            col_major.len(),
            nrows * ncols,
            "col_major slice length mismatch"
        );
        Self {
            nrows,
            ncols,
            data: col_major,
        }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        assert!(r < self.nrows && c < self.ncols);
        self.data[c * self.nrows + r]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        assert!(r < self.nrows && c < self.ncols);
        self.data[c * self.nrows + r] = val;
    }

    #[inline]
    pub fn add_assign_at(&mut self, r: usize, c: usize, val: f64) {
        assert!(r < self.nrows && c < self.ncols);
        self.data[c * self.nrows + r] += val;
    }

    #[inline]
    pub fn col(&self, c: usize) -> &[f64] {
        let start = c * self.nrows;
        &self.data[start..start + self.nrows]
    }

    #[inline]
    pub fn col_mut(&mut self, c: usize) -> &mut [f64] {
        let start = c * self.nrows;
        &mut self.data[start..start + self.nrows]
    }

    #[inline]
    pub fn fill_zero(&mut self) {
        self.data.fill(0.0);
    }

    #[inline]
    pub fn copy_from(&mut self, other: &ColMat) {
        assert_eq!(self.nrows, other.nrows);
        assert_eq!(self.ncols, other.ncols);
        self.data.copy_from_slice(&other.data);
    }

    pub fn transpose(&self) -> Self {
        let mut t = Self::zeros(self.ncols, self.nrows);
        for c in 0..self.ncols {
            for r in 0..self.nrows {
                t.set(c, r, self.get(r, c));
            }
        }
        t
    }

    pub fn to_row_major(&self) -> Vec<f64> {
        let mut out = vec![0.0; self.nrows * self.ncols];
        for r in 0..self.nrows {
            for c in 0..self.ncols {
                out[r * self.ncols + c] = self.get(r, c);
            }
        }
        out
    }

    pub fn max_abs(&self) -> f64 {
        self.data.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()))
    }

    /// Indices of columns that contain at least one non-zero entry (`|v| > tol`).
    pub fn active_cols(&self, tol: f64) -> Vec<usize> {
        let mut cols = Vec::with_capacity(self.ncols);
        for c in 0..self.ncols {
            if self.col(c).iter().any(|&v| v.abs() > tol) {
                cols.push(c);
            }
        }
        cols
    }

    /// `self * other` allocating a new `ColMat`.
    pub fn mul(&self, other: &ColMat) -> ColMat {
        assert_eq!(self.ncols, other.nrows);
        let mut out = ColMat::zeros(self.nrows, other.ncols);
        dgemm_add(&mut out, self, other);
        out
    }

    /// `self * x` allocating a new `Vec<f64>`.
    pub fn mul_vec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(self.ncols, x.len());
        let mut y = vec![0.0; self.nrows];
        dgemv_add(&mut y, self, x);
        y
    }

    /// `self^T * x` allocating a new `Vec<f64>`.
    pub fn mul_t_vec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(self.nrows, x.len());
        let mut y = vec![0.0; self.ncols];
        for c in 0..self.ncols {
            y[c] = ddot(self.col(c), x);
        }
        y
    }

    /// `self + other`
    pub fn add(&self, other: &ColMat) -> ColMat {
        assert_eq!(self.nrows, other.nrows);
        assert_eq!(self.ncols, other.ncols);
        let mut out = self.clone();
        for (o, &v) in out.data.iter_mut().zip(other.data.iter()) {
            *o += v;
        }
        out
    }

    /// `self - other`
    pub fn sub(&self, other: &ColMat) -> ColMat {
        assert_eq!(self.nrows, other.nrows);
        assert_eq!(self.ncols, other.ncols);
        let mut out = self.clone();
        for (o, &v) in out.data.iter_mut().zip(other.data.iter()) {
            *o -= v;
        }
        out
    }

    pub fn scale(&mut self, alpha: f64) {
        for v in &mut self.data {
            *v *= alpha;
        }
    }
}

// ============================================================================
// ARM64 NEON SIMD & Portable Hot Kernels
// ============================================================================

/// Compute `y[i] += a * x[i]` for `i in 0..len`.
/// Uses ARM64 NEON 4x-unrolled `vfmaq_f64` on `aarch64`.
#[inline(always)]
pub fn daxpy_inplace(y: &mut [f64], x: &[f64], a: f64) {
    assert_eq!(y.len(), x.len());
    if a == 0.0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            daxpy_neon(y.as_mut_ptr(), x.as_ptr(), y.len(), a);
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for (yi, &xi) in y.iter_mut().zip(x.iter()) {
            *yi += a * xi;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn daxpy_neon(y: *mut f64, x: *const f64, len: usize, a: f64) {
    use core::arch::aarch64::*;
    unsafe {
        let va = vdupq_n_f64(a);
        let mut i = 0usize;
        while i + 8 <= len {
            let y0 = vld1q_f64(y.add(i));
            let y1 = vld1q_f64(y.add(i + 2));
            let y2 = vld1q_f64(y.add(i + 4));
            let y3 = vld1q_f64(y.add(i + 6));
            let x0 = vld1q_f64(x.add(i));
            let x1 = vld1q_f64(x.add(i + 2));
            let x2 = vld1q_f64(x.add(i + 4));
            let x3 = vld1q_f64(x.add(i + 6));
            vst1q_f64(y.add(i), vfmaq_f64(y0, x0, va));
            vst1q_f64(y.add(i + 2), vfmaq_f64(y1, x1, va));
            vst1q_f64(y.add(i + 4), vfmaq_f64(y2, x2, va));
            vst1q_f64(y.add(i + 6), vfmaq_f64(y3, x3, va));
            i += 8;
        }
        while i + 2 <= len {
            let y0 = vld1q_f64(y.add(i));
            let x0 = vld1q_f64(x.add(i));
            vst1q_f64(y.add(i), vfmaq_f64(y0, x0, va));
            i += 2;
        }
        if i < len {
            *y.add(i) += a * *x.add(i);
        }
    }
}

/// Dot product `sum_i x[i] * y[i]` with ARM64 NEON acceleration.
#[inline(always)]
pub fn ddot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { ddot_neon(x.as_ptr(), y.as_ptr(), x.len()) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut s = 0.0;
        for (&xi, &yi) in x.iter().zip(y.iter()) {
            s += xi * yi;
        }
        s
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn ddot_neon(x: *const f64, y: *const f64, len: usize) -> f64 {
    use core::arch::aarch64::*;
    unsafe {
        let mut acc0 = vdupq_n_f64(0.0);
        let mut acc1 = vdupq_n_f64(0.0);
        let mut i = 0usize;
        while i + 4 <= len {
            let x0 = vld1q_f64(x.add(i));
            let y0 = vld1q_f64(y.add(i));
            let x1 = vld1q_f64(x.add(i + 2));
            let y1 = vld1q_f64(y.add(i + 2));
            acc0 = vfmaq_f64(acc0, x0, y0);
            acc1 = vfmaq_f64(acc1, x1, y1);
            i += 4;
        }
        acc0 = vaddq_f64(acc0, acc1);
        while i + 2 <= len {
            let x0 = vld1q_f64(x.add(i));
            let y0 = vld1q_f64(y.add(i));
            acc0 = vfmaq_f64(acc0, x0, y0);
            i += 2;
        }
        let mut sum = vgetq_lane_f64(acc0, 0) + vgetq_lane_f64(acc0, 1);
        if i < len {
            sum += *x.add(i) * *y.add(i);
        }
        sum
    }
}

/// `c += a * b` for column-major matrices (`c` is `m x n`, `a` is `m x k`, `b` is `k x n`).
#[inline]
pub fn dgemm_add(c: &mut ColMat, a: &ColMat, b: &ColMat) {
    let m = a.nrows;
    let k = a.ncols;
    let n = b.ncols;
    assert_eq!(c.nrows, m);
    assert_eq!(c.ncols, n);
    assert_eq!(b.nrows, k);

    for j in 0..n {
        let b_col = &b.data[j * k..(j + 1) * k];
        let c_col = &mut c.data[j * m..(j + 1) * m];
        for p in 0..k {
            let bpj = b_col[p];
            if bpj != 0.0 {
                let a_col = &a.data[p * m..(p + 1) * m];
                daxpy_inplace(c_col, a_col, bpj);
            }
        }
    }
}

/// Exact structural-sparsity-aware `c += a * b` using precomputed non-zero columns
/// of `a` and `b`. Produces mathematically identical results to dense `dgemm_add`.
#[inline]
pub fn dgemm_add_active(
    c: &mut ColMat,
    a: &ColMat,
    b: &ColMat,
    a_active_cols: &[usize],
    b_active_cols: &[usize],
) {
    let m = a.nrows;
    let k = a.ncols;
    assert_eq!(c.nrows, m);
    assert_eq!(b.nrows, k);

    for &j in b_active_cols {
        let b_col = &b.data[j * k..(j + 1) * k];
        let c_col = &mut c.data[j * m..(j + 1) * m];
        for &p in a_active_cols {
            let bpj = b_col[p];
            if bpj != 0.0 {
                let a_col = &a.data[p * m..(p + 1) * m];
                daxpy_inplace(c_col, a_col, bpj);
            }
        }
    }
}

/// `c = a * b^T` (allocating result).
pub fn dgemm_nt(a: &ColMat, b: &ColMat) -> ColMat {
    assert_eq!(a.ncols, b.ncols);
    let m = a.nrows;
    let k = a.ncols;
    let n = b.nrows;
    let mut c = ColMat::zeros(m, n);
    for p in 0..k {
        let a_col = a.col(p);
        let b_col = b.col(p);
        for j in 0..n {
            let bjp = b_col[j];
            if bjp != 0.0 {
                daxpy_inplace(c.col_mut(j), a_col, bjp);
            }
        }
    }
    c
}

/// `y += a * x` (column-major AXPY).
#[inline]
pub fn dgemv_add(y: &mut [f64], a: &ColMat, x: &[f64]) {
    let m = a.nrows;
    let k = a.ncols;
    assert_eq!(y.len(), m);
    assert_eq!(x.len(), k);
    for p in 0..k {
        let xp = x[p];
        if xp != 0.0 {
            let a_col = &a.data[p * m..(p + 1) * m];
            daxpy_inplace(y, a_col, xp);
        }
    }
}

/// Accumulate narrow column blocks in registers instead of streaming y for each column.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn narrow_add<const N: usize>(y: &mut [f64], a: &ColMat, x: &[f64], cols: &[usize]) {
    let mut acc: [f64; N] = y[..].try_into().unwrap();
    for &p in cols {
        let value = x[p];
        let col = &a.data[p * N..(p + 1) * N];
        for i in 0..N {
            acc[i] = value.mul_add(col[i], acc[i]);
        }
    }
    y.copy_from_slice(&acc);
}

/// `y += a * x` iterating only over `active_cols` of `a`.
#[inline]
pub fn dgemv_add_active(y: &mut [f64], a: &ColMat, x: &[f64], active_cols: &[usize]) {
    let m = a.nrows;
    assert_eq!(y.len(), m);
    #[cfg(target_arch = "aarch64")]
    match m {
        6 => return narrow_add::<6>(y, a, x, active_cols),
        12 => return narrow_add::<12>(y, a, x, active_cols),
        20 => return narrow_add::<20>(y, a, x, active_cols),
        _ => {}
    }
    for &p in active_cols {
        let xp = x[p];
        if xp != 0.0 {
            let a_col = &a.data[p * m..(p + 1) * m];
            daxpy_inplace(y, a_col, xp);
        }
    }
}

// ============================================================================
// LU Factorization with Partial Pivoting (Zero-Allocation In-Place)
// ============================================================================

/// In-place LU factorization with partial pivoting on column-major `n x n` matrix `a`.
///
/// Follows LAPACK `dgetrf` storage:
/// - `L` (unit lower triangular) stored strictly below diagonal.
/// - `U` (upper triangular) stored on and above diagonal.
/// - `piv[k]` stores the pivot row index swapped with row `k` (applied across all columns `0..n`).
///
/// Returns `Ok(log_abs_det)` = `sum_k ln(|U[k,k]|)`.
#[inline]
pub fn lu_factor_inplace(a: &mut [f64], piv: &mut [usize], n: usize) -> Result<f64, LinAlgError> {
    assert_eq!(a.len(), n.checked_mul(n).unwrap());
    assert_eq!(piv.len(), n);
    let mut log_abs_det = 0.0;

    for k in 0..n {
        let col_k_off = k * n;
        // Find pivot in rows k..n of column k
        let mut p = k;
        let mut max_val = unsafe { (*a.get_unchecked(col_k_off + k)).abs() };
        for i in (k + 1)..n {
            let v = unsafe { (*a.get_unchecked(col_k_off + i)).abs() };
            if v > max_val {
                max_val = v;
                p = i;
            }
        }
        if max_val <= 1e-14 || !max_val.is_finite() {
            return Err(LinAlgError::SingularMatrix {
                pivot_index: k,
                pivot_abs: max_val,
            });
        }
        piv[k] = p;
        if p != k {
            // Swap rows k and p across all columns 0..n (contiguous permutation for L & U)
            for j in 0..n {
                let off = j * n;
                a.swap(off + k, off + p);
            }
        }

        let diag = unsafe { *a.get_unchecked(col_k_off + k) };
        log_abs_det += diag.abs().ln();
        let inv_diag = 1.0 / diag;

        // Scale column k below diagonal: L[k+1..n, k] = A[k+1..n, k] / diag
        for i in (k + 1)..n {
            unsafe {
                *a.get_unchecked_mut(col_k_off + i) *= inv_diag;
            }
        }

        // Trailing submatrix update: for each col j > k:
        // A[k+1..n, j] -= A[k, j] * L[k+1..n, k]
        let rem = n - (k + 1);
        if rem > 0 {
            let (left, right) = a.split_at_mut((k + 1) * n);
            let l_col = &left[col_k_off + k + 1..col_k_off + n];
            for j_rel in 0..(n - k - 1) {
                let col_j = &mut right[j_rel * n..(j_rel + 1) * n];
                let u_kj = col_j[k];
                if u_kj != 0.0 {
                    daxpy_inplace(&mut col_j[k + 1..n], l_col, -u_kj);
                }
            }
        }
    }

    Ok(log_abs_det)
}

/// Solve `M x = b` in-place using pre-factored `(lu, piv)` from `lu_factor_inplace`.
#[inline]
pub fn lu_solve_vec_inplace(lu: &[f64], piv: &[usize], n: usize, b: &mut [f64]) {
    assert_eq!(lu.len(), n.checked_mul(n).unwrap());
    assert_eq!(piv.len(), n);
    assert_eq!(b.len(), n);

    // Apply row permutations
    for k in 0..n {
        let p = piv[k];
        if p != k {
            b.swap(k, p);
        }
    }

    // Forward substitution: L y = P b (unit lower triangular, column-oriented AXPY)
    for k in 0..n {
        let bk = b[k];
        if bk != 0.0 && k + 1 < n {
            let l_col = &lu[k * n + k + 1..k * n + n];
            daxpy_inplace(&mut b[k + 1..n], l_col, -bk);
        }
    }

    // Backward substitution: U x = y (column-oriented AXPY)
    for k in (0..n).rev() {
        let diag = unsafe { *lu.get_unchecked(k * n + k) };
        let xk = b[k] / diag;
        unsafe {
            *b.get_unchecked_mut(k) = xk;
        }
        if xk != 0.0 && k > 0 {
            let u_col = &lu[k * n..k * n + k];
            daxpy_inplace(&mut b[0..k], u_col, -xk);
        }
    }
}

/// Solve `M X = B` in-place where `B` is column-major `n x nrhs`.
/// Processes 4 RHS columns at a time when possible to reuse `LU` values in registers.
#[inline]
pub fn lu_solve_mat_inplace(lu: &[f64], piv: &[usize], n: usize, nrhs: usize, b: &mut [f64]) {
    assert_eq!(b.len(), n.checked_mul(nrhs).unwrap());
    assert_eq!(lu.len(), n.checked_mul(n).unwrap());
    assert_eq!(piv.len(), n);
    let mut col = 0;
    while col + 4 <= nrhs {
        let base = col * n;
        let b4 = &mut b[base..base + 4 * n];
        // Apply row permutations to all 4 columns
        for k in 0..n {
            let p = piv[k];
            if p != k {
                b4.swap(k, p);
                b4.swap(n + k, n + p);
                b4.swap(2 * n + k, 2 * n + p);
                b4.swap(3 * n + k, 3 * n + p);
            }
        }
        // Forward substitution: L y = P b (reusing l_col across 4 RHS columns!)
        for k in 0..n {
            if k + 1 < n {
                let l_col = &lu[k * n + k + 1..k * n + n];
                let (c0, rest) = b4.split_at_mut(n);
                let (c1, rest) = rest.split_at_mut(n);
                let (c2, c3) = rest.split_at_mut(n);
                let v0 = c0[k];
                let v1 = c1[k];
                let v2 = c2[k];
                let v3 = c3[k];
                if v0 != 0.0 {
                    daxpy_inplace(&mut c0[k + 1..n], l_col, -v0);
                }
                if v1 != 0.0 {
                    daxpy_inplace(&mut c1[k + 1..n], l_col, -v1);
                }
                if v2 != 0.0 {
                    daxpy_inplace(&mut c2[k + 1..n], l_col, -v2);
                }
                if v3 != 0.0 {
                    daxpy_inplace(&mut c3[k + 1..n], l_col, -v3);
                }
            }
        }
        // Backward substitution: U x = y (reusing u_col & inv_diag across 4 RHS columns!)
        for k in (0..n).rev() {
            let inv_diag = 1.0 / unsafe { *lu.get_unchecked(k * n + k) };
            let (c0, rest) = b4.split_at_mut(n);
            let (c1, rest) = rest.split_at_mut(n);
            let (c2, c3) = rest.split_at_mut(n);
            let x0 = c0[k] * inv_diag;
            let x1 = c1[k] * inv_diag;
            let x2 = c2[k] * inv_diag;
            let x3 = c3[k] * inv_diag;
            unsafe {
                *c0.get_unchecked_mut(k) = x0;
                *c1.get_unchecked_mut(k) = x1;
                *c2.get_unchecked_mut(k) = x2;
                *c3.get_unchecked_mut(k) = x3;
            }
            if k > 0 {
                let u_col = &lu[k * n..k * n + k];
                if x0 != 0.0 {
                    daxpy_inplace(&mut c0[0..k], u_col, -x0);
                }
                if x1 != 0.0 {
                    daxpy_inplace(&mut c1[0..k], u_col, -x1);
                }
                if x2 != 0.0 {
                    daxpy_inplace(&mut c2[0..k], u_col, -x2);
                }
                if x3 != 0.0 {
                    daxpy_inplace(&mut c3[0..k], u_col, -x3);
                }
            }
        }
        col += 4;
    }
    while col < nrhs {
        lu_solve_vec_inplace(lu, piv, n, &mut b[col * n..(col + 1) * n]);
        col += 1;
    }
}

/// Convenience: solve `A X = B` allocating a copy of `A` and returning `X`.
pub fn solve_linear_mat(a: &ColMat, b: &ColMat) -> Result<ColMat, LinAlgError> {
    assert_eq!(a.nrows, a.ncols);
    assert_eq!(a.nrows, b.nrows);
    let n = a.nrows;
    let mut lu = a.data.clone();
    let mut piv = vec![0usize; n];
    lu_factor_inplace(&mut lu, &mut piv, n)?;
    let mut x = b.clone();
    lu_solve_mat_inplace(&lu, &piv, n, b.ncols, &mut x.data);
    Ok(x)
}

/// Convenience: solve `A x = b` returning `(x, log_abs_det_A)`.
pub fn solve_linear_vec_with_logdet(a: &ColMat, b: &[f64]) -> Result<(Vec<f64>, f64), LinAlgError> {
    assert_eq!(a.nrows, a.ncols);
    assert_eq!(a.nrows, b.len());
    let n = a.nrows;
    let mut lu = a.data.clone();
    let mut piv = vec![0usize; n];
    let logdet = lu_factor_inplace(&mut lu, &mut piv, n)?;
    let mut x = b.to_vec();
    lu_solve_vec_inplace(&lu, &piv, n, &mut x);
    Ok((x, logdet))
}

/// Invert a square matrix via LU.
pub fn invert_matrix(a: &ColMat) -> Result<ColMat, LinAlgError> {
    let eye = ColMat::identity(a.nrows);
    solve_linear_mat(a, &eye)
}

// ============================================================================
// Cholesky Factorization (SPD)
// ============================================================================

/// Compute lower-triangular Cholesky factor `L` such that `A = L L^T`.
/// Returns `(L, log_det_A)`.
pub fn cholesky_lower(a: &ColMat) -> Result<(ColMat, f64), LinAlgError> {
    assert_eq!(a.nrows, a.ncols);
    let n = a.nrows;
    let mut l = ColMat::zeros(n, n);
    let mut log_det = 0.0;

    for j in 0..n {
        let mut sum = a.get(j, j);
        for k in 0..j {
            let ljk = l.get(j, k);
            sum -= ljk * ljk;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return Err(LinAlgError::NotPositiveDefinite {
                index: j,
                value: sum,
            });
        }
        let diag = sum.sqrt();
        l.set(j, j, diag);
        log_det += 2.0 * diag.ln();
        let inv_diag = 1.0 / diag;

        for i in (j + 1)..n {
            let mut s = 0.5 * (a.get(i, j) + a.get(j, i));
            for k in 0..j {
                s -= l.get(i, k) * l.get(j, k);
            }
            l.set(i, j, s * inv_diag);
        }
    }

    Ok((l, log_det))
}

/// Solve `L L^T x = b` given lower Cholesky factor `L`.
pub fn cholesky_solve_vec(l: &ColMat, b: &[f64]) -> Vec<f64> {
    let mut x = b.to_vec();
    cholesky_solve_into(l, &mut x);
    x
}

pub fn cholesky_solve_into(l: &ColMat, x: &mut [f64]) {
    let n = l.nrows;
    assert_eq!(n, x.len());
    // Forward substitution: L y = b
    for j in 0..n {
        x[j] /= l.get(j, j);
        let xj = x[j];
        if xj != 0.0 && j + 1 < n {
            let l_col = &l.col(j)[j + 1..n];
            daxpy_inplace(&mut x[j + 1..n], l_col, -xj);
        }
    }
    // Backward substitution: L^T x = y
    for i in (0..n).rev() {
        let mut s = x[i];
        for r in (i + 1)..n {
            s -= l.get(r, i) * x[r];
        }
        x[i] = s / l.get(i, i);
    }
}

/// Solve `L L^T X = B` given lower Cholesky factor `L`.
pub fn cholesky_solve_mat(l: &ColMat, b: &ColMat) -> ColMat {
    let mut out = b.clone();
    for c in 0..b.ncols {
        cholesky_solve_into(l, out.col_mut(c));
    }
    out
}

/// Compute `A^{-1}` and `log det(A)` for symmetric positive-definite `A`. No implicit ridge.
pub fn spd_inv_and_logdet(a: &ColMat) -> Result<(ColMat, f64), LinAlgError> {
    let (l, log_det) = cholesky_lower(a)?;
    Ok((cholesky_solve_mat(&l, &ColMat::identity(a.nrows)), log_det))
}

// ============================================================================
// Discrete Lyapunov Equation Solver (Smith Doubling)
// ============================================================================

/// Solve discrete Lyapunov equation `X = P X P^T + Q` via Smith's doubling algorithm.
/// Requires `P` to be stable (`rho(P) < 1`). Converges quadratically in ~8-15 iterations.
pub fn solve_discrete_lyapunov(
    p: &ColMat,
    q: &ColMat,
    max_iter: usize,
    tol: f64,
) -> Result<ColMat, LinAlgError> {
    assert_eq!(p.nrows, p.ncols);
    assert_eq!(q.nrows, p.nrows);
    assert_eq!(q.ncols, p.nrows);

    let mut pk = p.clone();
    let mut xk = q.clone();
    for _ in 0..max_iter {
        let px = pk.mul(&xk);
        let pxpt = dgemm_nt(&px, &pk);
        let mut diff = 0.0_f64;
        for (x_el, &add_el) in xk.data.iter_mut().zip(pxpt.data.iter()) {
            *x_el += add_el;
            diff = diff.max(add_el.abs());
        }
        let pk_next = pk.mul(&pk);
        let pk_norm = pk_next.max_abs();
        pk = pk_next;
        if diff < tol && pk_norm < tol {
            // Symmetrize
            let n = xk.nrows;
            for i in 0..n {
                for j in (i + 1)..n {
                    let avg = 0.5 * (xk.get(i, j) + xk.get(j, i));
                    xk.set(i, j, avg);
                    xk.set(j, i, avg);
                }
            }
            return Ok(xk);
        }
    }
    Err(LinAlgError::ConvergenceFailure {
        method: "discrete_lyapunov_doubling",
        residual: pk.max_abs(),
    })
}

// ============================================================================
// Real Nonsymmetric Eigenvalues: Hessenberg + Francis Double-Shift QR
// ============================================================================

/// Complex eigenvalue `(re, im)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    #[inline]
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
}

/// Compute all eigenvalues of a general real square matrix via Householder Hessenberg
/// reduction followed by implicit Francis double-shift QR iteration.
pub fn real_eigenvalues(a: &ColMat) -> Result<Vec<Complex64>, LinAlgError> {
    assert_eq!(a.nrows, a.ncols);
    let n = a.nrows;
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return Ok(vec![Complex64 {
            re: a.get(0, 0),
            im: 0.0,
        }]);
    }

    // Work in row-major `h[r * n + c]` for textbook Francis QR clarity
    let mut h = a.to_row_major();
    let idx = |r: usize, c: usize| r * n + c;

    // 1. Reduce to upper Hessenberg form via Householder reflections
    for k in 0..(n.saturating_sub(2)) {
        let mut scale = 0.0_f64;
        for i in (k + 1)..n {
            scale += h[idx(i, k)].abs();
        }
        if scale == 0.0 {
            continue;
        }
        let mut norm2 = 0.0_f64;
        for i in (k + 1)..n {
            h[idx(i, k)] /= scale;
            norm2 += h[idx(i, k)] * h[idx(i, k)];
        }
        let mut g = norm2.sqrt();
        if h[idx(k + 1, k)] > 0.0 {
            g = -g;
        }
        let beta = norm2 - h[idx(k + 1, k)] * g;
        h[idx(k + 1, k)] -= g;

        // Apply from left: H[k+1..n, k+1..n] -= (u (u^T H)) / beta
        for j in (k + 1)..n {
            let mut s = 0.0;
            for i in (k + 1)..n {
                s += h[idx(i, k)] * h[idx(i, j)];
            }
            s /= beta;
            for i in (k + 1)..n {
                h[idx(i, j)] -= s * h[idx(i, k)];
            }
        }
        // Apply from right: H[0..n, k+1..n] -= ((H u) u^T) / beta
        for i in 0..n {
            let mut s = 0.0;
            for j in (k + 1)..n {
                s += h[idx(i, j)] * h[idx(j, k)];
            }
            s /= beta;
            for j in (k + 1)..n {
                h[idx(i, j)] -= s * h[idx(j, k)];
            }
        }
        h[idx(k + 1, k)] = scale * g;
        for i in (k + 2)..n {
            h[idx(i, k)] = 0.0;
        }
    }

    // 2. Implicit Francis double-shift QR iteration (EISPACK hqr)
    let eps = f64::EPSILON;
    let mut eigs = Vec::with_capacity(n);
    let mut norm = 0.0_f64;
    for i in 0..n {
        for j in i.saturating_sub(1)..n {
            norm += h[idx(i, j)].abs();
        }
    }
    if norm == 0.0 {
        for _ in 0..n {
            eigs.push(Complex64 { re: 0.0, im: 0.0 });
        }
        return Ok(eigs);
    }

    let mut nn = n; // active size (deflated from bottom-right)
    let mut total_iter = 0usize;
    let max_total_iter = 60 * n.max(10);
    let mut iter_since_deflate = 0usize;
    let mut t_shift = 0.0_f64;

    while nn > 0 {
        if total_iter > max_total_iter {
            return Err(LinAlgError::ConvergenceFailure {
                method: "francis_qr",
                residual: norm,
            });
        }
        let en = nn - 1;
        // Look for single small sub-diagonal element
        let mut l = en;
        while l > 0 {
            let mut s = h[idx(l - 1, l - 1)].abs() + h[idx(l, l)].abs();
            if s == 0.0 {
                s = norm;
            }
            if h[idx(l, l - 1)].abs() <= eps * s {
                h[idx(l, l - 1)] = 0.0;
                break;
            }
            l -= 1;
        }

        let x = h[idx(en, en)];
        if l == en {
            // One real eigenvalue converged
            eigs.push(Complex64 {
                re: x + t_shift,
                im: 0.0,
            });
            nn -= 1;
            iter_since_deflate = 0;
        } else {
            let y = h[idx(en - 1, en - 1)];
            let w = h[idx(en, en - 1)] * h[idx(en - 1, en)];
            if l == en - 1 {
                // 2x2 block converged
                let p = 0.5 * (y - x);
                let q = p * p + w;
                let z = q.abs().sqrt();
                let x_shifted = x + t_shift;
                if q >= 0.0 {
                    let z = if p >= 0.0 { p + z } else { p - z };
                    eigs.push(Complex64 {
                        re: x_shifted + z,
                        im: 0.0,
                    });
                    eigs.push(Complex64 {
                        re: if z != 0.0 {
                            x_shifted - w / z
                        } else {
                            x_shifted + z
                        },
                        im: 0.0,
                    });
                } else {
                    eigs.push(Complex64 {
                        re: x_shifted + p,
                        im: z,
                    });
                    eigs.push(Complex64 {
                        re: x_shifted + p,
                        im: -z,
                    });
                }
                nn -= 2;
                iter_since_deflate = 0;
            } else {
                // Perform Francis double shift step on h[l..=en, l..=en]
                total_iter += 1;
                iter_since_deflate += 1;
                let (mut xx, mut yy, mut ww) = (x, y, w);
                if iter_since_deflate == 10 || iter_since_deflate == 20 {
                    t_shift += xx;
                    for i in 0..nn {
                        h[idx(i, i)] -= xx;
                    }
                    let s = h[idx(en, en - 1)].abs() + h[idx(en - 1, en - 2)].abs();
                    xx = 0.75 * s;
                    yy = 0.75 * s;
                    ww = -0.4375 * s * s;
                }

                // Look for two consecutive small sub-diagonal elements
                let mut m = en - 2;
                let mut p_val;
                let mut q_val;
                let mut r_val;
                loop {
                    let zz = h[idx(m, m)];
                    let r = xx - zz;
                    let s = yy - zz;
                    p_val = (r * s - ww) / h[idx(m + 1, m)] + h[idx(m, m + 1)];
                    q_val = h[idx(m + 1, m + 1)] - zz - r - s;
                    r_val = h[idx(m + 2, m + 1)];
                    let sc = p_val.abs() + q_val.abs() + r_val.abs();
                    if sc != 0.0 {
                        p_val /= sc;
                        q_val /= sc;
                        r_val /= sc;
                    }
                    if m == l {
                        break;
                    }
                    let lhs = h[idx(m, m - 1)].abs() * (q_val.abs() + r_val.abs());
                    let rhs = p_val.abs()
                        * (h[idx(m - 1, m - 1)].abs() + zz.abs() + h[idx(m + 1, m + 1)].abs());
                    if lhs <= eps * rhs {
                        break;
                    }
                    m -= 1;
                }

                for i in (m + 2)..=en {
                    h[idx(i, i - 2)] = 0.0;
                    if i != m + 2 {
                        h[idx(i, i - 3)] = 0.0;
                    }
                }

                // Double QR step involving rows l..=en and columns m..=en
                for k in m..en {
                    let notlast = k != en - 1;
                    if k != m {
                        p_val = h[idx(k, k - 1)];
                        q_val = h[idx(k + 1, k - 1)];
                        r_val = if notlast { h[idx(k + 2, k - 1)] } else { 0.0 };
                        let sc = p_val.abs() + q_val.abs() + r_val.abs();
                        if sc == 0.0 {
                            continue;
                        }
                        p_val /= sc;
                        q_val /= sc;
                        r_val /= sc;
                    }
                    let mut s = (p_val * p_val + q_val * q_val + r_val * r_val).sqrt();
                    if p_val < 0.0 {
                        s = -s;
                    }
                    if s != 0.0 {
                        if k != m {
                            h[idx(k, k - 1)] = -s
                                * (h[idx(k, k - 1)].abs()
                                    + h[idx(k + 1, k - 1)].abs()
                                    + if notlast {
                                        h[idx(k + 2, k - 1)].abs()
                                    } else {
                                        0.0
                                    });
                        } else if l != m {
                            h[idx(k, k - 1)] = -h[idx(k, k - 1)];
                        }
                        p_val += s;
                        let x_r = p_val / s;
                        let y_r = q_val / s;
                        let z_r = r_val / s;
                        q_val /= p_val;
                        r_val /= p_val;

                        // Row modification
                        for j in k..nn {
                            let mut pp = h[idx(k, j)] + q_val * h[idx(k + 1, j)];
                            if notlast {
                                pp += r_val * h[idx(k + 2, j)];
                                h[idx(k + 2, j)] -= pp * z_r;
                            }
                            h[idx(k + 1, j)] -= pp * y_r;
                            h[idx(k, j)] -= pp * x_r;
                        }

                        // Column modification
                        let j_max = (k + 3).min(en);
                        for i in l..=j_max {
                            let mut pp = x_r * h[idx(i, k)] + y_r * h[idx(i, k + 1)];
                            if notlast {
                                pp += z_r * h[idx(i, k + 2)];
                                h[idx(i, k + 2)] -= pp * r_val;
                            }
                            h[idx(i, k + 1)] -= pp * q_val;
                            h[idx(i, k)] -= pp;
                        }
                    }
                }
            }
        }
    }

    Ok(eigs)
}

/// Spectral radius `max_i |lambda_i(A)|`.
pub fn spectral_radius(a: &ColMat) -> Result<f64, LinAlgError> {
    let eigs = real_eigenvalues(a)?;
    Ok(eigs.into_iter().map(|z| z.abs()).fold(0.0_f64, f64::max))
}

// ============================================================================
// Deterministic PRNG (Xoshiro256**) + Normal Draws (Zero External Deps)
// ============================================================================

#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
    spare: Option<f64>,
}

impl Rng {
    pub fn seed_from_u64(mut seed: u64) -> Self {
        let mut s = [0u64; 4];
        for slot in &mut s {
            // SplitMix64 seeding
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            *slot = z ^ (z >> 31);
        }
        Self { s, spare: None }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // Uniform in (0, 1]
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        if u == 0.0 { 1e-16 } else { u }
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}
