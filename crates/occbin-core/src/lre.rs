//! Linear Rational Expectations (LRE) solver for the reference regime:
//! `A E_t[x_{t+1}] + B x_t + C x_{t-1} + E eps_t = 0`.
//!
//! Solves the quadratic matrix equation `A P^2 + B P + C = 0` via Cyclic Reduction
//! (Bini, Latouche & Meini; Dynare `cycle_reduction`) and verifies Blanchard-Kahn
//! determinacy via exact spectral radii `rho(P) < 1` and `rho(-(A P + B)^{-1} A) < 1`.

use crate::linalg::{
    ColMat, LinAlgError, dgemm_add, lu_factor_inplace, lu_solve_mat_inplace, solve_linear_mat,
    spectral_radius,
};
use std::fmt;

/// Linear rational expectations solution `x_t = P x_{t-1} + Q eps_t`.
#[derive(Debug, Clone)]
pub struct LreSolution {
    /// Transition matrix `P` (`n x n`).
    pub p: ColMat,
    /// Shock impact matrix `Q = -(A P + B)^{-1} E` (`n x k`).
    pub q: ColMat,
    /// Forward matrix `F = -(A P + B)^{-1} A` (`n x n`), used for anticipated news shocks & BK check.
    pub f: ColMat,
    /// Spectral radius `rho(P)`. Must be `< 1.0` for stability.
    pub rho_p: f64,
    /// Spectral radius `rho(F)`. Must be `< 1.0` for uniqueness (Blanchard-Kahn).
    pub rho_f: f64,
    /// Residual `||A P^2 + B P + C||_inf`.
    pub residual: f64,
    /// Number of Cyclic Reduction iterations.
    pub iterations: usize,
}

#[derive(Debug, Clone)]
pub enum LreError {
    InvalidModel(&'static str),
    LinAlg(LinAlgError),
    Indeterminate { rho_p: f64, rho_f: f64 },
    Unstable { rho_p: f64, rho_f: f64 },
    NonConvergent { residual: f64 },
}

impl fmt::Display for LreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidModel(reason) => write!(f, "invalid model: {reason}"),
            Self::LinAlg(e) => write!(f, "LRE linear algebra error: {}", e),
            Self::Indeterminate { rho_p, rho_f } => write!(
                f,
                "Blanchard-Kahn indeterminacy: rho(P) = {:.6}, rho(F) = {:.6} (requires rho(F) < 1)",
                rho_p, rho_f
            ),
            Self::Unstable { rho_p, rho_f } => write!(
                f,
                "Blanchard-Kahn instability: rho(P) = {:.6}, rho(F) = {:.6} (requires rho(P) < 1)",
                rho_p, rho_f
            ),
            Self::NonConvergent { residual } => {
                write!(
                    f,
                    "Cyclic Reduction did not converge (residual = {:e})",
                    residual
                )
            }
        }
    }
}

impl std::error::Error for LreError {}

impl From<LinAlgError> for LreError {
    fn from(e: LinAlgError) -> Self {
        Self::LinAlg(e)
    }
}

/// Solve `A E_t[x_{t+1}] + B x_t + C x_{t-1} + E eps_t = 0` for the unique saddle-path
/// rational expectations decision rule `x_t = P x_{t-1} + Q eps_t`.
pub fn solve_lre(
    a: &ColMat,
    b: &ColMat,
    c: &ColMat,
    e: &ColMat,
    max_iter: usize,
    tol: f64,
) -> Result<LreSolution, LreError> {
    let n = a.nrows;
    assert_eq!(a.ncols, n);
    assert_eq!(b.nrows, n);
    assert_eq!(b.ncols, n);
    assert_eq!(c.nrows, n);
    assert_eq!(c.ncols, n);
    assert_eq!(e.nrows, n);

    if n == 0
        || !tol.is_finite()
        || tol <= 0.
        || [a, b, c, e]
            .iter()
            .any(|m| m.data.iter().any(|v| !v.is_finite()))
    {
        return Err(LreError::NonConvergent { residual: f64::NAN });
    }
    let (p, iterations) = match cyclic_reduction(a, b, c, max_iter, tol) {
        Ok(res) => res,
        Err(_) => {
            // Fallback: Möbius shift `P = s I + P_tilde` with small shift `s` to make B_tilde nonsingular
            let mut solved = None;
            for &shift in &[0.05_f64, -0.05, 0.15, -0.15, 0.3] {
                // Substitute P = shift * I + P_tilde into A P^2 + B P + C = 0:
                // A P_tilde^2 + (B + 2*shift*A) P_tilde + (shift^2 A + shift B + C) = 0
                let mut b_s = b.clone();
                for (bi, &ai) in b_s.data.iter_mut().zip(a.data.iter()) {
                    *bi += 2.0 * shift * ai;
                }
                let mut c_s = c.clone();
                for i in 0..c_s.data.len() {
                    c_s.data[i] += shift * shift * a.data[i] + shift * b.data[i];
                }
                if let Ok((mut p_tilde, it)) = cyclic_reduction(a, &b_s, &c_s, max_iter, tol) {
                    for i in 0..n {
                        p_tilde.add_assign_at(i, i, shift);
                    }
                    let res = lre_residual(a, b, c, &p_tilde);
                    if res < 1e-8 {
                        solved = Some((p_tilde, it));
                        break;
                    }
                }
            }
            solved.ok_or(LreError::NonConvergent { residual: f64::NAN })?
        }
    };

    let residual = lre_residual(a, b, c, &p);
    if residual > 1e-7 || !residual.is_finite() {
        return Err(LreError::NonConvergent { residual });
    }

    // M = A * P + B
    let mut m = b.clone();
    dgemm_add(&mut m, a, &p);

    // Solve M * Q = -E and M * F = -A
    let mut neg_e = e.clone();
    neg_e.scale(-1.0);
    let q = solve_linear_mat(&m, &neg_e)?;

    let mut neg_a = a.clone();
    neg_a.scale(-1.0);
    let f = solve_linear_mat(&m, &neg_a)?;

    // Verify Blanchard-Kahn determinacy: rho(P) < 1 and rho(F) < 1
    let rho_p = spectral_radius(&p)?;
    let rho_f = spectral_radius(&f)?;

    if !rho_p.is_finite() || rho_p >= 1.0 {
        return Err(LreError::Unstable { rho_p, rho_f });
    }
    if !rho_f.is_finite() || rho_f >= 1.0 {
        return Err(LreError::Indeterminate { rho_p, rho_f });
    }

    Ok(LreSolution {
        p,
        q,
        f,
        rho_p,
        rho_f,
        residual,
        iterations,
    })
}

/// Cyclic Reduction (Bini, Latouche & Meini) for `A P^2 + B P + C = 0`.
fn cyclic_reduction(
    a: &ColMat,
    b: &ColMat,
    c: &ColMat,
    max_iter: usize,
    tol: f64,
) -> Result<(ColMat, usize), LreError> {
    let n = a.nrows;
    let mut ak = a.clone();
    let mut bk = b.clone();
    let mut ck = c.clone();
    let mut b_hat = b.clone();

    let mut lu = vec![0.0; n * n];
    let mut piv = vec![0usize; n];
    let mut rhs = vec![0.0; n * 2 * n]; // [A_k, C_k]

    for iter in 1..=max_iter {
        // Factor B_k
        lu.copy_from_slice(&bk.data);
        lu_factor_inplace(&mut lu, &mut piv, n)?;

        // Solve B_k * [W_a, W_c] = [A_k, C_k]
        rhs[0..n * n].copy_from_slice(&ak.data);
        rhs[n * n..2 * n * n].copy_from_slice(&ck.data);
        lu_solve_mat_inplace(&lu, &piv, n, 2 * n, &mut rhs);

        let w_a = ColMat::from_col_major(n, n, rhs[0..n * n].to_vec());
        let w_c = ColMat::from_col_major(n, n, rhs[n * n..2 * n * n].to_vec());

        // T1 = A_k * W_c, T2 = C_k * W_a
        let t1 = ak.mul(&w_c);
        let t2 = ck.mul(&w_a);

        // A_{k+1} = -A_k * W_a, C_{k+1} = -C_k * W_c
        let mut a_next = ak.mul(&w_a);
        a_next.scale(-1.0);
        let mut c_next = ck.mul(&w_c);
        c_next.scale(-1.0);

        // B_{k+1} = B_k - T1 - T2, B_hat_{k+1} = B_hat_k - T1
        for i in 0..n * n {
            bk.data[i] -= t1.data[i] + t2.data[i];
            b_hat.data[i] -= t1.data[i];
        }

        ak = a_next;
        ck = c_next;

        let c_norm = ck.max_abs();
        let a_norm = ak.max_abs();
        if c_norm < tol || (a_norm < tol && iter >= 4) {
            // Solve B_hat * P = -C
            let mut neg_c = c.clone();
            neg_c.scale(-1.0);
            let p = solve_linear_mat(&b_hat, &neg_c)?;
            let res = lre_residual(a, b, c, &p);
            if res < 1e-10 || c_norm < tol {
                return Ok((p, iter));
            }
        }
    }

    // One final check at max_iter
    let mut neg_c = c.clone();
    neg_c.scale(-1.0);
    if let Ok(p) = solve_linear_mat(&b_hat, &neg_c) {
        let res = lre_residual(a, b, c, &p);
        if res < 1e-8 {
            return Ok((p, max_iter));
        }
        return Err(LreError::NonConvergent { residual: res });
    }
    Err(LreError::NonConvergent {
        residual: ck.max_abs(),
    })
}

/// Compute `||A P^2 + B P + C||_inf`.
pub fn lre_residual(a: &ColMat, b: &ColMat, c: &ColMat, p: &ColMat) -> f64 {
    let p2 = p.mul(p);
    let ap2 = a.mul(&p2);
    let bp = b.mul(p);
    let mut max_err = 0.0_f64;
    for i in 0..c.data.len() {
        let v = (ap2.data[i] + bp.data[i] + c.data[i]).abs();
        if v > max_err {
            max_err = v;
        }
    }
    max_err
}
