//! Piecewise-linear DSGE model representation for 1-constraint (2 regimes)
//! and 2-constraint (4 regimes) OccBin systems.

use crate::linalg::ColMat;
use crate::lre::{LreError, LreSolution, solve_lre};

/// Structural matrices for a single regime `r`:
/// `A_r E_t[x_{t+1}] + B_r x_t + C_r x_{t-1} + D_r + E_r eps_t = 0`.
#[derive(Debug, Clone)]
pub struct RegimeMatrices {
    pub a: ColMat,
    pub b: ColMat,
    pub c: ColMat,
    /// Constant intercept vector `D_r` (`n`), typically zero in reference regime `r = 0`.
    pub d: Vec<f64>,
    /// Shock loading matrix `E_r` (`n x k`).
    pub e: ColMat,
    /// Precomputed non-zero column indices of `A_r` (exact algebraic sparsity).
    pub a_active_cols: Vec<usize>,
    /// Precomputed non-zero column indices of `C_r` (exact algebraic sparsity).
    pub c_active_cols: Vec<usize>,
    /// Precomputed `-C_r` compressed into only its active columns (`n x c_active_cols.len()`).
    pub neg_c_active: Vec<f64>,
    /// Precomputed `-C_r` dense (`n x n`).
    pub neg_c_dense: Vec<f64>,
}

impl RegimeMatrices {
    pub fn new(a: ColMat, b: ColMat, c: ColMat, d: Vec<f64>, e: ColMat) -> Self {
        let n = a.nrows;
        assert_eq!(a.ncols, n, "A must be square n x n");
        assert_eq!(b.nrows, n, "B must be n x n");
        assert_eq!(b.ncols, n, "B must be n x n");
        assert_eq!(c.nrows, n, "C must be n x n");
        assert_eq!(c.ncols, n, "C must be n x n");
        assert_eq!(d.len(), n, "D must have length n");
        assert_eq!(e.nrows, n, "E must have n rows");

        let a_active_cols = a.active_cols(0.0);
        let c_active_cols = c.active_cols(0.0);
        let mut neg_c_active = Vec::with_capacity(n * c_active_cols.len());
        for &col_idx in &c_active_cols {
            for &v in c.col(col_idx) {
                neg_c_active.push(-v);
            }
        }
        let neg_c_dense: Vec<f64> = c.data.iter().map(|&v| -v).collect();

        Self {
            a,
            b,
            c,
            d,
            e,
            a_active_cols,
            c_active_cols,
            neg_c_active,
            neg_c_dense,
        }
    }
}

/// Comparison direction for an affine constraint trigger.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Inequality {
    /// Triggered when `value < 0.0`.
    LessThan,
    /// Triggered when `value <= 0.0`.
    LessOrEqual,
    /// Triggered when `value > 0.0`.
    GreaterThan,
    /// Triggered when `value >= 0.0`.
    GreaterOrEqual,
}

/// Sparse affine functional evaluated at `(x_t, x_{t-1}, eps_t)`:
/// `val = sum (idx, w) in curr * x_t[idx] + sum (idx, w) in lag * x_{t-1}[idx] + sum (idx, w) in shock * eps_t[idx] + offset`.
#[derive(Debug, Clone)]
pub struct LinearCondition {
    pub curr_terms: Vec<(usize, f64)>,
    pub lag_terms: Vec<(usize, f64)>,
    pub shock_terms: Vec<(usize, f64)>,
    pub offset: f64,
    pub op: Inequality,
    /// Numerical tolerance to avoid chattering around zero (default `1e-12`).
    pub tol: f64,
}

impl LinearCondition {
    /// Shorthand: `x_t[var] < bound` (i.e. `x_t[var] - bound < 0`).
    pub fn var_lt(var: usize, bound: f64) -> Self {
        Self {
            curr_terms: vec![(var, 1.0)],
            lag_terms: Vec::new(),
            shock_terms: Vec::new(),
            offset: -bound,
            op: Inequality::LessThan,
            tol: 1e-12,
        }
    }

    /// Shorthand: `x_t[var] > bound` (i.e. `x_t[var] - bound > 0`).
    pub fn var_gt(var: usize, bound: f64) -> Self {
        Self {
            curr_terms: vec![(var, 1.0)],
            lag_terms: Vec::new(),
            shock_terms: Vec::new(),
            offset: -bound,
            op: Inequality::GreaterThan,
            tol: 1e-12,
        }
    }

    /// Evaluate the raw affine expression value at `(x_t, x_{t-1}, eps_t)`.
    #[inline]
    pub fn value(&self, x_curr: &[f64], x_lag: &[f64], eps: &[f64]) -> f64 {
        let mut v = self.offset;
        for &(i, w) in &self.curr_terms {
            v += w * x_curr[i];
        }
        for &(i, w) in &self.lag_terms {
            v += w * x_lag[i];
        }
        for &(i, w) in &self.shock_terms {
            v += w * eps[i];
        }
        v
    }

    /// Check whether the condition triggers at `(x_t, x_{t-1}, eps_t)`.
    #[inline]
    pub fn is_triggered(&self, x_curr: &[f64], x_lag: &[f64], eps: &[f64]) -> bool {
        let v = self.value(x_curr, x_lag, eps);
        match self.op {
            Inequality::LessThan => v < -self.tol,
            Inequality::LessOrEqual => v <= self.tol,
            Inequality::GreaterThan => v > self.tol,
            Inequality::GreaterOrEqual => v >= -self.tol,
        }
    }
}

/// Occasionally binding constraint specification (`occbin_constraints` parity).
#[derive(Debug, Clone)]
pub struct Constraint {
    pub name: String,
    /// Checked when the constraint is currently RELAXED (`bit == 0`). If triggered, switches to BINDING (`1`).
    pub bind: LinearCondition,
    /// Checked when the constraint is currently BINDING (`bit == 1`). If triggered, switches to RELAXED (`0`).
    pub relax: LinearCondition,
}

/// Complete piecewise-linear OccBin model (supports 1 constraint = 2 regimes, or 2 constraints = 4 regimes).
///
/// Regime bitmask convention (matching Guerrieri & Iacoviello 2015 / Dynare):
/// - 1-constraint (`n_constraints == 1`):
///   - `0`: Reference regime (`0`) — unconstrained
///   - `1`: Alternative regime (`1`) — constraint 1 binds
/// - 2-constraint (`n_constraints == 2`):
///   - `0` (`0b00`): Reference regime — neither binds
///   - `1` (`0b01`): Constraint 1 binds only
///   - `2` (`0b10`): Constraint 2 binds only
///   - `3` (`0b11`): Both constraints 1 and 2 bind
#[derive(Debug, Clone)]
pub struct OccBinModel {
    pub name: String,
    pub var_names: Vec<String>,
    pub shock_names: Vec<String>,
    pub n_vars: usize,
    pub n_shocks: usize,
    pub regimes: Vec<RegimeMatrices>,
    pub constraints: Vec<Constraint>,
    /// Solved Blanchard-Kahn linear decision rule for reference regime `0`.
    pub ref_solution: LreSolution,
    /// Active non-zero columns of `P_ref` (exact algebraic sparsity).
    pub p_ref_active_cols: Vec<usize>,
}

impl OccBinModel {
    /// Construct and validate an OccBin model, solving the reference regime LRE system via Cyclic Reduction.
    pub fn new(
        name: impl Into<String>,
        var_names: Vec<String>,
        shock_names: Vec<String>,
        regimes: Vec<RegimeMatrices>,
        constraints: Vec<Constraint>,
    ) -> Result<Self, LreError> {
        let n_constraints = constraints.len();
        assert!(
            n_constraints == 1 || n_constraints == 2,
            "OccBinModel supports 1 or 2 constraints (got {})",
            n_constraints
        );
        let expected_regimes = 1usize << n_constraints;
        assert_eq!(
            regimes.len(),
            expected_regimes,
            "Expected {} regimes for {} constraint(s), got {}",
            expected_regimes,
            n_constraints,
            regimes.len()
        );
        let n_vars = var_names.len();
        let n_shocks = shock_names.len();
        for (idx, reg) in regimes.iter().enumerate() {
            assert_eq!(reg.a.nrows, n_vars, "Regime {} A nrows mismatch", idx);
            assert_eq!(reg.e.ncols, n_shocks, "Regime {} E ncols mismatch", idx);
        }

        // The terminal rule is homogeneous in deviations from steady state.
        let r0 = &regimes[0];
        if r0.d.iter().any(|&x| x != 0.) {
            return Err(LreError::InvalidModel(
                "center the reference regime before solving",
            ));
        }
        for c in constraints.iter().flat_map(|c| [&c.bind, &c.relax]) {
            if !c.offset.is_finite()
                || !c.tol.is_finite()
                || c.tol < 0.
                || c.curr_terms
                    .iter()
                    .chain(&c.lag_terms)
                    .any(|&(i, w)| i >= n_vars || !w.is_finite())
                || c.shock_terms
                    .iter()
                    .any(|&(i, w)| i >= n_shocks || !w.is_finite())
            {
                return Err(LreError::InvalidModel(
                    "invalid constraint index, coefficient or tolerance",
                ));
            }
        }
        for r in &regimes {
            if r.a
                .data
                .iter()
                .chain(&r.b.data)
                .chain(&r.c.data)
                .chain(&r.d)
                .chain(&r.e.data)
                .any(|v| !v.is_finite())
            {
                return Err(LreError::InvalidModel("nonfinite regime matrix"));
            }
        }
        let ref_solution = solve_lre(&r0.a, &r0.b, &r0.c, &r0.e, 100, 1e-13)?;
        let p_ref_active_cols = ref_solution.p.active_cols(0.0);

        Ok(Self {
            name: name.into(),
            var_names,
            shock_names,
            n_vars,
            n_shocks,
            regimes,
            constraints,
            ref_solution,
            p_ref_active_cols,
        })
    }

    #[inline]
    pub fn n_constraints(&self) -> usize {
        self.constraints.len()
    }

    /// Update regime bitmask at a single period given guessed `current_regime` and state `(x_t, x_{t-1}, eps_t)`.
    #[inline]
    pub fn evaluate_regime(
        &self,
        current_regime: u8,
        x_curr: &[f64],
        x_lag: &[f64],
        eps: &[f64],
    ) -> u8 {
        let mut next = current_regime;
        for (c_idx, constraint) in self.constraints.iter().enumerate() {
            let mask = 1u8 << c_idx;
            if (current_regime & mask) == 0 {
                if constraint.bind.is_triggered(x_curr, x_lag, eps) {
                    next |= mask;
                }
            } else if constraint.relax.is_triggered(x_curr, x_lag, eps) {
                next &= !mask;
            }
        }
        next
    }
}
