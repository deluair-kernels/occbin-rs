//! ZLB / Piecewise-Linear Historical Shock Decomposition
//! (Giovannini, Pfeiffer & Ratto 2021; Guerrieri & Iacoviello 2017).
//!
//! Implements BOTH:
//! 1. **Exact Additive Smoothed-Rule Decomposition**: decomposes `x_{t|T}` into
//!    `init + regime_intercept + sum_j shock_j` along the smoothed time-varying rules
//!    `(P_t, d_t, Q_t)` with exact additive identity (`< 1e-13` residual).
//! 2. **Endogenous-Regime Counterfactual Decomposition**: re-simulates the full nonlinear
//!    OccBin model omitting each shock (allowing binding durations to adjust endogenously!)
//!    plus the linear counterfactual to quantify the exact OBC/ZLB macroeconomic wedge.

use crate::linalg::{daxpy_inplace, dgemv_add};
use crate::model::OccBinModel;
use crate::solver::{PeriodDecisionRule, SolverOptions, simulate_piecewise};

/// Exact additive historical shock decomposition along smoothed time-varying decision rules.
#[derive(Debug, Clone)]
pub struct AdditiveShockDecomposition {
    /// Contribution of initial state `x_0` (`T x n_vars`).
    pub initial_condition: Vec<Vec<f64>>,
    /// Contribution of piecewise-linear regime intercepts `d_t` (`T x n_vars`).
    pub regime_intercept: Vec<Vec<f64>>,
    /// Per-shock contributions (`n_shocks` outer, each `T x n_vars`).
    pub shock_contributions: Vec<Vec<Vec<f64>>>,
    /// Total reconstructed state (`init + regime + sum_j shock_j`, `T x n_vars`).
    pub total: Vec<Vec<f64>>,
    /// Maximum absolute discrepancy against supplied smoothed states.
    pub max_reconstruction_error: f64,
}

/// Compute exact additive historical shock decomposition from smoothed/inverted
/// decision rules `(P_t, d_t, Q_t)` and shocks `eps_t`.
///
/// Guarantees `initial_condition[t] + regime_intercept[t] + sum_j shock_contributions[j][t] == x_t`
/// to machine precision.
pub fn shock_decomposition_additive(
    x0: &[f64],
    rules: &[PeriodDecisionRule],
    shocks: &[Vec<f64>],
    reference_states: &[Vec<f64>],
) -> AdditiveShockDecomposition {
    let t_len = rules.len();
    assert_eq!(shocks.len(), t_len);
    assert_eq!(reference_states.len(), t_len);
    let n = x0.len();
    let k = if t_len > 0 { shocks[0].len() } else { 0 };

    let mut initial_condition = Vec::with_capacity(t_len);
    let mut regime_intercept = Vec::with_capacity(t_len);
    let mut shock_contributions = vec![Vec::with_capacity(t_len); k];
    let mut total = Vec::with_capacity(t_len);

    let mut cur_init = x0.to_vec();
    let mut cur_reg = vec![0.0; n];
    let mut cur_shocks = vec![vec![0.0; n]; k];
    let mut max_err = 0.0_f64;

    for t in 0..t_len {
        let rule = &rules[t];

        // 1. Initial condition propagation: x_t^(init) = P_t x_{t-1}^(init)
        let mut next_init = vec![0.0; n];
        dgemv_add(&mut next_init, &rule.p1, &cur_init);

        // 2. Regime intercept propagation: x_t^(reg) = P_t x_{t-1}^(reg) + d_t
        let mut next_reg = rule.d1.clone();
        dgemv_add(&mut next_reg, &rule.p1, &cur_reg);

        // 3. Shock j propagation: x_t^(j) = P_t x_{t-1}^(j) + Q_{t,:,j} eps_{t,j}
        let mut next_shocks = Vec::with_capacity(k);
        for j in 0..k {
            let mut ns = vec![0.0; n];
            dgemv_add(&mut ns, &rule.p1, &cur_shocks[j]);
            let ej = shocks[t][j];
            if ej != 0.0 {
                daxpy_inplace(&mut ns, rule.q1.col(j), ej);
            }
            next_shocks.push(ns);
        }

        // Sum all components and check exact identity against reference_states[t]
        let mut sum_t = vec![0.0; n];
        for i in 0..n {
            let mut s = next_init[i] + next_reg[i];
            for j in 0..k {
                s += next_shocks[j][i];
            }
            sum_t[i] = s;
            max_err = max_err.max((s - reference_states[t][i]).abs());
        }

        initial_condition.push(next_init.clone());
        regime_intercept.push(next_reg.clone());
        for j in 0..k {
            shock_contributions[j].push(next_shocks[j].clone());
        }
        total.push(sum_t);

        cur_init = next_init;
        cur_reg = next_reg;
        cur_shocks = next_shocks;
    }

    AdditiveShockDecomposition {
        initial_condition,
        regime_intercept,
        shock_contributions,
        total,
        max_reconstruction_error: max_err,
    }
}

/// Nonlinear endogenous-regime counterfactual decomposition (Guerrieri & Iacoviello 2017).
#[derive(Debug, Clone)]
pub struct CounterfactualDecomposition {
    /// Baseline nonlinear OccBin simulation under all smoothed shocks (`T x n_vars`).
    pub baseline_occbin: Vec<Vec<f64>>,
    /// Unconstrained linear simulation under identical smoothed shocks (`T x n_vars`).
    pub baseline_linear: Vec<Vec<f64>>,
    /// Exact OBC macroeconomic wedge: `baseline_occbin[t] - baseline_linear[t]`.
    pub obc_wedge: Vec<Vec<f64>>,
    /// Leave-one-out marginal contribution of each shock `j`:
    /// `baseline_occbin - simulate(shocks with j zeroed)` (endogenous regime re-solve!).
    pub leave_one_out: Vec<Vec<Vec<f64>>>,
    /// Standalone contribution of each shock `j`:
    /// `simulate(only shock j active) - simulate(zero shocks)`.
    pub standalone: Vec<Vec<Vec<f64>>>,
    /// Realized binding periods count in baseline vs when shock `j` is omitted.
    pub baseline_binding_periods: usize,
    pub leave_one_out_binding_periods: Vec<usize>,
}

/// Compute endogenous-regime nonlinear counterfactual shock decomposition.
pub fn shock_decomposition_counterfactual(
    model: &OccBinModel,
    x0: &[f64],
    shocks: &[Vec<f64>],
    opts: &SolverOptions,
) -> CounterfactualDecomposition {
    let t_len = shocks.len();
    let n = model.n_vars;
    let k = model.n_shocks;

    let base_sim = simulate_piecewise(model, x0, shocks, opts);
    base_sim.check_convergence().expect("OccBin path failed");
    let baseline_binding_periods = base_sim.regimes.iter().filter(|&&r| r != 0).count();

    let mut obc_wedge = Vec::with_capacity(t_len);
    for t in 0..t_len {
        let w: Vec<f64> = (0..n)
            .map(|i| base_sim.piecewise[t][i] - base_sim.linear[t][i])
            .collect();
        obc_wedge.push(w);
    }

    // Zero-shock baseline for standalone comparisons
    let zero_shocks = vec![vec![0.0; k]; t_len];
    let zero_sim = simulate_piecewise(model, x0, &zero_shocks, opts);
    zero_sim.check_convergence().expect("OccBin path failed");

    let mut leave_one_out = Vec::with_capacity(k);
    let mut standalone = Vec::with_capacity(k);
    let mut leave_one_out_binding_periods = Vec::with_capacity(k);

    for j in 0..k {
        // Leave-one-out: zero shock j across all t
        let mut loo_shocks = shocks.to_vec();
        for t in 0..t_len {
            loo_shocks[t][j] = 0.0;
        }
        let loo_sim = simulate_piecewise(model, x0, &loo_shocks, opts);
        loo_sim.check_convergence().expect("OccBin path failed");
        leave_one_out_binding_periods.push(loo_sim.regimes.iter().filter(|&&r| r != 0).count());

        let mut loo_contrib = Vec::with_capacity(t_len);
        for t in 0..t_len {
            loo_contrib.push(
                (0..n)
                    .map(|i| base_sim.piecewise[t][i] - loo_sim.piecewise[t][i])
                    .collect(),
            );
        }
        leave_one_out.push(loo_contrib);

        // Standalone: keep only shock j
        let mut only_shocks = vec![vec![0.0; k]; t_len];
        for t in 0..t_len {
            only_shocks[t][j] = shocks[t][j];
        }
        let only_sim = simulate_piecewise(model, x0, &only_shocks, opts);
        only_sim.check_convergence().expect("OccBin path failed");
        let mut only_contrib = Vec::with_capacity(t_len);
        for t in 0..t_len {
            only_contrib.push(
                (0..n)
                    .map(|i| only_sim.piecewise[t][i] - zero_sim.piecewise[t][i])
                    .collect(),
            );
        }
        standalone.push(only_contrib);
    }

    CounterfactualDecomposition {
        baseline_occbin: base_sim.piecewise,
        baseline_linear: base_sim.linear,
        obc_wedge,
        leave_one_out,
        standalone,
        baseline_binding_periods,
        leave_one_out_binding_periods,
    }
}
