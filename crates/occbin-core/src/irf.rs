//! State-dependent nonlinear IRFs and Monte Carlo Generalized IRFs (GIRFs)
//! for piecewise-linear OccBin models.

use crate::linalg::{ColMat, Rng, cholesky_lower};
use crate::model::OccBinModel;
use crate::solver::{
    ConstraintDuration, SolverOptions, simulate_piecewise,
};

/// Result of a state-dependent nonlinear impulse response function computation.
#[derive(Debug, Clone)]
pub struct NonlinearIrfResult {
    pub shock_idx: usize,
    pub shock_size: f64,
    pub horizon: usize,
    /// Nonlinear IRF: `x_shocked[t] - x_baseline[t]` (`horizon x n_vars`).
    pub irf: Vec<Vec<f64>>,
    /// Unconstrained reference-regime linear IRF (`horizon x n_vars`).
    pub linear_irf: Vec<Vec<f64>>,
    /// OBC amplification wedge: `irf[t] - linear_irf[t]` (`horizon x n_vars`).
    pub obc_wedge: Vec<Vec<f64>>,
    /// Realized regimes along the baseline path (`horizon`).
    pub baseline_regimes: Vec<u8>,
    /// Realized regimes along the shocked path (`horizon`).
    pub shocked_regimes: Vec<u8>,
    /// Expected binding durations at each horizon along the shocked path.
    pub shocked_expected_durations: Vec<Vec<ConstraintDuration>>,
}

/// Compute state-dependent nonlinear IRF starting from arbitrary state `x0`
/// and optional baseline shock path `baseline_shocks` (zeros if `None`).
///
/// `IRF_t(x0, delta) = x_t(x0, base + delta * e_j) - x_t(x0, base)` for `t = 0..horizon`.
pub fn compute_state_dependent_irf(
    model: &OccBinModel,
    x0: &[f64],
    shock_idx: usize,
    shock_size: f64,
    horizon: usize,
    baseline_shocks: Option<&[Vec<f64>]>,
    opts: &SolverOptions,
) -> NonlinearIrfResult {
    assert!(shock_idx < model.n_shocks, "shock_idx out of bounds");
    assert!(horizon >= 1, "IRF horizon must be >= 1");

    let n = model.n_vars;
    let k = model.n_shocks;

    let mut base_shocks = vec![vec![0.0; k]; horizon];
    if let Some(bs) = baseline_shocks {
        let copy_len = bs.len().min(horizon);
        for t in 0..copy_len {
            base_shocks[t].copy_from_slice(&bs[t]);
        }
    }

    let mut shocked_shocks = base_shocks.clone();
    shocked_shocks[0][shock_idx] += shock_size;

    let base_sim = simulate_piecewise(model, x0, &base_shocks, opts);
    let shock_sim = simulate_piecewise(model, x0, &shocked_shocks, opts);

    let mut irf = Vec::with_capacity(horizon);
    let mut linear_irf = Vec::with_capacity(horizon);
    let mut obc_wedge = Vec::with_capacity(horizon);

    for t in 0..horizon {
        let mut diff_pw = vec![0.0; n];
        let mut diff_lin = vec![0.0; n];
        let mut wedge = vec![0.0; n];
        for i in 0..n {
            diff_pw[i] = shock_sim.piecewise[t][i] - base_sim.piecewise[t][i];
            diff_lin[i] = shock_sim.linear[t][i] - base_sim.linear[t][i];
            wedge[i] = diff_pw[i] - diff_lin[i];
        }
        irf.push(diff_pw);
        linear_irf.push(diff_lin);
        obc_wedge.push(wedge);
    }

    NonlinearIrfResult {
        shock_idx,
        shock_size,
        horizon,
        irf,
        linear_irf,
        obc_wedge,
        baseline_regimes: base_sim.regimes,
        shocked_regimes: shock_sim.regimes,
        shocked_expected_durations: shock_sim.expected_durations,
    }
}

/// Result of a Monte Carlo Generalized Impulse Response Function (Koop, Pesaran & Potter 1996).
#[derive(Debug, Clone)]
pub struct GirfResult {
    pub shock_idx: usize,
    pub shock_size: f64,
    pub horizon: usize,
    pub n_draws: usize,
    /// Mean GIRF `E[x_{t+h} | x_0, eps_1 = delta] - E[x_{t+h} | x_0, eps_1 = 0]`.
    pub mean_irf: Vec<Vec<f64>>,
    /// Standard error of the Monte Carlo GIRF estimate across draws.
    pub std_err: Vec<Vec<f64>>,
    /// Binding probability at each horizon `t` for each constraint under the shocked path.
    pub shocked_bind_prob: Vec<Vec<f64>>,
    /// Binding probability at each horizon `t` for each constraint under the baseline path.
    pub baseline_bind_prob: Vec<Vec<f64>>,
}

/// Compute Koop-Pesaran-Potter Generalized IRF integrating over future shocks
/// `eps_{2..H} ~ N(0, sigma_eps)` using antithetic variates for variance reduction.
pub fn compute_girf(
    model: &OccBinModel,
    x0: &[f64],
    shock_idx: usize,
    shock_size: f64,
    sigma_eps: &ColMat,
    horizon: usize,
    n_draws: usize,
    seed: u64,
    opts: &SolverOptions,
) -> GirfResult {
    assert!(shock_idx < model.n_shocks);
    assert!(n_draws >= 2);
    let n = model.n_vars;
    let k = model.n_shocks;
    let nc = model.n_constraints();

    let (chol_sigma, _) =
        cholesky_lower(sigma_eps).expect("sigma_eps must be positive definite for GIRF");

    let mut rng = Rng::seed_from_u64(seed);
    let mut sum_irf = vec![vec![0.0; n]; horizon];
    let mut sum_sq = vec![vec![0.0; n]; horizon];
    let mut shocked_bind_cnt = vec![vec![0usize; nc]; horizon];
    let mut base_bind_cnt = vec![vec![0usize; nc]; horizon];

    let pairs = (n_draws + 1) / 2;
    let actual_draws = pairs * 2;
    let mut z_draw = vec![0.0; k];

    for _ in 0..pairs {
        let mut fut_pos = vec![vec![0.0; k]; horizon];
        let mut fut_neg = vec![vec![0.0; k]; horizon];
        for t in 1..horizon {
            for j in 0..k {
                z_draw[j] = rng.next_normal();
            }
            let eps = chol_sigma.mul_vec(&z_draw);
            for j in 0..k {
                fut_pos[t][j] = eps[j];
                fut_neg[t][j] = -eps[j];
            }
        }

        for future_shocks in [&fut_pos, &fut_neg] {
            let res = compute_state_dependent_irf(
                model,
                x0,
                shock_idx,
                shock_size,
                horizon,
                Some(future_shocks),
                opts,
            );
            for t in 0..horizon {
                for i in 0..n {
                    let v = res.irf[t][i];
                    sum_irf[t][i] += v;
                    sum_sq[t][i] += v * v;
                }
                for c in 0..nc {
                    let mask = 1u8 << c;
                    if (res.shocked_regimes[t] & mask) != 0 {
                        shocked_bind_cnt[t][c] += 1;
                    }
                    if (res.baseline_regimes[t] & mask) != 0 {
                        base_bind_cnt[t][c] += 1;
                    }
                }
            }
        }
    }

    let inv_m = 1.0 / (actual_draws as f64);
    let mut mean_irf = vec![vec![0.0; n]; horizon];
    let mut std_err = vec![vec![0.0; n]; horizon];
    let mut shocked_bind_prob = vec![vec![0.0; nc]; horizon];
    let mut baseline_bind_prob = vec![vec![0.0; nc]; horizon];

    for t in 0..horizon {
        for i in 0..n {
            let m = sum_irf[t][i] * inv_m;
            let var = ((sum_sq[t][i] * inv_m) - m * m).max(0.0);
            mean_irf[t][i] = m;
            std_err[t][i] = (var * inv_m).sqrt();
        }
        for c in 0..nc {
            shocked_bind_prob[t][c] = shocked_bind_cnt[t][c] as f64 * inv_m;
            baseline_bind_prob[t][c] = base_bind_cnt[t][c] as f64 * inv_m;
        }
    }

    GirfResult {
        shock_idx,
        shock_size,
        horizon,
        n_draws: actual_draws,
        mean_irf,
        std_err,
        shocked_bind_prob,
        baseline_bind_prob,
    }
}
