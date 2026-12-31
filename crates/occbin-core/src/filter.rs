//! Piecewise-Linear Inversion Filter (Guerrieri & Iacoviello 2017 JME) and
//! Piecewise-Linear Kalman Filter (PKF) + Durbin-Koopman Smoother (PKS)
//! (Giovannini, Pfeiffer & Ratto 2021; Dynare `occbin_filter`).

use crate::linalg::{
    ColMat, LinAlgError, cholesky_lower, cholesky_solve_vec, ddot, dgemm_nt, dgemv_add,
    lu_factor_inplace, lu_solve_vec_inplace, solve_discrete_lyapunov, spd_inv_and_logdet,
};
use crate::model::OccBinModel;
use crate::solver::{
    ConstraintDuration, OccBinWorkspace, PeriodDecisionRule, SolverKernelMode, SolverOptions,
    backward_recursion_from_workspace, extract_durations, forward_check_in_place,
    last_binding_period,
};
use std::f64::consts::PI;
use std::fmt;

/// Observation equation specification: `y_t = H x_t + y_bar + eta_t`, `eta_t ~ N(0, R)`,
/// with structural shock covariance `eps_t ~ N(0, sigma_eps)`.
#[derive(Debug, Clone)]
pub struct ObservationSpec {
    /// Observation loading matrix `H` (`n_obs x n_vars`).
    pub h: ColMat,
    /// Steady-state observation mean `y_bar` (`n_obs`).
    pub y_bar: Vec<f64>,
    /// Structural shock covariance `Sigma_eps` (`n_shocks x n_shocks`, SPD).
    pub sigma_eps: ColMat,
    /// Measurement error covariance `R` (`n_obs x n_obs`, symmetric PSD; zero for Inversion Filter).
    pub r_meas: ColMat,
}

impl ObservationSpec {
    pub fn new(h: ColMat, y_bar: Vec<f64>, sigma_eps: ColMat, r_meas: ColMat) -> Self {
        let n_obs = h.nrows;
        assert_eq!(y_bar.len(), n_obs);
        assert_eq!(r_meas.nrows, n_obs);
        assert_eq!(r_meas.ncols, n_obs);
        assert_eq!(sigma_eps.nrows, sigma_eps.ncols);
        Self {
            h,
            y_bar,
            sigma_eps,
            r_meas,
        }
    }
}

#[derive(Debug, Clone)]
pub enum FilterError {
    LinAlg(LinAlgError),
    InvalidDimension(&'static str),
    InversionFailed { period: usize, reason: &'static str },
    PkfRegimeDidNotConverge { period: usize },
}

impl fmt::Display for FilterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LinAlg(e) => write!(f, "filter linear algebra error: {}", e),
            Self::InvalidDimension(msg) => write!(f, "invalid filter dimension: {}", msg),
            Self::InversionFailed { period, reason } => {
                write!(f, "inversion filter failed at period {}: {}", period, reason)
            }
            Self::PkfRegimeDidNotConverge { period } => {
                write!(f, "PKF regime fixed point did not converge at period {}", period)
            }
        }
    }
}

impl std::error::Error for FilterError {}

impl From<LinAlgError> for FilterError {
    fn from(e: LinAlgError) -> Self {
        Self::LinAlg(e)
    }
}

// ============================================================================
// 1. Guerrieri & Iacoviello (2017 JME) Piecewise-Linear Inversion Filter
// ============================================================================

/// Configuration for the Guerrieri-Iacoviello (2017) Inversion Filter.
#[derive(Debug, Clone)]
pub struct InversionFilterOptions {
    pub solver: SolverOptions,
    /// Maximum fixed-point regime iterations per period `t`.
    pub max_regime_iter: usize,
    /// If `true`, allow fallback search over 1-constraint binding durations `(1..=max_search_dur)`
    /// if fixed-point iteration cycles.
    pub enable_duration_search: bool,
    pub max_search_dur: usize,
}

impl Default for InversionFilterOptions {
    fn default() -> Self {
        Self {
            solver: SolverOptions::default(),
            max_regime_iter: 40,
            enable_duration_search: true,
            max_search_dur: 24,
        }
    }
}

/// Output of the Guerrieri-Iacoviello (2017) Inversion Filter.
#[derive(Debug, Clone)]
pub struct InversionFilterResult {
    /// Exact change-of-variables log-likelihood:
    /// `sum_t [ -k/2 ln(2 pi) - 1/2 ln|Sigma_eps| - 1/2 eps_t' Sigma_eps^{-1} eps_t - ln|det(H Q_t)| ]`.
    pub log_likelihood: f64,
    /// Per-period log-likelihood contributions.
    pub period_loglik: Vec<f64>,
    /// Per-period Jacobian log-determinants `ln|det(H Q_t)|`.
    pub period_log_abs_det_j: Vec<f64>,
    /// Filtered states `x_t` (`T x n_vars`).
    pub states: Vec<Vec<f64>>,
    /// Inverted structural shocks `eps_t` (`T x n_shocks`).
    pub shocks: Vec<Vec<f64>>,
    /// Realized regime at each period `t`.
    pub regimes: Vec<u8>,
    /// Expected binding durations at each period `t`.
    pub expected_durations: Vec<Vec<ConstraintDuration>>,
    /// Period-1 decision rules `(P_t, d_t, Q_t)` at each period `t`.
    pub decision_rules: Vec<PeriodDecisionRule>,
    /// Total OccBin regime evaluations across the sample.
    pub total_regime_evals: usize,
}

/// Run the exact Guerrieri & Iacoviello (2017, JME) Inversion Filter on `observations` (`T x k`).
///
/// Requires square observation mapping (`n_obs == n_shocks`) and zero measurement error.
/// Evaluates the exact change-of-variables log-likelihood including `-ln|det(H Q_1(r_t))|`.
pub fn inversion_filter(
    model: &OccBinModel,
    obs: &ObservationSpec,
    observations: &[Vec<f64>],
    x0: &[f64],
    opts: &InversionFilterOptions,
) -> Result<InversionFilterResult, FilterError> {
    let n = model.n_vars;
    let k = model.n_shocks;
    let n_obs = obs.h.nrows;
    if n_obs != k {
        return Err(FilterError::InvalidDimension(
            "Inversion Filter requires n_obs == n_shocks; use PKF for non-square systems",
        ));
    }
    if x0.len() != n {
        return Err(FilterError::InvalidDimension("x0 length must equal n_vars"));
    }

    let (chol_sig, log_det_sig) = cholesky_lower(&obs.sigma_eps)?;
    let const_term = -0.5 * (k as f64) * (2.0 * PI).ln() - 0.5 * log_det_sig;

    let t_len = observations.len();
    let h = opts.solver.max_horizon;
    let mut ws = OccBinWorkspace::new(model, h);

    let mut states = Vec::with_capacity(t_len);
    let mut shocks = Vec::with_capacity(t_len);
    let mut regimes = Vec::with_capacity(t_len);
    let mut expected_durations = Vec::with_capacity(t_len);
    let mut decision_rules = Vec::with_capacity(t_len);
    let mut period_loglik = Vec::with_capacity(t_len);
    let mut period_log_abs_det_j = Vec::with_capacity(t_len);
    let mut total_loglik = 0.0;
    let mut total_regime_evals = 0usize;

    let mut x_prev = x0.to_vec();
    let mut prev_regime_seq = vec![0u8; h];
    let mut j_mat = ColMat::zeros(k, k);
    let mut j_piv = vec![0usize; k];
    let mut rhs_y = vec![0.0; k];
    let mut base_x = vec![0.0; n];
    let mut eps_cand = vec![0.0; k];
    let zero_eps = vec![0.0; k];

    for (t, y_t) in observations.iter().enumerate() {
        if y_t.len() != k {
            return Err(FilterError::InvalidDimension("observation row length mismatch"));
        }

        // Warm-start candidate regime by shifting previous period's converged sequence left by 1
        if t == 0 {
            ws.regime_guess[..h].fill(0);
        } else {
            for i in 0..(h - 1) {
                ws.regime_guess[i] = prev_regime_seq[i + 1];
            }
            ws.regime_guess[h - 1] = 0;
        }

        let mut converged = false;
        let mut final_log_det_j = 0.0;
        let mut final_t_last = 0usize;
        ws.visited.clear();

        for _iter in 0..opts.max_regime_iter {
            total_regime_evals += 1;
            let t_last = last_binding_period(&ws.regime_guess[..h]);
            if t_last >= h {
                break;
            }
            ws.visited.push(fnv1a(&ws.regime_guess[..h]));

            // Compute (P_1..P_T, d_1..d_T, Q_1) for guessed regime
            backward_recursion_from_workspace(
                model,
                &mut ws,
                t_last,
                &zero_eps,
                None,
                true,
                opts.solver.kernel_mode,
            )?;

            // Base state without shock: base_x = P_1 * x_prev + d_1
            if t_last == 0 {
                base_x.fill(0.0);
                dgemv_add(&mut base_x, &model.ref_solution.p, &x_prev);
                // J = H * Q_ref
                j_mat.fill_zero();
                crate::linalg::dgemm_add(&mut j_mat, &obs.h, &model.ref_solution.q);
            } else {
                base_x.copy_from_slice(&ws.d_store[0]);
                dgemv_add(&mut base_x, &ws.p_store[0], &x_prev);
                // J = H * Q_1
                j_mat.fill_zero();
                crate::linalg::dgemm_add(&mut j_mat, &obs.h, &ws.q1_buf);
            }

            // rhs_y = y_t - y_bar - H * base_x
            let h_base = obs.h.mul_vec(&base_x);
            for i in 0..k {
                rhs_y[i] = y_t[i] - obs.y_bar[i] - h_base[i];
            }

            // Solve J * eps_cand = rhs_y
            let mut j_lu = j_mat.data.clone();
            let log_det_j = match lu_factor_inplace(&mut j_lu, &mut j_piv, k) {
                Ok(ld) => ld,
                Err(_) => {
                    // Singular Jacobian under this regime guess (e.g. ZLB pins observable rate)
                    return Err(FilterError::InversionFailed {
                        period: t,
                        reason: "singular Jacobian H * Q_1(r) — use PKF when an observable is pinned by the constraint",
                    });
                }
            };
            eps_cand.copy_from_slice(&rhs_y);
            lu_solve_vec_inplace(&j_lu, &j_piv, k, &mut eps_cand);

            // Compute shock_impact = Q_1 * eps_cand and run forward check
            ws.shock_impact.fill(0.0);
            if t_last == 0 {
                dgemv_add(&mut ws.shock_impact, &model.ref_solution.q, &eps_cand);
            } else {
                dgemv_add(&mut ws.shock_impact, &ws.q1_buf, &eps_cand);
            }
            forward_check_in_place(
                model,
                &mut ws,
                &x_prev,
                &eps_cand,
                None,
                t_last,
                h,
                opts.solver.kernel_mode,
            );

            if ws.regime_next[..h] == ws.regime_guess[..h] {
                converged = true;
                final_log_det_j = log_det_j;
                final_t_last = t_last;
                break;
            }

            let next_h = fnv1a(&ws.regime_next[..h]);
            if ws.visited.contains(&next_h) {
                break;
            }
            ws.regime_guess[..h].copy_from_slice(&ws.regime_next[..h]);
        }

        // Optional systematic search over contiguous 1-constraint binding durations if fixed-point cycled
        if !converged && opts.enable_duration_search && model.n_constraints() == 1 {
            'search: for start in 0..=3 {
                for dur in 0..=opts.max_search_dur {
                    if start + dur >= h {
                        continue;
                    }
                    ws.regime_guess[..h].fill(0);
                    for tau in start..(start + dur) {
                        ws.regime_guess[tau] = 1;
                    }
                    total_regime_evals += 1;
                    let t_last = last_binding_period(&ws.regime_guess[..h]);
                    if backward_recursion_from_workspace(
                        model,
                        &mut ws,
                        t_last,
                        &zero_eps,
                        None,
                        true,
                        opts.solver.kernel_mode,
                    )
                    .is_err()
                    {
                        continue;
                    }
                    if t_last == 0 {
                        base_x.fill(0.0);
                        dgemv_add(&mut base_x, &model.ref_solution.p, &x_prev);
                        j_mat.fill_zero();
                        crate::linalg::dgemm_add(&mut j_mat, &obs.h, &model.ref_solution.q);
                    } else {
                        base_x.copy_from_slice(&ws.d_store[0]);
                        dgemv_add(&mut base_x, &ws.p_store[0], &x_prev);
                        j_mat.fill_zero();
                        crate::linalg::dgemm_add(&mut j_mat, &obs.h, &ws.q1_buf);
                    }
                    let h_base = obs.h.mul_vec(&base_x);
                    for i in 0..k {
                        rhs_y[i] = y_t[i] - obs.y_bar[i] - h_base[i];
                    }
                    let mut j_lu = j_mat.data.clone();
                    let Ok(log_det_j) = lu_factor_inplace(&mut j_lu, &mut j_piv, k) else {
                        continue;
                    };
                    eps_cand.copy_from_slice(&rhs_y);
                    lu_solve_vec_inplace(&j_lu, &j_piv, k, &mut eps_cand);
                    ws.shock_impact.fill(0.0);
                    if t_last == 0 {
                        dgemv_add(&mut ws.shock_impact, &model.ref_solution.q, &eps_cand);
                    } else {
                        dgemv_add(&mut ws.shock_impact, &ws.q1_buf, &eps_cand);
                    }
                    forward_check_in_place(
                        model,
                        &mut ws,
                        &x_prev,
                        &eps_cand,
                        None,
                        t_last,
                        h,
                        opts.solver.kernel_mode,
                    );
                    if ws.regime_next[..h] == ws.regime_guess[..h] {
                        converged = true;
                        final_log_det_j = log_det_j;
                        final_t_last = t_last;
                        break 'search;
                    }
                }
            }
        }

        if !converged {
            return Err(FilterError::InversionFailed {
                period: t,
                reason: "regime fixed point did not converge",
            });
        }

        // Exact log-likelihood contribution at period t
        let sig_inv_eps = cholesky_solve_vec(&chol_sig, &eps_cand);
        let quad = ddot(&eps_cand, &sig_inv_eps);
        let ll_t = const_term - 0.5 * quad - final_log_det_j;
        total_loglik += ll_t;

        let x_cur = ws.x_traj[1].clone();
        let (p1, d1, q1) = if final_t_last == 0 {
            (
                model.ref_solution.p.clone(),
                vec![0.0; n],
                model.ref_solution.q.clone(),
            )
        } else {
            (ws.p_store[0].clone(), ws.d_store[0].clone(), ws.q1_buf.clone())
        };

        prev_regime_seq.copy_from_slice(&ws.regime_guess[..h]);
        period_loglik.push(ll_t);
        period_log_abs_det_j.push(final_log_det_j);
        states.push(x_cur.clone());
        shocks.push(eps_cand.clone());
        regimes.push(ws.regime_guess[0]);
        expected_durations.push(extract_durations(&ws.regime_guess[..h], model.n_constraints()));
        decision_rules.push(PeriodDecisionRule {
            p1,
            d1,
            q1,
            regime_seq: prev_regime_seq.clone(),
            last_binding_period: final_t_last,
        });

        x_prev = x_cur;
    }

    Ok(InversionFilterResult {
        log_likelihood: total_loglik,
        period_loglik,
        period_log_abs_det_j,
        states,
        shocks,
        regimes,
        expected_durations,
        decision_rules,
        total_regime_evals,
    })
}

/// Fast zero-overhead likelihood evaluation for MCMC (Guerrieri-Iacoviello 2017 Inversion Filter).
/// Reuses `ws` without storing full per-period decision rule matrices.
pub fn inversion_filter_loglik_fast(
    model: &OccBinModel,
    obs: &ObservationSpec,
    observations: &[Vec<f64>],
    x0: &[f64],
    ws: &mut OccBinWorkspace,
    opts: &InversionFilterOptions,
) -> Result<(f64, usize), FilterError> {
    let n = model.n_vars;
    let k = model.n_shocks;
    if obs.h.nrows != k {
        return Err(FilterError::InvalidDimension("Inversion Filter requires n_obs == n_shocks"));
    }
    let (chol_sig, log_det_sig) = cholesky_lower(&obs.sigma_eps)?;
    let const_term = -0.5 * (k as f64) * (2.0 * PI).ln() - 0.5 * log_det_sig;

    let h = opts.solver.max_horizon;
    ws.ensure_horizon(h);

    let mut x_prev = x0.to_vec();
    let mut prev_regime_seq = vec![0u8; h];
    let mut j_mat = ColMat::zeros(k, k);
    let mut j_lu = vec![0.0; k * k];
    let mut j_piv = vec![0usize; k];
    let mut rhs_y = vec![0.0; k];
    let mut base_x = vec![0.0; n];
    let mut h_base = vec![0.0; k];
    let mut eps_cand = vec![0.0; k];
    let zero_eps = vec![0.0; k];
    let mut total_ll = 0.0;
    let mut total_evals = 0usize;

    for (t, y_t) in observations.iter().enumerate() {
        if t == 0 {
            ws.regime_guess[..h].fill(0);
        } else {
            for i in 0..(h - 1) {
                ws.regime_guess[i] = prev_regime_seq[i + 1];
            }
            ws.regime_guess[h - 1] = 0;
        }
        ws.visited.clear();
        let mut converged = false;
        let mut final_log_det_j = 0.0;

        for _ in 0..opts.max_regime_iter {
            total_evals += 1;
            let t_last = last_binding_period(&ws.regime_guess[..h]);
            if t_last >= h {
                break;
            }
            ws.visited.push(fnv1a(&ws.regime_guess[..h]));

            backward_recursion_from_workspace(
                model,
                ws,
                t_last,
                &zero_eps,
                None,
                true,
                opts.solver.kernel_mode,
            )?;

            if t_last == 0 {
                base_x.fill(0.0);
                dgemv_add(&mut base_x, &model.ref_solution.p, &x_prev);
                j_mat.fill_zero();
                crate::linalg::dgemm_add(&mut j_mat, &obs.h, &model.ref_solution.q);
            } else {
                base_x.copy_from_slice(&ws.d_store[0]);
                dgemv_add(&mut base_x, &ws.p_store[0], &x_prev);
                j_mat.fill_zero();
                crate::linalg::dgemm_add(&mut j_mat, &obs.h, &ws.q1_buf);
            }

            h_base.fill(0.0);
            dgemv_add(&mut h_base, &obs.h, &base_x);
            for i in 0..k {
                rhs_y[i] = y_t[i] - obs.y_bar[i] - h_base[i];
            }

            j_lu.copy_from_slice(&j_mat.data);
            let log_det_j = lu_factor_inplace(&mut j_lu, &mut j_piv, k)?;
            eps_cand.copy_from_slice(&rhs_y);
            lu_solve_vec_inplace(&j_lu, &j_piv, k, &mut eps_cand);

            ws.shock_impact.fill(0.0);
            if t_last == 0 {
                dgemv_add(&mut ws.shock_impact, &model.ref_solution.q, &eps_cand);
            } else {
                dgemv_add(&mut ws.shock_impact, &ws.q1_buf, &eps_cand);
            }
            forward_check_in_place(
                model,
                ws,
                &x_prev,
                &eps_cand,
                None,
                t_last,
                h,
                opts.solver.kernel_mode,
            );

            if ws.regime_next[..h] == ws.regime_guess[..h] {
                converged = true;
                final_log_det_j = log_det_j;
                break;
            }
            let nh = fnv1a(&ws.regime_next[..h]);
            if ws.visited.contains(&nh) {
                break;
            }
            ws.regime_guess[..h].copy_from_slice(&ws.regime_next[..h]);
        }

        if !converged {
            return Err(FilterError::InversionFailed {
                period: t,
                reason: "regime fixed point did not converge",
            });
        }

        let sig_inv_eps = cholesky_solve_vec(&chol_sig, &eps_cand);
        let quad = ddot(&eps_cand, &sig_inv_eps);
        total_ll += const_term - 0.5 * quad - final_log_det_j;
        prev_regime_seq.copy_from_slice(&ws.regime_guess[..h]);
        x_prev.copy_from_slice(&ws.x_traj[1]);
    }

    Ok((total_ll, total_evals))
}

// ============================================================================
// 2. Giovannini, Pfeiffer & Ratto (2021) Piecewise-Linear Kalman Filter (PKF)
//    & Exact Durbin-Koopman / Bryson-Frazier Smoother (PKS)
// ============================================================================

/// Configuration for the Piecewise-Linear Kalman Filter & Smoother.
#[derive(Debug, Clone)]
pub struct PkfOptions {
    pub solver: SolverOptions,
    /// Maximum regime fixed-point iterations per period `t` inside the PKF.
    pub max_regime_iter: usize,
    /// Initial prior state covariance. If `None`, computed automatically from the
    /// reference-regime discrete Lyapunov equation `Sigma = P Sigma P' + Q Sigma_eps Q'`.
    pub init_cov: Option<ColMat>,
    /// Initial prior state mean. If `None`, zeros.
    pub init_mean: Option<Vec<f64>>,
    /// Number of global PKF-PKS smoother regime refinement iterations (`0` = single PKF + PKS pass).
    pub smoother_regime_passes: usize,
}

impl Default for PkfOptions {
    fn default() -> Self {
        Self {
            solver: SolverOptions::default(),
            max_regime_iter: 30,
            init_cov: None,
            init_mean: None,
            smoother_regime_passes: 0,
        }
    }
}

/// Stored per-period filter quantities needed by the exact Durbin-Koopman smoother.
#[derive(Debug, Clone)]
pub struct PkfStepCache {
    pub rule: PeriodDecisionRule,
    pub x_pred: Vec<f64>,
    pub cov_pred: ColMat,
    pub x_filt: Vec<f64>,
    pub cov_filt: ColMat,
    pub eps_filt: Vec<f64>,
    /// Observed indices (non-NaN entries in `y_t`).
    pub obs_indices: Vec<usize>,
    /// Sub-observation matrix `H_t` (`m_t x n`).
    pub h_t: ColMat,
    /// Innovation vector `v_t` (`m_t`).
    pub v_t: Vec<f64>,
    /// `F_t^{-1}` (`m_t x m_t`).
    pub f_inv: ColMat,
    /// Updating Kalman gain `K_t = Sigma_{t|t-1} H_t^T F_t^{-1}` (`n x m_t`).
    pub k_gain: ColMat,
    pub loglik: f64,
}

/// Output of the Piecewise-Linear Kalman Filter (PKF).
#[derive(Debug, Clone)]
pub struct PkfResult {
    pub log_likelihood: f64,
    pub period_loglik: Vec<f64>,
    pub x0: Vec<f64>,
    pub cov0: ColMat,
    pub filtered_states: Vec<Vec<f64>>,
    pub predicted_states: Vec<Vec<f64>>,
    pub filtered_shocks: Vec<Vec<f64>>,
    pub regimes: Vec<u8>,
    pub expected_durations: Vec<Vec<ConstraintDuration>>,
    pub steps: Vec<PkfStepCache>,
    pub total_regime_evals: usize,
}

/// Output of the Piecewise-Linear Kalman Smoother (PKS).
#[derive(Debug, Clone)]
pub struct PksResult {
    /// Smoothed initial state `x_{0|T}`.
    pub x0_smooth: Vec<f64>,
    /// Smoothed initial state covariance `Sigma_{0|T}`.
    pub cov0_smooth: ColMat,
    /// Smoothed states `x_{t|T}` (`T x n_vars`).
    pub smoothed_states: Vec<Vec<f64>>,
    /// Smoothed state covariances `Sigma_{t|T}` (`T` matrices of `n x n`).
    pub smoothed_covs: Vec<ColMat>,
    /// Smoothed structural shocks `eps_{t|T}` (`T x n_shocks`).
    pub smoothed_shocks: Vec<Vec<f64>>,
    /// Decision rules `(P_t, d_t, Q_t)` used in smoothing.
    pub decision_rules: Vec<PeriodDecisionRule>,
    /// Realized regimes at each period `t`.
    pub regimes: Vec<u8>,
    /// Maximum state transition residual `max_t ||x_{t|T} - (P_t x_{t-1|T} + d_t + Q_t eps_{t|T})||_inf`.
    pub max_transition_residual: f64,
    /// Underlying PKF log-likelihood.
    pub log_likelihood: f64,
}

/// Compute steady-state unconditional covariance `Sigma = P Sigma P' + Q Sigma_eps Q'`
/// for the reference regime.
pub fn reference_steady_state_cov(
    model: &OccBinModel,
    sigma_eps: &ColMat,
) -> Result<ColMat, LinAlgError> {
    let q_sig = model.ref_solution.q.mul(sigma_eps);
    let q_sig_qt = dgemm_nt(&q_sig, &model.ref_solution.q);
    solve_discrete_lyapunov(&model.ref_solution.p, &q_sig_qt, 100, 1e-13)
}

/// Run the Giovannini, Pfeiffer & Ratto (2021) Piecewise-Linear Kalman Filter (PKF).
///
/// Supports:
/// - Arbitrary `n_obs` (`< k`, `== k`, or `> k`)
/// - Measurement error covariance `R >= 0`
/// - Missing observations (`f64::NAN` entries in any `y_t`)
/// - Exact GPR (2021) 1-step-back state + shock regime verification `(x_{t-1|t}, eps_{t|t})`
pub fn pkf_filter(
    model: &OccBinModel,
    obs: &ObservationSpec,
    observations: &[Vec<f64>],
    opts: &PkfOptions,
) -> Result<PkfResult, FilterError> {
    let n = model.n_vars;
    let k = model.n_shocks;
    let n_obs_full = obs.h.nrows;
    let h_hor = opts.solver.max_horizon;

    let x0 = opts.init_mean.clone().unwrap_or_else(|| vec![0.0; n]);
    let cov0 = match &opts.init_cov {
        Some(c) => c.clone(),
        None => reference_steady_state_cov(model, &obs.sigma_eps)?,
    };

    let t_len = observations.len();
    let mut ws = OccBinWorkspace::new(model, h_hor);
    let zero_eps = vec![0.0; k];

    let mut x_prev = x0.clone();
    let mut cov_prev = cov0.clone();
    let mut prev_regime_seq = vec![0u8; h_hor];

    let mut filtered_states = Vec::with_capacity(t_len);
    let mut predicted_states = Vec::with_capacity(t_len);
    let mut filtered_shocks = Vec::with_capacity(t_len);
    let mut regimes = Vec::with_capacity(t_len);
    let mut expected_durations = Vec::with_capacity(t_len);
    let mut period_loglik = Vec::with_capacity(t_len);
    let mut steps = Vec::with_capacity(t_len);
    let mut total_loglik = 0.0;
    let mut total_regime_evals = 0usize;

    for (t, y_full) in observations.iter().enumerate() {
        if y_full.len() != n_obs_full {
            return Err(FilterError::InvalidDimension("observation length mismatch"));
        }
        // Extract non-missing observables at period t
        let obs_indices: Vec<usize> = (0..n_obs_full).filter(|&i| y_full[i].is_finite()).collect();
        let m_t = obs_indices.len();
        let (h_t, y_t, y_bar_t, r_t) = slice_observation(obs, y_full, &obs_indices);

        // Warm-start regime guess from shifted t-1 sequence
        if t == 0 {
            ws.regime_guess[..h_hor].fill(0);
        } else {
            for i in 0..(h_hor - 1) {
                ws.regime_guess[i] = prev_regime_seq[i + 1];
            }
            ws.regime_guess[h_hor - 1] = 0;
        }
        ws.visited.clear();

        let mut step_out: Option<PkfStepCache> = None;

        for iter in 0..opts.max_regime_iter {
            total_regime_evals += 1;
            let t_last = last_binding_period(&ws.regime_guess[..h_hor]);
            if t_last >= h_hor {
                return Err(FilterError::PkfRegimeDidNotConverge { period: t });
            }
            ws.visited.push(fnv1a(&ws.regime_guess[..h_hor]));

            backward_recursion_from_workspace(
                model,
                &mut ws,
                t_last,
                &zero_eps,
                None,
                true,
                opts.solver.kernel_mode,
            )?;

            let (p_t, d_t, q_t) = if t_last == 0 {
                (
                    model.ref_solution.p.clone(),
                    vec![0.0; n],
                    model.ref_solution.q.clone(),
                )
            } else {
                (ws.p_store[0].clone(), ws.d_store[0].clone(), ws.q1_buf.clone())
            };

            // 1. Kalman Predict:
            //    x_{t|t-1} = P_t x_{t-1|t-1} + d_t
            //    Sigma_{t|t-1} = P_t Sigma_{t-1|t-1} P_t' + Q_t Sigma_eps Q_t'
            let mut x_pred = d_t.clone();
            dgemv_add(&mut x_pred, &p_t, &x_prev);
            let p_cov = p_t.mul(&cov_prev);
            let p_cov_pt = dgemm_nt(&p_cov, &p_t);
            let q_sig = q_t.mul(&obs.sigma_eps);
            let q_sig_qt = dgemm_nt(&q_sig, &q_t);
            let cov_pred = p_cov_pt.add(&q_sig_qt);

            // 2. Kalman Update (handling m_t == 0 missing-all-obs cleanly)
            let (x_filt, cov_filt, eps_filt, x_prev_upd, v_t, f_inv, k_gain, ll_t) = if m_t == 0 {
                (
                    x_pred.clone(),
                    cov_pred.clone(),
                    vec![0.0; k],
                    x_prev.clone(),
                    Vec::new(),
                    ColMat::zeros(0, 0),
                    ColMat::zeros(n, 0),
                    0.0,
                )
            } else {
                let h_xpred = h_t.mul_vec(&x_pred);
                let mut v_t = vec![0.0; m_t];
                for i in 0..m_t {
                    v_t[i] = y_t[i] - y_bar_t[i] - h_xpred[i];
                }
                // F_t = H_t Sigma_{t|t-1} H_t' + R_t
                let cov_ht = dgemm_nt(&cov_pred, &h_t); // n x m_t
                let f_mat = h_t.mul(&cov_ht).add(&r_t); // m_t x m_t
                let (f_inv, log_det_f) = spd_inv_and_logdet(&f_mat)?;

                // f_inv_v = F_t^{-1} v_t
                let f_inv_v = f_inv.mul_vec(&v_t);
                let quad = ddot(&v_t, &f_inv_v);
                let ll_t = -0.5 * ((m_t as f64) * (2.0 * PI).ln() + log_det_f + quad);

                // K_t = Sigma_{t|t-1} H_t' F_t^{-1}
                let k_gain = cov_ht.mul(&f_inv); // n x m_t

                // x_{t|t} = x_{t|t-1} + K_t v_t
                let mut x_filt = x_pred.clone();
                dgemv_add(&mut x_filt, &k_gain, &v_t);

                // Joseph stabilized covariance update:
                // Sigma_{t|t} = (I - K_t H_t) Sigma_{t|t-1} (I - K_t H_t)' + K_t R_t K_t'
                let kh = k_gain.mul(&h_t);
                let mut i_minus_kh = ColMat::identity(n);
                for idx in 0..i_minus_kh.data.len() {
                    i_minus_kh.data[idx] -= kh.data[idx];
                }
                let tmp1 = i_minus_kh.mul(&cov_pred);
                let mut cov_filt = dgemm_nt(&tmp1, &i_minus_kh);
                if r_t.max_abs() > 0.0 {
                    let kr = k_gain.mul(&r_t);
                    let krkt = dgemm_nt(&kr, &k_gain);
                    cov_filt = cov_filt.add(&krkt);
                }
                // Enforce exact symmetry
                for i in 0..n {
                    for j in (i + 1)..n {
                        let avg = 0.5 * (cov_filt.get(i, j) + cov_filt.get(j, i));
                        cov_filt.set(i, j, avg);
                        cov_filt.set(j, i, avg);
                    }
                }

                // Exact GPR (2021) updated shock & 1-step-back smoothed state:
                //   ht_finv_v = H_t' F_t^{-1} v_t (len n)
                //   eps_{t|t} = Sigma_eps Q_t' H_t' F_t^{-1} v_t
                //   x_{t-1|t} = x_{t-1|t-1} + Sigma_{t-1|t-1} P_t' H_t' F_t^{-1} v_t
                // Satisfies identically: P_t x_{t-1|t} + d_t + Q_t eps_{t|t} == x_{t|t}!
                let ht_finv_v = h_t.mul_t_vec(&f_inv_v);
                let qt_ht_finv_v = q_t.mul_t_vec(&ht_finv_v);
                let eps_filt = obs.sigma_eps.mul_vec(&qt_ht_finv_v);

                let pt_ht_finv_v = p_t.mul_t_vec(&ht_finv_v);
                let mut x_prev_upd = x_prev.clone();
                dgemv_add(&mut x_prev_upd, &cov_prev, &pt_ht_finv_v);

                (x_filt, cov_filt, eps_filt, x_prev_upd, v_t, f_inv, k_gain, ll_t)
            };

            // 3. Regime consistency verification (GPR 2021 Algorithm 1):
            //    Forward-check from (x_{t-1|t}, eps_{t|t}) so x_traj[1] == x_{t|t} identically!
            ws.shock_impact.fill(0.0);
            dgemv_add(&mut ws.shock_impact, &q_t, &eps_filt);
            forward_check_in_place(
                model,
                &mut ws,
                &x_prev_upd,
                &eps_filt,
                None,
                t_last,
                h_hor,
                opts.solver.kernel_mode,
            );

            let matched = ws.regime_next[..h_hor] == ws.regime_guess[..h_hor];
            let next_hash = fnv1a(&ws.regime_next[..h_hor]);
            let is_cycle = !matched && ws.visited.contains(&next_hash);
            let is_last = iter + 1 == opts.max_regime_iter;

            if matched || is_cycle || is_last {
                // Accept current consistent (or best cycle-guarded) regime
                step_out = Some(PkfStepCache {
                    rule: PeriodDecisionRule {
                        p1: p_t,
                        d1: d_t,
                        q1: q_t,
                        regime_seq: ws.regime_guess[..h_hor].to_vec(),
                        last_binding_period: t_last,
                    },
                    x_pred,
                    cov_pred,
                    x_filt,
                    cov_filt,
                    eps_filt,
                    obs_indices,
                    h_t,
                    v_t,
                    f_inv,
                    k_gain,
                    loglik: ll_t,
                });
                break;
            }

            ws.regime_guess[..h_hor].copy_from_slice(&ws.regime_next[..h_hor]);
        }

        let step = step_out.ok_or(FilterError::PkfRegimeDidNotConverge { period: t })?;
        total_loglik += step.loglik;
        prev_regime_seq.copy_from_slice(&step.rule.regime_seq);
        x_prev = step.x_filt.clone();
        cov_prev = step.cov_filt.clone();

        period_loglik.push(step.loglik);
        filtered_states.push(step.x_filt.clone());
        predicted_states.push(step.x_pred.clone());
        filtered_shocks.push(step.eps_filt.clone());
        regimes.push(step.rule.regime_seq[0]);
        expected_durations.push(extract_durations(
            &step.rule.regime_seq,
            model.n_constraints(),
        ));
        steps.push(step);
    }

    Ok(PkfResult {
        log_likelihood: total_loglik,
        period_loglik,
        x0,
        cov0,
        filtered_states,
        predicted_states,
        filtered_shocks,
        regimes,
        expected_durations,
        steps,
        total_regime_evals,
    })
}

/// Exact Durbin-Koopman / Bryson-Frazier adjoint backward smoother for time-varying
/// piecewise-linear state space `x_t = P_t x_{t-1} + d_t + Q_t eps_t`.
///
/// Never inverts `Sigma_{t|t-1}` (immune to rank-deficient DSGE state covariances) and
/// guarantees `x_{t|T} == P_t x_{t-1|T} + d_t + Q_t eps_{t|T}` to machine precision.
pub fn pkf_smooth(obs: &ObservationSpec, pkf: &PkfResult) -> PksResult {
    let t_len = pkf.steps.len();
    let n = pkf.x0.len();
    let k = obs.sigma_eps.nrows;

    let mut smoothed_states = vec![vec![0.0; n]; t_len];
    let mut smoothed_covs = vec![ColMat::zeros(n, n); t_len];
    let mut smoothed_shocks = vec![vec![0.0; k]; t_len];
    let mut decision_rules = Vec::with_capacity(t_len);
    let mut regimes = Vec::with_capacity(t_len);

    // Adjoint information from strictly future observations {t+1..T} about x_t
    let mut lambda_fut = vec![0.0; n];
    let mut big_lambda_fut = ColMat::zeros(n, n);

    for t in (0..t_len).rev() {
        let st = &pkf.steps[t];
        let m_t = st.obs_indices.len();

        // r_t = H_t' F_t^{-1} v_t + (I - K_t H_t)' lambda_fut
        // N_t = H_t' F_t^{-1} H_t + (I - K_t H_t)' big_lambda_fut (I - K_t H_t)
        let (r_t, n_mat) = if m_t == 0 {
            (lambda_fut.clone(), big_lambda_fut.clone())
        } else {
            let f_inv_v = st.f_inv.mul_vec(&st.v_t);
            let ht_finv_v = st.h_t.mul_t_vec(&f_inv_v);

            let kh = st.k_gain.mul(&st.h_t);
            let mut i_minus_kh = ColMat::identity(n);
            for idx in 0..i_minus_kh.data.len() {
                i_minus_kh.data[idx] -= kh.data[idx];
            }

            let mut r_t = i_minus_kh.mul_t_vec(&lambda_fut);
            for i in 0..n {
                r_t[i] += ht_finv_v[i];
            }

            let finv_h = st.f_inv.mul(&st.h_t); // m_t x n
            let ht_finv_h = st.h_t.transpose().mul(&finv_h); // n x n
            let imkh_t = i_minus_kh.transpose();
            let tmp = imkh_t.mul(&big_lambda_fut).mul(&i_minus_kh);
            let n_mat = ht_finv_h.add(&tmp);
            (r_t, n_mat)
        };

        // Smoothed state: x_{t|T} = x_{t|t-1} + Sigma_{t|t-1} r_t
        let mut x_sm = st.x_pred.clone();
        dgemv_add(&mut x_sm, &st.cov_pred, &r_t);

        // Smoothed covariance: Sigma_{t|T} = Sigma_{t|t-1} - Sigma_{t|t-1} N_t Sigma_{t|t-1}
        let s_n = st.cov_pred.mul(&n_mat);
        let s_n_s = s_n.mul(&st.cov_pred);
        let mut cov_sm = st.cov_pred.sub(&s_n_s);
        for i in 0..n {
            for j in (i + 1)..n {
                let avg = 0.5 * (cov_sm.get(i, j) + cov_sm.get(j, i));
                cov_sm.set(i, j, avg);
                cov_sm.set(j, i, avg);
            }
        }

        // Smoothed shock: eps_{t|T} = Sigma_eps Q_t' r_t
        let qt_r = st.rule.q1.mul_t_vec(&r_t);
        let eps_sm = obs.sigma_eps.mul_vec(&qt_r);

        smoothed_states[t] = x_sm;
        smoothed_covs[t] = cov_sm;
        smoothed_shocks[t] = eps_sm;

        // Propagate adjoint backward to t - 1:
        // lambda_{t-1} = P_t' r_t,  Lambda_{t-1} = P_t' N_t P_t
        lambda_fut = st.rule.p1.mul_t_vec(&r_t);
        let pt = st.rule.p1.transpose();
        big_lambda_fut = pt.mul(&n_mat).mul(&st.rule.p1);
    }

    // Smoothed initial state x_{0|T} = x_{0|0} + Sigma_{0|0} lambda_0
    let mut x0_smooth = pkf.x0.clone();
    dgemv_add(&mut x0_smooth, &pkf.cov0, &lambda_fut);
    let s0_l0 = pkf.cov0.mul(&big_lambda_fut);
    let cov0_smooth = pkf.cov0.sub(&s0_l0.mul(&pkf.cov0));

    // Verify exact transition identity across all periods t = 0..T
    let mut max_res = 0.0_f64;
    for t in 0..t_len {
        let st = &pkf.steps[t];
        let x_prev_sm = if t == 0 { &x0_smooth } else { &smoothed_states[t - 1] };
        let mut recon = st.rule.d1.clone();
        dgemv_add(&mut recon, &st.rule.p1, x_prev_sm);
        dgemv_add(&mut recon, &st.rule.q1, &smoothed_shocks[t]);
        for i in 0..n {
            max_res = max_res.max((smoothed_states[t][i] - recon[i]).abs());
        }
        decision_rules.push(st.rule.clone());
        regimes.push(st.rule.regime_seq[0]);
    }

    PksResult {
        x0_smooth,
        cov0_smooth,
        smoothed_states,
        smoothed_covs,
        smoothed_shocks,
        decision_rules,
        regimes,
        max_transition_residual: max_res,
        log_likelihood: pkf.log_likelihood,
    }
}

/// Convenience: run PKF followed by exact Durbin-Koopman PKS, with optional global
/// regime refinement passes (Dynare `occbin_smoother` parity).
pub fn pkf_filter_and_smooth(
    model: &OccBinModel,
    obs: &ObservationSpec,
    observations: &[Vec<f64>],
    opts: &PkfOptions,
) -> Result<(PkfResult, PksResult), FilterError> {
    let pkf = pkf_filter(model, obs, observations, opts)?;
    let mut pks = pkf_smooth(obs, &pkf);

    if opts.smoother_regime_passes > 0 {
        let h_hor = opts.solver.max_horizon;
        let mut ws = OccBinWorkspace::new(model, h_hor);
        for _pass in 0..opts.smoother_regime_passes {
            let mut updated_regimes = Vec::with_capacity(observations.len());
            let mut any_changed = false;
            for t in 0..observations.len() {
                let x_prev = if t == 0 { &pks.x0_smooth } else { &pks.smoothed_states[t - 1] };
                let (_, _, _) = crate::solver::solve_period_in_place(
                    model,
                    &mut ws,
                    x_prev,
                    &pks.smoothed_shocks[t],
                    None,
                    Some(&pks.decision_rules[t].regime_seq),
                    true,
                    &opts.solver,
                );
                let new_seq = ws.regime_guess[..h_hor].to_vec();
                if new_seq != pks.decision_rules[t].regime_seq {
                    any_changed = true;
                }
                updated_regimes.push(new_seq);
            }
            if !any_changed {
                break;
            }
            // Re-run linear time-varying Kalman filter + smoother under updated regimes
            let pkf_fixed = pkf_filter_fixed_regimes(
                model,
                obs,
                observations,
                &updated_regimes,
                &pkf.x0,
                &pkf.cov0,
                opts.solver.kernel_mode,
            )?;
            pks = pkf_smooth(obs, &pkf_fixed);
        }
    }

    Ok((pkf, pks))
}

/// Run the linear time-varying Kalman filter for a given fixed sequence of period regimes.
fn pkf_filter_fixed_regimes(
    model: &OccBinModel,
    obs: &ObservationSpec,
    observations: &[Vec<f64>],
    regime_seqs: &[Vec<u8>],
    x0: &[f64],
    cov0: &ColMat,
    mode: SolverKernelMode,
) -> Result<PkfResult, FilterError> {
    let n = model.n_vars;
    let k = model.n_shocks;
    let h_hor = regime_seqs.first().map(|r| r.len()).unwrap_or(100);
    let mut ws = OccBinWorkspace::new(model, h_hor);
    let zero_eps = vec![0.0; k];

    let mut x_prev = x0.to_vec();
    let mut cov_prev = cov0.clone();
    let mut steps = Vec::with_capacity(observations.len());
    let mut filtered_states = Vec::with_capacity(observations.len());
    let mut predicted_states = Vec::with_capacity(observations.len());
    let mut filtered_shocks = Vec::with_capacity(observations.len());
    let mut regimes = Vec::with_capacity(observations.len());
    let mut expected_durations = Vec::with_capacity(observations.len());
    let mut period_loglik = Vec::with_capacity(observations.len());
    let mut total_loglik = 0.0;

    for (t, y_full) in observations.iter().enumerate() {
        let obs_indices: Vec<usize> = (0..obs.h.nrows).filter(|&i| y_full[i].is_finite()).collect();
        let m_t = obs_indices.len();
        let (h_t, y_t, y_bar_t, r_t) = slice_observation(obs, y_full, &obs_indices);

        ws.regime_guess[..h_hor].copy_from_slice(&regime_seqs[t]);
        let t_last = last_binding_period(&ws.regime_guess[..h_hor]);
        backward_recursion_from_workspace(model, &mut ws, t_last, &zero_eps, None, true, mode)?;

        let (p_t, d_t, q_t) = if t_last == 0 {
            (model.ref_solution.p.clone(), vec![0.0; n], model.ref_solution.q.clone())
        } else {
            (ws.p_store[0].clone(), ws.d_store[0].clone(), ws.q1_buf.clone())
        };

        let mut x_pred = d_t.clone();
        dgemv_add(&mut x_pred, &p_t, &x_prev);
        let p_cov = p_t.mul(&cov_prev);
        let cov_pred = dgemm_nt(&p_cov, &p_t).add(&dgemm_nt(&q_t.mul(&obs.sigma_eps), &q_t));

        let (x_filt, cov_filt, eps_filt, v_t, f_inv, k_gain, ll_t) = if m_t == 0 {
            (x_pred.clone(), cov_pred.clone(), vec![0.0; k], Vec::new(), ColMat::zeros(0, 0), ColMat::zeros(n, 0), 0.0)
        } else {
            let h_xpred = h_t.mul_vec(&x_pred);
            let v_t: Vec<f64> = (0..m_t).map(|i| y_t[i] - y_bar_t[i] - h_xpred[i]).collect();
            let cov_ht = dgemm_nt(&cov_pred, &h_t);
            let f_mat = h_t.mul(&cov_ht).add(&r_t);
            let (f_inv, log_det_f) = spd_inv_and_logdet(&f_mat)?;
            let f_inv_v = f_inv.mul_vec(&v_t);
            let ll_t = -0.5 * ((m_t as f64) * (2.0 * PI).ln() + log_det_f + ddot(&v_t, &f_inv_v));
            let k_gain = cov_ht.mul(&f_inv);
            let mut x_filt = x_pred.clone();
            dgemv_add(&mut x_filt, &k_gain, &v_t);
            let kh = k_gain.mul(&h_t);
            let mut imkh = ColMat::identity(n);
            for i in 0..imkh.data.len() {
                imkh.data[i] -= kh.data[i];
            }
            let mut cov_filt = dgemm_nt(&imkh.mul(&cov_pred), &imkh);
            if r_t.max_abs() > 0.0 {
                cov_filt = cov_filt.add(&dgemm_nt(&k_gain.mul(&r_t), &k_gain));
            }
            let eps_filt = obs.sigma_eps.mul_vec(&q_t.mul_t_vec(&h_t.mul_t_vec(&f_inv_v)));
            (x_filt, cov_filt, eps_filt, v_t, f_inv, k_gain, ll_t)
        };

        total_loglik += ll_t;
        x_prev = x_filt.clone();
        cov_prev = cov_filt.clone();
        period_loglik.push(ll_t);
        filtered_states.push(x_filt.clone());
        predicted_states.push(x_pred.clone());
        filtered_shocks.push(eps_filt.clone());
        regimes.push(regime_seqs[t][0]);
        expected_durations.push(extract_durations(&regime_seqs[t], model.n_constraints()));
        steps.push(PkfStepCache {
            rule: PeriodDecisionRule {
                p1: p_t,
                d1: d_t,
                q1: q_t,
                regime_seq: regime_seqs[t].clone(),
                last_binding_period: t_last,
            },
            x_pred,
            cov_pred,
            x_filt,
            cov_filt,
            eps_filt,
            obs_indices,
            h_t,
            v_t,
            f_inv,
            k_gain,
            loglik: ll_t,
        });
    }

    Ok(PkfResult {
        log_likelihood: total_loglik,
        period_loglik,
        x0: x0.to_vec(),
        cov0: cov0.clone(),
        filtered_states,
        predicted_states,
        filtered_shocks,
        regimes,
        expected_durations,
        steps,
        total_regime_evals: observations.len(),
    })
}

fn slice_observation(
    obs: &ObservationSpec,
    y_full: &[f64],
    indices: &[usize],
) -> (ColMat, Vec<f64>, Vec<f64>, ColMat) {
    let m = indices.len();
    let n = obs.h.ncols;
    let mut h_t = ColMat::zeros(m, n);
    let mut y_t = Vec::with_capacity(m);
    let mut y_bar_t = Vec::with_capacity(m);
    let mut r_t = ColMat::zeros(m, m);
    for (row_out, &row_in) in indices.iter().enumerate() {
        y_t.push(y_full[row_in]);
        y_bar_t.push(obs.y_bar[row_in]);
        for c in 0..n {
            h_t.set(row_out, c, obs.h.get(row_in, c));
        }
        for (col_out, &col_in) in indices.iter().enumerate() {
            r_t.set(row_out, col_out, obs.r_meas.get(row_in, col_in));
        }
    }
    (h_t, y_t, y_bar_t, r_t)
}

#[inline]
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}
