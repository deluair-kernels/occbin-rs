//! Core OccBin guess-and-verify backward recursion solver (Guerrieri & Iacoviello 2015 JME).
//!
//! Features:
//! - Zero-allocation hot loop via reusable `OccBinWorkspace`
//! - Exact algebraic sparse-column mode AND dense parity mode
//! - 1- and 2-constraint piecewise-linear regime sequences
//! - Unanticipated & anticipated (news) shocks
//! - Cycle detection + Dynare-style `curb_retrench`
//! - Exact expected & realized regime-duration tracking
//! - Warm-started multi-period piecewise-linear simulation

use crate::linalg::{
    ColMat, LinAlgError, dgemm_add, dgemm_add_active, dgemv_add, dgemv_add_active,
    lu_factor_inplace, lu_solve_mat_inplace, lu_solve_vec_inplace,
};
use crate::model::OccBinModel;

/// Execution kernel mode for backward recursion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SolverKernelMode {
    /// Exploit exact structural zero columns of `C_r` and `A_r` (algebraically identical, faster).
    SparseCols,
    /// Full dense `n x n` matrix products and `n`-RHS LU solves (for apples-to-apples dense benchmarks).
    Dense,
}

/// Configuration options for the OccBin solver (`occbin_solver` parity).
#[derive(Debug, Clone)]
pub struct SolverOptions {
    /// Maximum foresight horizon `H` (quarters) for regime binding (`nperiods` in Dynare).
    pub max_horizon: usize,
    /// Maximum guess-and-verify iterations per period (`maxit` in Dynare).
    pub max_iter: usize,
    /// Enable Dynare-style `curb_retrench` if simultaneous regime updates cycle.
    pub curb_retrench: bool,
    /// Linear algebra kernel mode (`SparseCols` by default).
    pub kernel_mode: SolverKernelMode,
}

impl Default for SolverOptions {
    fn default() -> Self {
        Self {
            max_horizon: 100,
            max_iter: 100,
            curb_retrench: true,
            kernel_mode: SolverKernelMode::SparseCols,
        }
    }
}

/// Convergence status of a single-period OccBin guess-and-verify solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvergenceStatus {
    Converged,
    CurbRetrenchConverged,
    MaxIterationsExceeded,
    HorizonExceeded,
    SingularSystem,
}

/// Expected binding spell for a single constraint as anticipated at a given period.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstraintDuration {
    pub constraint_idx: usize,
    /// Whether the constraint binds immediately at `tau = 1` (current period).
    pub binds_now: bool,
    /// First period `tau >= 1` where the constraint binds (`None` if never binds in `1..=H`).
    pub first_bind: Option<usize>,
    /// Last period `tau >= 1` where the constraint binds (`None` if never binds in `1..=H`).
    pub last_bind: Option<usize>,
    /// Total number of periods in `1..=H` where the constraint binds.
    pub total_periods: usize,
}

/// Realized continuous binding spell across a multi-period simulation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RealizedSpell {
    pub constraint_idx: usize,
    /// 0-indexed start period in the simulation.
    pub start_t: usize,
    /// 0-indexed inclusive end period in the simulation.
    pub end_t: usize,
    /// Duration in periods (`end_t - start_t + 1`).
    pub duration: usize,
}

/// Period-1 time-varying decision rule: `x_1 = P_1 x_0 + d_1 + Q_1 eps_1`.
#[derive(Debug, Clone)]
pub struct PeriodDecisionRule {
    pub p1: ColMat,
    pub d1: Vec<f64>,
    pub q1: ColMat,
    pub regime_seq: Vec<u8>,
    pub last_binding_period: usize,
}

/// Output of a single-period OccBin guess-and-verify solve (starting from `x_0` with shocks).
#[derive(Debug, Clone)]
pub struct SingleSolveResult {
    pub status: ConvergenceStatus,
    pub iterations: usize,
    /// Realized state `x_1` at period 1.
    pub x1: Vec<f64>,
    /// Realized regime at period 1.
    pub regime1: u8,
    /// Full expected state path `x_1 .. x_H` (length `H`, each length `n`).
    pub expected_path: Vec<Vec<f64>>,
    /// Converged regime sequence `r_1 .. r_H` (length `H`).
    pub regime_seq: Vec<u8>,
    /// Last period `T` (`0..=H`) where `r_tau != 0`.
    pub last_binding_period: usize,
    /// Exact expected binding duration summary per constraint.
    pub durations: Vec<ConstraintDuration>,
}

/// Output of a multi-period OccBin simulation (`t = 0..T_sim`).
#[derive(Debug, Clone)]
pub struct SimulationResult {
    /// Piecewise-linear state trajectory (`T_sim` rows, each length `n_vars`).
    pub piecewise: Vec<Vec<f64>>,
    /// Unconstrained reference-regime linear trajectory (`T_sim` rows, each length `n_vars`).
    pub linear: Vec<Vec<f64>>,
    /// Realized regime bitmask at each period `t = 0..T_sim`.
    pub regimes: Vec<u8>,
    /// Expected binding durations at each period `t` (outer len `T_sim`, inner len `n_constraints`).
    pub expected_durations: Vec<Vec<ConstraintDuration>>,
    /// Realized continuous binding spells across the sample.
    pub realized_spells: Vec<RealizedSpell>,
    /// Convergence status per period.
    pub statuses: Vec<ConvergenceStatus>,
    /// Total guess-and-verify iterations summed across all periods.
    pub total_iterations: usize,
}

/// Reusable pre-allocated workspace for zero-allocation OccBin hot loops.
#[derive(Debug, Clone)]
pub struct OccBinWorkspace {
    pub n: usize,
    pub k: usize,
    pub h: usize,
    /// `p_store[tau]` stores `P_{tau+1}` (`n x n` column-major) for `tau in 0..h`.
    pub p_store: Vec<ColMat>,
    /// `d_store[tau]` stores `d_{tau+1}` (length `n`) for `tau in 0..h`.
    pub d_store: Vec<Vec<f64>>,
    /// Active non-zero columns of `P_{tau+1}` for each `tau in 0..h`.
    pub p_active: Vec<Vec<usize>>,
    /// Scratch `n x n` matrix for `M_tau = B_r + A_r * P_{tau+1}` and its LU factor.
    pub m_lu: ColMat,
    /// Scratch pivot array for LU (length `n`).
    pub piv: Vec<usize>,
    /// Scratch RHS vector for `d_tau` (length `n`).
    pub rhs_d: Vec<f64>,
    /// Scratch RHS buffer for `P_tau` active columns (`n * n`).
    pub rhs_p: Vec<f64>,
    /// Scratch matrix for `Q_1` (`n x k`).
    pub q1_buf: ColMat,
    /// Scratch `x_1` shock contribution `Q_1 * eps_1` (length `n`).
    pub shock_impact: Vec<f64>,
    /// Forward trajectory `x_traj[0] = x_0`, `x_traj[tau] = x_tau` for `tau = 1..=h`.
    pub x_traj: Vec<Vec<f64>>,
    /// Current guessed regime sequence `r_1..r_H` (length `h`).
    pub regime_guess: Vec<u8>,
    /// Updated regime sequence after forward check (length `h`).
    pub regime_next: Vec<u8>,
    /// Visited regime sequence hashes for cycle detection.
    pub visited: Vec<u64>,
    /// Zero shock slice of length `k` for periods without news shocks.
    pub zero_eps: Vec<f64>,
}

impl OccBinWorkspace {
    pub fn new(model: &OccBinModel, max_horizon: usize) -> Self {
        let n = model.n_vars;
        let k = model.n_shocks;
        let h = max_horizon;
        Self {
            n,
            k,
            h,
            p_store: (0..h).map(|_| ColMat::zeros(n, n)).collect(),
            d_store: (0..h).map(|_| vec![0.0; n]).collect(),
            p_active: (0..h).map(|_| Vec::with_capacity(n)).collect(),
            m_lu: ColMat::zeros(n, n),
            piv: vec![0usize; n],
            rhs_d: vec![0.0; n],
            rhs_p: vec![0.0; n * n],
            q1_buf: ColMat::zeros(n, k),
            shock_impact: vec![0.0; n],
            x_traj: (0..=h).map(|_| vec![0.0; n]).collect(),
            regime_guess: vec![0u8; h],
            regime_next: vec![0u8; h],
            visited: Vec::with_capacity(128),
            zero_eps: vec![0.0; k],
        }
    }

    pub fn ensure_horizon(&mut self, max_horizon: usize) {
        if max_horizon > self.h {
            let extra = max_horizon - self.h;
            for _ in 0..extra {
                self.p_store.push(ColMat::zeros(self.n, self.n));
                self.d_store.push(vec![0.0; self.n]);
                self.p_active.push(Vec::with_capacity(self.n));
                self.x_traj.push(vec![0.0; self.n]);
            }
            self.regime_guess.resize(max_horizon, 0);
            self.regime_next.resize(max_horizon, 0);
            self.h = max_horizon;
        }
    }
}

/// FNV-1a hash of a regime sequence for O(H) cycle detection with zero allocation.
#[inline]
fn hash_regimes(regimes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in regimes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Compute `T = max { tau in 1..=H : regimes[tau - 1] != 0 }` (0 if all unconstrained).
#[inline]
pub fn last_binding_period(regimes: &[u8]) -> usize {
    for i in (0..regimes.len()).rev() {
        if regimes[i] != 0 {
            return i + 1;
        }
    }
    0
}

/// Run the backward recursion for a fixed regime sequence `regimes[0..H]` (where `T = last_binding_period`),
/// computing `(P_tau, d_tau)` for `tau = 1..=T` in `ws` and optionally `Q_1` (`compute_q1`).
///
/// Supports optional anticipated shocks `news_shocks` (`news_shocks[tau - 1]` is `eps_tau` for `tau >= 2`).
/// For `tau = 1`, `eps_1` is handled via `Q_1 * eps_1` (or directly if `compute_q1 == false` and `eps_1` provided).
pub fn backward_recursion_in_place(
    model: &OccBinModel,
    ws: &mut OccBinWorkspace,
    regimes: &[u8],
    t_last: usize,
    eps1: &[f64],
    news_shocks: Option<&[&[f64]]>,
    compute_q1: bool,
    mode: SolverKernelMode,
) -> Result<(), LinAlgError> {
    let n = model.n_vars;
    let k = model.n_shocks;
    debug_assert!(t_last <= ws.h);

    if t_last == 0 {
        // Pure reference regime: x_1 = P_ref x_0 + Q_ref eps_1 (plus news shocks if present)
        if compute_q1 {
            ws.q1_buf.copy_from(&model.ref_solution.q);
        }
        ws.shock_impact.fill(0.0);
        dgemv_add(&mut ws.shock_impact, &model.ref_solution.q, eps1);
        return Ok(());
    }

    for tau_idx in (0..t_last).rev() {
        let r = regimes[tau_idx] as usize;
        let reg = &model.regimes[r];

        // 1. Form M_tau = B_r + A_r * P_{tau+1}
        ws.m_lu.copy_from(&reg.b);
        if tau_idx + 1 == t_last {
            // Next period is reference regime P_ref
            match mode {
                SolverKernelMode::SparseCols => {
                    dgemm_add_active(
                        &mut ws.m_lu,
                        &reg.a,
                        &model.ref_solution.p,
                        &reg.a_active_cols,
                        &model.p_ref_active_cols,
                    );
                }
                SolverKernelMode::Dense => {
                    dgemm_add(&mut ws.m_lu, &reg.a, &model.ref_solution.p);
                }
            }
        } else {
            let p_next = &ws.p_store[tau_idx + 1];
            match mode {
                SolverKernelMode::SparseCols => {
                    dgemm_add_active(
                        &mut ws.m_lu,
                        &reg.a,
                        p_next,
                        &reg.a_active_cols,
                        &ws.p_active[tau_idx + 1],
                    );
                }
                SolverKernelMode::Dense => {
                    dgemm_add(&mut ws.m_lu, &reg.a, p_next);
                }
            }
        }

        // 2. LU factor M_tau in-place
        lu_factor_inplace(&mut ws.m_lu.data, &mut ws.piv, n)?;

        // 3. Solve M_tau * P_tau = -C_r
        let p_cur = &mut ws.p_store[tau_idx];
        match mode {
            SolverKernelMode::SparseCols => {
                let n_act = reg.c_active_cols.len();
                let need_clear = ws.p_active[tau_idx] != reg.c_active_cols;
                if need_clear {
                    p_cur.fill_zero();
                    ws.p_active[tau_idx].clear();
                    ws.p_active[tau_idx].extend_from_slice(&reg.c_active_cols);
                }
                if n_act > 0 {
                    let slice = &mut ws.rhs_p[0..n * n_act];
                    slice.copy_from_slice(&reg.neg_c_active);
                    lu_solve_mat_inplace(&ws.m_lu.data, &ws.piv, n, n_act, slice);
                    for (j_loc, &col_idx) in reg.c_active_cols.iter().enumerate() {
                        p_cur
                            .col_mut(col_idx)
                            .copy_from_slice(&slice[j_loc * n..(j_loc + 1) * n]);
                    }
                }
            }
            SolverKernelMode::Dense => {
                p_cur.data.copy_from_slice(&reg.neg_c_dense);
                lu_solve_mat_inplace(&ws.m_lu.data, &ws.piv, n, n, &mut p_cur.data);
            }
        }

        // 4. Solve M_tau * d_tau = -(D_r + A_r * d_{tau+1} [+ E_r * eps_tau for anticipated tau >= 2])
        for i in 0..n {
            ws.rhs_d[i] = -reg.d[i];
        }
        if tau_idx + 1 < t_last {
            // rhs_d -= A_r * d_{tau+1}
            let d_next = &ws.d_store[tau_idx + 1];
            // Compute A_r * d_next directly into rhs_d with negative sign:
            for &col_idx in &reg.a_active_cols {
                let val = -unsafe { *d_next.get_unchecked(col_idx) };
                if val != 0.0 {
                    crate::linalg::daxpy_inplace(&mut ws.rhs_d, reg.a.col(col_idx), val);
                }
            }
        }
        if tau_idx >= 1 {
            if let Some(news) = news_shocks {
                if tau_idx < news.len() {
                    let eps_tau = news[tau_idx];
                    for j in 0..k {
                        let ej = -eps_tau[j];
                        if ej != 0.0 {
                            crate::linalg::daxpy_inplace(&mut ws.rhs_d, reg.e.col(j), ej);
                        }
                    }
                }
            }
        }
        lu_solve_vec_inplace(&ws.m_lu.data, &ws.piv, n, &mut ws.rhs_d);
        ws.d_store[tau_idx].copy_from_slice(&ws.rhs_d);

        // 5. At tau == 1 (tau_idx == 0), compute Q_1 (if requested) and/or shock_impact = -M_1^{-1} E_r eps_1
        if tau_idx == 0 {
            if compute_q1 {
                for i in 0..reg.e.data.len() {
                    ws.q1_buf.data[i] = -reg.e.data[i];
                }
                lu_solve_mat_inplace(&ws.m_lu.data, &ws.piv, n, k, &mut ws.q1_buf.data);
                ws.shock_impact.fill(0.0);
                dgemv_add(&mut ws.shock_impact, &ws.q1_buf, eps1);
            } else {
                // Single vector solve M_1 * impact = -E_r * eps_1 (faster than k-RHS matrix solve!)
                ws.shock_impact.fill(0.0);
                for j in 0..k {
                    let ej = -eps1[j];
                    if ej != 0.0 {
                        crate::linalg::daxpy_inplace(&mut ws.shock_impact, reg.e.col(j), ej);
                    }
                }
                lu_solve_vec_inplace(&ws.m_lu.data, &ws.piv, n, &mut ws.shock_impact);
            }
        }
    }

    Ok(())
}

/// Forward simulate `x_1 .. x_H` in `ws.x_traj` using the decision rules computed by
/// `backward_recursion_in_place` and evaluate the implied regime sequence `ws.regime_next[0..H]`.
#[inline]
pub fn forward_check_in_place(
    model: &OccBinModel,
    ws: &mut OccBinWorkspace,
    x0: &[f64],
    eps1: &[f64],
    news_shocks: Option<&[&[f64]]>,
    t_last: usize,
    horizon: usize,
    mode: SolverKernelMode,
) {
    let n = model.n_vars;
    ws.x_traj[0].copy_from_slice(x0);

    for tau in 1..=horizon {
        let (prev_slice, cur_slice) = {
            let (left, right) = ws.x_traj.split_at_mut(tau);
            (&left[tau - 1][..n], &mut right[0][..n])
        };

        if tau <= t_last {
            cur_slice.copy_from_slice(&ws.d_store[tau - 1]);
            match mode {
                SolverKernelMode::SparseCols => {
                    dgemv_add_active(cur_slice, &ws.p_store[tau - 1], prev_slice, &ws.p_active[tau - 1]);
                }
                SolverKernelMode::Dense => {
                    dgemv_add(cur_slice, &ws.p_store[tau - 1], prev_slice);
                }
            }
            if tau == 1 {
                for i in 0..n {
                    cur_slice[i] += ws.shock_impact[i];
                }
            }
        } else {
            cur_slice.fill(0.0);
            match mode {
                SolverKernelMode::SparseCols => {
                    dgemv_add_active(cur_slice, &model.ref_solution.p, prev_slice, &model.p_ref_active_cols);
                }
                SolverKernelMode::Dense => {
                    dgemv_add(cur_slice, &model.ref_solution.p, prev_slice);
                }
            }
            if tau == 1 {
                for i in 0..n {
                    cur_slice[i] += ws.shock_impact[i];
                }
            } else if let Some(news) = news_shocks {
                if tau - 1 < news.len() {
                    dgemv_add(cur_slice, &model.ref_solution.q, news[tau - 1]);
                }
            }
        }

        let eps_tau: &[f64] = if tau == 1 {
            eps1
        } else if let Some(news) = news_shocks {
            if tau - 1 < news.len() {
                news[tau - 1]
            } else {
                &ws.zero_eps
            }
        } else {
            &ws.zero_eps
        };

        ws.regime_next[tau - 1] =
            model.evaluate_regime(ws.regime_guess[tau - 1], cur_slice, prev_slice, eps_tau);
    }
}

/// Extract exact expected binding duration metadata for each constraint from `regime_seq`.
pub fn extract_durations(regime_seq: &[u8], n_constraints: usize) -> Vec<ConstraintDuration> {
    let mut out = Vec::with_capacity(n_constraints);
    for c_idx in 0..n_constraints {
        let mask = 1u8 << c_idx;
        let mut first_bind = None;
        let mut last_bind = None;
        let mut total_periods = 0usize;
        for (i, &r) in regime_seq.iter().enumerate() {
            if (r & mask) != 0 {
                let tau = i + 1;
                if first_bind.is_none() {
                    first_bind = Some(tau);
                }
                last_bind = Some(tau);
                total_periods += 1;
            }
        }
        let binds_now = !regime_seq.is_empty() && (regime_seq[0] & mask) != 0;
        out.push(ConstraintDuration {
            constraint_idx: c_idx,
            binds_now,
            first_bind,
            last_bind,
            total_periods,
        });
    }
    out
}

/// Extract continuous realized binding spells from a simulation's realized `regimes[0..T]`.
pub fn extract_realized_spells(regimes: &[u8], n_constraints: usize) -> Vec<RealizedSpell> {
    let mut spells = Vec::new();
    for c_idx in 0..n_constraints {
        let mask = 1u8 << c_idx;
        let mut start: Option<usize> = None;
        for (t, &r) in regimes.iter().enumerate() {
            let binds = (r & mask) != 0;
            match (start, binds) {
                (None, true) => start = Some(t),
                (Some(s), false) => {
                    spells.push(RealizedSpell {
                        constraint_idx: c_idx,
                        start_t: s,
                        end_t: t - 1,
                        duration: t - s,
                    });
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = start {
            let end_t = regimes.len() - 1;
            spells.push(RealizedSpell {
                constraint_idx: c_idx,
                start_t: s,
                end_t,
                duration: end_t - s + 1,
            });
        }
    }
    spells
}

/// Solve a single-period OccBin guess-and-verify problem in-place in `ws` (zero allocation!).
///
/// If `warm_guess` is `Some(g)`, initializes `ws.regime_guess` from `g`; otherwise initializes to `0` (reference).
/// Returns `(ConvergenceStatus, iterations, last_binding_period)`.
pub fn solve_period_in_place(
    model: &OccBinModel,
    ws: &mut OccBinWorkspace,
    x0: &[f64],
    eps1: &[f64],
    news_shocks: Option<&[&[f64]]>,
    warm_guess: Option<&[u8]>,
    compute_q1: bool,
    opts: &SolverOptions,
) -> (ConvergenceStatus, usize, usize) {
    let h = opts.max_horizon;
    ws.ensure_horizon(h);
    if let Some(g) = warm_guess {
        let copy_len = g.len().min(h);
        ws.regime_guess[..copy_len].copy_from_slice(&g[..copy_len]);
        ws.regime_guess[copy_len..h].fill(0);
    } else {
        ws.regime_guess[..h].fill(0);
    }
    solve_period_with_current_guess(model, ws, x0, eps1, news_shocks, compute_q1, opts)
}

/// Core guess-and-verify loop operating directly on `ws.regime_guess[..h]` (zero allocation).
fn solve_period_with_current_guess(
    model: &OccBinModel,
    ws: &mut OccBinWorkspace,
    x0: &[f64],
    eps1: &[f64],
    news_shocks: Option<&[&[f64]]>,
    compute_q1: bool,
    opts: &SolverOptions,
) -> (ConvergenceStatus, usize, usize) {
    let h = opts.max_horizon;
    ws.visited.clear();
    let mut curbed = false;

    for iter in 1..=opts.max_iter {
        let t_bind = last_binding_period(&ws.regime_guess[..h]);
        let t_news = news_shocks.map(|ns| ns.len()).unwrap_or(0);
        let t_last = t_bind.max(t_news);
        if t_last >= h {
            return (ConvergenceStatus::HorizonExceeded, iter, t_bind);
        }

        let guess_hash = hash_regimes(&ws.regime_guess[..h]);
        ws.visited.push(guess_hash);

        if backward_recursion_from_workspace(
            model,
            ws,
            t_last,
            eps1,
            news_shocks,
            compute_q1,
            opts.kernel_mode,
        )
        .is_err()
        {
            return (ConvergenceStatus::SingularSystem, iter, t_bind);
        }

        forward_check_in_place(model, ws, x0, eps1, news_shocks, t_last, h, opts.kernel_mode);

        if ws.regime_next[..h] == ws.regime_guess[..h] {
            let status = if curbed {
                ConvergenceStatus::CurbRetrenchConverged
            } else {
                ConvergenceStatus::Converged
            };
            return (status, iter, t_bind);
        }

        let next_hash = hash_regimes(&ws.regime_next[..h]);
        if opts.curb_retrench && ws.visited.contains(&next_hash) {
            curbed = true;
            let mut changed = false;
            for tau in 0..h {
                if ws.regime_next[tau] > ws.regime_guess[tau] {
                    ws.regime_guess[tau] = ws.regime_next[tau];
                    changed = true;
                    break;
                }
            }
            if !changed {
                for tau in (0..h).rev() {
                    if ws.regime_guess[tau] != ws.regime_next[tau] {
                        ws.regime_guess[tau] = ws.regime_next[tau];
                        changed = true;
                        break;
                    }
                }
            }
            if !changed || ws.visited.contains(&hash_regimes(&ws.regime_guess[..h])) {
                ws.regime_guess[..h].copy_from_slice(&ws.regime_next[..h]);
            }
        } else {
            ws.regime_guess[..h].copy_from_slice(&ws.regime_next[..h]);
        }
    }

    let t_last = last_binding_period(&ws.regime_guess[..h]);
    (ConvergenceStatus::MaxIterationsExceeded, opts.max_iter, t_last)
}

/// Zero-allocation version of `backward_recursion_in_place` that reads `ws.regime_guess` directly.
pub fn backward_recursion_from_workspace(
    model: &OccBinModel,
    ws: &mut OccBinWorkspace,
    t_last: usize,
    eps1: &[f64],
    news_shocks: Option<&[&[f64]]>,
    compute_q1: bool,
    mode: SolverKernelMode,
) -> Result<(), LinAlgError> {
    let n = model.n_vars;
    let k = model.n_shocks;
    debug_assert!(t_last <= ws.h);

    if t_last == 0 {
        if compute_q1 {
            ws.q1_buf.copy_from(&model.ref_solution.q);
        }
        ws.shock_impact.fill(0.0);
        dgemv_add(&mut ws.shock_impact, &model.ref_solution.q, eps1);
        return Ok(());
    }

    for tau_idx in (0..t_last).rev() {
        let r = ws.regime_guess[tau_idx] as usize;
        let reg = &model.regimes[r];

        ws.m_lu.copy_from(&reg.b);
        if tau_idx + 1 == t_last {
            match mode {
                SolverKernelMode::SparseCols => {
                    dgemm_add_active(
                        &mut ws.m_lu,
                        &reg.a,
                        &model.ref_solution.p,
                        &reg.a_active_cols,
                        &model.p_ref_active_cols,
                    );
                }
                SolverKernelMode::Dense => {
                    dgemm_add(&mut ws.m_lu, &reg.a, &model.ref_solution.p);
                }
            }
        } else {
            let p_next = &ws.p_store[tau_idx + 1];
            match mode {
                SolverKernelMode::SparseCols => {
                    dgemm_add_active(
                        &mut ws.m_lu,
                        &reg.a,
                        p_next,
                        &reg.a_active_cols,
                        &ws.p_active[tau_idx + 1],
                    );
                }
                SolverKernelMode::Dense => {
                    dgemm_add(&mut ws.m_lu, &reg.a, p_next);
                }
            }
        }

        lu_factor_inplace(&mut ws.m_lu.data, &mut ws.piv, n)?;

        let p_cur = &mut ws.p_store[tau_idx];
        match mode {
            SolverKernelMode::SparseCols => {
                let n_act = reg.c_active_cols.len();
                let need_clear = ws.p_active[tau_idx] != reg.c_active_cols;
                if need_clear {
                    p_cur.fill_zero();
                    ws.p_active[tau_idx].clear();
                    ws.p_active[tau_idx].extend_from_slice(&reg.c_active_cols);
                }
                if n_act > 0 {
                    let slice = &mut ws.rhs_p[0..n * n_act];
                    slice.copy_from_slice(&reg.neg_c_active);
                    lu_solve_mat_inplace(&ws.m_lu.data, &ws.piv, n, n_act, slice);
                    for (j_loc, &col_idx) in reg.c_active_cols.iter().enumerate() {
                        p_cur
                            .col_mut(col_idx)
                            .copy_from_slice(&slice[j_loc * n..(j_loc + 1) * n]);
                    }
                }
            }
            SolverKernelMode::Dense => {
                p_cur.data.copy_from_slice(&reg.neg_c_dense);
                lu_solve_mat_inplace(&ws.m_lu.data, &ws.piv, n, n, &mut p_cur.data);
            }
        }

        for i in 0..n {
            ws.rhs_d[i] = -reg.d[i];
        }
        if tau_idx + 1 < t_last {
            let d_next = &ws.d_store[tau_idx + 1];
            for &col_idx in &reg.a_active_cols {
                let val = -unsafe { *d_next.get_unchecked(col_idx) };
                if val != 0.0 {
                    crate::linalg::daxpy_inplace(&mut ws.rhs_d, reg.a.col(col_idx), val);
                }
            }
        }
        if tau_idx >= 1 {
            if let Some(news) = news_shocks {
                if tau_idx < news.len() {
                    let eps_tau = news[tau_idx];
                    for j in 0..k {
                        let ej = -eps_tau[j];
                        if ej != 0.0 {
                            crate::linalg::daxpy_inplace(&mut ws.rhs_d, reg.e.col(j), ej);
                        }
                    }
                }
            }
        }
        lu_solve_vec_inplace(&ws.m_lu.data, &ws.piv, n, &mut ws.rhs_d);
        ws.d_store[tau_idx].copy_from_slice(&ws.rhs_d);

        if tau_idx == 0 {
            if compute_q1 {
                for i in 0..reg.e.data.len() {
                    ws.q1_buf.data[i] = -reg.e.data[i];
                }
                lu_solve_mat_inplace(&ws.m_lu.data, &ws.piv, n, k, &mut ws.q1_buf.data);
                ws.shock_impact.fill(0.0);
                dgemv_add(&mut ws.shock_impact, &ws.q1_buf, eps1);
            } else {
                ws.shock_impact.fill(0.0);
                for j in 0..k {
                    let ej = -eps1[j];
                    if ej != 0.0 {
                        crate::linalg::daxpy_inplace(&mut ws.shock_impact, reg.e.col(j), ej);
                    }
                }
                lu_solve_vec_inplace(&ws.m_lu.data, &ws.piv, n, &mut ws.shock_impact);
            }
        }
    }

    Ok(())
}

/// Zero-allocation single-period OccBin solve (uses `backward_recursion_from_workspace`).
pub fn solve_period_zero_alloc(
    model: &OccBinModel,
    ws: &mut OccBinWorkspace,
    x0: &[f64],
    eps1: &[f64],
    news_shocks: Option<&[&[f64]]>,
    warm_shift_from_prev: bool,
    compute_q1: bool,
    opts: &SolverOptions,
) -> (ConvergenceStatus, usize, usize) {
    let h = opts.max_horizon;
    ws.ensure_horizon(h);

    if warm_shift_from_prev {
        // Shift previous converged regime sequence left by 1 period
        for i in 0..(h - 1) {
            ws.regime_guess[i] = ws.regime_guess[i + 1];
        }
        ws.regime_guess[h - 1] = 0;
    } else {
        ws.regime_guess[..h].fill(0);
    }

    solve_period_with_current_guess(model, ws, x0, eps1, news_shocks, compute_q1, opts)
}

/// High-level single-period OccBin solve returning the full expected trajectory and duration tracking.
pub fn solve_single_period(
    model: &OccBinModel,
    x0: &[f64],
    eps1: &[f64],
    news_shocks: Option<&[&[f64]]>,
    opts: &SolverOptions,
) -> SingleSolveResult {
    let mut ws = OccBinWorkspace::new(model, opts.max_horizon);
    let (status, iterations, t_last) =
        solve_period_zero_alloc(model, &mut ws, x0, eps1, news_shocks, false, false, opts);
    let h = opts.max_horizon;
    let regime_seq = ws.regime_guess[..h].to_vec();
    let durations = extract_durations(&regime_seq, model.n_constraints());
    let expected_path = ws.x_traj[1..=h].to_vec();
    let x1 = ws.x_traj[1].clone();
    let regime1 = regime_seq[0];
    SingleSolveResult {
        status,
        iterations,
        x1,
        regime1,
        expected_path,
        regime_seq,
        last_binding_period: t_last,
        durations,
    }
}

/// Extract the period-1 decision rule `(P_1, d_1, Q_1)` for a given regime sequence `regimes`.
pub fn compute_period1_decision_rule(
    model: &OccBinModel,
    ws: &mut OccBinWorkspace,
    regimes: &[u8],
    mode: SolverKernelMode,
) -> Result<PeriodDecisionRule, LinAlgError> {
    let h = regimes.len();
    ws.ensure_horizon(h);
    ws.regime_guess[..h].copy_from_slice(regimes);
    let t_last = last_binding_period(&ws.regime_guess[..h]);
    let zero_eps = vec![0.0; model.n_shocks];
    backward_recursion_from_workspace(model, ws, t_last, &zero_eps, None, true, mode)?;

    let (p1, d1, q1) = if t_last == 0 {
        (
            model.ref_solution.p.clone(),
            vec![0.0; model.n_vars],
            model.ref_solution.q.clone(),
        )
    } else {
        (ws.p_store[0].clone(), ws.d_store[0].clone(), ws.q1_buf.clone())
    };
    Ok(PeriodDecisionRule {
        p1,
        d1,
        q1,
        regime_seq: regimes.to_vec(),
        last_binding_period: t_last,
    })
}

/// Simulate a multi-period shock path `shocks[0..T_sim]` (each shock unanticipated until period `t`)
/// starting from initial state `x0`.
///
/// Computes both the piecewise-linear OccBin trajectory and the unconstrained linear counterfactual,
/// plus exact expected and realized regime durations.
pub fn simulate_piecewise(
    model: &OccBinModel,
    x0: &[f64],
    shocks: &[Vec<f64>],
    opts: &SolverOptions,
) -> SimulationResult {
    let t_sim = shocks.len();
    let n = model.n_vars;
    let h = opts.max_horizon;
    let mut ws = OccBinWorkspace::new(model, h);

    let mut piecewise = Vec::with_capacity(t_sim);
    let mut linear = Vec::with_capacity(t_sim);
    let mut regimes = Vec::with_capacity(t_sim);
    let mut expected_durations = Vec::with_capacity(t_sim);
    let mut statuses = Vec::with_capacity(t_sim);
    let mut total_iterations = 0usize;

    let mut x_prev_pw = x0.to_vec();
    let mut x_prev_lin = x0.to_vec();

    for (t, eps_t) in shocks.iter().enumerate() {
        let (status, iters, _t_last) = solve_period_zero_alloc(
            model,
            &mut ws,
            &x_prev_pw,
            eps_t,
            None,
            t > 0, // warm-start by shifting previous period's converged regime sequence!
            false,
            opts,
        );
        total_iterations += iters;
        statuses.push(status);

        let x_cur_pw = ws.x_traj[1].clone();
        let reg1 = ws.regime_guess[0];
        let durs = extract_durations(&ws.regime_guess[..h], model.n_constraints());

        // Linear counterfactual: x_lin_t = P_ref x_lin_{t-1} + Q_ref eps_t
        let mut x_cur_lin = vec![0.0; n];
        dgemv_add_active(
            &mut x_cur_lin,
            &model.ref_solution.p,
            &x_prev_lin,
            &model.p_ref_active_cols,
        );
        dgemv_add(&mut x_cur_lin, &model.ref_solution.q, eps_t);

        piecewise.push(x_cur_pw.clone());
        linear.push(x_cur_lin.clone());
        regimes.push(reg1);
        expected_durations.push(durs);

        x_prev_pw = x_cur_pw;
        x_prev_lin = x_cur_lin;
    }

    let realized_spells = extract_realized_spells(&regimes, model.n_constraints());

    SimulationResult {
        piecewise,
        linear,
        regimes,
        expected_durations,
        realized_spells,
        statuses,
        total_iterations,
    }
}

/// Pure zero-allocation hot-loop multi-period simulation writing directly into caller-provided
/// flat buffer `out_states` (`T_sim * n_vars`), returning `(total_iterations, checksum)`.
/// Used for in-process microbenchmarking without per-period Vec allocations.
pub fn simulate_piecewise_flat_into(
    model: &OccBinModel,
    ws: &mut OccBinWorkspace,
    x0: &[f64],
    shocks_flat: &[f64],
    t_sim: usize,
    opts: &SolverOptions,
    out_states: &mut [f64],
    out_regimes: &mut [u8],
) -> (usize, usize) {
    let n = model.n_vars;
    let k = model.n_shocks;
    debug_assert_eq!(shocks_flat.len(), t_sim * k);
    debug_assert_eq!(out_states.len(), t_sim * n);
    debug_assert_eq!(out_regimes.len(), t_sim);

    let mut x_prev = vec![0.0; n];
    x_prev.copy_from_slice(x0);
    let mut total_iters = 0usize;
    let mut binding_periods = 0usize;

    for t in 0..t_sim {
        let eps_t = &shocks_flat[t * k..(t + 1) * k];
        let (_status, iters, _t_last) = solve_period_zero_alloc(
            model,
            ws,
            &x_prev,
            eps_t,
            None,
            t > 0,
            false,
            opts,
        );
        total_iters += iters;
        let reg1 = ws.regime_guess[0];
        if reg1 != 0 {
            binding_periods += 1;
        }
        out_regimes[t] = reg1;
        out_states[t * n..(t + 1) * n].copy_from_slice(&ws.x_traj[1]);
        x_prev.copy_from_slice(&ws.x_traj[1]);
    }
    (total_iters, binding_periods)
}
