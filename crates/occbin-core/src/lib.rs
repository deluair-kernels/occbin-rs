//! `occbin-core`: Production-grade Piecewise-Linear Rational Expectations (OccBin) solver,
//! State-Dependent Nonlinear IRFs, Guerrieri-Iacoviello (2017) Inversion Filter,
//! Giovannini-Pfeiffer-Ratto (2021) Piecewise-Linear Kalman Filter/Smoother (PKF/PKS),
//! and Historical Shock Decomposition in pure Rust with ARM64 NEON acceleration.

pub mod decomp;
pub mod empirical;
pub mod filter;
pub mod irf;
pub mod linalg;
pub mod lre;
pub mod model;
pub mod models;
pub mod solver;

pub use decomp::{
    AdditiveShockDecomposition, CounterfactualDecomposition, shock_decomposition_additive,
    shock_decomposition_counterfactual,
};
pub use filter::{
    FilterError, InversionFilterOptions, InversionFilterResult, ObservationSpec, PkfOptions,
    PkfResult, PksResult, inversion_filter, inversion_filter_loglik_fast, pkf_filter,
    pkf_filter_and_smooth, pkf_smooth, reference_steady_state_cov,
};
pub use irf::{GirfResult, NonlinearIrfResult, compute_girf, compute_state_dependent_irf};
pub use linalg::{ColMat, Complex64, LinAlgError, Rng};
pub use lre::{LreError, LreSolution, solve_lre};
pub use model::{Constraint, Inequality, LinearCondition, OccBinModel, RegimeMatrices};
pub use solver::{
    ConstraintDuration, ConvergenceStatus, OccBinWorkspace, PeriodDecisionRule, RealizedSpell,
    SimulationResult, SingleSolveResult, SolverKernelMode, SolverOptions,
    compute_period1_decision_rule, simulate_batch_into, simulate_piecewise,
    simulate_piecewise_flat_into, solve_period_in_place, solve_period_zero_alloc,
    solve_single_period, try_simulate_piecewise_flat_into,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{cholesky_lower, solve_discrete_lyapunov, spectral_radius};

    #[test]
    fn test_all_canonical_models_blanchard_kahn_determinate() {
        for m in [
            models::nk_zlb(),
            models::nk_collateral_zlb(),
            models::medium_scale_nk_dnwr_zlb(),
        ] {
            assert!(
                m.ref_solution.residual < 1e-12,
                "{} LRE residual too large: {:e}",
                m.name,
                m.ref_solution.residual
            );
            assert!(
                m.ref_solution.rho_p < 1.0,
                "{} rho(P) = {}",
                m.name,
                m.ref_solution.rho_p
            );
            assert!(
                m.ref_solution.rho_f < 1.0,
                "{} rho(F) = {}",
                m.name,
                m.ref_solution.rho_f
            );
        }
    }

    #[test]
    fn test_lyapunov_solver_exact() {
        let m = models::nk_zlb();
        let sig = ColMat::identity(m.n_shocks);
        let q_sig_qt = linalg::dgemm_nt(&m.ref_solution.q.mul(&sig), &m.ref_solution.q);
        let cov = solve_discrete_lyapunov(&m.ref_solution.p, &q_sig_qt, 100, 1e-14).unwrap();
        let lhs = cov.clone();
        let rhs = linalg::dgemm_nt(&m.ref_solution.p.mul(&cov), &m.ref_solution.p).add(&q_sig_qt);
        let diff = lhs.sub(&rhs).max_abs();
        assert!(diff < 1e-13, "Lyapunov residual = {:e}", diff);
    }

    #[test]
    fn test_sparse_and_dense_kernels_bit_identical_accuracy() {
        let m = models::medium_scale_nk_dnwr_zlb();
        let mut shocks = vec![vec![0.0; m.n_shocks]; 40];
        shocks[0][1] = -0.08; // strong negative demand shock -> hits ZLB & DNWR
        shocks[8][0] = -0.03;
        shocks[15][1] = 0.05;

        let x0 = vec![0.0; m.n_vars];
        let opts_sparse = SolverOptions {
            max_horizon: 80,
            max_iter: 100,
            curb_retrench: true,
            kernel_mode: SolverKernelMode::SparseCols,
        };
        let opts_dense = SolverOptions {
            kernel_mode: SolverKernelMode::Dense,
            ..opts_sparse.clone()
        };

        let s_sparse = simulate_piecewise(&m, &x0, &shocks, &opts_sparse);
        let s_dense = simulate_piecewise(&m, &x0, &shocks, &opts_dense);

        assert_eq!(s_sparse.regimes, s_dense.regimes);
        assert!(
            s_sparse.regimes.iter().any(|&r| r != 0),
            "shock should trigger at least one constraint"
        );
        let mut max_diff = 0.0_f64;
        for t in 0..shocks.len() {
            for i in 0..m.n_vars {
                max_diff = max_diff.max((s_sparse.piecewise[t][i] - s_dense.piecewise[t][i]).abs());
            }
        }
        assert!(
            max_diff < 1e-13,
            "SparseCols vs Dense mismatch: {:e}",
            max_diff
        );
    }

    #[test]
    fn test_nk_zlb_state_dependent_irf_asymmetry_and_amplification() {
        let m = models::nk_zlb();
        let x0 = vec![0.0; m.n_vars];
        let opts = SolverOptions::default();

        // Large negative natural rate shock hits ZLB; positive shock of same magnitude stays unconstrained
        let irf_neg = compute_state_dependent_irf(&m, &x0, 0, -0.025, 24, None, &opts);
        let irf_pos = compute_state_dependent_irf(&m, &x0, 0, 0.025, 24, None, &opts);

        // Positive shock never binds ZLB => piecewise == linear
        assert!(irf_pos.shocked_regimes.iter().all(|&r| r == 0));
        let pos_wedge = irf_pos.obc_wedge[0][0].abs();
        assert!(
            pos_wedge < 1e-13,
            "positive shock should have zero OBC wedge"
        );

        // Negative shock binds ZLB for multiple quarters and deepens output drop (deflationary spiral)
        assert_eq!(
            irf_neg.shocked_regimes[0], 1,
            "negative shock must bind ZLB at t=0"
        );
        assert!(
            irf_neg.shocked_expected_durations[0][0].total_periods >= 3,
            "expected ZLB duration should be >= 3 quarters, got {}",
            irf_neg.shocked_expected_durations[0][0].total_periods
        );
        // Output drop at ZLB must be strictly deeper than linear counterfactual (negative OBC wedge on y)
        assert!(
            irf_neg.irf[0][0] < irf_neg.linear_irf[0][0] - 1e-3,
            "ZLB must amplify output contraction: occbin={}, linear={}",
            irf_neg.irf[0][0],
            irf_neg.linear_irf[0][0]
        );
        // Interest rate must never breach r_min = -0.01
        for t in 0..24 {
            assert!(
                irf_neg.irf[t][2] >= -0.01 - 1e-12,
                "ZLB violated at t={}: r={}",
                t,
                irf_neg.irf[t][2]
            );
        }
    }

    #[test]
    fn test_two_constraint_model_hits_all_four_regimes() {
        let m = models::nk_collateral_zlb();
        let x0 = vec![0.0; m.n_vars];
        let opts = SolverOptions::default();

        // Scenario A: normal (small shock) -> regime 0
        let s0 = solve_single_period(&m, &x0, &[0.001, 0.0, 0.0, 0.0], None, &opts);
        assert_eq!(s0.regime1, 0);

        // Scenario B: large negative demand shock + positive LTV headroom -> ZLB only (regime 1)
        let s1 = solve_single_period(&m, &x0, &[-0.06, 0.0, 0.10, 0.0], None, &opts);
        assert_eq!(
            s1.regime1, 1,
            "expected ZLB only (regime 1), got {}",
            s1.regime1
        );

        // Scenario C: large negative LTV/collateral shock with mild positive demand -> Collateral only (regime 2)
        let s2 = solve_single_period(&m, &x0, &[0.03, 0.0, -0.08, 0.0], None, &opts);
        assert_eq!(
            s2.regime1, 2,
            "expected Collateral only (regime 2), got {}",
            s2.regime1
        );

        // Scenario D: simultaneous negative demand + negative collateral/housing crisis -> Both bind (regime 3)
        let s3 = solve_single_period(&m, &x0, &[-0.06, -0.05, -0.08, 0.0], None, &opts);
        assert_eq!(
            s3.regime1, 3,
            "expected Both ZLB+Collateral (regime 3), got {}",
            s3.regime1
        );
    }

    #[test]
    fn test_inversion_filter_exact_recovery_and_pkf_equivalence() {
        let m = models::nk_zlb();
        let x0 = vec![0.0; m.n_vars];
        let opts = SolverOptions::default();

        // True structural shocks including a deep ZLB episode (quarters 5..12)
        // Note: observe [y, pi, r_not] so Jacobian H*Q_1 stays nonsingular even during ZLB!
        // (Or equivalently in 2-shock ZLB with [y, pi] observed via PKF!)
        let mut true_shocks = vec![vec![0.0; 3]; 30];
        let mut rng = Rng::seed_from_u64(42);
        for t in 0..30 {
            true_shocks[t][0] = 0.004 * rng.next_normal();
            true_shocks[t][1] = 0.002 * rng.next_normal();
            true_shocks[t][2] = 0.002 * rng.next_normal();
        }
        true_shocks[5][0] = -0.028; // push sharply into ZLB
        true_shocks[6][0] = -0.012;

        let sim = simulate_piecewise(&m, &x0, &true_shocks, &opts);
        assert!(
            sim.regimes.iter().any(|&r| r == 1),
            "true simulation must enter ZLB"
        );

        // Observation matrix H selecting [y (0), pi (1), r_not (3)] -> square 3x3
        let mut h_obs = ColMat::zeros(3, m.n_vars);
        h_obs.set(0, 0, 1.0);
        h_obs.set(1, 1, 1.0);
        h_obs.set(2, 3, 1.0);

        let mut sigma_eps = ColMat::zeros(3, 3);
        sigma_eps.set(0, 0, 0.01_f64.powi(2));
        sigma_eps.set(1, 1, 0.005_f64.powi(2));
        sigma_eps.set(2, 2, 0.005_f64.powi(2));

        let obs_spec = ObservationSpec::new(
            h_obs.clone(),
            vec![0.0; 3],
            sigma_eps.clone(),
            ColMat::zeros(3, 3),
        );

        let ys: Vec<Vec<f64>> = sim.piecewise.iter().map(|x| h_obs.mul_vec(x)).collect();

        // 1. Run Guerrieri-Iacoviello Inversion Filter
        let inv_opts = InversionFilterOptions::default();
        let inv_res = inversion_filter(&m, &obs_spec, &ys, &x0, &inv_opts).unwrap();

        assert_eq!(
            inv_res.regimes, sim.regimes,
            "Inversion filter must recover exact ZLB regimes"
        );
        let mut max_shock_err = 0.0_f64;
        let mut max_state_err = 0.0_f64;
        for t in 0..30 {
            for j in 0..3 {
                max_shock_err = max_shock_err.max((inv_res.shocks[t][j] - true_shocks[t][j]).abs());
            }
            for i in 0..m.n_vars {
                max_state_err =
                    max_state_err.max((inv_res.states[t][i] - sim.piecewise[t][i]).abs());
            }
        }
        assert!(
            max_shock_err < 1e-11,
            "shock recovery error = {:e}",
            max_shock_err
        );
        assert!(
            max_state_err < 1e-11,
            "state recovery error = {:e}",
            max_state_err
        );

        // 2. Verify PKF with zero init_cov & zero R reproduces Inversion Filter log-likelihood identically!
        let pkf_opts = PkfOptions {
            init_cov: Some(ColMat::zeros(m.n_vars, m.n_vars)),
            init_mean: Some(x0.clone()),
            ..PkfOptions::default()
        };
        let (pkf_res, pks_res) = pkf_filter_and_smooth(&m, &obs_spec, &ys, &pkf_opts).unwrap();
        assert_eq!(pkf_res.regimes, inv_res.regimes);
        assert!(
            (pkf_res.log_likelihood - inv_res.log_likelihood).abs() < 1e-9,
            "PKF loglik ({}) must equal Inversion Filter exact Jacobian loglik ({})",
            pkf_res.log_likelihood,
            inv_res.log_likelihood
        );
        assert!(
            pks_res.max_transition_residual < 1e-12,
            "PKS transition residual = {:e}",
            pks_res.max_transition_residual
        );

        // 3. Verify fast MCMC loglik matches full Inversion Filter
        let mut ws = OccBinWorkspace::new(&m, inv_opts.solver.max_horizon);
        let (fast_ll, _) =
            inversion_filter_loglik_fast(&m, &obs_spec, &ys, &x0, &mut ws, &inv_opts).unwrap();
        assert!((fast_ll - inv_res.log_likelihood).abs() < 1e-12);
    }

    #[test]
    fn test_pkf_pks_with_measurement_error_missing_data_and_shock_decomposition() {
        let m = models::nk_zlb();
        let x0 = vec![0.0; m.n_vars];
        let opts = SolverOptions::default();

        // Simulate realistic ZLB history with actual policy rate r_t observed (which pins at -0.01 during ZLB!)
        let mut true_shocks = vec![vec![0.0; 3]; 36];
        let mut rng = Rng::seed_from_u64(12345);
        for t in 0..36 {
            true_shocks[t][0] = 0.005 * rng.next_normal();
            true_shocks[t][1] = 0.002 * rng.next_normal();
            true_shocks[t][2] = 0.0015 * rng.next_normal();
        }
        true_shocks[8][0] = -0.030;
        true_shocks[9][0] = -0.010;

        let sim = simulate_piecewise(&m, &x0, &true_shocks, &opts);

        // Observe [y, pi, r] WITH small measurement error + missing observation at t=15!
        let mut h_obs = ColMat::zeros(3, m.n_vars);
        h_obs.set(0, 0, 1.0);
        h_obs.set(1, 1, 1.0);
        h_obs.set(2, 2, 1.0); // actual rate r_t (flat at ZLB!)

        let mut sigma_eps = ColMat::zeros(3, 3);
        sigma_eps.set(0, 0, 0.01_f64.powi(2));
        sigma_eps.set(1, 1, 0.004_f64.powi(2));
        sigma_eps.set(2, 2, 0.003_f64.powi(2));

        let mut r_meas = ColMat::zeros(3, 3);
        r_meas.set(0, 0, 1e-6);
        r_meas.set(1, 1, 1e-6);
        r_meas.set(2, 2, 1e-7);

        let obs_spec = ObservationSpec::new(h_obs.clone(), vec![0.0; 3], sigma_eps, r_meas);
        let mut ys: Vec<Vec<f64>> = sim.piecewise.iter().map(|x| h_obs.mul_vec(x)).collect();
        ys[15][1] = f64::NAN; // missing inflation at quarter 15

        let pkf_opts = PkfOptions {
            smoother_regime_passes: 2,
            ..PkfOptions::default()
        };
        let (pkf, pks) = pkf_filter_and_smooth(&m, &obs_spec, &ys, &pkf_opts).unwrap();

        assert!(pkf.log_likelihood.is_finite());
        assert!(
            pkf.regimes.iter().any(|&r| r == 1),
            "PKF must detect the ZLB episode from observed [y, pi, r]"
        );
        assert!(
            pks.max_transition_residual < 1e-11,
            "PKS transition residual must be machine precision: {:e}",
            pks.max_transition_residual
        );

        // Historical shock decomposition: additive reconstruction must be exact!
        let add_dec = shock_decomposition_additive(
            &pks.x0_smooth,
            &pks.decision_rules,
            &pks.smoothed_shocks,
            &pks.smoothed_states,
        );
        assert!(
            add_dec.max_reconstruction_error < 1e-11,
            "Additive historical shock decomposition error = {:e}",
            add_dec.max_reconstruction_error
        );

        // Counterfactual decomposition: omitting demand shock must eliminate/reduce ZLB binding
        let cf_dec =
            shock_decomposition_counterfactual(&m, &pks.x0_smooth, &pks.smoothed_shocks, &opts);
        assert!(cf_dec.baseline_binding_periods > 0);
        assert!(
            cf_dec.leave_one_out_binding_periods[0] < cf_dec.baseline_binding_periods,
            "omitting natural-rate demand shock should reduce ZLB episodes"
        );
    }

    #[test]
    fn test_girf_runs_cleanly() {
        let m = models::nk_zlb();
        let x0 = vec![0.0; m.n_vars];
        let mut sig = ColMat::zeros(3, 3);
        sig.set(0, 0, 0.004_f64.powi(2));
        sig.set(1, 1, 0.002_f64.powi(2));
        sig.set(2, 2, 0.002_f64.powi(2));
        let girf = compute_girf(
            &m,
            &x0,
            0,
            -0.025,
            &sig,
            12,
            20,
            99,
            &SolverOptions::default(),
        );
        assert_eq!(girf.n_draws, 20);
        assert!(girf.shocked_bind_prob[0][0] > 0.9);
        assert!(girf.mean_irf[0][0] < 0.0);
    }

    #[test]
    fn test_cholesky_and_eigenvalues_known_matrix() {
        // 3x3 matrix with known eigenvalues 3, 1 +/- 2i (max |lambda| = 3)
        let a = ColMat::from_row_major(3, 3, &[3.0, 0.0, 0.0, 0.0, 1.0, -2.0, 0.0, 2.0, 1.0]);
        let rho = spectral_radius(&a).unwrap();
        assert!((rho - 3.0).abs() < 1e-12);

        let spd = ColMat::from_row_major(2, 2, &[4.0, 2.0, 2.0, 3.0]);
        let (l, logdet) = cholesky_lower(&spd).unwrap();
        let llt = linalg::dgemm_nt(&l, &l);
        assert!(llt.sub(&spd).max_abs() < 1e-14);
        assert!((logdet - (8.0_f64).ln()).abs() < 1e-14);
    }

    #[test]
    fn test_anticipated_news_shocks_forward_guidance_at_zlb() {
        let m = models::nk_zlb();
        let x0 = vec![0.0; m.n_vars];
        let opts = SolverOptions::default();

        // Deep negative natural-rate shock at t=1 (puts economy at ZLB)
        let eps1 = vec![-0.025, 0.0, 0.0];
        let base = solve_single_period(&m, &x0, &eps1, None, &opts);
        assert_eq!(base.status, ConvergenceStatus::Converged);
        assert_eq!(base.regime1, 1);

        // Anticipated expansionary monetary forward guidance shock right after liftoff
        // (keeping rates lower than Taylor rule prescribes once economy exits ZLB)
        let fg_idx = base.last_binding_period + 1;
        let zero = vec![0.0, 0.0, 0.0];
        let fg_shock = vec![0.0, 0.0, -0.008];
        let mut news_vecs = vec![zero.clone(); fg_idx + 1];
        news_vecs[0] = eps1.clone();
        news_vecs[fg_idx] = fg_shock;
        let news: Vec<&[f64]> = news_vecs.iter().map(|v| v.as_slice()).collect();
        let with_fg = solve_single_period(&m, &x0, &eps1, Some(&news), &opts);
        assert_eq!(with_fg.status, ConvergenceStatus::Converged);
        // Expansionary forward guidance must stimulate output today (y_1 higher than without FG)
        assert!(
            with_fg.x1[0] > base.x1[0] + 1e-4,
            "Forward guidance news shock should raise output today: fg={} vs base={} (liftoff={})",
            with_fg.x1[0],
            base.x1[0],
            base.last_binding_period
        );
    }

    #[test]
    fn test_realized_spells_and_expected_duration_tracking() {
        let m = models::nk_zlb();
        let x0 = vec![0.0; m.n_vars];
        let mut shocks = vec![vec![0.0; m.n_shocks]; 30];
        shocks[2][0] = -0.026; // Episode 1
        shocks[18][0] = -0.024; // Episode 2

        let sim = simulate_piecewise(&m, &x0, &shocks, &SolverOptions::default());
        assert_eq!(
            sim.realized_spells.len(),
            2,
            "expected exactly 2 distinct ZLB spells, got {:?}",
            sim.realized_spells
        );
        assert_eq!(sim.realized_spells[0].start_t, 2);
        assert_eq!(sim.realized_spells[1].start_t, 18);
        // Under perfect foresight with no subsequent shocks, expected duration at spell onset
        // equals realized spell duration!
        let exp_dur_1 = sim.expected_durations[2][0].total_periods;
        assert_eq!(exp_dur_1, sim.realized_spells[0].duration);
        assert_eq!(sim.expected_durations[2][0].first_bind, Some(1));
        assert_eq!(sim.expected_durations[2][0].last_bind, Some(exp_dur_1));
    }
}
