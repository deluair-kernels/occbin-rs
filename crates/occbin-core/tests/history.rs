use occbin_core::{
    empirical::{History, nk_observation, policy_fit},
    *,
};

fn panel() -> History {
    History::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../data/us_nk_dsge.csv"
    ))
    .unwrap()
}

#[test]
fn empirical_inversion_restarts_after_pinned_forecast() {
    let data = panel();
    let m = models::nk_zlb();
    let obs = nk_observation(false);
    let opts = InversionFilterOptions::default();
    let inv = inversion_filter(&m, &obs, &data.observations, &[0.; 6], &opts).unwrap();
    assert_eq!(data.quarters[102], "2009Q3");
    assert_eq!(inv.decision_rules[101].regime_seq[1], 1);
    assert_eq!(inv.regimes[102], 0);
    let sim = simulate_piecewise(&m, &[0.; 6], &inv.shocks, &opts.solver);
    sim.check_convergence().unwrap();
    assert_eq!(inv.regimes, sim.regimes);
    for (x, y) in sim.piecewise.iter().zip(data.observations) {
        for i in 0..3 {
            assert!((x[i] - y[i]).abs() < 1e-11);
        }
    }
}

#[test]
fn support_density_rejects_contradictory_duplicate_observations() {
    let m = models::nk_zlb();
    let mut h = ColMat::zeros(2, 6);
    h.set(0, 0, 1.);
    h.set(1, 0, 1.);
    let obs = ObservationSpec::new(
        h,
        vec![0.; 2],
        nk_observation(true).sigma_eps,
        ColMat::zeros(2, 2),
    );
    let opts = PkfOptions::default();
    let (f, s) = pkf_filter_and_smooth(
        &m,
        &obs,
        &[vec![0.002; 2], vec![f64::NAN; 2], vec![0.003, f64::NAN]],
        &opts,
    )
    .unwrap();
    assert_eq!(
        f.steps
            .iter()
            .map(|s| s.innovation_rank)
            .collect::<Vec<_>>(),
        [1, 0, 1]
    );
    assert_eq!(f.period_loglik[1], 0.);
    assert!(s.max_transition_residual < 1e-12);
    let single = pkf_filter(&m, &obs, &[vec![0.002, f64::NAN]], &opts).unwrap();
    assert!((f.period_loglik[0] - single.log_likelihood + 0.5 * 2f64.ln()).abs() < 1e-12);
    assert!(matches!(
        pkf_filter(&m, &obs, &[vec![0.002, 0.003]], &opts),
        Err(FilterError::OffSupport { period: 0 })
    ));
}

#[test]
fn malformed_filters_return_errors() {
    let m = models::nk_zlb();
    let mut o = nk_observation(true);
    let x = [0.; 6];
    assert!(inversion_filter(&m, &o, &[], &x, &Default::default()).is_err());
    o.r_meas.set(0, 0, -1.);
    assert!(pkf_filter(&m, &o, &[], &Default::default()).is_err());
    let o = nk_observation(false);
    let mut ws = OccBinWorkspace::new(&m, 1);
    for row in [vec![1.], vec![f64::NAN; 3], vec![f64::INFINITY; 3]] {
        assert!(
            inversion_filter_loglik_fast(&m, &o, &[row], &x, &mut ws, &Default::default()).is_err()
        );
    }
    let mut opts = PkfOptions::default();
    opts.solver.max_horizon = 0;
    assert!(pkf_filter(&m, &o, &[], &opts).is_err());
    opts.solver.max_horizon = 60;
    opts.max_regime_iter = 1;
    assert!(matches!(
        pkf_filter(&m, &o, &[vec![-0.03, -0.01, -0.02]], &opts),
        Err(FilterError::PkfRegimeDidNotConverge { period: 0 })
    ));
}

#[test]
fn batch_resets_even_for_uneven_blocks_and_reports_failure() {
    let m = models::nk_zlb();
    let mut e = vec![0.; 5 * 2 * 3];
    e[0] = -0.03;
    let mut states = vec![0.; 60];
    let mut g = vec![0; 10];
    let mut opts = SolverOptions::default();
    simulate_batch_into(&m, &[0.; 6], &e, 2, &opts, 2, &mut states, &mut g).unwrap();
    assert_eq!(g[0], 1);
    assert!(states[12..].iter().all(|&x| x == 0.));
    opts.max_horizon = 2;
    assert_eq!(
        simulate_batch_into(&m, &[0.; 6], &e, 2, &opts, 3, &mut states, &mut g),
        Err((0, 0, ConvergenceStatus::HorizonExceeded))
    );
    e[0] = f64::NAN;
    assert_eq!(
        simulate_batch_into(&m, &[0.; 6], &e, 2, &opts, 3, &mut states, &mut g),
        Err((0, 0, ConvergenceStatus::NonFinite))
    );
}

#[test]
fn policy_skips_missing_pairs_and_detects_collinearity() {
    let mut data = panel();
    data.observations[30][2] = f64::NAN;
    let fit = policy_fit(&data, 4, 101, 7).unwrap();
    assert_eq!(fit.observations, 168);
    assert_eq!(fit.se, policy_fit(&data, 4, 101, 7).unwrap().se);
    assert_eq!(fit.se.len(), 9);
    for row in &mut data.observations {
        row[1] = row[0];
    }
    assert!(policy_fit(&data, 4, 101, 7).is_err());
}

#[test]
fn girf_standard_error_uses_pair_means() {
    let m = models::nk_zlb();
    let opts = SolverOptions::default();
    let sigma = nk_observation(true).sigma_eps;
    let g = compute_girf(&m, &[0.; 6], 0, -0.02, &sigma, 5, 4, 17, &opts);
    let mut rng = Rng::seed_from_u64(17);
    let l = linalg::cholesky_lower(&sigma).unwrap().0;
    let mut means = [0.; 2];
    for mean in &mut means {
        let mut e = vec![vec![0.; 3]; 5];
        for row in &mut e[1..] {
            *row = l.mul_vec(&[rng.next_normal(), rng.next_normal(), rng.next_normal()]);
        }
        for _ in 0..2 {
            let irf = compute_state_dependent_irf(&m, &[0.; 6], 0, -0.02, 5, Some(&e), &opts);
            *mean += irf.irf[3][0] / 2.;
            for v in e.iter_mut().flatten() {
                *v = -*v;
            }
        }
    }
    assert!((g.std_err[3][0] - (means[0] - means[1]).abs() / 2.).abs() < 1e-12);
}

#[test]
fn collateral_trigger_and_equation_share_the_same_price() {
    let m = models::nk_collateral_zlb();
    let mut rng = Rng::seed_from_u64(7);
    let shocks: Vec<Vec<_>> = (0..60)
        .map(|_| (0..4).map(|_| 0.012 * rng.next_normal()).collect())
        .collect();
    let sim = simulate_piecewise(&m, &[0.; 12], &shocks, &SolverOptions::default());
    sim.check_convergence().unwrap();
    assert!(sim.regimes.contains(&3));
    for (x, mask) in sim.piecewise.iter().zip(sim.regimes) {
        let slack = 0.85 * x[3] + 0.5 * x[2] + x[11] + 0.02 - x[4];
        assert!(slack >= -1e-12 && x[5] >= -1e-12);
        if mask & 2 != 0 {
            assert!(slack.abs() < 1e-12)
        } else {
            assert!(x[5].abs() < 1e-12)
        }
    }
}
