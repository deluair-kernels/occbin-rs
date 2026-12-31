//! `occbin` CLI for piecewise-linear DSGE simulation, state-dependent nonlinear IRFs,
//! Guerrieri-Iacoviello Inversion Filter, PKF/PKS smoothing, and ZLB shock decomposition.

use occbin_core::{
    ColMat, InversionFilterOptions, ObservationSpec, PkfOptions, Rng, SolverOptions,
    compute_state_dependent_irf, inversion_filter, models, pkf_filter_and_smooth,
    shock_decomposition_additive, shock_decomposition_counterfactual, simulate_piecewise,
};
use std::env;
use std::process;

fn print_usage() {
    eprintln!(
        "occbin — Piecewise-Linear Rational Expectations (OccBin) & PKF CLI

USAGE:
  occbin models                                   List built-in canonical DSGE models & BK diagnostics
  occbin irf    [--model <name>] [--shock <idx>] [--size <val>] [--horizon <H>]
  occbin sim    [--model <name>] [--periods <T>] [--seed <S>]
  occbin filter [--model <name>] [--periods <T>] [--mode inversion|pkf]
  occbin decomp [--model <name>] [--periods <T>]

MODELS:
  nk_zlb                    3-equation New Keynesian + ZLB (1 constraint, n=6, k=3)
  nk_collateral_zlb         NK + Housing Collateral Constraint + ZLB (2 constraints, n=12, k=4)
  medium_scale_nk_dnwr_zlb  20-var Smets-Wouters-style NK + DNWR + ZLB (2 constraints, n=20, k=5)"
    );
}

fn load_model(name: &str) -> occbin_core::OccBinModel {
    match name {
        "nk_zlb" => models::nk_zlb(),
        "nk_collateral_zlb" => models::nk_collateral_zlb(),
        "medium_scale_nk_dnwr_zlb" => models::medium_scale_nk_dnwr_zlb(),
        other => {
            eprintln!("Unknown model '{}'. Run `occbin models` for valid names.", other);
            process::exit(1);
        }
    }
}

fn arg_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].as_str())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(0);
    }

    match args[1].as_str() {
        "models" => {
            println!("{{\"models\":[");
            let list = [
                models::nk_zlb(),
                models::nk_collateral_zlb(),
                models::medium_scale_nk_dnwr_zlb(),
            ];
            for (idx, m) in list.iter().enumerate() {
                let comma = if idx + 1 < list.len() { "," } else { "" };
                println!(
                    "  {{\"name\":\"{}\",\"n_vars\":{},\"n_shocks\":{},\"n_constraints\":{},\"n_regimes\":{},\"rho_p\":{:.10},\"rho_f\":{:.10},\"lre_residual\":{:.3e}}}{}",
                    m.name,
                    m.n_vars,
                    m.n_shocks,
                    m.n_constraints(),
                    m.regimes.len(),
                    m.ref_solution.rho_p,
                    m.ref_solution.rho_f,
                    m.ref_solution.residual,
                    comma
                );
            }
            println!("]}}");
        }
        "irf" => {
            let model_name = arg_val(&args, "--model").unwrap_or("nk_zlb");
            let shock_idx: usize = arg_val(&args, "--shock").unwrap_or("0").parse().unwrap();
            let size: f64 = arg_val(&args, "--size").unwrap_or("-0.025").parse().unwrap();
            let horizon: usize = arg_val(&args, "--horizon").unwrap_or("20").parse().unwrap();

            let m = load_model(model_name);
            let x0 = vec![0.0; m.n_vars];
            let res = compute_state_dependent_irf(
                &m,
                &x0,
                shock_idx,
                size,
                horizon,
                None,
                &SolverOptions::default(),
            );
            println!(
                "Model: {} | Shock: {} ({:+.4}) | Horizon: {}",
                m.name, m.shock_names[shock_idx], size, horizon
            );
            println!(
                "{:>3}  {:>6}  {:>11}  {:>11}  {:>11}  {:>11}",
                "t", "regime", "y_occbin", "y_linear", "obc_wedge", "exp_dur_c0"
            );
            for t in 0..horizon {
                println!(
                    "{:>3}  {:>6}  {:>+11.6}  {:>+11.6}  {:>+11.6}  {:>11}",
                    t,
                    res.shocked_regimes[t],
                    res.irf[t][0],
                    res.linear_irf[t][0],
                    res.obc_wedge[t][0],
                    res.shocked_expected_durations[t][0].total_periods
                );
            }
        }
        "sim" => {
            let model_name = arg_val(&args, "--model").unwrap_or("nk_collateral_zlb");
            let periods: usize = arg_val(&args, "--periods").unwrap_or("60").parse().unwrap();
            let seed: u64 = arg_val(&args, "--seed").unwrap_or("7").parse().unwrap();

            let m = load_model(model_name);
            let mut rng = Rng::seed_from_u64(seed);
            let mut shocks = vec![vec![0.0; m.n_shocks]; periods];
            for t in 0..periods {
                for j in 0..m.n_shocks {
                    shocks[t][j] = 0.012 * rng.next_normal();
                }
            }
            let x0 = vec![0.0; m.n_vars];
            let sim = simulate_piecewise(&m, &x0, &shocks, &SolverOptions::default());
            let bind_cnt = sim.regimes.iter().filter(|&&r| r != 0).count();
            println!(
                "Simulated {} for {} quarters | Binding periods: {} | Spells: {} | Total G&V iters: {}",
                m.name,
                periods,
                bind_cnt,
                sim.realized_spells.len(),
                sim.total_iterations
            );
            for sp in &sim.realized_spells {
                println!(
                    "  Constraint {} ({}): t={}..={} (duration {} qtrs)",
                    sp.constraint_idx,
                    m.constraints[sp.constraint_idx].name,
                    sp.start_t,
                    sp.end_t,
                    sp.duration
                );
            }
        }
        "filter" => {
            let model_name = arg_val(&args, "--model").unwrap_or("nk_zlb");
            let periods: usize = arg_val(&args, "--periods").unwrap_or("40").parse().unwrap();
            let mode = arg_val(&args, "--mode").unwrap_or("pkf");
            let m = load_model(model_name);
            if m.name != "nk_zlb" {
                eprintln!("Demo filter CLI currently configured for nk_zlb; use occbin-core API for custom H matrices.");
                process::exit(1);
            }
            let mut rng = Rng::seed_from_u64(42);
            let mut shocks = vec![vec![0.0; 3]; periods];
            for t in 0..periods {
                shocks[t][0] = 0.005 * rng.next_normal();
                shocks[t][1] = 0.002 * rng.next_normal();
                shocks[t][2] = 0.002 * rng.next_normal();
            }
            if periods > 10 {
                shocks[8][0] = -0.028;
                shocks[9][0] = -0.012;
            }
            let x0 = vec![0.0; m.n_vars];
            let sim = simulate_piecewise(&m, &x0, &shocks, &SolverOptions::default());

            let mut sigma_eps = ColMat::zeros(3, 3);
            sigma_eps.set(0, 0, 0.01_f64.powi(2));
            sigma_eps.set(1, 1, 0.005_f64.powi(2));
            sigma_eps.set(2, 2, 0.005_f64.powi(2));

            if mode == "inversion" {
                let mut h_obs = ColMat::zeros(3, m.n_vars);
                h_obs.set(0, 0, 1.0);
                h_obs.set(1, 1, 1.0);
                h_obs.set(2, 3, 1.0);
                let ys: Vec<Vec<f64>> = sim.piecewise.iter().map(|x| h_obs.mul_vec(x)).collect();
                let obs = ObservationSpec::new(h_obs, vec![0.0; 3], sigma_eps, ColMat::zeros(3, 3));
                let res = inversion_filter(&m, &obs, &ys, &x0, &InversionFilterOptions::default())
                    .unwrap();
                println!(
                    "Inversion Filter | T={} | loglik={:.6} | ZLB quarters={} | regime_evals={}",
                    periods,
                    res.log_likelihood,
                    res.regimes.iter().filter(|&&r| r != 0).count(),
                    res.total_regime_evals
                );
            } else {
                let mut h_obs = ColMat::zeros(3, m.n_vars);
                h_obs.set(0, 0, 1.0);
                h_obs.set(1, 1, 1.0);
                h_obs.set(2, 2, 1.0);
                let mut r_meas = ColMat::zeros(3, 3);
                r_meas.set(0, 0, 1e-6);
                r_meas.set(1, 1, 1e-6);
                r_meas.set(2, 2, 1e-7);
                let ys: Vec<Vec<f64>> = sim.piecewise.iter().map(|x| h_obs.mul_vec(x)).collect();
                let obs = ObservationSpec::new(h_obs, vec![0.0; 3], sigma_eps, r_meas);
                let (pkf, pks) =
                    pkf_filter_and_smooth(&m, &obs, &ys, &PkfOptions::default()).unwrap();
                println!(
                    "PKF + PKS | T={} | loglik={:.6} | ZLB quarters={} | max_pks_residual={:.3e}",
                    periods,
                    pkf.log_likelihood,
                    pkf.regimes.iter().filter(|&&r| r != 0).count(),
                    pks.max_transition_residual
                );
            }
        }
        "decomp" => {
            let periods: usize = arg_val(&args, "--periods").unwrap_or("32").parse().unwrap();
            let m = models::nk_zlb();
            let mut rng = Rng::seed_from_u64(42);
            let mut shocks = vec![vec![0.0; 3]; periods];
            for t in 0..periods {
                shocks[t][0] = 0.005 * rng.next_normal();
                shocks[t][1] = 0.002 * rng.next_normal();
                shocks[t][2] = 0.002 * rng.next_normal();
            }
            if periods > 10 {
                shocks[8][0] = -0.028;
                shocks[9][0] = -0.012;
            }
            let x0 = vec![0.0; m.n_vars];
            let sim = simulate_piecewise(&m, &x0, &shocks, &SolverOptions::default());
            let mut h_obs = ColMat::zeros(3, m.n_vars);
            h_obs.set(0, 0, 1.0);
            h_obs.set(1, 1, 1.0);
            h_obs.set(2, 2, 1.0);
            let mut sigma_eps = ColMat::zeros(3, 3);
            sigma_eps.set(0, 0, 0.01_f64.powi(2));
            sigma_eps.set(1, 1, 0.005_f64.powi(2));
            sigma_eps.set(2, 2, 0.005_f64.powi(2));
            let mut r_meas = ColMat::zeros(3, 3);
            r_meas.set(0, 0, 1e-6);
            r_meas.set(1, 1, 1e-6);
            r_meas.set(2, 2, 1e-7);
            let ys: Vec<Vec<f64>> = sim.piecewise.iter().map(|x| h_obs.mul_vec(x)).collect();
            let obs = ObservationSpec::new(h_obs, vec![0.0; 3], sigma_eps, r_meas);
            let (_pkf, pks) = pkf_filter_and_smooth(&m, &obs, &ys, &PkfOptions::default()).unwrap();
            let add_dec = shock_decomposition_additive(
                &pks.x0_smooth,
                &pks.decision_rules,
                &pks.smoothed_shocks,
                &pks.smoothed_states,
            );
            let cf_dec = shock_decomposition_counterfactual(
                &m,
                &pks.x0_smooth,
                &pks.smoothed_shocks,
                &SolverOptions::default(),
            );
            println!(
                "ZLB Historical Shock Decomposition | T={} | Additive recon err={:.3e} | ZLB qtrs baseline={} vs no-demand={}",
                periods,
                add_dec.max_reconstruction_error,
                cf_dec.baseline_binding_periods,
                cf_dec.leave_one_out_binding_periods[0]
            );
        }
        _ => {
            print_usage();
            process::exit(1);
        }
    }
}
