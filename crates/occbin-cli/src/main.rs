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
  occbin policy --input <file.csv|file.json> [--lags 4] [--draws 999] [--seed 7]
  occbin history --input <file.csv|file.json> [--mode pkf|inversion]
  occbin models                                   List built-in canonical DSGE models & BK diagnostics
  occbin irf    [--model <name>] [--shock <idx>] [--size <val>] [--horizon <H>]
  occbin sim    [--model <name>] [--periods <T>] [--seed <S>]
  occbin filter [--model <name>] [--periods <T> | --input <file>] [--mode inversion|pkf]
  occbin decomp [--model <name>] [--periods <T> | --input <file>]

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
            eprintln!(
                "Unknown model '{}'. Run `occbin models` for valid names.",
                other
            );
            process::exit(1);
        }
    }
}

fn arg_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].as_str())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(0);
    }

    if let Err(error) = run(&args) {
        eprintln!("{} error: {error}", args[1]);
        process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let command = args[1].as_str();
    let options: &[&str] = match command {
        "models" => &[],
        "irf" => &["--model", "--shock", "--size", "--horizon"],
        "sim" => &["--model", "--periods", "--seed"],
        "filter" | "decomp" => &["--model", "--periods", "--input", "--mode"],
        "history" => &["--input", "--mode"],
        "policy" => &["--input", "--lags", "--seed", "--draws"],
        _ => {
            print_usage();
            return Err("unknown command".into());
        }
    };
    let mut seen = std::collections::HashSet::new();
    for pair in args[2..].chunks(2) {
        if pair.len() != 2 || !options.contains(&pair[0].as_str()) || !seen.insert(pair[0].as_str())
        {
            return Err(format!("unknown, repeated or incomplete option {}", pair[0]).into());
        }
    }
    if let Some(mode) = arg_val(args, "--mode") {
        if !matches!(mode, "pkf" | "inversion")
            || (command == "decomp" && !seen.contains("--input"))
        {
            return Err("expected pkf or inversion on a filter or input file".into());
        }
    }
    if matches!(command, "history" | "policy") || seen.contains("--input") {
        if seen.contains("--periods") || arg_val(args, "--model").is_some_and(|m| m != "nk_zlb") {
            return Err("file input uses the full nk_zlb history".into());
        }
        return history(args);
    }
    if command == "decomp" && arg_val(args, "--model").is_some_and(|m| m != "nk_zlb") {
        return Err("demo decomposition requires nk_zlb".into());
    }
    match command {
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
            let model_name = arg_val(args, "--model").unwrap_or("nk_zlb");
            let shock_idx: usize = arg_val(args, "--shock").unwrap_or("0").parse()?;
            let size: f64 = arg_val(args, "--size").unwrap_or("-0.025").parse()?;
            let horizon: usize = arg_val(args, "--horizon").unwrap_or("20").parse()?;

            let m = load_model(model_name);
            let x0 = vec![0.0; m.n_vars];
            if shock_idx >= m.n_shocks || !size.is_finite() || horizon == 0 {
                return Err("invalid shock index, shock size or horizon".into());
            }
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
            let model_name = arg_val(args, "--model").unwrap_or("nk_collateral_zlb");
            let periods: usize = arg_val(args, "--periods").unwrap_or("60").parse()?;
            let seed: u64 = arg_val(args, "--seed").unwrap_or("7").parse()?;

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
            sim.check_convergence()
                .map_err(|(t, status)| format!("solve failed in quarter {} ({status:?})", t + 1))?;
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
            let model_name = arg_val(args, "--model").unwrap_or("nk_zlb");
            let periods: usize = arg_val(args, "--periods").unwrap_or("40").parse()?;
            let mode = arg_val(args, "--mode").unwrap_or("pkf");
            let m = load_model(model_name);
            if m.name != "nk_zlb" {
                eprintln!(
                    "Demo filter CLI currently configured for nk_zlb; use occbin-core API for custom H matrices."
                );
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
            sim.check_convergence()
                .map_err(|(t, status)| format!("solve failed in quarter {} ({status:?})", t + 1))?;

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
                let res = inversion_filter(&m, &obs, &ys, &x0, &InversionFilterOptions::default())?;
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
                let (pkf, pks) = pkf_filter_and_smooth(&m, &obs, &ys, &PkfOptions::default())?;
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
            let periods: usize = arg_val(args, "--periods").unwrap_or("32").parse()?;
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
            sim.check_convergence()
                .map_err(|(t, status)| format!("solve failed in quarter {} ({status:?})", t + 1))?;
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
            let (_pkf, pks) = pkf_filter_and_smooth(&m, &obs, &ys, &PkfOptions::default())?;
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
    Ok(())
}

fn history(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use occbin_core::empirical::{History, nk_observation};
    use serde_json::json;
    let panel = History::read(arg_val(args, "--input").ok_or("missing --input")?)?;
    if args[1] == "policy" {
        let lags = arg_val(args, "--lags").unwrap_or("4").parse()?;
        let draws = arg_val(args, "--draws").unwrap_or("999").parse()?;
        let seed = arg_val(args, "--seed").unwrap_or("7").parse()?;
        let f = occbin_core::empirical::policy_fit(&panel, lags, draws, seed)?;
        println!(
            "{}",
            json!({"names":["constant","lag_rate","gap","inflation"],"coefficients":f.coefficients,"se":f.se,"rank":f.rank,"n":f.observations,"clusters":f.clusters,"max_leverage":f.max_leverage,"lags":lags,"draws":draws,"seed":seed})
        );
        return Ok(());
    }
    let model = models::nk_zlb();
    let mode = arg_val(args, "--mode").unwrap_or("pkf");
    let ys = &panel.observations;
    let (ll, period_ll, initial, rules, states, shocks, ranks, unmatched) = match mode {
        "pkf" => {
            let (f, s) =
                pkf_filter_and_smooth(&model, &nk_observation(true), ys, &PkfOptions::default())?;
            let ranks = f
                .steps
                .iter()
                .map(|step| step.innovation_rank)
                .collect::<Vec<_>>();
            let unmatched = f
                .steps
                .iter()
                .enumerate()
                .filter(|(_, step)| !step.regime_matched)
                .map(|(t, _)| panel.quarters[t].clone())
                .collect::<Vec<_>>();
            (
                f.log_likelihood,
                f.period_loglik,
                s.x0_smooth,
                s.decision_rules,
                s.smoothed_states,
                s.smoothed_shocks,
                ranks,
                unmatched,
            )
        }
        "inversion" => {
            let x = vec![0.; model.n_vars];
            let f = inversion_filter(
                &model,
                &nk_observation(false),
                ys,
                &x,
                &InversionFilterOptions::default(),
            )?;
            (
                f.log_likelihood,
                f.period_loglik,
                x,
                f.decision_rules,
                f.states,
                f.shocks,
                vec![3; ys.len()],
                vec![],
            )
        }
        _ => return Err("expected pkf or inversion".into()),
    };
    let d = shock_decomposition_additive(&initial, &rules, &shocks, &states);
    let regimes: Vec<_> = rules.iter().map(|r| r.regime_seq[0]).collect();
    let spells: Vec<_> = occbin_core::solver::extract_realized_spells(&regimes, 1)
        .iter()
        .map(|s| {
            json!([
                panel.quarters[s.start_t],
                panel.quarters[s.end_t],
                s.duration
            ])
        })
        .collect();
    let rows:Vec<_>=(0..ys.len()).map(|t|json!({"quarter":panel.quarters[t],"loglik":period_ll[t],"rank":ranks[t],"regime":regimes[t],
        "expected_binding_quarters":rules[t].regime_seq.iter().filter(|&&r|r!=0).count(),"state":states[t],"shocks":shocks[t],
        "output_parts":[d.initial_condition[t][0],d.regime_intercept[t][0],d.shock_contributions[0][t][0],d.shock_contributions[1][t][0],d.shock_contributions[2][t][0]]})).collect();
    println!(
        "{}",
        json!({"mode":mode,"loglik":ll,"unmatched":unmatched,"spells":spells,"variables":model.var_names,"innovations":model.shock_names,"max_reconstruction_error":d.max_reconstruction_error,"rows":rows})
    );
    Ok(())
}
