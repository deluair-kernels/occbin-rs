//! In-process microbenchmark binary (`occbin-bench`) for `occbin-rs`.
//!
//! Times the core compute loop IN-PROCESS over `N_RUNS` (default 11) runs after warmup
//! (zero CLI process-spawn overhead), outputting exact numerical checksums and timings
//! in JSON for direct comparison against Clang `-O3` C (`benchmarks/reference.c`)
//! and Python/NumPy/SciPy (`benchmarks/check.py`).
//!
//! Also supports `--dump-fixture <path>` so C and Python run on the EXACT same matrices,
//! reference solution `(P_ref, Q_ref)`, shock paths, and observations!

use occbin_core::{
    ColMat, InversionFilterOptions, ObservationSpec, OccBinModel, OccBinWorkspace, PkfOptions,
    SolverKernelMode, SolverOptions, inversion_filter_loglik_fast, models, pkf_filter_and_smooth,
    simulate_piecewise, simulate_piecewise_flat_into,
};
use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

/// Deterministic analytical shock sequence (reproducible bit-for-bit in Rust, C, and Python
/// without cross-language RNG drift!).
fn deterministic_shocks_flat(t_sim: usize, k: usize, model_tag: &str) -> Vec<f64> {
    let mut shocks = vec![0.0; t_sim * k];
    for t in 0..t_sim {
        let tf = (t + 1) as f64;
        for j in 0..k {
            let jf = (j + 1) as f64;
            // Smooth quasi-periodic forcing
            let base = 0.004 * (0.37 * tf + 1.13 * jf).sin()
                + 0.0025 * (0.83 * tf - 0.71 * jf).cos();
            shocks[t * k + j] = base;
        }
        // Inject repeated realistic recession / ZLB / credit crisis episodes
        match model_tag {
            "nk_zlb" => {
                if t % 40 == 5 {
                    shocks[t * k] = -0.028;
                } else if t % 40 == 6 {
                    shocks[t * k] = -0.014;
                } else if t % 40 == 22 {
                    shocks[t * k] = -0.022;
                }
            }
            "nk_collateral_zlb" => {
                if t % 40 == 5 {
                    shocks[t * k] = -0.055; // negative demand -> ZLB
                    shocks[t * k + 2] = -0.075; // credit crunch -> Collateral binds too
                } else if t % 40 == 6 {
                    shocks[t * k] = -0.020;
                    shocks[t * k + 2] = -0.030;
                } else if t % 40 == 20 {
                    shocks[t * k + 2] = -0.070; // collateral-only stress
                    shocks[t * k] = 0.020;
                }
            }
            "medium_scale_nk_dnwr_zlb" => {
                if t % 40 == 5 {
                    shocks[t * k + 1] = -0.075; // deep demand contraction -> ZLB + DNWR
                    shocks[t * k + 2] = -0.035;
                } else if t % 40 == 6 {
                    shocks[t * k + 1] = -0.030;
                } else if t % 40 == 22 {
                    shocks[t * k + 1] = -0.055;
                }
            }
            _ => {}
        }
    }
    shocks
}

/// Deterministic weighted scalar checksum over a state matrix (`t_sim x n_vars`)
/// for cross-language numerical parity verification (`< 1e-11` tolerance).
fn state_checksum(states: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for (idx, &v) in states.iter().enumerate() {
        let w = 1.0 + ((idx % 17) as f64) * 0.125;
        s += v * w;
    }
    s
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = samples.len();
    if n % 2 == 1 {
        samples[n / 2]
    } else {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    }
}

fn write_json_f64_slice<W: Write>(w: &mut W, slice: &[f64]) -> std::io::Result<()> {
    write!(w, "[")?;
    for (i, &v) in slice.iter().enumerate() {
        if i > 0 {
            write!(w, ",")?;
        }
        write!(w, "{:.17e}", v)?;
    }
    write!(w, "]")
}

fn dump_model_fixture(path: &str, m: &OccBinModel, t_sim: usize, max_horizon: usize) {
    let f = File::create(path).expect("failed to create fixture file");
    let mut w = BufWriter::new(f);
    let shocks_flat = deterministic_shocks_flat(t_sim, m.n_shocks, &m.name);

    writeln!(w, "{{").unwrap();
    writeln!(w, "  \"name\": \"{}\",", m.name).unwrap();
    writeln!(w, "  \"n_vars\": {},", m.n_vars).unwrap();
    writeln!(w, "  \"n_shocks\": {},", m.n_shocks).unwrap();
    writeln!(w, "  \"n_constraints\": {},", m.n_constraints()).unwrap();
    writeln!(w, "  \"n_regimes\": {},", m.regimes.len()).unwrap();
    writeln!(w, "  \"t_sim\": {},", t_sim).unwrap();
    writeln!(w, "  \"max_horizon\": {},", max_horizon).unwrap();

    write!(w, "  \"p_ref\": ").unwrap();
    write_json_f64_slice(&mut w, &m.ref_solution.p.to_row_major()).unwrap();
    writeln!(w, ",").unwrap();

    write!(w, "  \"q_ref\": ").unwrap();
    write_json_f64_slice(&mut w, &m.ref_solution.q.to_row_major()).unwrap();
    writeln!(w, ",").unwrap();

    write!(w, "  \"shocks\": ").unwrap();
    write_json_f64_slice(&mut w, &shocks_flat).unwrap();
    writeln!(w, ",").unwrap();

    writeln!(w, "  \"regimes\": [").unwrap();
    for (r_idx, reg) in m.regimes.iter().enumerate() {
        writeln!(w, "    {{").unwrap();
        write!(w, "      \"a\": ").unwrap();
        write_json_f64_slice(&mut w, &reg.a.to_row_major()).unwrap();
        writeln!(w, ",").unwrap();
        write!(w, "      \"b\": ").unwrap();
        write_json_f64_slice(&mut w, &reg.b.to_row_major()).unwrap();
        writeln!(w, ",").unwrap();
        write!(w, "      \"c\": ").unwrap();
        write_json_f64_slice(&mut w, &reg.c.to_row_major()).unwrap();
        writeln!(w, ",").unwrap();
        write!(w, "      \"d\": ").unwrap();
        write_json_f64_slice(&mut w, &reg.d).unwrap();
        writeln!(w, ",").unwrap();
        write!(w, "      \"e\": ").unwrap();
        write_json_f64_slice(&mut w, &reg.e.to_row_major()).unwrap();
        writeln!(w).unwrap();
        let comma = if r_idx + 1 < m.regimes.len() { "," } else { "" };
        writeln!(w, "    }}{}", comma).unwrap();
    }
    writeln!(w, "  ],").unwrap();

    writeln!(w, "  \"constraints\": [").unwrap();
    for (c_idx, con) in m.constraints.iter().enumerate() {
        let write_cond = |w: &mut BufWriter<File>, cond: &occbin_core::LinearCondition| {
            let mut weights = vec![0.0; m.n_vars];
            for &(idx, val) in &cond.curr_terms {
                weights[idx] += val;
            }
            let op_str = match cond.op {
                occbin_core::Inequality::LessThan => "lt",
                occbin_core::Inequality::LessOrEqual => "le",
                occbin_core::Inequality::GreaterThan => "gt",
                occbin_core::Inequality::GreaterOrEqual => "ge",
            };
            write!(w, "{{\"w\": ").unwrap();
            write_json_f64_slice(w, &weights).unwrap();
            write!(w, ", \"offset\": {:.17e}, \"op\": \"{}\"}}", cond.offset, op_str).unwrap();
        };
        write!(w, "    {{\"name\": \"{}\", \"bind\": ", con.name).unwrap();
        write_cond(&mut w, &con.bind);
        write!(w, ", \"relax\": ").unwrap();
        write_cond(&mut w, &con.relax);
        let comma = if c_idx + 1 < m.constraints.len() { "," } else { "" };
        writeln!(w, "}}{}", comma).unwrap();
    }
    writeln!(w, "  ]").unwrap();
    writeln!(w, "}}").unwrap();
}

struct SimBenchMetrics {
    median_ms: f64,
    min_ms: f64,
    checksum: f64,
    total_iters: usize,
    binding_periods: usize,
}

fn bench_sim(
    m: &OccBinModel,
    t_sim: usize,
    max_horizon: usize,
    n_runs: usize,
    mode: SolverKernelMode,
) -> SimBenchMetrics {
    let shocks_flat = deterministic_shocks_flat(t_sim, m.n_shocks, &m.name);
    let x0 = vec![0.0; m.n_vars];
    let opts = SolverOptions {
        max_horizon,
        max_iter: 100,
        curb_retrench: true,
        kernel_mode: mode,
    };

    let mut ws = OccBinWorkspace::new(m, max_horizon);
    let mut out_states = vec![0.0; t_sim * m.n_vars];
    let mut out_regimes = vec![0u8; t_sim];

    // Warmup (5 full runs so CPU P-cores reach steady clock)
    for _ in 0..5 {
        simulate_piecewise_flat_into(
            m,
            &mut ws,
            &x0,
            &shocks_flat,
            t_sim,
            &opts,
            &mut out_states,
            &mut out_regimes,
        );
    }

    let mut runs_ms = Vec::with_capacity(n_runs);
    let mut total_iters = 0usize;
    let mut binding_periods = 0usize;
    for _ in 0..n_runs {
        let t0 = Instant::now();
        let (it, bp) = simulate_piecewise_flat_into(
            m,
            &mut ws,
            &x0,
            &shocks_flat,
            t_sim,
            &opts,
            &mut out_states,
            &mut out_regimes,
        );
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
        runs_ms.push(dt_ms);
        total_iters = it;
        binding_periods = bp;
    }

    let checksum = state_checksum(&out_states);
    let mut sorted = runs_ms.clone();
    let med = median_ms(&mut sorted);
    let min = sorted[0];

    SimBenchMetrics {
        median_ms: med,
        min_ms: min,
        checksum,
        total_iters,
        binding_periods,
    }
}

fn bench_inversion_filter(m: &OccBinModel, t_obs: usize, n_runs: usize) -> (f64, f64, f64, usize) {
    let shocks_flat = deterministic_shocks_flat(t_obs, m.n_shocks, &m.name);
    let shocks: Vec<Vec<f64>> = (0..t_obs)
        .map(|t| shocks_flat[t * m.n_shocks..(t + 1) * m.n_shocks].to_vec())
        .collect();
    let x0 = vec![0.0; m.n_vars];
    let opts = SolverOptions {
        max_horizon: 60,
        ..SolverOptions::default()
    };
    let sim = simulate_piecewise(m, &x0, &shocks, &opts);

    // Observe [y(0), pi(1), r_not(3)] for exact nonsingular 3x3 inversion
    let mut h_obs = ColMat::zeros(3, m.n_vars);
    h_obs.set(0, 0, 1.0);
    h_obs.set(1, 1, 1.0);
    h_obs.set(2, 3, 1.0);
    let mut sigma_eps = ColMat::zeros(3, 3);
    sigma_eps.set(0, 0, 0.01_f64.powi(2));
    sigma_eps.set(1, 1, 0.005_f64.powi(2));
    sigma_eps.set(2, 2, 0.005_f64.powi(2));
    let obs = ObservationSpec::new(h_obs.clone(), vec![0.0; 3], sigma_eps, ColMat::zeros(3, 3));
    let ys: Vec<Vec<f64>> = sim.piecewise.iter().map(|x| h_obs.mul_vec(x)).collect();

    let inv_opts = InversionFilterOptions {
        solver: opts,
        ..InversionFilterOptions::default()
    };
    let mut ws = OccBinWorkspace::new(m, 60);

    // Warmup
    let _ = inversion_filter_loglik_fast(m, &obs, &ys, &x0, &mut ws, &inv_opts).unwrap();

    let mut runs_ms = Vec::with_capacity(n_runs);
    let mut ll = 0.0;
    let mut evals = 0usize;
    for _ in 0..n_runs {
        let t0 = Instant::now();
        let (val, ev) =
            inversion_filter_loglik_fast(m, &obs, &ys, &x0, &mut ws, &inv_opts).unwrap();
        runs_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        ll = val;
        evals = ev;
    }
    let mut sorted = runs_ms.clone();
    let med = median_ms(&mut sorted);
    (med, sorted[0], ll, evals)
}

fn bench_pkf_pks(m: &OccBinModel, t_obs: usize, n_runs: usize) -> (f64, f64, f64, f64) {
    let shocks_flat = deterministic_shocks_flat(t_obs, m.n_shocks, &m.name);
    let shocks: Vec<Vec<f64>> = (0..t_obs)
        .map(|t| shocks_flat[t * m.n_shocks..(t + 1) * m.n_shocks].to_vec())
        .collect();
    let x0 = vec![0.0; m.n_vars];
    let opts = SolverOptions {
        max_horizon: 60,
        ..SolverOptions::default()
    };
    let sim = simulate_piecewise(m, &x0, &shocks, &opts);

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
    let obs = ObservationSpec::new(h_obs.clone(), vec![0.0; 3], sigma_eps, r_meas);
    let ys: Vec<Vec<f64>> = sim.piecewise.iter().map(|x| h_obs.mul_vec(x)).collect();

    let pkf_opts = PkfOptions {
        solver: opts,
        ..PkfOptions::default()
    };

    // Warmup
    let _ = pkf_filter_and_smooth(m, &obs, &ys, &pkf_opts).unwrap();

    let mut runs_ms = Vec::with_capacity(n_runs);
    let mut ll = 0.0;
    let mut max_res = 0.0;
    for _ in 0..n_runs {
        let t0 = Instant::now();
        let (pkf, pks) = pkf_filter_and_smooth(m, &obs, &ys, &pkf_opts).unwrap();
        runs_ms.push(t0.elapsed().as_secs_f64() * 1e3);
        ll = pkf.log_likelihood;
        max_res = pks.max_transition_residual;
    }
    let mut sorted = runs_ms.clone();
    (median_ms(&mut sorted), sorted[0], ll, max_res)
}

fn main() {
    let args: Vec<String> = env::args().collect();

    // Optional: dump exact binary/JSON fixtures for C and Python parity benchmarks
    if let Some(pos) = args.iter().position(|a| a == "--dump-fixtures") {
        let dir = &args[pos + 1];
        std::fs::create_dir_all(dir).expect("create fixture dir");
        dump_model_fixture(&format!("{}/nk_zlb.json", dir), &models::nk_zlb(), 200, 60);
        dump_model_fixture(
            &format!("{}/nk_collateral_zlb.json", dir),
            &models::nk_collateral_zlb(),
            200,
            60,
        );
        dump_model_fixture(
            &format!("{}/medium_scale_nk_dnwr_zlb.json", dir),
            &models::medium_scale_nk_dnwr_zlb(),
            200,
            60,
        );
        eprintln!("Dumped fixtures to {}", dir);
        return;
    }

    let n_runs: usize = args
        .windows(2)
        .find(|w| w[0] == "--runs")
        .map(|w| w[1].parse().unwrap())
        .unwrap_or(11);

    let m1 = models::nk_zlb();
    let m2 = models::nk_collateral_zlb();
    let m3 = models::medium_scale_nk_dnwr_zlb();

    let s1_sparse = bench_sim(&m1, 200, 60, n_runs, SolverKernelMode::SparseCols);
    let s1_dense = bench_sim(&m1, 200, 60, n_runs, SolverKernelMode::Dense);

    let s2_sparse = bench_sim(&m2, 200, 60, n_runs, SolverKernelMode::SparseCols);
    let s2_dense = bench_sim(&m2, 200, 60, n_runs, SolverKernelMode::Dense);

    let s3_sparse = bench_sim(&m3, 200, 60, n_runs, SolverKernelMode::SparseCols);
    let s3_dense = bench_sim(&m3, 200, 60, n_runs, SolverKernelMode::Dense);

    let (inv_med, inv_min, inv_ll, inv_evals) = bench_inversion_filter(&m1, 120, n_runs);
    let (pkf_med, pkf_min, pkf_ll, pkf_res) = bench_pkf_pks(&m1, 120, n_runs);

    println!("{{");
    println!("  \"n_runs\": {},", n_runs);
    println!("  \"arch\": \"{}\",", env::consts::ARCH);
    println!("  \"neon_enabled\": {},", cfg!(target_arch = "aarch64"));
    println!("  \"workloads\": {{");
    let print_sim = |key: &str, sp: &SimBenchMetrics, dn: &SimBenchMetrics, comma: &str| {
        println!("    \"{}\": {{", key);
        println!("      \"rust_sparse_median_ms\": {:.6},", sp.median_ms);
        println!("      \"rust_sparse_min_ms\": {:.6},", sp.min_ms);
        println!("      \"rust_dense_median_ms\": {:.6},", dn.median_ms);
        println!("      \"rust_dense_min_ms\": {:.6},", dn.min_ms);
        println!("      \"checksum_sparse\": {:.15e},", sp.checksum);
        println!("      \"checksum_dense\": {:.15e},", dn.checksum);
        println!("      \"total_iters\": {},", sp.total_iters);
        println!("      \"binding_periods\": {}", sp.binding_periods);
        println!("    }}{}", comma);
    };
    print_sim("nk_zlb_sim_200q", &s1_sparse, &s1_dense, ",");
    print_sim("nk_collateral_zlb_sim_200q", &s2_sparse, &s2_dense, ",");
    print_sim("medium_scale_20var_sim_200q", &s3_sparse, &s3_dense, ",");
    println!("    \"inversion_filter_nk_zlb_120q\": {{");
    println!("      \"rust_median_ms\": {:.6},", inv_med);
    println!("      \"rust_min_ms\": {:.6},", inv_min);
    println!("      \"log_likelihood\": {:.12},", inv_ll);
    println!("      \"total_regime_evals\": {}", inv_evals);
    println!("    }},");
    println!("    \"pkf_pks_nk_zlb_120q\": {{");
    println!("      \"rust_median_ms\": {:.6},", pkf_med);
    println!("      \"rust_min_ms\": {:.6},", pkf_min);
    println!("      \"log_likelihood\": {:.12},", pkf_ll);
    println!("      \"max_transition_residual\": {:.3e}", pkf_res);
    println!("    }}");
    println!("  }}");
    println!("}}");
}
