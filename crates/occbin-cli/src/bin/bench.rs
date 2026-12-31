//! Same-host empirical benchmark. No parsing, process launch or output inside timers.
use occbin_core::{
    empirical::{History, nk_observation},
    *,
};
use serde_json::json;
use std::{
    fs::File,
    hint::black_box,
    io::{BufWriter, Write},
    time::Instant,
};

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

fn dump_model_fixture(path: &str, m: &OccBinModel, shocks_flat: &[f64], max_horizon: usize) {
    let f = File::create(path).expect("failed to create fixture file");
    let mut w = BufWriter::new(f);
    let t_sim = shocks_flat.len() / m.n_shocks;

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
            write!(
                w,
                ", \"offset\": {:.17e}, \"op\": \"{}\"}}",
                cond.offset, op_str
            )
            .unwrap();
        };
        write!(w, "    {{\"name\": \"{}\", \"bind\": ", con.name).unwrap();
        write_cond(&mut w, &con.bind);
        write!(w, ", \"relax\": ").unwrap();
        write_cond(&mut w, &con.relax);
        let comma = if c_idx + 1 < m.constraints.len() {
            ","
        } else {
            ""
        };
        writeln!(w, "}}{}", comma).unwrap();
    }
    writeln!(w, "  ]").unwrap();
    writeln!(w, "}}").unwrap();
}

fn measure<T>(mut f: impl FnMut() -> T) -> (Vec<f64>, T) {
    let warm = Instant::now();
    while warm.elapsed().as_millis() < 50 {
        black_box(f());
    }
    let mut out = black_box(f());
    let mut samples = Vec::new();
    for _ in 0..7 {
        let start = Instant::now();
        let value = black_box(f());
        samples.push(start.elapsed().as_secs_f64() * 1e3);
        out = value;
    }
    (samples, out)
}

fn main() {
    let dir = std::env::args().nth(1).expect("fixture directory");
    std::fs::create_dir_all(&dir).unwrap();
    let ys = History::read("data/us_nk_dsge.csv").unwrap().observations;
    let nk = models::nk_zlb();
    let x = [0.; 6];
    let exact = nk_observation(false);
    let noisy = nk_observation(true);
    let solver = SolverOptions {
        max_horizon: 32,
        ..Default::default()
    };
    let inv = InversionFilterOptions {
        solver: solver.clone(),
        ..Default::default()
    };
    let pk = PkfOptions {
        solver: solver.clone(),
        ..Default::default()
    };
    let history = inversion_filter(&nk, &exact, &ys, &x, &inv).unwrap();
    let mut ws = OccBinWorkspace::new(&nk, 32);
    let (samples, (ll, evals)) =
        measure(|| inversion_filter_loglik_fast(&nk, &exact, &ys, &x, &mut ws, &inv).unwrap());
    assert_eq!(ll, history.log_likelihood);
    let mut results = json!({"inversion":{"samples":samples,"checksum":ll,"iterations":evals}});
    let (samples, (f, s)) = measure(|| pkf_filter_and_smooth(&nk, &noisy, &ys, &pk).unwrap());
    assert!(f.steps.iter().all(|step| step.regime_matched));
    results["pkf_pks"] = json!({"samples":samples,"checksum":f.log_likelihood,"iterations":f.total_regime_evals,"residual":s.max_transition_residual,"states":s.smoothed_states,"shocks":s.smoothed_shocks});
    for (model, key, paths) in [
        (nk.clone(), "nk", 1),
        (models::nk_collateral_zlb(), "credit", 1),
        (models::medium_scale_nk_dnwr_zlb(), "wage", 1),
        (nk, "stress", 600),
    ] {
        let mut inputs = Vec::new();
        for i in 0..paths {
            for e in &history.shocks {
                let (d, u, m) = (e[0], e[1], e[2]);
                match key {
                    "credit" => inputs.extend([d, u, 2. * d, m]),
                    "wage" => inputs.extend([0., d, 0., u, 0.]),
                    "stress" => inputs.extend([
                        d * (0.8 + (i % 30) as f64 * 0.02),
                        u,
                        m * (0.8 + (i / 30) as f64 * 0.02),
                    ]),
                    _ => inputs.extend([1.2 * d, u, m]),
                }
            }
        }
        dump_model_fixture(&format!("{dir}/{key}.json"), &model, &inputs, 32);
        let n = model.n_vars;
        let t = ys.len();
        let x = vec![0.; n];
        let mut ws = OccBinWorkspace::new(&model, 32);
        let mut states = vec![0.; t * paths * n];
        let mut regimes = vec![0; t * paths];
        let run = |mode, ws: &mut OccBinWorkspace, states: &mut [f64], regimes: &mut [u8]| {
            let opts = SolverOptions {
                kernel_mode: mode,
                ..solver.clone()
            };
            measure(|| {
                let mut iters = 0;
                for (idx, path) in inputs.chunks_exact(t * model.n_shocks).enumerate() {
                    iters += solver::try_simulate_piecewise_flat_into(
                        &model,
                        ws,
                        &x,
                        path,
                        t,
                        &opts,
                        &mut states[idx * t * n..(idx + 1) * t * n],
                        &mut regimes[idx * t..(idx + 1) * t],
                    )
                    .unwrap_or_else(|e| panic!("{key} scenario {idx} {e:?}"))
                    .0;
                }
                iters
            })
        };
        let (samples, iterations) = run(
            SolverKernelMode::SparseCols,
            &mut ws,
            &mut states,
            &mut regimes,
        );
        let mut dense = vec![0.; states.len()];
        let mut masks = vec![0; regimes.len()];
        let (dense_samples, _) = run(SolverKernelMode::Dense, &mut ws, &mut dense, &mut masks);
        assert_eq!(masks, regimes);
        let diff = dense
            .iter()
            .zip(&states)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        assert!(diff <= 1e-10 && states.iter().all(|s| s.is_finite()));
        let mut file = BufWriter::new(File::create(format!("{dir}/{key}.rust")).unwrap());
        for v in &states {
            file.write_all(&v.to_le_bytes()).unwrap();
        }
        file.write_all(&regimes).unwrap();
        results[key] = json!({"samples":samples,"iterations":iterations,"dense_samples":dense_samples,"dense_max_error":diff,"paths":paths,"quarters":t,"binding":regimes.iter().filter(|&&r|r!=0).count()});
        if paths > 1 {
            let (times, ()) = measure(|| {
                simulate_batch_into(&model, &x, &inputs, t, &solver, 4, &mut dense, &mut masks)
                    .unwrap()
            });
            assert_eq!(states, dense);
            assert_eq!(regimes, masks);
            results[key]["four_worker_samples"] = json!(times);
        }
    }
    println!("{results}");
}
