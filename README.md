# `occbin-rs`

Pure-Rust, zero-external-dependency implementation of **OccBin** piecewise-linear rational expectations solvers, state-dependent nonlinear IRFs, the **Guerrieri & Iacoviello (2017) Inversion Filter**, and the **Giovannini, Pfeiffer & Ratto (2021) Piecewise-Linear Kalman Filter & Durbin-Koopman Smoother (PKF/PKS)** — replacing Dynare's MATLAB `occbin_setup` / `occbin_constraints` / `occbin_solver` / `occbin_filter` stack.

Designed for central-bank and academic DSGE estimation workflows (ZLB/ELB, housing/credit collateral limits, downward nominal wage rigidity) where embedding OccBin inside MCMC likelihood evaluation requires thousands of regime-duration fixed-point solves per second.

## Algorithms Implemented

1. **Reference-Regime Linear Rational Expectations (`occbin_core::lre`)**
   - Solves $A \mathbb{E}_t x_{t+1} + B x_t + C x_{t-1} + E \varepsilon_t = 0$ for the saddle-path decision rule $x_t = P_{\text{ref}} x_{t-1} + Q_{\text{ref}} \varepsilon_t$ via **Cyclic Reduction** (with Möbius shift fallback when $B$ is singular).
   - Verifies Blanchard-Kahn determinacy rigorously by computing exact eigenvalues of $P_{\text{ref}}$ and $F = -(A P_{\text{ref}} + B)^{-1} A$ via Householder Hessenberg + Francis double-shift QR ($\rho(P_{\text{ref}}) < 1$ and $\rho(F) < 1$).

2. **1- & 2-Constraint Guess-and-Verify Backward Recursion (`occbin_core::solver`)**
   - Supports 1-constraint (2 regimes: `0`, `1`) and 2-constraint (4 regimes: `00`, `10`, `01`, `11`) systems with asymmetric `bind` and `relax` affine conditions over $(x_t, x_{t-1}, \varepsilon_t)$.
   - For a guessed regime sequence $(r_1, \dots, r_H)$ returning to the reference regime after $T = \max\{\tau : r_\tau \ne 0\}$, recurses backward from $P_{T+1} = P_{\text{ref}}, d_{T+1} = 0$:
     $$M_\tau = B_{r_\tau} + A_{r_\tau} P_{\tau+1}, \qquad P_\tau = -M_\tau^{-1} C_{r_\tau}, \qquad d_\tau = -M_\tau^{-1}\left(D_{r_\tau} + A_{r_\tau} d_{\tau+1} + E_{r_\tau} \varepsilon_\tau^{\text{news}}\right)$$
     and $Q_1 = -M_1^{-1} E_{r_1}$.
   - Zero-allocation hot loop via reusable `OccBinWorkspace`, ARM64 NEON (`vfmaq_f64`) column-major kernels, 4-column-blocked triangular solves, exact structural zero-column skipping (`SparseCols`, algebraically identical to `Dense`), warm-started regime shifting across quarters, FNV-1a cycle detection with Dynare-style `curb_retrench`, anticipated news shocks (forward guidance beyond liftoff), and exact expected & realized regime-duration spell tracking.

3. **State-Dependent Nonlinear IRFs & GIRFs (`occbin_core::irf`)**
   - Computes $\text{IRF}_t(x_0, \delta) = x_t(x_0, \varepsilon^{\text{base}} + \delta e_j) - x_t(x_0, \varepsilon^{\text{base}})$ from any initial state $x_0$, linear counterfactual, OBC amplification wedge, expected duration profiles, and antithetic Monte Carlo Koop-Pesaran-Potter GIRFs.

4. **Guerrieri-Iacoviello (2017) Inversion Filter & Giovannini-Pfeiffer-Ratto (2021) PKF/PKS (`occbin_core::filter`)**
   - **Inversion Filter** ($n_y = k$, $R = 0$): solves $J_t \varepsilon_t = y_t - \bar{y} - H (P_1(r^{(t)}) x_{t-1} + d_1(r^{(t)}))$ where $J_t = H Q_1(r^{(t)})$ jointly with the regime fixed point, and evaluates the exact change-of-variables log-likelihood:
     $$\log p(y_{1:T}) = -\frac{T k}{2}\ln(2\pi) - \frac{T}{2}\ln|\Sigma_\varepsilon| - \frac{1}{2}\sum_{t=1}^T \varepsilon_t^\top \Sigma_\varepsilon^{-1}\varepsilon_t - \sum_{t=1}^T \ln|\det J_t|.$$
   - **PKF + Durbin-Koopman PKS**: supports arbitrary $n_y$, measurement error $R \succeq 0$, missing observations (`NaN`), steady-state Lyapunov initialization (Smith doubling), Joseph-form covariance updates, exact GPR (2021) 1-step-back state/shock regime verification $(\hat{x}_{t-1|t}, \hat{\varepsilon}_{t|t})$, and adjoint smoothing without inverting $\Sigma_{t|t-1}$.

5. **Historical Shock Decomposition (`occbin_core::decomp`)**
   - Exact additive smoothed-rule decomposition ($x_t^{(\text{init})} + x_t^{(\text{regime})} + \sum_j x_t^{(j)} \equiv \hat{x}_{t|T}$ to $< 10^{-11}$) plus endogenous-regime leave-one-out / standalone counterfactuals and OBC macroeconomic wedge.

## Measured Benchmarks & Numerical Parity

Source: [`benchmarks/results.json`](benchmarks/results.json), measured in-process (zero CLI spawn overhead) on **Apple M4** (`arm64`, NEON enabled, `Darwin 25.6.0`), `rustc 1.101.0` (`opt-level=3`, `lto="fat"`, `codegen-units=1`), `Apple clang 21.0.0` (`-O3 -mcpu=native`), `Python 3.11.15` / `NumPy 2.4.2` / `SciPy 1.17.1`. Medians over 11 runs (Rust & C, after 5 warmups) and 7 runs (Python/SciPy, after 1 warmup).

### Multi-Period OccBin Simulation (200 Quarters, Horizon $H = 60$)

| Workload | $n$ / OBCs | Rust (`SparseCols`) | Rust (`Dense`) | Clang `-O3` C | Python / SciPy | Speedup vs Python | Speedup vs C (`Sparse` / `Dense`) | Max Checksum Diff (vs C / vs Py) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `nk_zlb` (100 binding qtrs) | 6 / 1 | **0.374 ms** | 0.483 ms | 0.569 ms | 27.07 ms | **72.5x** | **1.52x** / 1.18x | `0.0` / `0.0` |
| `nk_collateral_zlb` (63 binding qtrs) | 12 / 2 | **4.094 ms** | 5.321 ms | 6.090 ms | 133.79 ms | **32.7x** | **1.49x** / 1.14x | `0.0` / `4.26e-14` |
| `medium_scale_nk_dnwr_zlb` (187 binding qtrs) | 20 / 2 | **12.238 ms** | 16.571 ms | 20.840 ms | 142.26 ms | **11.6x** | **1.70x** / 1.26x | `0.0` / `8.53e-14` |

### Likelihood Evaluation & Smoothing (120 Quarters, `nk_zlb`, Horizon $H = 60$)

| Workload | Rust (`occbin-rs`) | Python / SciPy | Speedup vs Python | Log-Likelihood Abs Diff vs SciPy | PKS Transition Residual |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Guerrieri-Iacoviello (2017) Inversion Filter | **0.324 ms** (~3,089 evals/s) | 27.96 ms | **86.4x** | `4.55e-13` | — |
| Giovannini-Pfeiffer-Ratto (2021) PKF + PKS | **0.662 ms** (~1,510 evals/s) | 28.35 ms | **42.8x** | `2.27e-13` | `4.66e-15` |

## Usage

### CLI

```bash
cargo build --release

# Inspect canonical models & Blanchard-Kahn diagnostics
./target/release/occbin models

# State-dependent nonlinear IRF at the ZLB
./target/release/occbin irf --model nk_zlb --shock 0 --size -0.025 --horizon 20

# 2-constraint housing collateral + ZLB simulation with spell tracking
./target/release/occbin sim --model nk_collateral_zlb --periods 60 --seed 7

# Guerrieri-Iacoviello Inversion Filter & PKF+PKS smoothing
./target/release/occbin filter --model nk_zlb --periods 40 --mode inversion
./target/release/occbin filter --model nk_zlb --periods 40 --mode pkf

# ZLB historical shock decomposition (additive + endogenous counterfactual)
./target/release/occbin decomp --model nk_zlb --periods 32
```

### Library (`occbin-core`)

```rust
use occbin_core::{
    SolverOptions, compute_state_dependent_irf, models, simulate_piecewise,
};

let model = models::nk_collateral_zlb(); // 2-constraint, 4-regime DSGE
let x0 = vec![0.0; model.n_vars];
let opts = SolverOptions::default();

// State-dependent nonlinear IRF comparing OccBin vs unconstrained linear path
let irf = compute_state_dependent_irf(&model, &x0, 0, -0.06, 24, None, &opts);
println!("Impact output gap: occbin={:.4}, linear={:.4}, wedge={:.4}",
    irf.irf[0][0], irf.linear_irf[0][0], irf.obc_wedge[0][0]);
```

## Verification

All CI is 100% local (zero GitHub Actions hosted workflows). Run all 6 verification gates — release unit/integration tests, CLI smoke tests, Clang `-O3` C reference build, Python/SciPy numerical parity checks, and `benchmarks/results.json` regeneration — via:

```bash
./scripts/verify.sh
```

## Limitations

- **First-order piecewise-linear approximation**: Like Guerrieri & Iacoviello (2015), agents expect future innovations $\varepsilon_{t+h} = 0$ ($h \ge 1$) during each period's perfect-foresight solve, so precautionary saving against *future* constraint-binding risk is not captured (use global projection / time iteration for precautionary risk premia).
- **Constraint count**: Supports 1-constraint (2 regimes) and 2-constraint (4 regimes) models, matching Dynare's `occbin_constraints`. Models with $\ge 3$ simultaneous constraints are not currently supported.
- **No `.mod` parser**: Models are constructed programmatically via `RegimeMatrices` / `OccBinModel::new` rather than parsing Dynare `.mod` text files.
- **PKF/Inversion Filter observability**: The exact square Inversion Filter requires $H Q_1(r^{(t)})$ to remain nonsingular in every visited regime; when a binding constraint pins an observed variable directly (e.g. policy rate $r_t$ stuck at the ZLB), use `pkf_filter` with small measurement error $R \succ 0$ or omit the pinned observable.

## License

MIT — see [`LICENSE`](LICENSE).
