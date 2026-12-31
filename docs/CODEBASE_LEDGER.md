# Codebase Ledger — `occbin-rs`

## Workspace & Module Map

```text
occbin-rs/
├── Cargo.toml                              Workspace manifest (release: opt-level=3, lto="fat", codegen-units=1)
├── crates/
│   ├── occbin-core/src/
│   │   ├── lib.rs                          Public API re-exports and 11-test verification suite
│   │   ├── linalg.rs                       ColMat (column-major), ARM64 NEON daxpy/ddot, 4-col blocked LU,
│   │   │                                   Cholesky, Smith discrete Lyapunov doubling, Francis double-shift QR, Xoshiro256**
│   │   ├── lre.rs                          Cyclic Reduction solver for A P^2 + B P + C = 0 + Möbius shift fallback +
│   │   │                                   Blanchard-Kahn determinacy check (rho(P) < 1 and rho(-(A P + B)^{-1} A) < 1)
│   │   ├── model.rs                        RegimeMatrices, sparse LinearCondition (bind/relax), 1- & 2-constraint OccBinModel,
│   │   │                                   precomputed structural sparsity masks (a_active_cols, c_active_cols)
│   │   ├── solver.rs                       Zero-allocation OccBinWorkspace, guess-and-verify backward recursion (SparseCols & Dense),
│   │   │                                   anticipated news shocks, cycle-guarded curb_retrench, expected & realized spell tracking
│   │   ├── irf.rs                          State-dependent nonlinear IRFs, linear counterfactual & OBC wedge, antithetic MC GIRF
│   │   ├── filter.rs                       Guerrieri-Iacoviello (2017) Inversion Filter w/ exact -ln|det(H Q_1)| Jacobian;
│   │   │                                   Giovannini-Pfeiffer-Ratto (2021) PKF w/ missing data & Joseph cov + Durbin-Koopman PKS
│   │   ├── decomp.rs                       Exact additive smoothed-rule historical shock decomposition + endogenous-regime counterfactual
│   │   └── models.rs                       Canonical NK-ZLB (n=6, 1 OBC), NK+Collateral+ZLB (n=12, 2 OBCs), Medium-Scale NK+DNWR+ZLB (n=20, 2 OBCs)
│   └── occbin-cli/src/
│       ├── main.rs                         CLI (`models`, `irf`, `sim`, `filter`, `decomp`)
│       └── bin/bench.rs                    In-process microbenchmark binary (11 runs after 5 warmups) + fixture dumper
├── benchmarks/
│   ├── reference.c                         Clang -O3 -mcpu=native column-major C reference kernel
│   ├── check.py                            Python/NumPy/SciPy reference + cross-language parity assertions + results.json writer
│   └── results.json                        Machine-measured same-host benchmark & parity receipt
└── scripts/
    └── verify.sh                           Local-only 6-gate verification pipeline (zero GitHub Actions hosted CI)
```

## Key Algorithms & Verified Invariants

1. **Reference-Regime LRE (`lre.rs`)**:
   - Solves $A P^2 + B P + C = 0$ via Cyclic Reduction (`Bini, Latouche & Meini`; Dynare `cycle_reduction`), with Möbius shift fallback when $B$ is singular.
   - Verifies both $\|A P^2 + B P + C\|_\infty < 10^{-12}$ and exact Blanchard-Kahn determinacy ($\rho(P) < 1$ and $\rho(F) < 1$ where $F = -(A P + B)^{-1} A$) via Francis double-shift QR eigenvalues.
   - Cross-verified against `scipy.linalg.eigvals` in `benchmarks/check.py` (residuals $\le 8.88 \times 10^{-16}$).

2. **Piecewise-Linear Backward Recursion (`solver.rs`)**:
   - Zero-allocation hot loop via reusable `OccBinWorkspace`.
   - Supports 1-constraint (2 regimes) and 2-constraint (4 regimes: `00`, `10`, `01`, `11`) with asymmetric `bind` and `relax` affine conditions.
   - `SolverKernelMode::SparseCols` exploits exact structural zero columns of $A_r$ and $C_r$ with zero approximation; verified bit-identical (`0.0` checksum difference) to `SolverKernelMode::Dense` and Clang `-O3` C on all 3 canonical models.
   - Anticipated news shocks extend backward recursion horizon to $\max(T_{\text{bind}}, K_{\text{news}})$ so forward guidance after ZLB liftoff propagates cleanly to $t = 1$.
   - Cycle detection via FNV-1a regime hashing triggers Dynare-style `curb_retrench`.

3. **Inversion Filter, PKF & Durbin-Koopman PKS (`filter.rs`)**:
   - **Guerrieri & Iacoviello (2017) Inversion Filter**: exact change-of-variables log-likelihood including $-\sum_t \ln|\det(H Q_1^{(t)})|$; verified against Python/SciPy (`|diff| < 1e-12`) and against exact shock recovery (`< 1e-11`).
   - **Giovannini, Pfeiffer & Ratto (2021) PKF**: handles arbitrary $n_y$, measurement error $R \succeq 0$, missing observations (`NaN`), Joseph-form covariance updates, and exact 1-step-back state + shock regime verification $(\hat{x}_{t-1|t}, \hat{\varepsilon}_{t|t})$ satisfying $P_t \hat{x}_{t-1|t} + d_t + Q_t \hat{\varepsilon}_{t|t} \equiv \hat{x}_{t|t}$.
   - **Equivalence invariant**: When $n_y = k$, $R = 0$, and $\Sigma_{0|0} = 0$, PKF reproduces the Inversion Filter log-likelihood identically (`< 1e-9`).
   - **Durbin-Koopman / Bryson-Frazier PKS**: never inverts $\Sigma_{t|t-1}$ (safe for singular DSGE state covariances) and satisfies $\hat{x}_{t|T} = P_t \hat{x}_{t-1|T} + d_t + Q_t \hat{\varepsilon}_{t|T}$ to $< 10^{-14}$.

4. **Historical Shock Decomposition (`decomp.rs`)**:
   - **Additive smoothed-rule decomposition**: `init + regime_intercept + sum_j shock_j == x_{t|T}` verified to `< 1e-11`.
   - **Endogenous-regime counterfactual decomposition**: re-solves the full nonlinear OccBin model with each shock omitted (or standalone) plus the linear counterfactual to quantify the exact OBC/ZLB macroeconomic wedge.

## Test & Verification Receipts

All 11 unit/integration tests in `crates/occbin-core/src/lib.rs` plus 6 local gates in `scripts/verify.sh`:
- `test_all_canonical_models_blanchard_kahn_determinate`
- `test_lyapunov_solver_exact`
- `test_sparse_and_dense_kernels_bit_identical_accuracy`
- `test_nk_zlb_state_dependent_irf_asymmetry_and_amplification`
- `test_two_constraint_model_hits_all_four_regimes`
- `test_inversion_filter_exact_recovery_and_pkf_equivalence`
- `test_pkf_pks_with_measurement_error_missing_data_and_shock_decomposition`
- `test_girf_runs_cleanly`
- `test_cholesky_and_eigenvalues_known_matrix`
- `test_anticipated_news_shocks_forward_guidance_at_zlb`
- `test_realized_spells_and_expected_duration_tracking`

Cross-language parity & performance receipts live in [`benchmarks/results.json`](../benchmarks/results.json) and are regenerated on every `./scripts/verify.sh` run.
