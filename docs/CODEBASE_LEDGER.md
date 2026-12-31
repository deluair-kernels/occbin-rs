# occbin-rs implementation ledger

## Solver conventions

| Source under `crates/occbin-core/src` | Responsibility |
|---|---|
| `model.rs`, `models.rs` | Regime matrices, affine conditions with current, lagged and shock terms, three calibrated examples |
| `lre.rs` | Cyclic reduction, shifted polynomial retry, residual and spectral checks |
| `linalg.rs` | Column-major storage, NEON vector updates, partial-pivot LU, four-column solves, Cholesky, Lyapunov doubling and eigenvalues |
| `solver.rs` | Regime iteration, anticipated news, duration metadata, serial and scoped batch simulation |
| `irf.rs`, `decomp.rs` | State-dependent and generalized responses, fixed-rule additive decomposition and endogenous counterfactuals |
| `filter.rs` | Exact inversion, one-step-back regime verification, Joseph covariance update and adjoint smoother |
| `empirical.rs` | CSV/JSON observation mapping, NK calibration and descriptive policy regression |

Each regime supplies A, B, C, D and E for `A E_t[x(t+1)] + B x(t) + C x(t-1) + D + E eps(t) = 0`. Center the reference regime so that D is zero. Set bit zero for the first constraint, bit one for the second. The built-in collateral limit uses contemporaneous house prices in both the trigger and binding equation. Earlier versions mixed current and expected prices, allowing failed regime iteration on the original seed-7 path.

The reference solution solves `A P² + B P + C = 0` and `(B + A P) Q = -E`. Both P and the forward matrix must have spectral radius below one. Terminal rules use the reference solution. Recursion extends to the last binding date or last nonzero future news date. The current innovation is supplied separately. A binding terminal date requires a longer horizon. Verification checks the full path, including the free tail.

`OccBinWorkspace` stores separate arrays of rules, intercepts, active columns and masks. Sparse solves skip exact zero columns. ARM64 has register accumulators for the 6, 12 and 20 row cases. The flat API uses prior output slices for the next state. `try_simulate_piecewise_flat_into` stops at the first failed quarter. `simulate_piecewise` retains diagnostic statuses, so check `check_convergence()` before using its output. The convenience flat wrapper, IRFs and counterfactual helpers panic on failed paths. `simulate_batch_into` partitions independent histories into contiguous blocks with one workspace per scoped worker and deterministic output order.

Realized spells are zero-based with inclusive endpoints. Expected first and last dates start at one. Total expected binding quarters count disjoint spells separately from free gaps. GIRFs round odd draw counts up to complete antithetic pairs and compute Monte Carlo errors across pair means with Welford updates. One pair gives an undefined standard error.

## Likelihood and decomposition

The full and likelihood-only inversion APIs share a solver. Both require zero measurement variance, complete square observations and an invertible HQ. The Jacobian contribution is −log|det HQ|. A singular warm guess can restart at the free path. For one constraint the optional fallback searches contiguous spells across feasible start dates up to the duration cap. It does not enumerate arbitrary disjoint paths or guarantee uniqueness.

The PKF verifies each candidate using the updated previous state and current structural shock. It returns a period error on a cycle or exhausted iteration cap. The filter validates covariance dimensions, finiteness, symmetry and positive semidefiniteness. Cholesky is the primary innovation solve. Small or failed pivots trigger SVD with a relative cutoff of 64 times machine epsilon times dimension. The log density uses numerical rank and a pseudo-determinant. Compare such densities only under a common support convention. Inconsistent observations outside the supported subspace fail. No implicit diagonal ridge is applied.

The adjoint smoother reuses matrix and vector scratch storage and never inverts the predicted state covariance. Per-period filter caches, returned histories and singular fallback factorizations still allocate. Optional refinement reruns a fixed-rule filter after solving at smoothed states and shocks. The original filtering likelihood remains in the first return value. The second describes the final smoothing pass. The additive decomposition holds the smoothed rules fixed. Standalone and leave-one-out paths re-solve regimes and need not sum to the baseline.

## Empirical inference

`occbin history` reads the schema and units in the [manifest](../data/MANIFEST.md). The calibrated NK model is fixed for this CLI command. Library callers can supply other models and observation specifications. `occbin policy` fits a separate descriptive regression in percentage points. The regressors are an intercept, lagged rate, gap and inflation. Complete-case selection preserves calendar distance in HAC lag weights. The SVD rejects rank-deficient designs. Leverage-one rows and singular cluster adjustments are errors.

- HC0 uses squared residuals. HC1 scales by n/(n−p). HC2 and HC3 divide by one minus leverage raised to powers one and two.
- HAC uses Bartlett weights through the specified lag without a degrees-of-freedom multiplier.
- Calendar-year CRV1 scales the cluster sum by G/(G−1) times (n−1)/(n−p). CRV2 assumes identity working covariance and applies the inverse square root of each residual projection block. CRV3 uses its inverse and the (G−1)/G multiplier.
- Wild bootstrap standard errors use the sample standard deviation of fixed-design coefficient updates with one Rademacher multiplier per year per draw. Defaults are 999 draws and seed 7. These are regression uncertainties, with no structural parameter estimation.

## Local verification and reproducibility

`scripts/verify.sh` checks tracked artifacts, formatting, locked release tests, demo commands, real CSV and JSON equivalence, bad inputs, native Clang builds and independent numerical parity. `crates/occbin-core/tests/history.rs` covers the observed 2009 forecast restart, duplicate and missing observations, failed paths, collateral complementarity, inference and antithetic errors. Original structural tests remain in `lib.rs`.

`crates/occbin-cli/src/bin/bench.rs` prepares temporary model fixtures, runs both Rust solver modes and compares scoped output to serial output. `benchmarks/reference.c`, `filter.c`, `reference.R` and `check.py` implement the comparison kernels. The C loader is for trusted fixtures with fixed size limits. The reference filters target this complete panel only. The R and Python reference simulators are used on paths that converge without cycle recovery. Reference clocks exclude parsing and serialization. BLAS thread limits are set to one. Large temporary fixtures stay outside version control.

`scripts/report.py` validates medians, speedups, absolute error bounds and the [README](../README.md) tables. The default verification run writes to ignored `target/`. Explicit recording updates [results.json](../benchmarks/results.json) and regenerates the tables. Raw timings are host-specific. No external CI is configured.
