# occbin-rs

Rust tools for solving and filtering piecewise-linear DSGE models with one or two occasionally binding constraints. The library exposes regime matrices, affine bind and relax conditions, and decision rules. The CLI includes calibrated New Keynesian examples with a policy floor, a collateral limit and downward nominal wage rigidity.

## Run the US history

```sh
cargo build --locked --release
bin=target/release/occbin
$bin history --input data/us_nk_dsge.csv --mode pkf > target/history.json
$bin history --input data/us_nk_dsge.csv --mode inversion > target/inverted.json
$bin policy --input data/us_nk_dsge.csv --lags 4 --draws 999 --seed 7
$bin irf --model nk_zlb --shock 0 --size -0.025 --horizon 20
$bin sim --model nk_collateral_zlb --periods 60 --seed 7
```

The [staged panel](data/MANIFEST.md) covers 1984Q1 through 2026Q3. `history` and `policy` accept CSV with a header or a JSON array of records. Supply consecutive `quarter` labels in YYYYQn format, `x` and `pi` in quarterly percentage points, and `FEDFUNDS` in annual percent. Extra columns are ignored. For a missing quarter include the date and explicit missing observations. The reader accepts blanks, NA, N/A, NaN, a dot and JSON null.

The observation vector is (x/100, pi/100, (FEDFUNDS − 4)/400). The third component measures the actual policy rate relative to the calibrated 4% annual steady state. The model floor is −0.01 per quarter. Both filters use independent shock standard deviations of 0.01, 0.005 and 0.005.

- `pkf` uses the reference stationary prior and diagonal measurement variances of 1e−6, 1e−6 and 1e−7. Missing observations are omitted from each update. An entirely missing row advances the prediction with zero log likelihood contribution. A singular innovation covariance invokes an SVD and a density on its supported subspace. Contradictory duplicate measurements fail.
- `inversion` starts at zero with exact measurements. It requires three complete observations and an invertible observation Jacobian. If a shifted forecast pins a rate that is now above the floor, inversion retries from a free path. A genuinely pinned observation can prevent identification. Use PKF with a suitable measurement specification in that case.
- Each JSON row includes the state, shocks, log likelihood contribution, rank, current mask, expected total binding quarters and output contributions in the order initial condition, regime intercept, demand, cost push, monetary policy. The decomposition conditions on the fitted rules. Re-solving after removing a shock can change those rules.

## US findings and same-host benchmarks

<!-- measured -->
The federal funds rate averaged 0.25% or less in **36 of 171 quarters**. The PKF selected 0 realized spells at the exact zero floor. A low observed rate and a binding model constraint are distinct events.

| Quarter | Supplied gap (%) | Centered inflation (pp) | Funds rate (% annual) | Smoothed gap (%) | Demand contribution (pp) |
|---|---:|---:|---:|---:|---:|
| 2009Q2 | -2.7787 | -0.7650 | 0.1800 | -2.7784 | -5.5003 |
| 2020Q2 | -8.9387 | -0.9976 | 0.0600 | -8.9283 | -19.2664 |
| 2026Q3 | -0.0633 | -0.1009 | 3.6700 | -0.0655 | -0.0622 |

Contributions can exceed the total when other components offset them. Maximum additive reconstruction error was 7.11e-17. The inversion and PKF log likelihoods were 1808.328057 and 1807.492731 under their different priors and measurement assumptions.

The descriptive policy regression uses 170 complete quarters and 43 calendar years. The dependent variable is the quarterly rate deviation in percentage points. Standard errors below apply to this regression only.

| Term | OLS | HC3 | CRV3 | HAC (4) | Wild cluster |
|---|---:|---:|---:|---:|---:|
| constant | -0.01298 | 0.00965 | 0.01333 | 0.01332 | 0.01255 |
| lag_rate | 0.95561 | 0.01762 | 0.01498 | 0.01611 | 0.01311 |
| gap | 0.02495 | 0.00797 | 0.01009 | 0.01035 | 0.00911 |
| inflation | 0.07645 | 0.02955 | 0.04257 | 0.03899 | 0.03540 |

### Seven-run medians on Apple M4

macOS-27.3.1-arm64-arm-64bit, rustc 1.101.0, Apple clang version 21.0.0, Python 3.12.13, NumPy 2.6.0, SciPy 1.18.1, Rscript (R) version 4.6.2 (2026-10-29).

| Workload | Binding quarters | Rust ms | clang ms (speedup) | python ms (speedup) | R ms (speedup) |
|---|---:|---:|---:|---:|---:|
| NK stress | 38 | 0.0799 | 0.1180 (1.48×) | 7.1236 (89.18×) | 4.6210 (57.85×) |
| Collateral | 12 | 0.1108 | 0.2200 (1.98×) | 7.6970 (69.45×) | 4.2238 (38.11×) |
| Wage floor | 34 | 0.5260 | 0.8910 (1.69×) | 13.2688 (25.22×) | 10.1092 (19.22×) |
| 600 histories | 12908 | 40.6418 | 57.1800 (1.41×) | 3573.6556 (87.93×) | 2449.9772 (60.28×) |
| Inversion | — | 0.0743 | 0.1770 (2.38×) | 6.2755 (84.42×) | 5.8379 (78.54×) |
| PKF + PKS | — | 0.3637 | 0.4280 (1.18×) | 10.5424 (28.98×) | 9.6462 (26.52×) |

Absolute differences against Rust are shown as checksum error / largest element or likelihood error.

| Workload | Rust checksum | clang | python | R |
|---|---:|---:|---:|---:|
| NK stress | -1.2326838064 | 0.00e+00 / 0.00e+00 | 8.88e-16 / 2.78e-17 | 8.88e-16 / 2.78e-17 |
| Collateral | -0.7299517032 | 0.00e+00 / 3.47e-18 | 0.00e+00 / 1.39e-17 | 1.11e-16 / 1.39e-17 |
| Wage floor | -1.3742062175 | 1.78e-15 / 9.02e-17 | 2.00e-15 / 5.55e-17 | 4.00e-15 / 9.71e-17 |
| 600 histories | -664.7671038379 | 0.00e+00 / 0.00e+00 | 2.27e-13 / 5.55e-17 | 2.27e-13 / 5.55e-17 |
| Inversion | 1808.3280570900 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 | 0.00e+00 / 0.00e+00 |
| PKF + PKS | 1807.4927311448 | 6.82e-13 / 6.82e-13 | 6.82e-13 / 6.82e-13 | 0.00e+00 / 2.64e-16 |

The four-worker Rust batch took **11.694 ms** including thread setup. Its states and masks matched the serial run exactly. All engines produced identical simulation masks.
<!-- end measured -->

## Benchmark design

All timings are in-process. Each engine warms up for at least 50 ms plus a full run, then records seven samples. Tables report medians in milliseconds and reference time divided by single-thread Rust time. The [receipt](benchmarks/results.json) contains samples, checksums, fixture hashes, spectral checks, tool versions and parity errors. The references implement the algorithms locally in C, base R and Python with NumPy/SciPy. No Dynare or MATLAB timings were collected.

The simulation inputs are counterfactuals based on the 171 inverted demand, cost-push and monetary innovations (d, u, m). The NK case scales demand by 1.2. The collateral case uses (d, u, 2d, m) and the wage case uses (0, d, 0, u, 0). These are stress assumptions. Housing, credit and wage shocks were not estimated from separate series. The large run crosses 30 demand multipliers from 0.80 to 1.38 with 20 monetary multipliers from 0.80 to 1.18 in increments of 0.02. Each path resets to zero and solves all 171 quarters anew. This yields 102,600 scenario-quarters from 171 historical observations.

The benchmark shares structural matrices and the reference solution, independently checked with SciPy, and uses a 32-quarter foresight horizon. Rust and Clang both exploit structural zero columns. The two likelihood workloads use actual observations. File loading, fixture preparation, process launch and output comparisons are outside timers. The solver checks every simulated state, the weighted sum of flattened states with weights 1 + (index mod 17)/8, and exact regime masks. Inversion checks total likelihood. PKF/PKS checks likelihood and every smoothed state and shock. The absolute tolerance is 1e−10. Time ratios vary with host load.

## Library and limits

```rust
use occbin_core::{models, simulate_piecewise, SolverOptions};
let model = models::nk_collateral_zlb();
let mut shocks = vec![vec![0.0; model.n_shocks]; 24];
shocks[0] = vec![-0.06, -0.05, -0.08, 0.0];
let path = simulate_piecewise(&model, &vec![0.0; model.n_vars],
                              &shocks, &SolverOptions::default());
path.check_convergence().unwrap();
println!("{:?}", path.realized_spells);
```

[Implementation guide](docs/CODEBASE_LEDGER.md) covers backward recursion, filter conventions and tests. Models are supplied as centered matrices. There is no Dynare `.mod` parser, global nonlinear solution, heterogeneous-agent distribution solver or parameter estimator. The calibrated models are illustrations. The algorithm assumes zero future surprises during each solve, so it omits precautionary responses to future uncertainty. A finite horizon can miss distant episodes. Cycles and multiple fixed points are possible. The PKF likelihood is conditional on locally selected rules. Smoother refinement is bounded by a user-specified pass count and does not guarantee global consistency.

## Local verification

On Apple Silicon with Rust, Clang and Python (NumPy, SciPy, statsmodels), run `./scripts/verify.sh`. Base R runs whenever `Rscript` is on PATH. Set `PYTHON` to select the scientific environment. Verification reruns all engines into `target/results.json`, checks the committed tables and leaves tracked measurements unchanged. Use `./scripts/verify.sh --record` to refresh the receipt and tables together. No hosted CI is used.

[MIT license](LICENSE)
