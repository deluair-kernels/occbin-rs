//! Canonical macroeconomic DSGE models with occasionally binding constraints:
//!
//! 1. `nk_zlb()` — Canonical 3-equation New Keynesian model with Zero Lower Bound (1 constraint, `n = 6, k = 3`),
//!    following Galí (2015) and Guerrieri & Iacoviello (2015 JME, Section 2).
//! 2. `nk_collateral_zlb()` — 2-constraint New Keynesian + Housing Collateral Constraint + ZLB model
//!    (2 constraints, 4 regimes `00/10/01/11`, `n = 12, k = 4`), following Guerrieri & Iacoviello (2015 Section 3, 2017 JME).
//! 3. `medium_scale_nk_dnwr_zlb()` — 20-variable Smets-Wouters-style NK model with ZLB + Downward Nominal Wage Rigidity
//!    (2 constraints, 4 regimes, `n = 20, k = 5`) for realistic central-bank-scale benchmarking.

use crate::linalg::ColMat;
use crate::model::{Constraint, LinearCondition, OccBinModel, RegimeMatrices};

/// Build the canonical 3-equation New Keynesian model with Zero Lower Bound (1 constraint).
///
/// Variables (`n = 6`, quarterly deviations from steady state):
/// - `0: y`     — output gap
/// - `1: pi`    — quarterly inflation
/// - `2: r`     — nominal policy rate (deviation from steady state `r_ss`)
/// - `3: r_not` — notional Taylor-rule interest rate
/// - `4: rn`    — natural real interest rate shock process (AR(1))
/// - `5: u`     — cost-push shock process (AR(1))
///
/// Shocks (`k = 3`):
/// - `0: eps_rn` — natural rate / demand shock
/// - `1: eps_u`  — cost-push shock
/// - `2: eps_m`  — monetary policy shock
///
/// Calibration: `beta = 0.99`, `sigma = 1.0`, `kappa = 0.10`, `rho_r = 0.70`,
/// `phi_pi = 1.50`, `phi_y = 0.125`, `rho_rn = 0.85`, `rho_u = 0.50`, `r_min = -0.01`
/// (corresponding to 4% annualized steady-state nominal rate -> ZLB at `-1.0%` quarterly deviation).
pub fn nk_zlb() -> OccBinModel {
    let n = 6;
    let k = 3;
    let beta = 0.99;
    let inv_sigma = 1.0;
    let kappa = 0.10;
    let rho_r = 0.70;
    let phi_pi = 1.50;
    let phi_y = 0.125;
    let rho_rn = 0.85;
    let rho_u = 0.50;
    let r_min = -0.01; // -1% quarterly = 0% nominal floor when r_ss = +1%/qtr

    // Structural equations in form: A E_t[x_{t+1}] + B x_t + C x_{t-1} + D + E eps_t = 0
    // Eq 0 (IS curve):        y_t - E_t[y_{t+1}] + inv_sigma * (r_t - E_t[pi_{t+1}] - rn_t) = 0
    // Eq 1 (NKPC):            pi_t - beta * E_t[pi_{t+1}] - kappa * y_t - u_t = 0
    // Eq 2 (Notional Taylor): r_not_t - rho_r * r_{t-1} - (1-rho_r)*(phi_pi*pi_t + phi_y*y_t) - eps_m = 0
    // Eq 3 (Policy rate):
    //   Regime 0 (free):      r_t - r_not_t = 0
    //   Regime 1 (ZLB):       r_t - r_min = 0  (so D[3] = -r_min)
    // Eq 4 (Natural rate):    rn_t - rho_rn * rn_{t-1} - eps_rn = 0
    // Eq 5 (Cost-push):       u_t - rho_u * u_{t-1} - eps_u = 0

    let build_regime = |zlb_binds: bool| -> RegimeMatrices {
        let mut a = ColMat::zeros(n, n);
        let mut b = ColMat::zeros(n, n);
        let mut c = ColMat::zeros(n, n);
        let mut d = vec![0.0; n];
        let mut e = ColMat::zeros(n, k);

        // Eq 0: IS
        b.set(0, 0, 1.0);
        a.set(0, 0, -1.0);
        b.set(0, 2, inv_sigma);
        a.set(0, 1, -inv_sigma);
        b.set(0, 4, -inv_sigma);

        // Eq 1: NKPC
        b.set(1, 1, 1.0);
        a.set(1, 1, -beta);
        b.set(1, 0, -kappa);
        b.set(1, 5, -1.0);

        // Eq 2: Notional Taylor rule
        b.set(2, 3, 1.0);
        c.set(2, 2, -rho_r);
        b.set(2, 1, -(1.0 - rho_r) * phi_pi);
        b.set(2, 0, -(1.0 - rho_r) * phi_y);
        e.set(2, 2, -1.0);

        // Eq 3: Actual policy rate
        if !zlb_binds {
            b.set(3, 2, 1.0);
            b.set(3, 3, -1.0);
        } else {
            b.set(3, 2, 1.0);
            d[3] = -r_min;
        }

        // Eq 4: rn_t = rho_rn * rn_{t-1} + eps_rn
        b.set(4, 4, 1.0);
        c.set(4, 4, -rho_rn);
        e.set(4, 0, -1.0);

        // Eq 5: u_t = rho_u * u_{t-1} + eps_u
        b.set(5, 5, 1.0);
        c.set(5, 5, -rho_u);
        e.set(5, 1, -1.0);

        RegimeMatrices::new(a, b, c, d, e)
    };

    let regimes = vec![build_regime(false), build_regime(true)];
    let constraints = vec![Constraint {
        name: "ZLB".to_string(),
        bind: LinearCondition::var_lt(2, r_min),
        relax: LinearCondition::var_gt(3, r_min),
    }];

    OccBinModel::new(
        "nk_zlb",
        vec![
            "y".into(),
            "pi".into(),
            "r".into(),
            "r_not".into(),
            "rn".into(),
            "u".into(),
        ],
        vec!["eps_rn".into(), "eps_u".into(), "eps_m".into()],
        regimes,
        constraints,
    )
    .expect("canonical nk_zlb model must satisfy Blanchard-Kahn conditions")
}

/// Build a 2-constraint New Keynesian + Housing Collateral Constraint + ZLB model
/// (4 regimes: `00` normal, `10` ZLB only, `01` collateral constraint only, `11` both bind).
///
/// Inspired by Guerrieri & Iacoviello (2015 Section 3, 2017 JME).
///
/// Variables (`n = 12`):
/// - `0: y`       — output gap
/// - `1: c`       — borrower consumption
/// - `2: h`       — housing demand
/// - `3: q`       — real house price
/// - `4: b`       — household real borrowing
/// - `5: lam`     — collateral constraint shadow multiplier (`>= 0`)
/// - `6: pi`      — inflation
/// - `7: r`       — nominal policy rate
/// - `8: r_not`   — notional Taylor-rule rate
/// - `9: a_d`     — aggregate demand / preference shock
/// - `10: j_h`    — housing preference shock
/// - `11: m_ltv`  — credit / LTV shock
///
/// Shocks (`k = 4`): `eps_d`, `eps_h`, `eps_m`, `eps_i`.
pub fn nk_collateral_zlb() -> OccBinModel {
    let n = 12;
    let k = 4;

    let beta = 0.99;
    let beta_b = 0.96;
    let kappa = 0.08;
    let rho_r = 0.72;
    let phi_pi = 1.60;
    let phi_y = 0.125;
    let r_min = -0.01;
    let m_bar = 0.85; // steady-state LTV sensitivity
    let b_cap_offset = 0.02; // collateral headroom above steady state before constraint binds

    let build_regime = |zlb: bool, coll: bool| -> RegimeMatrices {
        let mut a = ColMat::zeros(n, n);
        let mut b = ColMat::zeros(n, n);
        let mut c = ColMat::zeros(n, n);
        let mut d = vec![0.0; n];
        let mut e = ColMat::zeros(n, k);

        // Eq 0: Output / aggregate demand linking consumption, housing wealth, and interest rate:
        // y_t - 0.75 c_t - 0.25 h_t - a_d_t = 0
        b.set(0, 0, 1.0);
        b.set(0, 1, -0.75);
        b.set(0, 2, -0.25);
        b.set(0, 9, -1.0);

        // Eq 1: Borrower Euler equation with collateral multiplier `lam`:
        // c_t - E_t[c_{t+1}] + 0.80 * (r_t - E_t[pi_{t+1}]) + 0.35 * lam_t - 0.50 * a_d_t = 0
        b.set(1, 1, 1.0);
        a.set(1, 1, -1.0);
        b.set(1, 7, 0.80);
        a.set(1, 6, -0.80);
        b.set(1, 5, 0.35);
        b.set(1, 9, -0.50);

        // Eq 2: Housing demand Euler equation:
        // q_t - beta_b * E_t[q_{t+1}] - 0.12 * j_h_t + 0.10 * h_t - 0.15 * c_t - 0.20 * lam_t = 0
        b.set(2, 3, 1.0);
        a.set(2, 3, -beta_b);
        b.set(2, 10, -0.12);
        b.set(2, 2, 0.10);
        b.set(2, 1, -0.15);
        b.set(2, 5, -0.20);

        // Eq 3: Housing supply / accumulation:
        // h_t - 0.80 * h_{t-1} - 0.22 * q_t = 0
        b.set(3, 2, 1.0);
        c.set(3, 2, -0.80);
        b.set(3, 3, -0.22);

        // Eq 4: Borrowing evolution (flow of funds / credit demand):
        // b_t - 0.78 * b_{t-1} - 0.45 * c_t + 0.35 * y_t - 0.25 * q_t - 0.30 * m_ltv_t + 0.40 * lam_t = 0
        b.set(4, 4, 1.0);
        c.set(4, 4, -0.78);
        b.set(4, 1, -0.45);
        b.set(4, 0, 0.35);
        b.set(4, 3, -0.25);
        b.set(4, 11, -0.30);
        b.set(4, 5, 0.40);

        // Eq 5: Collateral constraint complementarity (Constraint 2):
        if !coll {
            // Relaxed: shadow multiplier lam_t = 0
            b.set(5, 5, 1.0);
        } else {
            // Binding: b_t = m_bar * q_t + 0.50 * h_t + m_ltv_t + b_cap_offset
            b.set(5, 4, 1.0);
            b.set(5, 3, -m_bar);
            b.set(5, 2, -0.50);
            b.set(5, 11, -1.0);
            d[5] = -b_cap_offset;
        }

        // Eq 6: NKPC: pi_t - beta * E_t[pi_{t+1}] - kappa * y_t = 0
        b.set(6, 6, 1.0);
        a.set(6, 6, -beta);
        b.set(6, 0, -kappa);

        // Eq 7: Notional Taylor rule
        b.set(7, 8, 1.0);
        c.set(7, 7, -rho_r);
        b.set(7, 6, -(1.0 - rho_r) * phi_pi);
        b.set(7, 0, -(1.0 - rho_r) * phi_y);
        e.set(7, 3, -1.0);

        // Eq 8: Actual policy rate (Constraint 1: ZLB)
        if !zlb {
            b.set(8, 7, 1.0);
            b.set(8, 8, -1.0);
        } else {
            b.set(8, 7, 1.0);
            d[8] = -r_min;
        }

        // Eq 9: a_d_t = 0.85 * a_d_{t-1} + eps_d
        b.set(9, 9, 1.0);
        c.set(9, 9, -0.85);
        e.set(9, 0, -1.0);

        // Eq 10: j_h_t = 0.82 * j_h_{t-1} + eps_h
        b.set(10, 10, 1.0);
        c.set(10, 10, -0.82);
        e.set(10, 1, -1.0);

        // Eq 11: m_ltv_t = 0.80 * m_ltv_{t-1} + eps_m
        b.set(11, 11, 1.0);
        c.set(11, 11, -0.80);
        e.set(11, 2, -1.0);

        RegimeMatrices::new(a, b, c, d, e)
    };

    // Bitmask order: 0=(0,0), 1=(ZLB,0), 2=(0,Coll), 3=(ZLB,Coll)
    let regimes = vec![
        build_regime(false, false),
        build_regime(true, false),
        build_regime(false, true),
        build_regime(true, true),
    ];

    // Constraint 1 (bit 0): ZLB
    let c_zlb = Constraint {
        name: "ZLB".to_string(),
        bind: LinearCondition::var_lt(7, r_min),
        relax: LinearCondition::var_gt(8, r_min),
    };

    // Constraint 2 (bit 1): Collateral limit
    // Bind when b_t > m_bar * q_t + 0.50 * h_t + m_ltv_t + b_cap_offset
    // Relax when shadow multiplier lam_t < 0
    let c_coll = Constraint {
        name: "Collateral".to_string(),
        bind: LinearCondition {
            curr_terms: vec![(4, 1.0), (3, -m_bar), (2, -0.50), (11, -1.0)],
            lag_terms: Vec::new(),
            shock_terms: Vec::new(),
            offset: -b_cap_offset,
            op: crate::model::Inequality::GreaterThan,
            tol: 1e-12,
        },
        relax: LinearCondition::var_lt(5, 0.0),
    };

    OccBinModel::new(
        "nk_collateral_zlb",
        vec![
            "y".into(),
            "c".into(),
            "h".into(),
            "q".into(),
            "b".into(),
            "lam".into(),
            "pi".into(),
            "r".into(),
            "r_not".into(),
            "a_d".into(),
            "j_h".into(),
            "m_ltv".into(),
        ],
        vec![
            "eps_d".into(),
            "eps_h".into(),
            "eps_m".into(),
            "eps_i".into(),
        ],
        regimes,
        vec![c_zlb, c_coll],
    )
    .expect("nk_collateral_zlb must satisfy Blanchard-Kahn conditions")
}

/// Build a medium-scale 20-variable New Keynesian model with ZLB + Downward Nominal Wage Rigidity
/// (2 constraints, 4 regimes, `n = 20, k = 5`), matching central-bank medium-scale DSGE dimensions
/// (habit consumption, investment adjustment costs, capital accumulation, capacity utilization,
/// sticky prices, sticky wages + DNWR floor, Taylor rule + ZLB, 5 persistent AR(1) shocks).
pub fn medium_scale_nk_dnwr_zlb() -> OccBinModel {
    let n = 20;
    let k = 5;

    // Variables:
    //  0: y       output
    //  1: c       consumption (with habit)
    //  2: inv     investment (with adjustment costs)
    //  3: k_cap   capital stock
    //  4: q_k     Tobin's Q
    //  5: u_cap   capacity utilization
    //  6: rk      rental rate of capital
    //  7: lab     hours worked
    //  8: w       real wage
    //  9: dw_nom  nominal wage inflation (actual)
    // 10: dw_not  notional nominal wage inflation
    // 11: mc      real marginal cost
    // 12: pi      price inflation
    // 13: r       nominal policy rate
    // 14: r_not   notional policy rate
    // 15: z_tfp   TFP shock
    // 16: z_pref  demand / preference shock
    // 17: z_inv   investment efficiency shock
    // 18: z_mkp   price markup shock
    // 19: z_gov   government spending shock
    let beta = 0.99;
    let habit = 0.65;
    let delta = 0.025;
    let alpha = 0.33;
    let r_min = -0.01;
    let dw_floor = -0.005; // nominal wage cut floor (-0.5%/quarter)

    let build_regime = |zlb: bool, dnwr: bool| -> RegimeMatrices {
        let mut a = ColMat::zeros(n, n);
        let mut b = ColMat::zeros(n, n);
        let mut c = ColMat::zeros(n, n);
        let mut d = vec![0.0; n];
        let mut e = ColMat::zeros(n, k);

        // Eq 0: Resource constraint: y_t = 0.60 c_t + 0.20 inv_t + 0.20 z_gov_t
        b.set(0, 0, 1.0);
        b.set(0, 1, -0.60);
        b.set(0, 2, -0.20);
        b.set(0, 19, -0.20);

        // Eq 1: Consumption Euler with habit:
        // c_t = (habit/(1+habit)) c_{t-1} + (1/(1+habit)) E_t[c_{t+1}] - ((1-habit)/(1+habit)) (r_t - E_t[pi_{t+1}] - z_pref_t)
        let c1 = habit / (1.0 + habit);
        let c2 = 1.0 / (1.0 + habit);
        let c3 = (1.0 - habit) / (1.0 + habit);
        b.set(1, 1, 1.0);
        c.set(1, 1, -c1);
        a.set(1, 1, -c2);
        b.set(1, 13, c3);
        a.set(1, 12, -c3);
        b.set(1, 16, -c3);

        // Eq 2: Investment Euler (Smets-Wouters adjustment cost):
        // inv_t = 0.45 inv_{t-1} + 0.55 E_t[inv_{t+1}] + 0.25 q_k_t + z_inv_t
        b.set(2, 2, 1.0);
        c.set(2, 2, -0.45);
        a.set(2, 2, -0.55);
        b.set(2, 4, -0.25);
        b.set(2, 17, -1.0);

        // Eq 3: Capital accumulation: k_t = (1-delta) k_{t-1} + delta inv_t + 0.02 z_inv_t
        b.set(3, 3, 1.0);
        c.set(3, 3, -(1.0 - delta));
        b.set(3, 2, -delta);
        b.set(3, 17, -0.02);

        // Eq 4: Tobin's Q arbitrage:
        // q_k_t = -(r_t - E_t[pi_{t+1}]) + 0.035 E_t[rk_{t+1}] + (1 - 0.035) E_t[q_k_{t+1}]
        b.set(4, 4, 1.0);
        b.set(4, 13, 1.0);
        a.set(4, 12, -1.0);
        a.set(4, 6, -0.035);
        a.set(4, 4, -(1.0 - 0.035));

        // Eq 5: Capacity utilization: u_cap_t = 0.60 rk_t
        b.set(5, 5, 1.0);
        b.set(5, 6, -0.60);

        // Eq 6: Production function: y_t = z_tfp_t + alpha (k_{t-1} + u_cap_t) + (1-alpha) lab_t
        b.set(6, 0, 1.0);
        b.set(6, 15, -1.0);
        c.set(6, 3, -alpha);
        b.set(6, 5, -alpha);
        b.set(6, 7, -(1.0 - alpha));

        // Eq 7: Capital-labor ratio / rental rate: rk_t = w_t + lab_t - k_{t-1} - u_cap_t
        b.set(7, 6, 1.0);
        b.set(7, 8, -1.0);
        b.set(7, 7, -1.0);
        c.set(7, 3, 1.0);
        b.set(7, 5, 1.0);

        // Eq 8: Real marginal cost: mc_t = alpha rk_t + (1-alpha) w_t - z_tfp_t
        b.set(8, 11, 1.0);
        b.set(8, 6, -alpha);
        b.set(8, 8, -(1.0 - alpha));
        b.set(8, 15, 1.0);

        // Eq 9: Hybrid NKPC: pi_t = 0.20 pi_{t-1} + 0.79 E_t[pi_{t+1}] + 0.06 mc_t + z_mkp_t
        b.set(9, 12, 1.0);
        c.set(9, 12, -0.20);
        a.set(9, 12, -0.79);
        b.set(9, 11, -0.06);
        b.set(9, 18, -1.0);

        // Eq 10: Notional nominal wage Phillips curve:
        // dw_not_t = beta E_t[dw_nom_{t+1}] + 0.05 (1.5 lab_t + c_t - w_t) + 0.25 pi_{t-1}
        b.set(10, 10, 1.0);
        a.set(10, 9, -beta);
        b.set(10, 7, -0.075);
        b.set(10, 1, -0.05);
        b.set(10, 8, 0.05);
        c.set(10, 12, -0.25);

        // Eq 11: Actual nominal wage inflation (Constraint 2: DNWR)
        if !dnwr {
            b.set(11, 9, 1.0);
            b.set(11, 10, -1.0);
        } else {
            b.set(11, 9, 1.0);
            d[11] = -dw_floor;
        }

        // Eq 12: Real wage identity: w_t - w_{t-1} = dw_nom_t - pi_t
        b.set(12, 8, 1.0);
        c.set(12, 8, -1.0);
        b.set(12, 9, -1.0);
        b.set(12, 12, 1.0);

        // Eq 13: Notional Taylor rule:
        // r_not_t = 0.78 r_{t-1} + 0.22 (1.75 pi_t + 0.15 y_t)
        b.set(13, 14, 1.0);
        c.set(13, 13, -0.78);
        b.set(13, 12, -0.22 * 1.75);
        b.set(13, 0, -0.22 * 0.15);

        // Eq 14: Actual policy rate (Constraint 1: ZLB)
        if !zlb {
            b.set(14, 13, 1.0);
            b.set(14, 14, -1.0);
        } else {
            b.set(14, 13, 1.0);
            d[14] = -r_min;
        }

        // Eq 15..19: Five AR(1) structural shock processes
        let rhos = [0.92, 0.85, 0.80, 0.65, 0.88];
        for s in 0..5 {
            let v = 15 + s;
            b.set(v, v, 1.0);
            c.set(v, v, -rhos[s]);
            e.set(v, s, -1.0);
        }

        RegimeMatrices::new(a, b, c, d, e)
    };

    let regimes = vec![
        build_regime(false, false),
        build_regime(true, false),
        build_regime(false, true),
        build_regime(true, true),
    ];

    let constraints = vec![
        Constraint {
            name: "ZLB".to_string(),
            bind: LinearCondition::var_lt(13, r_min),
            relax: LinearCondition::var_gt(14, r_min),
        },
        Constraint {
            name: "DNWR".to_string(),
            bind: LinearCondition::var_lt(9, dw_floor),
            relax: LinearCondition::var_gt(10, dw_floor),
        },
    ];

    OccBinModel::new(
        "medium_scale_nk_dnwr_zlb",
        vec![
            "y".into(),
            "c".into(),
            "inv".into(),
            "k_cap".into(),
            "q_k".into(),
            "u_cap".into(),
            "rk".into(),
            "lab".into(),
            "w".into(),
            "dw_nom".into(),
            "dw_not".into(),
            "mc".into(),
            "pi".into(),
            "r".into(),
            "r_not".into(),
            "z_tfp".into(),
            "z_pref".into(),
            "z_inv".into(),
            "z_mkp".into(),
            "z_gov".into(),
        ],
        vec![
            "eps_tfp".into(),
            "eps_pref".into(),
            "eps_inv".into(),
            "eps_mkp".into(),
            "eps_gov".into(),
        ],
        regimes,
        constraints,
    )
    .expect("medium_scale_nk_dnwr_zlb must satisfy Blanchard-Kahn conditions")
}
