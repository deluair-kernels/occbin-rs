//! Quarterly US observations in the units of models::nk_zlb.
use crate::{ColMat, ObservationSpec};
use serde_json::Value;
use std::{error::Error, path::Path};

#[derive(Debug)]
pub struct History {
    pub quarters: Vec<String>,
    pub observations: Vec<Vec<f64>>,
}

fn number(s: &str) -> Result<f64, String> {
    let s = s.trim();
    if ["", "NA", "NaN", "N/A", ".", "null"]
        .iter()
        .any(|v| v.eq_ignore_ascii_case(s))
    {
        return Ok(f64::NAN);
    }
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("invalid number {s:?}"))
}

impl History {
    /// CSV with header or JSON array of records. Preserve fully missing dates.
    pub fn read(path: impl AsRef<Path>) -> Result<Self, Box<dyn Error>> {
        let path = path.as_ref();
        let mut history = Self {
            quarters: Vec::new(),
            observations: Vec::new(),
        };
        let mut previous = None;
        let mut append = |record: [&str; 4]| -> Result<(), String> {
            let [date, x, pi, rate] = record;
            let date = date.trim();
            let (year, q) = date.split_once('Q').ok_or("expected YYYYQn")?;
            if year.len() != 4
                || !year.bytes().all(|v| v.is_ascii_digit())
                || !matches!(q, "1" | "2" | "3" | "4")
            {
                return Err(format!("invalid quarter {date}"));
            }
            let index = year.parse::<i32>().unwrap() * 4 + q.parse::<i32>().unwrap();
            if previous.is_some_and(|v| v + 1 != index) {
                return Err(format!(
                    "nonconsecutive quarter {date}, insert explicit missing rows"
                ));
            }
            previous = Some(index);
            let parse = |s| number(s).map_err(|e| format!("{date} {e}"));
            history.quarters.push(date.into());
            history.observations.push(vec![
                parse(x)? / 100.,
                parse(pi)? / 100.,
                (parse(rate)? - 4.) / 400.,
            ]);
            Ok(())
        };
        let fields = ["quarter", "x", "pi", "FEDFUNDS"];
        match path.extension().and_then(|s| s.to_str()) {
            Some("csv") => {
                let mut reader = csv::ReaderBuilder::new()
                    .trim(csv::Trim::All)
                    .from_path(path)?;
                let headers = reader.headers()?;
                let mut indices = [0; 4];
                for (i, key) in fields.iter().enumerate() {
                    if headers.iter().filter(|s| s == key).count() != 1 {
                        return Err(format!("expected one {key} column").into());
                    }
                    indices[i] = headers.iter().position(|s| s == *key).unwrap();
                }
                for row in reader.records() {
                    let row = row?;
                    append(indices.map(|i| &row[i]))?;
                }
            }
            Some("json") => {
                let records: Vec<Value> = serde_json::from_slice(&std::fs::read(path)?)?;
                for row in records {
                    for key in fields {
                        if row.get(key).is_none() {
                            return Err(
                                format!("missing field {key}, use null for missing data").into()
                            );
                        }
                    }
                    let values = fields.map(|k| match &row[k] {
                        Value::String(s) => s.clone(),
                        v => v.to_string(),
                    });
                    append(values.each_ref().map(String::as_str))?;
                }
            }
            _ => return Err("expected .csv or .json".into()),
        }
        if history.quarters.is_empty() {
            return Err("empty history".into());
        }
        Ok(history)
    }
}

/// Observe actual rate, never substitute it for the shadow rate.
pub fn nk_observation(noisy: bool) -> ObservationSpec {
    let mut h = ColMat::zeros(3, 6);
    let mut sigma = ColMat::zeros(3, 3);
    let mut r = ColMat::zeros(3, 3);
    for i in 0..3 {
        h.set(i, i, 1.);
        sigma.set(i, i, [1e-4, 2.5e-5, 2.5e-5][i]);
        if noisy {
            r.set(i, i, [1e-6, 1e-6, 1e-7][i]);
        }
    }
    ObservationSpec::new(h, vec![0.; 3], sigma, r)
}

/// Descriptive quarterly policy regression in percentage points. Coefficients
/// and standard errors are ordered as intercept, lagged rate, gap, inflation.
#[derive(Debug)]
pub struct PolicyFit {
    pub coefficients: Vec<f64>,
    pub se: std::collections::BTreeMap<&'static str, Vec<f64>>,
    pub observations: usize,
    pub clusters: usize,
    pub rank: usize,
    pub max_leverage: f64,
}

/// Complete cases only. Keep calendar spacing for HAC. Reject unidentified
/// coefficients and leverage-one clusters instead of reporting spurious SEs.
pub fn policy_fit(
    panel: &History,
    lags: usize,
    draws: usize,
    seed: u64,
) -> Result<PolicyFit, &'static str> {
    use nalgebra::{DMatrix, DVector};
    use std::collections::BTreeMap;
    let y = &panel.observations;
    if draws < 2
        || lags >= y.len()
        || panel.quarters.len() != y.len()
        || y.iter().any(|r| r.len() != 3)
    {
        return Err("check dimensions, HAC lag and bootstrap draws");
    }
    let mut rows = Vec::new();
    let mut response = Vec::new();
    let mut groups = BTreeMap::<&str, Vec<usize>>::new();
    let mut time = Vec::new();
    for t in 1..y.len() {
        if y[t].iter().all(|v| v.is_finite()) && y[t - 1][2].is_finite() {
            let year = panel.quarters[t].get(..4).ok_or("invalid date")?;
            groups.entry(year).or_default().push(time.len());
            time.push(t);
            rows.extend([1., y[t - 1][2] * 100., y[t][0] * 100., y[t][1] * 100.]);
            response.push(100. * y[t][2]);
        }
    }
    let n = time.len();
    let g = groups.len();
    if n <= 4 || g < 2 {
        return Err("insufficient usable observations or years");
    }
    let x = DMatrix::from_row_slice(n, 4, &rows);
    let y = DVector::from_vec(response);
    let svd = x.clone().svd(true, true);
    let tol = f64::EPSILON * n as f64 * svd.singular_values.max();
    let rank = svd.singular_values.iter().filter(|&&s| s > tol).count();
    if rank < 4 {
        return Err("rank deficient policy regression");
    }
    let pinv = svd.pseudo_inverse(tol)?;
    let beta = &pinv * &y;
    let residual = y - &x * &beta;
    // Column t of X+ times residual t is the OLS influence contribution.
    let mut influence = pinv.clone();
    let mut hc = [[0.; 4]; 4];
    let mut max_leverage = 0.0_f64;
    for t in 0..n {
        let h = (x.row(t) * pinv.column(t))[0];
        max_leverage = max_leverage.max(h);
        if h >= 1. - 1e-12 {
            return Err("unit leverage");
        }
        influence.column_mut(t).scale_mut(residual[t]);
        for j in 0..4 {
            let v = influence[(j, t)].powi(2);
            hc[0][j] += v;
            hc[1][j] += v * n as f64 / (n - 4) as f64;
            hc[2][j] += v / (1. - h);
            hc[3][j] += v / (1. - h).powi(2);
        }
    }
    let mut hac = hc[0];
    for t in 0..n {
        for u in (0..t).rev() {
            let distance = time[t] - time[u];
            if distance > lags {
                break;
            }
            let weight = 1. - distance as f64 / (lags + 1) as f64;
            for j in 0..4 {
                hac[j] += 2. * weight * influence[(j, t)] * influence[(j, u)];
            }
        }
    }
    let mut cluster = [[0.; 4]; 3];
    let mut scores = Vec::new();
    let correction = g as f64 / (g - 1) as f64 * (n - 1) as f64 / (n - 4) as f64;
    for index in groups.values() {
        let p = pinv.select_columns(index);
        let e = residual.select_rows(index);
        let projection = x.select_rows(index) * &p;
        let eig = (DMatrix::identity(index.len(), index.len()) - projection).symmetric_eigen();
        if eig.eigenvalues.min() <= 1e-12 {
            return Err("singular cluster leverage adjustment");
        }
        let u = eig.eigenvectors;
        let adjust = |power: f64| {
            &p * &u
                * DMatrix::from_diagonal(&eig.eigenvalues.map(|v| v.powf(power)))
                * u.transpose()
                * &e
        };
        let score = &p * &e;
        let cr2 = adjust(-0.5);
        let cr3 = adjust(-1.);
        for j in 0..4 {
            cluster[0][j] += score[j].powi(2) * correction;
            cluster[1][j] += cr2[j].powi(2);
            cluster[2][j] += cr3[j].powi(2) * (g - 1) as f64 / g as f64;
        }
        scores.push(score);
    }
    // Wild cluster bootstrap. Fixed design makes X+ times signed residuals
    // exactly the coefficient change of each refit.
    let mut rng = crate::Rng::seed_from_u64(seed);
    let mut mean = [0.; 4];
    let mut bootstrap = [0.; 4];
    for b in 1..=draws {
        let mut delta = [0.; 4];
        for score in &scores {
            let sign = if rng.next_u64() & 1 == 1 { 1. } else { -1. };
            for j in 0..4 {
                delta[j] += sign * score[j];
            }
        }
        for j in 0..4 {
            let d = delta[j] - mean[j];
            mean[j] += d / b as f64;
            bootstrap[j] += d * (delta[j] - mean[j]) / (draws - 1) as f64;
        }
    }
    let names = [
        "HC0",
        "HC1",
        "HC2",
        "HC3",
        "CRV1",
        "CRV2",
        "CRV3",
        "HAC",
        "wild_cluster",
    ];
    let se = names
        .into_iter()
        .zip(hc.into_iter().chain(cluster).chain([hac, bootstrap]))
        .map(|(name, var)| (name, var.map(|v| v.max(0.).sqrt()).to_vec()))
        .collect();
    Ok(PolicyFit {
        coefficients: beta.as_slice().to_vec(),
        se,
        observations: n,
        clusters: g,
        rank,
        max_leverage,
    })
}
