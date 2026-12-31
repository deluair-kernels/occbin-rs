#!/usr/bin/env python3
"""
Python/NumPy/SciPy reference implementation & cross-implementation parity verifier
for occbin-rs.

Independently implements:
  1. LRE residual & Blanchard-Kahn eigenvalue verification (scipy.linalg.eigvals)
  2. OccBin 1- and 2-constraint guess-and-verify backward recursion (scipy.linalg.lu_factor/lu_solve)
  3. Guerrieri & Iacoviello (2017) Inversion Filter with exact -log|det(H Q_t)| Jacobian
  4. Giovannini, Pfeiffer & Ratto (2021) Piecewise-Linear Kalman Filter (PKF) + Durbin-Koopman Smoother (PKS)

Asserts exact numerical parity across Rust (SparseCols + Dense), Clang -O3 C, R and Python/SciPy,
measures 7+ run medians on the same host, and writes benchmarks/results.json.
"""

import csv
import hashlib
import json
import math
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import linalg as spla


def load_fixture(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    n = raw["n_vars"]
    k = raw["n_shocks"]
    t_sim = raw["t_sim"]
    raw["p_ref"] = np.array(raw["p_ref"], dtype=np.float64).reshape(n, n)
    raw["q_ref"] = np.array(raw["q_ref"], dtype=np.float64).reshape(n, k)
    raw["shocks"] = np.array(raw["shocks"], dtype=np.float64).reshape(t_sim, k)
    for reg in raw["regimes"]:
        reg["a"] = np.array(reg["a"], dtype=np.float64).reshape(n, n)
        reg["b"] = np.array(reg["b"], dtype=np.float64).reshape(n, n)
        reg["c"] = np.array(reg["c"], dtype=np.float64).reshape(n, n)
        reg["d"] = np.array(reg["d"], dtype=np.float64)
        reg["e"] = np.array(reg["e"], dtype=np.float64).reshape(n, k)
    for con in raw["constraints"]:
        con["bind"]["w"] = np.array(con["bind"]["w"], dtype=np.float64)
        con["relax"]["w"] = np.array(con["relax"]["w"], dtype=np.float64)
    return raw


def verify_lre_scipy(fx: dict) -> dict:
    r0 = fx["regimes"][0]
    A, B, C, E = r0["a"], r0["b"], r0["c"], r0["e"]
    P, Q = fx["p_ref"], fx["q_ref"]
    res_p = float(np.max(np.abs(A @ P @ P + B @ P + C)))
    M = A @ P + B
    res_q = float(np.max(np.abs(M @ Q + E)))
    F = -spla.solve(M, A)
    rho_p = float(np.max(np.abs(spla.eigvals(P))))
    rho_f = float(np.max(np.abs(spla.eigvals(F))))
    assert res_p < 1e-12, f"{fx['name']}: LRE P residual {res_p}"
    assert res_q < 1e-12, f"{fx['name']}: LRE Q residual {res_q}"
    assert rho_p < 1.0 and rho_f < 1.0, f"{fx['name']}: BK violated ({rho_p}, {rho_f})"
    return {"res_p": res_p, "res_q": res_q, "rho_p": rho_p, "rho_f": rho_f}


def eval_cond(cond: dict, x: np.ndarray) -> bool:
    v = float(np.dot(cond["w"], x) + cond["offset"])
    tol = 1e-12
    op = cond["op"]
    if op == "lt":
        return v < -tol
    if op == "le":
        return v <= tol
    if op == "gt":
        return v > tol
    return v >= -tol


def eval_regime(fx: dict, cur: int, x: np.ndarray) -> int:
    nxt = cur
    for c_idx, con in enumerate(fx["constraints"]):
        mask = 1 << c_idx
        if (cur & mask) == 0:
            if eval_cond(con["bind"], x):
                nxt |= mask
        else:
            if eval_cond(con["relax"], x):
                nxt &= ~mask
    return nxt


def backward_recursion_py(
    fx: dict, reg_seq: list, eps1: np.ndarray, compute_q1: bool = False
):
    t_last = 0
    for i in range(len(reg_seq) - 1, -1, -1):
        if reg_seq[i] != 0:
            t_last = i + 1
            break
    if t_last >= len(reg_seq):
        raise RuntimeError("horizon exhausted")
    if t_last == 0:
        q1 = fx["q_ref"] if compute_q1 else None
        return [], [], fx["q_ref"] @ eps1, q1, 0

    P_list = [None] * t_last
    d_list = [None] * t_last
    q1 = None
    shock_impact = None

    for tau in range(t_last - 1, -1, -1):
        reg = fx["regimes"][reg_seq[tau]]
        P_next = fx["p_ref"] if tau + 1 == t_last else P_list[tau + 1]
        M = reg["b"] + reg["a"] @ P_next
        lu_piv = spla.lu_factor(M, check_finite=False)
        P_list[tau] = spla.lu_solve(lu_piv, -reg["c"], check_finite=False)
        rhs_d = (
            -reg["d"] if tau + 1 == t_last else -(reg["d"] + reg["a"] @ d_list[tau + 1])
        )
        d_list[tau] = spla.lu_solve(lu_piv, rhs_d, check_finite=False)
        if tau == 0:
            if compute_q1:
                q1 = spla.lu_solve(lu_piv, -reg["e"], check_finite=False)
                shock_impact = q1 @ eps1
            else:
                shock_impact = spla.lu_solve(
                    lu_piv, -(reg["e"] @ eps1), check_finite=False
                )
    return P_list, d_list, shock_impact, q1, t_last


def simulate_occbin_py(fx: dict):
    n = fx["n_vars"]
    T = fx["t_sim"]
    H = fx["max_horizon"]
    shocks = fx["shocks"]
    P_ref = fx["p_ref"]

    out_states = np.zeros((T, n), dtype=np.float64)
    out_regimes = np.zeros(T, dtype=np.int32)
    x_prev = np.zeros(n, dtype=np.float64)
    r_guess = [0] * H
    total_iters = 0

    for t in range(T):
        eps1 = shocks[t]
        if t % 171 == 0:
            x_prev = np.zeros(n)
            r_guess = [0] * H
        else:
            r_guess = r_guess[1:] + [0]
        visited = set()

        for _ in range(100):
            total_iters += 1
            key = tuple(r_guess)
            visited.add(key)

            P_list, d_list, shock_impact, _, t_last = backward_recursion_py(
                fx, r_guess, eps1, False
            )
            x_cur = x_prev
            r_next = [0] * H
            x1 = None
            for tau in range(1, H + 1):
                if tau <= t_last:
                    x_cur = P_list[tau - 1] @ x_cur + d_list[tau - 1]
                else:
                    x_cur = P_ref @ x_cur
                if tau == 1:
                    x_cur = x_cur + shock_impact
                    x1 = x_cur
                r_next[tau - 1] = eval_regime(fx, r_guess[tau - 1], x_cur)

            if r_next == r_guess:
                break
            nxt_key = tuple(r_next)
            if nxt_key in visited:
                changed = False
                for tau in range(H):
                    if r_next[tau] > r_guess[tau]:
                        r_guess[tau] = r_next[tau]
                        changed = True
                        break
                if not changed:
                    for tau in range(H - 1, -1, -1):
                        if r_guess[tau] != r_next[tau]:
                            r_guess[tau] = r_next[tau]
                            changed = True
                            break
                if not changed:
                    r_guess = r_next
            else:
                r_guess = r_next

        else:
            raise RuntimeError(f"simulation failed at {t}")
        out_regimes[t] = r_guess[0]
        out_states[t] = x1
        x_prev = x1

    return out_states, out_regimes, total_iters


def inversion_filter_py(
    fx: dict, ys: np.ndarray, H_obs: np.ndarray, sigma_eps: np.ndarray
):
    T, k = ys.shape
    H = fx["max_horizon"]
    n = fx["n_vars"]
    P_ref = fx["p_ref"]
    Q_ref = fx["q_ref"]
    zero_eps = np.zeros(k)

    sign, logdet_sig = np.linalg.slogdet(sigma_eps)
    assert sign > 0
    sig_inv = np.linalg.inv(sigma_eps)
    const_term = -0.5 * k * math.log(2.0 * math.pi) - 0.5 * logdet_sig

    x_prev = np.zeros(n)
    prev_seq = [0] * H
    total_ll = 0.0
    total_evals = 0

    for t in range(T):
        y_t = ys[t]
        r_guess = [0] * H if t == 0 else prev_seq[1:] + [0]
        visited = set()
        for _ in range(40):
            total_evals += 1
            visited.add(tuple(r_guess))
            P_list, d_list, _, q1, t_last = backward_recursion_py(
                fx, r_guess, zero_eps, True
            )
            if t_last == 0:
                base_x = P_ref @ x_prev
                Q1 = Q_ref
            else:
                base_x = P_list[0] @ x_prev + d_list[0]
                Q1 = q1
            J = H_obs @ Q1
            rhs = y_t - H_obs @ base_x
            try:
                eps_cand = np.linalg.solve(J, rhs)
            except np.linalg.LinAlgError:
                if not t_last:
                    raise
                r_guess = [0] * H
                continue
            _, log_abs_det_j = np.linalg.slogdet(J)

            impact = Q1 @ eps_cand
            x_cur = x_prev
            r_next = [0] * H
            x1 = None
            for tau in range(1, H + 1):
                if tau <= t_last:
                    x_cur = P_list[tau - 1] @ x_cur + d_list[tau - 1]
                else:
                    x_cur = P_ref @ x_cur
                if tau == 1:
                    x_cur = x_cur + impact
                    x1 = x_cur
                r_next[tau - 1] = eval_regime(fx, r_guess[tau - 1], x_cur)

            if r_next == r_guess:
                total_ll += (
                    const_term
                    - 0.5 * float(eps_cand @ sig_inv @ eps_cand)
                    - float(log_abs_det_j)
                )
                prev_seq = r_guess
                x_prev = x1
                break
            r_guess = r_next

        else:
            raise RuntimeError(f"inversion failed at {t}")
    return total_ll, total_evals


def pkf_pks_py(
    fx: dict,
    ys: np.ndarray,
    H_obs: np.ndarray,
    sigma_eps: np.ndarray,
    R_meas: np.ndarray,
):
    T, m = ys.shape
    H = fx["max_horizon"]
    n = fx["n_vars"]
    k = fx["n_shocks"]
    P_ref, Q_ref = fx["p_ref"], fx["q_ref"]
    zero_eps = np.zeros(k)

    x_prev = np.zeros(n)
    cov_prev = spla.solve_discrete_lyapunov(P_ref, Q_ref @ sigma_eps @ Q_ref.T)
    x0 = x_prev.copy()
    cov0 = cov_prev.copy()
    prev_seq = [0] * H
    total_ll = 0.0
    steps = []

    for t in range(T):
        y_t = ys[t]
        r_guess = [0] * H if t == 0 else prev_seq[1:] + [0]
        visited = set()
        for it in range(30):
            visited.add(tuple(r_guess))
            P_list, d_list, _, q1, t_last = backward_recursion_py(
                fx, r_guess, zero_eps, True
            )
            if t_last == 0:
                P_t, d_t, Q_t = P_ref, np.zeros(n), Q_ref
            else:
                P_t, d_t, Q_t = P_list[0], d_list[0], q1

            x_pred = P_t @ x_prev + d_t
            cov_pred = P_t @ cov_prev @ P_t.T + Q_t @ sigma_eps @ Q_t.T
            v_t = y_t - H_obs @ x_pred
            F_t = H_obs @ cov_pred @ H_obs.T + R_meas
            F_inv = np.linalg.inv(F_t)
            _, log_det_f = np.linalg.slogdet(F_t)
            ll_t = -0.5 * (
                m * math.log(2.0 * math.pi)
                + float(log_det_f)
                + float(v_t @ F_inv @ v_t)
            )
            K_t = cov_pred @ H_obs.T @ F_inv
            x_filt = x_pred + K_t @ v_t
            I_KH = np.eye(n) - K_t @ H_obs
            cov_filt = I_KH @ cov_pred @ I_KH.T + K_t @ R_meas @ K_t.T
            cov_filt = 0.5 * (cov_filt + cov_filt.T)

            ht_finv_v = H_obs.T @ (F_inv @ v_t)
            eps_filt = sigma_eps @ (Q_t.T @ ht_finv_v)
            x_prev_upd = x_prev + cov_prev @ (P_t.T @ ht_finv_v)

            impact = Q_t @ eps_filt
            x_cur = x_prev_upd
            r_next = [0] * H
            for tau in range(1, H + 1):
                if tau <= t_last:
                    x_cur = P_list[tau - 1] @ x_cur + d_list[tau - 1]
                else:
                    x_cur = P_ref @ x_cur
                if tau == 1:
                    x_cur = x_cur + impact
                r_next[tau - 1] = eval_regime(fx, r_guess[tau - 1], x_cur)

            if r_next == r_guess:
                total_ll += ll_t
                prev_seq = r_guess
                steps.append((P_t, d_t, Q_t, x_pred, cov_pred, v_t, F_inv, K_t))
                x_prev = x_filt
                cov_prev = cov_filt
                break
            r_guess = r_next

        else:
            raise RuntimeError(f"PKF failed at {t}")
    # Durbin-Koopman / Bryson-Frazier backward smoother
    lam_fut = np.zeros(n)
    Lam_fut = np.zeros((n, n))
    x_sm = np.zeros((T, n))
    cov_sm = np.empty((T, n, n))
    eps_sm = np.zeros((T, k))
    for t in range(T - 1, -1, -1):
        P_t, d_t, Q_t, x_pred, cov_pred, v_t, F_inv, K_t = steps[t]
        I_KH = np.eye(n) - K_t @ H_obs
        r_t = H_obs.T @ (F_inv @ v_t) + I_KH.T @ lam_fut
        N_t = H_obs.T @ F_inv @ H_obs + I_KH.T @ Lam_fut @ I_KH
        cov_sm[t] = cov_pred - cov_pred @ N_t @ cov_pred
        x_sm[t] = x_pred + cov_pred @ r_t
        eps_sm[t] = sigma_eps @ (Q_t.T @ r_t)
        lam_fut = P_t.T @ r_t
        Lam_fut = P_t.T @ N_t @ P_t

    x0_sm = x0 + cov0 @ lam_fut
    max_res = 0.0
    for t in range(T):
        P_t, d_t, Q_t, *_ = steps[t]
        xp = x0_sm if t == 0 else x_sm[t - 1]
        recon = P_t @ xp + d_t + Q_t @ eps_sm[t]
        max_res = max(max_res, float(np.max(np.abs(x_sm[t] - recon))))

    return total_ll, max_res, x_sm, eps_sm


KEYS = ["nk", "credit", "wage", "stress"]
DATA = Path("data/us_nk_dsge.csv")


def r_fixture(path, fx):
    # Base R dget syntax for matrices, binary doubles for long shock paths.
    def mat(a):
        return f"matrix(c({','.join(str(float(v)) for v in a.flat)}),{a.shape[0]},byrow=TRUE)"

    regs = [
        "list(" + ",".join(k + "=" + mat(v) for k, v in r.items()) + ")"
        for r in fx["regimes"]
    ]
    cons = []
    for i, c in enumerate(fx["constraints"]):
        fields = []
        for k in ["bind", "relax"]:
            o = c[k]
            assert o["op"] in ("gt", "lt")
            sign = 1 if o["op"] == "gt" else -1
            fields.append(
                f"{k[0]}={mat(sign * o['w'][None, :])},{k[0]}o={sign * o['offset']}"
            )
        cons.append(f"list(bit={1 << i}L,{','.join(fields)})")
    path.with_suffix(
        ".R"
    ).write_text(f"""list(n={fx["n_vars"]},k={fx["n_shocks"]},T={fx["t_sim"]},length=171,H={fx["max_horizon"]},
    p={mat(fx["p_ref"])},q={mat(fx["q_ref"])},regs=list({",".join(regs)}),cons=list({",".join(cons)}))""")
    fx["shocks"].astype("<f8").tofile(path.with_suffix(".bin"))


def timed(fn):
    start = time.perf_counter()
    while time.perf_counter() - start < 0.05:
        fn()
    fn()
    samples = []
    for _ in range(7):
        start = time.perf_counter_ns()
        out = fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return samples, out


def run(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def path_result(path, fx):
    count = fx["n_vars"] * fx["t_sim"]
    return (
        np.fromfile(path, "<f8", count=count).reshape(-1, fx["n_vars"]),
        np.fromfile(path, "u1", offset=count * 8),
    )


def compare(a, b):
    assert a.shape == b.shape
    err = float(np.max(np.abs(a - b)))
    assert err <= 1e-10, err
    return err


def checksum(x):
    flat = x.ravel()
    return float(flat @ (1 + np.arange(flat.size) % 17 / 8))


def record(samples, check, base, error):
    assert len(samples) == 7 and min(samples) > 0 and abs(check - base) <= 1e-10, (
        samples,
        check,
        base,
    )
    return {
        "samples_ms": samples,
        "median_ms": statistics.median(samples),
        "checksum": check,
        "checksum_error": abs(check - base),
        "max_abs_error": error,
    }


def policy_check(ys, data):
    import statsmodels.api as sm

    fit = json.loads(run("target/release/occbin", "policy", "--input", DATA))
    y = ys[1:, 2] * 100
    x = np.column_stack([np.ones(len(y)), ys[:-1, 2] * 100, ys[1:, :2] * 100])
    years = np.array([r["quarter"][:4] for r in data[1:]], int)
    mod = sm.OLS(y, x).fit()
    errors = {"coefficients": compare(np.array(fit["coefficients"]), mod.params)}
    for name in ("HC0", "HC1", "HC2", "HC3", "HAC", "CRV1"):
        settings = {
            "HAC": {"maxlags": 4, "use_correction": False},
            "CRV1": {"groups": years},
        }
        bse = mod.get_robustcov_results(
            cov_type="cluster" if name == "CRV1" else name, **settings.get(name, {})
        ).bse
        errors[name] = compare(np.array(fit["se"][name]), bse)
    pinv = np.linalg.pinv(x)
    v2, v3 = np.zeros(4), np.zeros(4)
    for year in np.unique(years):
        mask = years == year
        p = pinv[:, mask]
        vals, u = np.linalg.eigh(np.eye(mask.sum()) - x[mask] @ p)
        v2 += (p @ u @ ((u.T @ mod.resid[mask]) / np.sqrt(vals))) ** 2
        # Independent leave-one-year-out refits for the CRV3 check.
        v3 += (np.linalg.lstsq(x[~mask], y[~mask], rcond=None)[0] - mod.params) ** 2
    errors["CRV2"] = compare(np.array(fit["se"]["CRV2"]), np.sqrt(v2))
    g = len(np.unique(years))
    errors["CRV3"] = compare(np.array(fit["se"]["CRV3"]), np.sqrt(v3 * (g - 1) / g))
    return {"fit": fit, "errors": errors, "statsmodels": sm.__version__}


def receipt(root):
    has_r = shutil.which("Rscript")
    host = {
        "hardware": run("sysctl", "-n", "machdep.cpu.brand_string"),
        "cores": int(run("sysctl", "-n", "hw.ncpu")),
        "os": platform.platform(),
        "rustc": run("rustc", "-V"),
        "clang": run("clang", "--version").splitlines()[0],
        "python": platform.python_version(),
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "R": run("Rscript", "--version") if has_r else None,
    }
    digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
    assert digest in Path("data/MANIFEST.md").read_text()
    data = list(csv.DictReader(DATA.open()))
    assert len(data) == 171
    ys = np.array(
        [
            [
                float(r["x"]) / 100,
                float(r["pi"]) / 100,
                (float(r["FEDFUNDS"]) - 4) / 400,
            ]
            for r in data
        ]
    )
    history = json.loads(run("target/release/occbin", "history", "--input", DATA))
    assert history["unmatched"] == [] and history["max_reconstruction_error"] <= 1e-10
    findings = {
        "rows": len(data),
        "at_or_below_025": sum(float(r["FEDFUNDS"]) <= 0.25 for r in data),
        "pkf_spells": history["spells"],
        "decomposition_error": history["max_reconstruction_error"],
        "quarters": [],
    }
    for i, r in enumerate(data):
        if r["quarter"] in ["2009Q2", "2020Q2", "2026Q3"]:
            row = history["rows"][i]
            findings["quarters"].append(
                [
                    r["quarter"],
                    float(r["x"]),
                    float(r["pi"]),
                    float(r["FEDFUNDS"]),
                    100 * row["state"][0],
                    100 * row["output_parts"][2],
                ]
            )
    result = {
        "host": host,
        "data": {str(DATA): digest},
        "findings": findings,
        "runs": 7,
        "warmups": "at least 50 ms then one full run",
        "horizon": 32,
        "flags": {"C": "-O3 -mcpu=native", "rust": "--release -C target-cpu=native"},
        "workloads": {},
    }
    result["policy"] = policy_check(ys, data)
    rust = json.loads(run("target/release/occbin-bench", root))
    models = {key: load_fixture(root / (key + ".json")) for key in KEYS}
    ys.astype("<f8").tofile(root / "ys.bin")
    c = {}
    for key, fx in models.items():
        path = root / (key + ".json")
        c[key] = list(
            map(float, run("target/reference_c", path, root / (key + ".cout")).split())
        )
        r_fixture(path, fx)
    if has_r:
        print("Timing base R", flush=True)
        r_lines = run(
            "Rscript", "--vanilla", "benchmarks/reference.R", root
        ).splitlines()
    for i, (key, fx) in enumerate(models.items()):
        print("Comparing", key, flush=True)
        stats = rust[key]
        x, g = path_result(root / (key + ".rust"), fx)
        assert len(g) == fx["t_sim"] and np.count_nonzero(g) == stats["binding"]
        base = checksum(x)
        engines = {"rust": record(stats["samples"], base, base, 0)}
        checks = {"clang": (c[key], path_result(root / (key + ".cout"), fx))}
        if has_r:
            checks["R"] = (
                list(map(float, r_lines[i].split())),
                path_result(root / (key + ".rout"), fx),
            )
        checks["python"] = timed(lambda fx=fx: simulate_occbin_py(fx))
        for engine, (samples, (states, regimes, *_)) in checks.items():
            assert np.array_equal(g, regimes), engine
            engines[engine] = record(
                samples, checksum(states), base, compare(x, states)
            )
        del stats["samples"]
        stats["dense_median_ms"] = statistics.median(stats["dense_samples"])
        if key == "stress":
            stats["four_worker_median_ms"] = statistics.median(
                stats["four_worker_samples"]
            )
            assert fx["t_sim"] == 102600
        assert np.any(g)
        result["workloads"][key] = dict(
            **stats,
            engines=engines,
            lre=verify_lre_scipy(fx),
            regime_counts=np.bincount(g, minlength=fx["n_regimes"]).tolist(),
            fixture_sha256=hashlib.sha256(
                (root / (key + ".json")).read_bytes()
            ).hexdigest(),
        )
    h = np.eye(3, 6)
    sig = np.diag([1e-4, 2.5e-5, 2.5e-5])
    noise = np.diag([1e-6, 1e-6, 1e-7])
    for key, fn in [
        ("inversion", lambda: inversion_filter_py(models["nk"], ys, h, sig)),
        ("pkf_pks", lambda: pkf_pks_py(models["nk"], ys, h, sig, noise)),
    ]:
        stats = rust[key]
        base = stats.pop("checksum")
        engines = {"rust": record(stats.pop("samples"), base, base, 0)}
        samples, out = timed(fn)
        err = abs(out[0] - base)
        extra = {
            "clang": (
                list(
                    map(
                        float,
                        run(
                            "target/filter_c",
                            root / "nk.json",
                            root / "ys.bin",
                            str(int(key == "pkf_pks")),
                            root / (key + ".cout"),
                        ).split(),
                    )
                ),
                ".cout",
            )
        }
        if has_r:
            extra["R"] = (
                list(map(float, r_lines[4 + int(key == "pkf_pks")].split())),
                ".rout",
            )
        for eng, (times, ext) in extra.items():
            values = np.fromfile(root / (key + ext), "<f8")
            diff = abs(values[0] - base)
            if key == "pkf_pks":
                diff = max(
                    diff,
                    compare(values[1:1027].reshape(-1, 6), np.array(stats["states"])),
                    compare(values[1027:].reshape(-1, 3), np.array(stats["shocks"])),
                )
            engines[eng] = record(times, float(values[0]), base, float(diff))
        if key == "pkf_pks":
            assert max(stats["residual"], out[1]) <= 1e-10
            err = max(
                err,
                compare(np.array(stats.pop("states")), out[2]),
                compare(np.array(stats.pop("shocks")), out[3]),
            )
        engines["python"] = record(samples, out[0], base, err)
        result["workloads"][key] = dict(**stats, engines=engines)
    for row in result["workloads"].values():
        for e in row["engines"].values():
            e["speedup"] = e["median_ms"] / row["engines"]["rust"]["median_ms"]
    return result


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        d = receipt(Path(tmp))
    Path(sys.argv[1]).write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
