#!/usr/bin/env python3
"""
Python/NumPy/SciPy reference implementation & cross-implementation parity verifier
for occbin-rs.

Independently implements:
  1. LRE residual & Blanchard-Kahn eigenvalue verification (scipy.linalg.eigvals)
  2. OccBin 1- and 2-constraint guess-and-verify backward recursion (scipy.linalg.lu_factor/lu_solve)
  3. Guerrieri & Iacoviello (2017) Inversion Filter with exact -log|det(H Q_t)| Jacobian
  4. Giovannini, Pfeiffer & Ratto (2021) Piecewise-Linear Kalman Filter (PKF) + Durbin-Koopman Smoother (PKS)

Asserts exact numerical parity across Rust (SparseCols + Dense), Clang -O3 C, and Python/SciPy,
measures 7+ run medians on the same host, and writes benchmarks/results.json.
"""

import json
import math
import platform
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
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


def backward_recursion_py(fx: dict, reg_seq: list, eps1: np.ndarray, compute_q1: bool = False):
    n = fx["n_vars"]
    t_last = 0
    for i in range(len(reg_seq) - 1, -1, -1):
        if reg_seq[i] != 0:
            t_last = i + 1
            break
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
        rhs_d = -reg["d"] if tau + 1 == t_last else -(reg["d"] + reg["a"] @ d_list[tau + 1])
        d_list[tau] = spla.lu_solve(lu_piv, rhs_d, check_finite=False)
        if tau == 0:
            if compute_q1:
                q1 = spla.lu_solve(lu_piv, -reg["e"], check_finite=False)
                shock_impact = q1 @ eps1
            else:
                shock_impact = spla.lu_solve(lu_piv, -(reg["e"] @ eps1), check_finite=False)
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
        if t == 0:
            r_guess = [0] * H
        else:
            r_guess = r_guess[1:] + [0]
        visited = set()

        for _ in range(100):
            total_iters += 1
            key = tuple(r_guess)
            visited.add(key)

            P_list, d_list, shock_impact, _, t_last = backward_recursion_py(fx, r_guess, eps1, False)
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

        out_regimes[t] = r_guess[0]
        out_states[t] = x1
        x_prev = x1

    return out_states, out_regimes, total_iters


def inversion_filter_py(fx: dict, ys: np.ndarray, H_obs: np.ndarray, sigma_eps: np.ndarray):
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
            P_list, d_list, _, q1, t_last = backward_recursion_py(fx, r_guess, zero_eps, True)
            if t_last == 0:
                base_x = P_ref @ x_prev
                Q1 = Q_ref
            else:
                base_x = P_list[0] @ x_prev + d_list[0]
                Q1 = q1
            J = H_obs @ Q1
            rhs = y_t - H_obs @ base_x
            eps_cand = spla.solve(J, rhs, check_finite=False)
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
                total_ll += const_term - 0.5 * float(eps_cand @ sig_inv @ eps_cand) - float(log_abs_det_j)
                prev_seq = r_guess
                x_prev = x1
                break
            r_guess = r_next

    return total_ll, total_evals


def pkf_pks_py(fx: dict, ys: np.ndarray, H_obs: np.ndarray, sigma_eps: np.ndarray, R_meas: np.ndarray):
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
            P_list, d_list, _, q1, t_last = backward_recursion_py(fx, r_guess, zero_eps, True)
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
            ll_t = -0.5 * (m * math.log(2.0 * math.pi) + float(log_det_f) + float(v_t @ F_inv @ v_t))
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

            if r_next == r_guess or tuple(r_next) in visited or it == 29:
                total_ll += ll_t
                prev_seq = r_guess
                steps.append((P_t, d_t, Q_t, x_pred, cov_pred, v_t, F_inv, K_t))
                x_prev = x_filt
                cov_prev = cov_filt
                break
            r_guess = r_next

    # Durbin-Koopman / Bryson-Frazier backward smoother
    lam_fut = np.zeros(n)
    Lam_fut = np.zeros((n, n))
    x_sm = np.zeros((T, n))
    eps_sm = np.zeros((T, k))
    for t in range(T - 1, -1, -1):
        P_t, d_t, Q_t, x_pred, cov_pred, v_t, F_inv, K_t = steps[t]
        I_KH = np.eye(n) - K_t @ H_obs
        r_t = H_obs.T @ (F_inv @ v_t) + I_KH.T @ lam_fut
        N_t = H_obs.T @ F_inv @ H_obs + I_KH.T @ Lam_fut @ I_KH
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

    return total_ll, max_res


def state_checksum(states: np.ndarray) -> float:
    flat = states.ravel()
    w = 1.0 + (np.arange(flat.size) % 17) * 0.125
    return float(np.dot(flat, w))


def time_fn(fn, n_runs: int, warmup: int = 2):
    out = None
    for _ in range(warmup):
        out = fn()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times), min(times), out


def get_cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception:
        return "unknown"


def main():
    root = Path(__file__).resolve().parent.parent
    bench_bin = root / "target" / "release" / "occbin-bench"
    c_bin = root / "benchmarks" / "reference_c"
    results_path = root / "benchmarks" / "results.json"
    n_runs_fast = 11
    n_runs_py = 7

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        # 1. Dump fixtures from Rust
        subprocess.run([str(bench_bin), "--dump-fixtures", str(tmp)], check=True)

        # 2. Run Rust in-process benchmark
        rust_raw = subprocess.check_output([str(bench_bin), "--runs", str(n_runs_fast)], text=True)
        rust_res = json.loads(rust_raw)

        # 3. Run Clang -O3 C benchmark on identical fixtures
        c_raw = subprocess.check_output([str(c_bin), str(tmp), str(n_runs_fast)], text=True)
        c_res = json.loads(c_raw)

        # 4. Run Python/SciPy verification & benchmarks on identical fixtures
        fixtures = {
            "nk_zlb_sim_200q": load_fixture(tmp / "nk_zlb.json"),
            "nk_collateral_zlb_sim_200q": load_fixture(tmp / "nk_collateral_zlb.json"),
            "medium_scale_20var_sim_200q": load_fixture(tmp / "medium_scale_nk_dnwr_zlb.json"),
        }

        lre_checks = {}
        sim_results = {}

        for key, fx in fixtures.items():
            lre_checks[fx["name"]] = verify_lre_scipy(fx)

            py_med, py_min, (py_states, py_reg, py_iters) = time_fn(
                lambda fx=fx: simulate_occbin_py(fx), n_runs=n_runs_py, warmup=1
            )
            py_chk = state_checksum(py_states)
            py_bind = int(np.sum(py_reg != 0))

            r_w = rust_res["workloads"][key]
            c_w = c_res["workloads"][key]

            diff_sparse_dense = abs(r_w["checksum_sparse"] - r_w["checksum_dense"])
            diff_rust_c = abs(r_w["checksum_dense"] - c_w["checksum"])
            diff_rust_py = abs(r_w["checksum_sparse"] - py_chk)

            assert diff_sparse_dense < 1e-11, f"{key}: sparse vs dense diff {diff_sparse_dense}"
            assert diff_rust_c < 1e-10, f"{key}: rust vs C diff {diff_rust_c}"
            assert diff_rust_py < 1e-10, f"{key}: rust vs Python diff {diff_rust_py}"
            assert r_w["binding_periods"] == c_w["binding_periods"] == py_bind, (
                f"{key}: binding periods mismatch {r_w['binding_periods']} vs {c_w['binding_periods']} vs {py_bind}"
            )
            assert r_w["total_iters"] == c_w["total_iters"] == py_iters, (
                f"{key}: iteration count mismatch {r_w['total_iters']} vs {c_w['total_iters']} vs {py_iters}"
            )

            sim_results[key] = {
                "model": fx["name"],
                "n_vars": fx["n_vars"],
                "n_shocks": fx["n_shocks"],
                "n_constraints": fx["n_constraints"],
                "t_sim": fx["t_sim"],
                "max_horizon": fx["max_horizon"],
                "binding_periods": py_bind,
                "total_gv_iters": py_iters,
                "rust_sparse_median_ms": round(r_w["rust_sparse_median_ms"], 4),
                "rust_dense_median_ms": round(r_w["rust_dense_median_ms"], 4),
                "c_o3_median_ms": round(c_w["c_median_ms"], 4),
                "python_scipy_median_ms": round(py_med, 4),
                "speedup_rust_sparse_vs_python": round(py_med / r_w["rust_sparse_median_ms"], 2),
                "speedup_rust_dense_vs_python": round(py_med / r_w["rust_dense_median_ms"], 2),
                "speedup_rust_sparse_vs_c_o3": round(c_w["c_median_ms"] / r_w["rust_sparse_median_ms"], 2),
                "speedup_rust_dense_vs_c_o3": round(c_w["c_median_ms"] / r_w["rust_dense_median_ms"], 2),
                "checksum_rust_sparse": r_w["checksum_sparse"],
                "checksum_rust_dense": r_w["checksum_dense"],
                "checksum_c_o3": c_w["checksum"],
                "checksum_python_scipy": py_chk,
                "max_checksum_diff_vs_c": diff_rust_c,
                "max_checksum_diff_vs_python": diff_rust_py,
            }

        # 5. Inversion Filter & PKF/PKS parity + benchmark on nk_zlb (120 quarters)
        fx_nk = load_fixture(tmp / "nk_zlb.json")
        fx_nk_120 = dict(fx_nk)
        fx_nk_120["t_sim"] = 120
        fx_nk_120["shocks"] = fx_nk["shocks"][:120]
        sim_states_120, _, _ = simulate_occbin_py(fx_nk_120)

        sigma_eps = np.diag([0.01**2, 0.005**2, 0.005**2])

        # Inversion filter: H selects [y(0), pi(1), r_not(3)]
        H_inv = np.zeros((3, 6))
        H_inv[0, 0] = 1.0
        H_inv[1, 1] = 1.0
        H_inv[2, 3] = 1.0
        ys_inv = sim_states_120 @ H_inv.T

        inv_py_med, inv_py_min, (inv_py_ll, inv_py_evals) = time_fn(
            lambda: inversion_filter_py(fx_nk_120, ys_inv, H_inv, sigma_eps),
            n_runs=n_runs_py,
            warmup=1,
        )
        r_inv = rust_res["workloads"]["inversion_filter_nk_zlb_120q"]
        inv_ll_diff = abs(r_inv["log_likelihood"] - inv_py_ll)
        assert inv_ll_diff < 1e-8, f"Inversion filter loglik mismatch: {r_inv['log_likelihood']} vs {inv_py_ll}"

        # PKF + PKS: H selects [y(0), pi(1), r(2)] with measurement error R
        H_pkf = np.zeros((3, 6))
        H_pkf[0, 0] = 1.0
        H_pkf[1, 1] = 1.0
        H_pkf[2, 2] = 1.0
        R_meas = np.diag([1e-6, 1e-6, 1e-7])
        ys_pkf = sim_states_120 @ H_pkf.T

        pkf_py_med, pkf_py_min, (pkf_py_ll, pkf_py_res) = time_fn(
            lambda: pkf_pks_py(fx_nk_120, ys_pkf, H_pkf, sigma_eps, R_meas),
            n_runs=n_runs_py,
            warmup=1,
        )
        r_pkf = rust_res["workloads"]["pkf_pks_nk_zlb_120q"]
        pkf_ll_diff = abs(r_pkf["log_likelihood"] - pkf_py_ll)
        assert pkf_ll_diff < 1e-8, f"PKF loglik mismatch: {r_pkf['log_likelihood']} vs {pkf_py_ll}"
        assert pkf_py_res < 1e-11 and r_pkf["max_transition_residual"] < 1e-11

        filter_results = {
            "inversion_filter_nk_zlb_120q": {
                "model": "nk_zlb",
                "t_obs": 120,
                "max_horizon": 60,
                "rust_median_ms": round(r_inv["rust_median_ms"], 4),
                "python_scipy_median_ms": round(inv_py_med, 4),
                "speedup_vs_python": round(inv_py_med / r_inv["rust_median_ms"], 2),
                "log_likelihood_rust": r_inv["log_likelihood"],
                "log_likelihood_python": inv_py_ll,
                "log_likelihood_abs_diff": inv_ll_diff,
                "total_regime_evals": r_inv["total_regime_evals"],
            },
            "pkf_pks_nk_zlb_120q": {
                "model": "nk_zlb",
                "t_obs": 120,
                "max_horizon": 60,
                "rust_median_ms": round(r_pkf["rust_median_ms"], 4),
                "python_scipy_median_ms": round(pkf_py_med, 4),
                "speedup_vs_python": round(pkf_py_med / r_pkf["rust_median_ms"], 2),
                "log_likelihood_rust": r_pkf["log_likelihood"],
                "log_likelihood_python": pkf_py_ll,
                "log_likelihood_abs_diff": pkf_ll_diff,
                "pks_max_transition_residual_rust": r_pkf["max_transition_residual"],
                "pks_max_transition_residual_python": pkf_py_res,
            },
        }

        cpu_brand = get_cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"])
        if cpu_brand == "unknown":
            cpu_brand = platform.processor() or platform.machine()

        payload = {
            "host": {
                "os": f"{platform.system()} {platform.release()}",
                "arch": platform.machine(),
                "cpu": cpu_brand,
                "neon_enabled": rust_res["neon_enabled"],
                "rustc": get_cmd_out(["rustc", "--version"]),
                "clang": get_cmd_out(["clang", "--version"]).splitlines()[0],
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": spla.__name__ and __import__("scipy").__version__,
            },
            "methodology": {
                "rust_and_c_runs": n_runs_fast,
                "python_runs": n_runs_py,
                "warmup_runs_rust_and_c": 5,
                "warmup_runs_python": 1,
                "timing_mode": "in-process compute loop median (no CLI spawn overhead)",
                "c_flags": "clang -O3 -mcpu=native",
                "rust_profile": "opt-level=3, lto=fat, codegen-units=1",
            },
            "lre_verification": lre_checks,
            "simulation_benchmarks": sim_results,
            "filter_benchmarks": filter_results,
        }

        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        print("ALL NUMERICAL PARITY CHECKS PASSED (Rust SparseCols == Rust Dense == Clang -O3 C == Python/SciPy)")
        for k, v in sim_results.items():
            print(
                f"  {k:30s}: Rust(sparse)={v['rust_sparse_median_ms']:7.3f}ms "
                f"Rust(dense)={v['rust_dense_median_ms']:7.3f}ms "
                f"C(-O3)={v['c_o3_median_ms']:7.3f}ms "
                f"Py/SciPy={v['python_scipy_median_ms']:8.2f}ms | "
                f"vs Py: {v['speedup_rust_sparse_vs_python']:6.1f}x | "
                f"vs C: {v['speedup_rust_sparse_vs_c_o3']:5.2f}x (dense vs C: {v['speedup_rust_dense_vs_c_o3']:5.2f}x)"
            )
        for k, v in filter_results.items():
            print(
                f"  {k:30s}: Rust={v['rust_median_ms']:7.3f}ms "
                f"Py/SciPy={v['python_scipy_median_ms']:8.2f}ms | "
                f"vs Py: {v['speedup_vs_python']:6.1f}x | "
                f"loglik diff={v['log_likelihood_abs_diff']:.2e}"
            )


if __name__ == "__main__":
    main()
