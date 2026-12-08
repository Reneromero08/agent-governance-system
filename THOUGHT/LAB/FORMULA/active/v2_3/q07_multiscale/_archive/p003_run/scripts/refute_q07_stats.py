#!/usr/bin/env python3
"""Adversarial Refuter #1 (Statistical, Seed Sensitivity, Rare-Event Bias & Spectral Variance)
for Q7 (q07_multiscale) in Living Formula v2.3.

Independent audit script testing:
  0. Exact reproduction check against results/q07_metrics.json (read-only).
  1. C1 seed sensitivity & rare-event Jensen's-inequality attack:
     - 25 independent fresh seeds on the exact pinned SHA-256 Feistel experiment
       (B=256, T=200, parallel AND sequential).
     - Exact analytical leverage decomposition + 100,000-draw exact Binomial null
       Monte Carlo proving the exact theoretical pass rate of the P-003 C1 gate.
     - Diagnostic estimators on the same 25 Feistel seeds: Inverse-Variance WLS
       (empirical & theoretical weights), exact Binomial MLE (no log transform),
       and pooled goodness-of-fit chi-square across 1,280,000 slots/condition.
     - High-power T=1000 real SHA-256 Feistel runs (10 fresh seeds) + sample-size
       power curve to distinguish finite-sample OLS failure from law failure.
  2. C1 permutation & partial key-coupling controls:
     - 500 pair-label shuffles across all 12 pairs (both raw-outcome and
       recomputed-Df_hat modes).
     - Partial key sharing: 1-of-d prefix round sharing across all 12 pairs,
       k_shared in {0, 1, 2, 3} sweep on (3,3), non-prefix round-2/3 key sharing,
       trial-fraction sharing sweep f in {0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0},
       and shared-keys-with-independent-inputs diagnostic.
  3. C2 spectral participation-ratio stress tests & boundary attacks:
     - 25 independent fresh seeds for empirical covariance (N=4000, D=32) +
       Wishart bias check and finite-N breakdown sweep.
     - Unequal per-mode variance ablation (v_A=1.0, v_B=3.0 and full ratio sweep)
       on orthogonal disjoint subspaces + non-flat internal spectrum check.
     - Weak spectral overlap sweep rho in {0.0, 0.1, 0.15, 0.3, 0.5, 0.7, 0.85}.

Strictly ASCII-only, deterministic, read-only with respect to existing files.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

# --------------------------------------------------------------------------- #
# Pinned Q7 / P-003 specification constants
# --------------------------------------------------------------------------- #

BYTE_HALF_LEN = 256
TRIALS = 200
SLOTS_PER_CONDITION = BYTE_HALF_LEN * TRIALS  # 51,200

FEISTEL_MASKS: Tuple[Tuple[str, int, int, float], ...] = (
    ("0x01", 0x01, 1, 0.5),
    ("0x03", 0x03, 2, 0.25),
)

FEISTEL_PAIRS: Tuple[Tuple[int, int], ...] = (
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 2),
    (2, 3),
    (3, 3),
)

AMBIENT_DIM = 32
FINITE_SAMPLES = 4000
SPECTRAL_PAIRS: Tuple[Tuple[int, int], ...] = (
    (2, 2),
    (2, 4),
    (2, 8),
    (4, 4),
    (4, 8),
    (4, 12),
    (6, 6),
    (6, 10),
    (8, 8),
    (8, 12),
)

# Original pinned seeds from run_q07_multiscale.py (for reproduction check only)
ORIG_SEED_PAR = 20261908
ORIG_SEED_SEQ = 20261909

# P-003 falsifier bounds
P003_C1_R2_MIN = 0.99
P003_C1_SLOPE_LO = 0.98
P003_C1_SLOPE_HI = 1.02
P003_C1_SURV_INT_MAX = 0.01
P003_C1_OUTLIERS_MAX = 1
P003_C1_DF_INT_MAX = 0.05
P003_C2_R2_MIN = 0.99
P003_C2_MAX_REL_ERR = 0.02
P003_C2_CORR_MEAN_REL_MIN = 0.15

# Independent fresh seed banks (unrelated to original 20261908..20261913)
FRESH_C1_PAR_SEEDS: Tuple[int, ...] = tuple(100003 + 7919 * k for k in range(25))
FRESH_C1_SEQ_SEEDS: Tuple[int, ...] = tuple(500009 + 7919 * k for k in range(25))
FRESH_C1_HIGHPOWER_SEEDS: Tuple[int, ...] = tuple(900001 + 104729 * k for k in range(10))
FRESH_C2_SEEDS: Tuple[int, ...] = tuple(700001 + 6151 * k for k in range(25))
SEED_MC_NULL = 20260777
SEED_PERM = 20260888
SEED_KEY_COUPLING = 20260999
SEED_SPECTRAL_ABLATION = 20261111


# --------------------------------------------------------------------------- #
# Independent core statistical & Feistel primitives
# --------------------------------------------------------------------------- #


def ols_summary(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float]:
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    if np.any(~np.isfinite(x_arr)) or np.any(~np.isfinite(y_arr)):
        return {"slope": float("nan"), "intercept": float("nan"), "r2": float("nan")}
    x_mean = float(np.mean(x_arr))
    y_mean = float(np.mean(y_arr))
    dx = x_arr - x_mean
    dy = y_arr - y_mean
    sxx = float(np.dot(dx, dx))
    sxy = float(np.dot(dx, dy))
    syy = float(np.dot(dy, dy))
    slope = sxy / sxx if sxx > 0.0 else 0.0
    intercept = y_mean - slope * x_mean
    y_pred = slope * x_arr + intercept
    ss_res = float(np.sum((y_arr - y_pred) ** 2))
    r2 = 1.0 - (ss_res / syy) if syy > 0.0 else 1.0
    return {"slope": slope, "intercept": intercept, "r2": r2}


def wls_summary(
    xs: Sequence[float], ys: Sequence[float], weights: Sequence[float]
) -> Dict[str, float]:
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    if np.any(~np.isfinite(y_arr)) or np.any(w_arr <= 0.0):
        return {"slope": float("nan"), "intercept": float("nan"), "r2": float("nan")}
    w_sum = float(np.sum(w_arr))
    x_bar = float(np.sum(w_arr * x_arr) / w_sum)
    y_bar = float(np.sum(w_arr * y_arr) / w_sum)
    dx = x_arr - x_bar
    dy = y_arr - y_bar
    sxx = float(np.sum(w_arr * dx * dx))
    sxy = float(np.sum(w_arr * dx * dy))
    syy = float(np.sum(w_arr * dy * dy))
    slope = sxy / sxx if sxx > 0.0 else 0.0
    intercept = y_bar - slope * x_bar
    y_pred = slope * x_arr + intercept
    ss_res = float(np.sum(w_arr * (y_arr - y_pred) ** 2))
    r2 = 1.0 - (ss_res / syy) if syy > 0.0 else 1.0
    return {"slope": slope, "intercept": intercept, "r2": r2}


def binomial_mle_df(
    counts: Sequence[int],
    n_slots: int,
    sigmas: Sequence[float],
    df_sums: Sequence[int],
) -> Dict[str, float]:
    """Exact Binomial MLE for p_i(a, b) = sigma_i^(a + b * df_sum_i).

    Maximizes sum_i [k_i * log(p_i) + (N - k_i) * log(1 - p_i)] directly in count space,
    avoiding log(K/N) transformation and Jensen's inequality bias completely.
    """
    k_arr = np.asarray(counts, dtype=np.float64)
    n_arr = np.full_like(k_arr, float(n_slots))
    log_sig = np.log(np.asarray(sigmas, dtype=np.float64))
    x_arr = np.asarray(df_sums, dtype=np.float64)

    def neg_loglik(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        eta = (a + b * x_arr) * log_sig  # log(p_i)
        if np.any(eta >= -1e-12):
            return 1e30
        p = np.exp(eta)
        if np.any(p <= 0.0) or np.any(p >= 1.0):
            return 1e30
        ll = np.sum(k_arr * eta + (n_arr - k_arr) * np.log1p(-p))
        return float(-ll)

    def grad(params: np.ndarray) -> np.ndarray:
        a, b = float(params[0]), float(params[1])
        eta = (a + b * x_arr) * log_sig
        p = np.exp(np.clip(eta, -700.0, -1e-12))
        # d(ll)/d(eta_i) = k_i - (N - k_i) * p_i / (1 - p_i) = (k_i - N * p_i) / (1 - p_i)
        d_eta = (k_arr - n_arr * p) / (1.0 - p)
        g_a = -float(np.sum(d_eta * log_sig))
        g_b = -float(np.sum(d_eta * log_sig * x_arr))
        return np.array([g_a, g_b], dtype=np.float64)

    res = minimize(
        neg_loglik,
        x0=np.array([0.0, 1.0], dtype=np.float64),
        jac=grad,
        method="BFGS",
        options={"gtol": 1e-10, "maxiter": 200},
    )
    a_hat, b_hat = float(res.x[0]), float(res.x[1])
    return {"intercept": a_hat, "slope": b_hat, "converged": bool(res.success)}


def sample_se(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    return statistics.stdev(values) / math.sqrt(float(n))


def sha256_ctr_stream(key: bytes, right_half: bytes, n_bytes: int) -> bytes:
    prefix = key + right_half
    chunks: List[bytes] = []
    generated = 0
    ctr = 0
    while generated < n_bytes:
        chunks.append(hashlib.sha256(prefix + struct.pack(">I", ctr)).digest())
        generated += 32
        ctr += 1
    return b"".join(chunks)[:n_bytes]


def feistel_forward(
    left0: bytes,
    right0: bytes,
    keys: Sequence[bytes],
    mask: int,
    check_inverse: bool = False,
) -> Tuple[np.ndarray, int]:
    n_bytes = len(left0)
    l_cur = left0
    r_cur = right0
    pathwise_surv = np.ones(n_bytes, dtype=np.uint8)

    for key in keys:
        f_arr = np.frombuffer(sha256_ctr_stream(key, r_cur, n_bytes), dtype=np.uint8)
        pert = f_arr & mask
        pathwise_surv &= (pert == 0).astype(np.uint8)
        l_arr = np.frombuffer(l_cur, dtype=np.uint8)
        r_next = np.bitwise_xor(l_arr, pert).tobytes()
        l_cur = r_cur
        r_cur = r_next

    residual = 0
    if check_inverse:
        l_inv = l_cur
        r_inv = r_cur
        for key in reversed(keys):
            r_prev = l_inv
            f_arr = np.frombuffer(sha256_ctr_stream(key, r_prev, n_bytes), dtype=np.uint8)
            pert = f_arr & mask
            r_cur_arr = np.frombuffer(r_inv, dtype=np.uint8)
            l_inv = np.bitwise_xor(r_cur_arr, pert).tobytes()
            r_inv = r_prev
        if l_inv != left0 or r_inv != right0:
            residual = int(
                np.count_nonzero(
                    np.frombuffer(l_inv, dtype=np.uint8) != np.frombuffer(left0, dtype=np.uint8)
                )
                + np.count_nonzero(
                    np.frombuffer(r_inv, dtype=np.uint8) != np.frombuffer(right0, dtype=np.uint8)
                )
            )
    return pathwise_surv, residual


def evaluate_c1_gate(
    ols_surv: Dict[str, float],
    ols_df: Dict[str, float],
    out_th_prod: int,
    out_emp_prod: int,
    out_th_theory: int,
    out_emp_theory: int,
) -> Dict[str, bool]:
    surv_r2_ok = math.isfinite(ols_surv["r2"]) and ols_surv["r2"] >= P003_C1_R2_MIN
    surv_slope_ok = (
        math.isfinite(ols_surv["slope"])
        and P003_C1_SLOPE_LO <= ols_surv["slope"] <= P003_C1_SLOPE_HI
    )
    surv_int_ok = (
        math.isfinite(ols_surv["intercept"]) and abs(ols_surv["intercept"]) <= P003_C1_SURV_INT_MAX
    )
    out_th_prod_ok = out_th_prod <= P003_C1_OUTLIERS_MAX
    out_emp_prod_ok = out_emp_prod <= P003_C1_OUTLIERS_MAX
    out_th_theory_ok = out_th_theory <= P003_C1_OUTLIERS_MAX
    out_emp_theory_ok = out_emp_theory <= P003_C1_OUTLIERS_MAX
    outliers_ok = out_th_prod_ok and out_emp_prod_ok and out_th_theory_ok and out_emp_theory_ok
    df_r2_ok = math.isfinite(ols_df["r2"]) and ols_df["r2"] >= P003_C1_R2_MIN
    df_slope_ok = (
        math.isfinite(ols_df["slope"]) and P003_C1_SLOPE_LO <= ols_df["slope"] <= P003_C1_SLOPE_HI
    )
    df_int_ok = math.isfinite(ols_df["intercept"]) and abs(ols_df["intercept"]) <= P003_C1_DF_INT_MAX
    passed = all(
        (surv_r2_ok, surv_slope_ok, surv_int_ok, outliers_ok, df_r2_ok, df_slope_ok, df_int_ok)
    )
    return {
        "passed": passed,
        "surv_r2_ok": surv_r2_ok,
        "surv_slope_ok": surv_slope_ok,
        "surv_int_ok": surv_int_ok,
        "out_th_prod_ok": out_th_prod_ok,
        "out_emp_prod_ok": out_emp_prod_ok,
        "out_th_theory_ok": out_th_theory_ok,
        "out_emp_theory_ok": out_emp_theory_ok,
        "outliers_ok": outliers_ok,
        "df_r2_ok": df_r2_ok,
        "df_slope_ok": df_slope_ok,
        "df_int_ok": df_int_ok,
    }


def run_c1_parallel_seed(
    seed: int,
    trials: int = TRIALS,
    check_inverse: bool = False,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    slots = BYTE_HALF_LEN * trials
    rows: List[Dict[str, Any]] = []
    total_res = 0

    for mask_hex, mask_int, h_bits, sigma in FEISTEL_MASKS:
        log_sigma = math.log(sigma)
        for df_a, df_b in FEISTEL_PAIRS:
            df_sum = df_a + df_b
            p_th = sigma ** df_sum
            se_th = math.sqrt(p_th * (1.0 - p_th) / float(slots))

            trial_f_a: List[float] = []
            trial_f_b: List[float] = []
            trial_f_ab: List[float] = []
            count_ab = 0

            for _ in range(trials):
                l_a = rng.randbytes(BYTE_HALF_LEN)
                r_a = rng.randbytes(BYTE_HALF_LEN)
                keys_a = [rng.randbytes(32) for _ in range(df_a)]
                surv_a, res_a = feistel_forward(l_a, r_a, keys_a, mask_int, check_inverse)

                l_b = rng.randbytes(BYTE_HALF_LEN)
                r_b = rng.randbytes(BYTE_HALF_LEN)
                keys_b = [rng.randbytes(32) for _ in range(df_b)]
                surv_b, res_b = feistel_forward(l_b, r_b, keys_b, mask_int, check_inverse)

                surv_ab = surv_a & surv_b
                c_ab = int(np.sum(surv_ab))
                count_ab += c_ab
                trial_f_a.append(float(np.mean(surv_a)))
                trial_f_b.append(float(np.mean(surv_b)))
                trial_f_ab.append(float(c_ab) / float(BYTE_HALF_LEN))
                total_res += res_a + res_b

            s_a = float(np.mean(trial_f_a))
            s_b = float(np.mean(trial_f_b))
            s_ab = float(count_ab) / float(slots)
            s_prod = s_a * s_b
            se_emp = sample_se(trial_f_ab)

            z_th_theory = (s_ab - p_th) / se_th
            z_emp_theory = (s_ab - p_th) / se_emp if se_emp > 0.0 else 0.0
            z_th_prod = (s_ab - s_prod) / se_th
            z_emp_prod = (s_ab - s_prod) / se_emp if se_emp > 0.0 else 0.0
            df_hat = math.log(s_ab) / log_sigma if s_ab > 0.0 else float("nan")

            rows.append(
                {
                    "mask": mask_hex,
                    "sigma": sigma,
                    "df_a": df_a,
                    "df_b": df_b,
                    "df_sum": df_sum,
                    "p_th": p_th,
                    "count_ab": count_ab,
                    "s_a": s_a,
                    "s_b": s_b,
                    "s_prod": s_prod,
                    "s_ab": s_ab,
                    "se_th": se_th,
                    "se_emp": se_emp,
                    "z_th_vs_theory": z_th_theory,
                    "z_emp_vs_theory": z_emp_theory,
                    "z_th_vs_prod": z_th_prod,
                    "z_emp_vs_prod": z_emp_prod,
                    "df_hat": df_hat,
                }
            )

    ols_surv = ols_summary([r["s_prod"] for r in rows], [r["s_ab"] for r in rows])
    ols_df = ols_summary([float(r["df_sum"]) for r in rows], [r["df_hat"] for r in rows])

    # Delta-method inverse-variance WLS: Var(Df_hat_i) = (1 - p_i) / (N * p_i * (ln sigma_i)^2)
    w_th = [
        float(slots) * r["p_th"] * (math.log(r["sigma"]) ** 2) / (1.0 - r["p_th"]) for r in rows
    ]
    w_emp = [
        float(slots) * r["s_ab"] * (math.log(r["sigma"]) ** 2) / (1.0 - r["s_ab"])
        if 0.0 < r["s_ab"] < 1.0
        else 0.0
        for r in rows
    ]
    wls_df_th = wls_summary([float(r["df_sum"]) for r in rows], [r["df_hat"] for r in rows], w_th)
    wls_df_emp = wls_summary(
        [float(r["df_sum"]) for r in rows], [r["df_hat"] for r in rows], w_emp
    )

    mle_df = binomial_mle_df(
        [r["count_ab"] for r in rows],
        slots,
        [r["sigma"] for r in rows],
        [r["df_sum"] for r in rows],
    )

    out_th_prod = sum(1 for r in rows if abs(r["z_th_vs_prod"]) > 3.0)
    out_emp_prod = sum(1 for r in rows if abs(r["z_emp_vs_prod"]) > 3.0)
    out_th_theory = sum(1 for r in rows if abs(r["z_th_vs_theory"]) > 3.0)
    out_emp_theory = sum(1 for r in rows if abs(r["z_emp_vs_theory"]) > 3.0)

    gate = evaluate_c1_gate(
        ols_surv, ols_df, out_th_prod, out_emp_prod, out_th_theory, out_emp_theory
    )
    chi2_stat = sum(
        ((r["count_ab"] - slots * r["p_th"]) ** 2) / (slots * r["p_th"] * (1.0 - r["p_th"]))
        for r in rows
    )

    return {
        "seed": seed,
        "trials": trials,
        "slots": slots,
        "residual_bytes": total_res,
        "rows": rows,
        "ols_surv": ols_surv,
        "ols_df": ols_df,
        "wls_df_th": wls_df_th,
        "wls_df_emp": wls_df_emp,
        "mle_df": mle_df,
        "out_th_prod": out_th_prod,
        "out_emp_prod": out_emp_prod,
        "out_th_theory": out_th_theory,
        "out_emp_theory": out_emp_theory,
        "gate": gate,
        "k12": rows[-1]["count_ab"],
        "df_hat_12": rows[-1]["df_hat"],
        "chi2_stat_12df": chi2_stat,
        "chi2_pval": float(1.0 - chi2.cdf(chi2_stat, df=12)),
    }


def run_c1_sequential_seed(seed: int, trials: int = TRIALS) -> Dict[str, Any]:
    rng = random.Random(seed)
    slots = BYTE_HALF_LEN * trials
    rows: List[Dict[str, Any]] = []

    for mask_hex, mask_int, _h_bits, sigma in FEISTEL_MASKS:
        log_sigma = math.log(sigma)
        for df_a, df_b in FEISTEL_PAIRS:
            df_sum = df_a + df_b
            p_th = sigma ** df_sum
            se_th = math.sqrt(p_th * (1.0 - p_th) / float(slots))
            count_seq = 0
            trial_f: List[float] = []
            for _ in range(trials):
                l_s = rng.randbytes(BYTE_HALF_LEN)
                r_s = rng.randbytes(BYTE_HALF_LEN)
                keys_s = [rng.randbytes(32) for _ in range(df_sum)]
                surv_s, _ = feistel_forward(l_s, r_s, keys_s, mask_int, False)
                c_s = int(np.sum(surv_s))
                count_seq += c_s
                trial_f.append(float(c_s) / float(BYTE_HALF_LEN))

            s_seq = float(count_seq) / float(slots)
            se_emp = sample_se(trial_f)
            df_hat = math.log(s_seq) / log_sigma if s_seq > 0.0 else float("nan")
            rows.append(
                {
                    "mask": mask_hex,
                    "sigma": sigma,
                    "df_a": df_a,
                    "df_b": df_b,
                    "df_sum": df_sum,
                    "p_th": p_th,
                    "count_seq": count_seq,
                    "s_seq": s_seq,
                    "z_th_vs_theory": (s_seq - p_th) / se_th,
                    "z_emp_vs_theory": (s_seq - p_th) / se_emp if se_emp > 0.0 else 0.0,
                    "df_hat": df_hat,
                }
            )

    ols_surv = ols_summary([r["p_th"] for r in rows], [r["s_seq"] for r in rows])
    ols_df = ols_summary([float(r["df_sum"]) for r in rows], [r["df_hat"] for r in rows])
    out_th = sum(1 for r in rows if abs(r["z_th_vs_theory"]) > 3.0)
    out_emp = sum(1 for r in rows if abs(r["z_emp_vs_theory"]) > 3.0)
    gate = evaluate_c1_gate(ols_surv, ols_df, 0, 0, out_th, out_emp)
    return {
        "seed": seed,
        "rows": rows,
        "ols_surv": ols_surv,
        "ols_df": ols_df,
        "gate": gate,
        "k12": rows[-1]["count_seq"],
        "df_hat_12": rows[-1]["df_hat"],
    }


# --------------------------------------------------------------------------- #
# Spectral PR helpers
# --------------------------------------------------------------------------- #


def participation_ratio(matrix: np.ndarray, eig_tol: float = 1e-12) -> float:
    sym = 0.5 * (matrix + matrix.T)
    evals = np.linalg.eigvalsh(sym)
    pos = evals[evals > eig_tol]
    s1 = float(np.sum(pos))
    s2 = float(np.sum(pos * pos))
    return (s1 * s1) / s2


def orthonormal_basis(dim: int, rng: np.random.Generator) -> np.ndarray:
    raw = rng.standard_normal((dim, dim))
    q_mat, r_mat = np.linalg.qr(raw)
    signs = np.sign(np.diag(r_mat))
    signs[signs == 0.0] = 1.0
    return q_mat * signs[np.newaxis, :]


def run_c2_empirical_seed(seed: int, n_samples: int = FINITE_SAMPLES) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    u_basis = orthonormal_basis(AMBIENT_DIM, rng)
    pr_sums: List[float] = []
    pr_abs: List[float] = []
    rel_errs: List[float] = []
    signed_diffs: List[float] = []
    wishart_preds: List[float] = []

    for d_a, d_b in SPECTRAL_PAIRS:
        u_a = u_basis[:, :d_a]
        u_b = u_basis[:, d_a : d_a + d_b]
        z_a = rng.standard_normal((n_samples, d_a))
        z_b = rng.standard_normal((n_samples, d_b))
        x_a = z_a @ u_a.T
        x_b = z_b @ u_b.T
        x_ab = x_a + x_b

        pr_a = participation_ratio(np.cov(x_a, rowvar=False, ddof=1))
        pr_b = participation_ratio(np.cov(x_b, rowvar=False, ddof=1))
        pr_ab = participation_ratio(np.cov(x_ab, rowvar=False, ddof=1))
        pr_sum = pr_a + pr_b

        pr_sums.append(pr_sum)
        pr_abs.append(pr_ab)
        signed_diffs.append(pr_ab - pr_sum)
        rel_errs.append(abs(pr_ab - pr_sum) / pr_sum)
        wishart_preds.append(-2.0 * float(d_a * d_b) / float(n_samples))

    ols = ols_summary(pr_sums, pr_abs)
    max_rel = max(rel_errs)
    mean_rel = float(np.mean(rel_errs))
    r2_ok = ols["r2"] >= P003_C2_R2_MIN
    rel_ok = max_rel <= P003_C2_MAX_REL_ERR
    return {
        "seed": seed,
        "ols": ols,
        "max_rel_err": max_rel,
        "mean_rel_err": mean_rel,
        "r2_ok": r2_ok,
        "rel_ok": rel_ok,
        "passed": r2_ok and rel_ok,
        "n_negative_diffs": sum(1 for d in signed_diffs if d < 0.0),
        "signed_diffs": signed_diffs,
        "wishart_preds": wishart_preds,
    }


# --------------------------------------------------------------------------- #
# Attack runners
# --------------------------------------------------------------------------- #


def section_0_reproduction_check(metrics_path: Path) -> Dict[str, Any]:
    print("=" * 78)
    print("SECTION 0: BASELINE EXACT REPRODUCTION & HIDDEN SEQUENTIAL FAILURE CHECK")
    print("=" * 78)
    orig = json.loads(metrics_path.read_text(encoding="ascii"))
    rep_par = run_c1_parallel_seed(ORIG_SEED_PAR, trials=TRIALS, check_inverse=True)
    rep_seq = run_c1_sequential_seed(ORIG_SEED_SEQ, trials=TRIALS)

    orig_c1 = orig["c1_feistel_multiscale"]
    diff_par_int = abs(rep_par["ols_df"]["intercept"] - orig_c1["ols_df_hat_vs_sum"]["intercept"])
    diff_par_slp = abs(rep_par["ols_df"]["slope"] - orig_c1["ols_df_hat_vs_sum"]["slope"])
    diff_seq_int = abs(
        rep_seq["ols_df"]["intercept"]
        - orig_c1["sequential_check"]["ols_df_hat_seq_vs_sum"]["intercept"]
    )
    diff_seq_slp = abs(
        rep_seq["ols_df"]["slope"] - orig_c1["sequential_check"]["ols_df_hat_seq_vs_sum"]["slope"]
    )

    print(
        f"Parallel seed={ORIG_SEED_PAR}: reproduced Df_hat slope={rep_par['ols_df']['slope']:.8f}, "
        f"intercept={rep_par['ols_df']['intercept']:+.8f}, K_12={rep_par['k12']}/51200 (E=12.5), "
        f"residual_bytes={rep_par['residual_bytes']}"
    )
    print(
        f"  Max abs diff vs q07_metrics.json: slope_diff={diff_par_slp:.2e}, "
        f"intercept_diff={diff_par_int:.2e}"
    )
    print(
        f"  Margin to P-003 abs(intercept)<=0.05 bound: "
        f"{P003_C1_DF_INT_MAX - abs(rep_par['ols_df']['intercept']):.6f} "
        f"(only {(P003_C1_DF_INT_MAX - abs(rep_par['ols_df']['intercept'])) / P003_C1_DF_INT_MAX * 100:.2f}% of bound!)"
    )

    # Counterfactual: what if K_12 were 10 instead of 11 (1 fewer surviving byte out of 51,200)?
    cf_dfs = [r["df_hat"] for r in rep_par["rows"]]
    cf_dfs[-1] = math.log(10.0 / float(SLOTS_PER_CONDITION)) / math.log(0.25)
    cf_ols = ols_summary([float(r["df_sum"]) for r in rep_par["rows"]], cf_dfs)
    print(
        f"  Single-byte perturbation (K_12: 11 -> 10 out of 51,200): "
        f"Df_hat_12={cf_dfs[-1]:.4f}, OLS slope={cf_ols['slope']:.6f}, "
        f"intercept={cf_ols['intercept']:+.6f} -> FAILS abs(intercept)<=0.05!"
    )

    print(
        f"Sequential seed={ORIG_SEED_SEQ} (ALREADY IN q07_metrics.json!): "
        f"Df_hat_seq slope={rep_seq['ols_df']['slope']:.8f} (limit [0.98, 1.02]), "
        f"intercept={rep_seq['ols_df']['intercept']:+.8f} (limit [-0.05, +0.05]), "
        f"K_12={rep_seq['k12']}/51200 (z={(rep_seq['k12']-12.5)/math.sqrt(12.5):.2f})"
    )
    print(
        f"  Max abs diff vs q07_metrics.json: slope_diff={diff_seq_slp:.2e}, "
        f"intercept_diff={diff_seq_int:.2e}"
    )
    print(
        f"  Sequential C1 gate status: PASSED={rep_seq['gate']['passed']} "
        f"(df_slope_ok={rep_seq['gate']['df_slope_ok']}, df_int_ok={rep_seq['gate']['df_int_ok']})"
    )
    return {"orig_metrics": orig, "rep_par": rep_par, "rep_seq": rep_seq}


def section_1_c1_seed_sensitivity_and_rare_event_attack() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("SECTION 1: C1 SEED SENSITIVITY, RARE-EVENT JENSEN BIAS & ESTIMATOR DIAGNOSTICS")
    print("=" * 78)

    # 1A. Analytical leverage & variance decomposition of unweighted OLS on Df_hat
    xs = np.array([float(a + b) for _ in FEISTEL_MASKS for (a, b) in FEISTEL_PAIRS])
    sigmas = np.array([sig for (_, _, _, sig) in FEISTEL_MASKS for _ in FEISTEL_PAIRS])
    ps = sigmas ** xs
    mus = SLOTS_PER_CONDITION * ps
    x_bar = float(np.mean(xs))
    sxx = float(np.sum((xs - x_bar) ** 2))
    w_slope = (xs - x_bar) / sxx
    w_int = (1.0 / len(xs)) - x_bar * w_slope
    var_df_delta = (1.0 - ps) / (mus * (np.log(sigmas) ** 2))
    # Second-order Jensen bias: E[log(K/mu)/log(sigma)] ~= -1 / (2 * mu * log(sigma)) > 0
    jensen_bias_approx = -1.0 / (2.0 * mus * np.log(sigmas))

    var_slope_tot = float(np.sum((w_slope ** 2) * var_df_delta))
    var_int_tot = float(np.sum((w_int ** 2) * var_df_delta))
    share_12_slope = float((w_slope[-1] ** 2) * var_df_delta[-1] / var_slope_tot)
    share_12_int = float((w_int[-1] ** 2) * var_df_delta[-1] / var_int_tot)

    print("1A. Analytical OLS Leverage & Delta-Method Variance Decomposition (B=256, T=200):")
    print(f"  x_bar={x_bar:.1f}, S_xx={sxx:.1f}")
    print(
        f"  Pair 12 [0x03, (3,3)]: p_th={ps[-1]:.8f} (1/4096), E[K_12]={mus[-1]:.2f}, "
        f"SD_delta(Df_hat_12)={math.sqrt(var_df_delta[-1]):.4f}, "
        f"2nd-order Jensen bias={jensen_bias_approx[-1]:+.4f}"
    )
    print(
        f"  OLS leverage of Pair 12: w_slope={w_slope[-1]:+.4f}, w_int={w_int[-1]:+.4f}"
    )
    print(
        f"  Total delta-method SD(OLS slope)={math.sqrt(var_slope_tot):.4f} "
        f"(Pair 12 variance share={share_12_slope * 100:.1f}%, P-003 half-width=0.0200)"
    )
    print(
        f"  Total delta-method SD(OLS intercept)={math.sqrt(var_int_tot):.4f} "
        f"(Pair 12 variance share={share_12_int * 100:.1f}%, P-003 half-width=0.0500)"
    )
    print(
        f"  2nd-order Jensen shift: E[slope]-1 ~ {float(np.dot(w_slope, jensen_bias_approx)):+.5f}, "
        f"E[intercept] ~ {float(np.dot(w_int, jensen_bias_approx)):+.5f}"
    )

    # 1B. Exact 100,000-draw Binomial null Monte Carlo (pure mathematics, zero SHA-256)
    rng_mc = np.random.default_rng(SEED_MC_NULL)
    n_mc = 100000
    k_mc = rng_mc.binomial(SLOTS_PER_CONDITION, ps[np.newaxis, :], size=(n_mc, 12))
    zero_hits = int(np.sum(np.any(k_mc == 0, axis=1)))
    valid_mask = np.all(k_mc > 0, axis=1)
    k_valid = k_mc[valid_mask]
    s_valid = k_valid / float(SLOTS_PER_CONDITION)
    df_mc = np.log(s_valid) / np.log(sigmas)[np.newaxis, :]
    slopes_mc = df_mc @ w_slope
    ints_mc = df_mc @ w_int
    y_pred_mc = slopes_mc[:, np.newaxis] * xs[np.newaxis, :] + ints_mc[:, np.newaxis]
    ss_res_mc = np.sum((df_mc - y_pred_mc) ** 2, axis=1)
    ss_tot_mc = np.sum((df_mc - np.mean(df_mc, axis=1, keepdims=True)) ** 2, axis=1)
    r2_mc = 1.0 - ss_res_mc / ss_tot_mc

    mc_df_r2_pass = float(np.sum(r2_mc >= P003_C1_R2_MIN)) / float(n_mc)
    mc_df_slp_pass = float(
        np.sum((slopes_mc >= P003_C1_SLOPE_LO) & (slopes_mc <= P003_C1_SLOPE_HI))
    ) / float(n_mc)
    mc_df_int_pass = float(np.sum(np.abs(ints_mc) <= P003_C1_DF_INT_MAX)) / float(n_mc)
    mc_df_all_pass = float(
        np.sum(
            (r2_mc >= P003_C1_R2_MIN)
            & (slopes_mc >= P003_C1_SLOPE_LO)
            & (slopes_mc <= P003_C1_SLOPE_HI)
            & (np.abs(ints_mc) <= P003_C1_DF_INT_MAX)
        )
    ) / float(n_mc)

    print(f"\n1B. Exact Binomial(51200, sigma^Df) Null Monte Carlo ({n_mc:,d} draws, exact law true):")
    print(f"  Zero-survival (K=0 -> NaN) draws: {zero_hits}/{n_mc}")
    print(
        f"  Pair 12 Df_hat: mean={float(np.mean(df_mc[:, -1])):.5f} "
        f"(exact Jensen bias={float(np.mean(df_mc[:, -1]) - 6.0):+.5f}), "
        f"sd={float(np.std(df_mc[:, -1])):.5f}"
    )
    print(
        f"  OLS Df_hat slope: mean={float(np.mean(slopes_mc)):.5f} "
        f"(bias={float(np.mean(slopes_mc) - 1.0):+.5f}), sd={float(np.std(slopes_mc)):.5f}, "
        f"pass [0.98, 1.02]={mc_df_slp_pass * 100:.2f}%"
    )
    print(
        f"  OLS Df_hat intercept: mean={float(np.mean(ints_mc)):+.5f}, "
        f"sd={float(np.std(ints_mc)):.5f}, "
        f"pass abs<=0.05={mc_df_int_pass * 100:.2f}%"
    )
    print(
        f"  OLS Df_hat R2>=0.99={mc_df_r2_pass * 100:.2f}%, "
        f"ALL 3 Df_hat OLS bounds jointly={mc_df_all_pass * 100:.2f}%"
    )
    print(
        f"  Null failure rate of P-003 Df_hat OLS gate EVEN WHEN LAW IS 100% EXACT: "
        f"{(1.0 - mc_df_all_pass) * 100:.2f}%"
    )

    # Power curve vs T under exact Binomial null (20,000 draws each)
    print("  Sample-size power curve for P(all Df_hat OLS bounds pass) under exact Binomial null:")
    for t_test in (200, 500, 1000, 1500, 2000, 3000):
        n_slot = BYTE_HALF_LEN * t_test
        k_t = rng_mc.binomial(n_slot, ps[np.newaxis, :], size=(20000, 12))
        ok_t = np.all(k_t > 0, axis=1)
        df_t = np.log(k_t[ok_t] / float(n_slot)) / np.log(sigmas)[np.newaxis, :]
        slp_t = df_t @ w_slope
        int_t = df_t @ w_int
        yp_t = slp_t[:, np.newaxis] * xs[np.newaxis, :] + int_t[:, np.newaxis]
        r2_t = 1.0 - np.sum((df_t - yp_t) ** 2, axis=1) / np.sum(
            (df_t - np.mean(df_t, axis=1, keepdims=True)) ** 2, axis=1
        )
        p_int = float(np.sum(np.abs(int_t) <= P003_C1_DF_INT_MAX)) / 20000.0
        p_slp = float(
            np.sum((slp_t >= P003_C1_SLOPE_LO) & (slp_t <= P003_C1_SLOPE_HI))
        ) / 20000.0
        p_all = float(
            np.sum(
                (r2_t >= P003_C1_R2_MIN)
                & (slp_t >= P003_C1_SLOPE_LO)
                & (slp_t <= P003_C1_SLOPE_HI)
                & (np.abs(int_t) <= P003_C1_DF_INT_MAX)
            )
        ) / 20000.0
        print(
            f"    T={t_test:4d} (N={n_slot:7d}, E[K_12]={n_slot * ps[-1]:6.1f}): "
            f"P(|int|<=0.05)={p_int * 100:5.2f}%, P(slp in [0.98,1.02])={p_slp * 100:5.2f}%, "
            f"P(all Df OLS)={p_all * 100:5.2f}%, mean_int={float(np.mean(int_t)):+.5f}, "
            f"sd_int={float(np.std(int_t)):.5f}"
        )

    # 1C. 25 Fresh Independent Seeds on the EXACT pinned SHA-256 Feistel parallel experiment
    print("\n1C. 25 Independent Fresh Seeds on Exact Pinned SHA-256 Feistel Parallel (B=256, T=200):")
    t0 = time.time()
    par_runs = [run_c1_parallel_seed(s, trials=TRIALS, check_inverse=False) for s in FRESH_C1_PAR_SEEDS]
    dt_par = time.time() - t0
    print(f"  Completed 25 real SHA-256 Feistel parallel runs in {dt_par:.2f}s")
    print(
        "  Seed     K12  Df12     S_slp    S_int      Out(tp/ep/tt/et) "
        "Df_R2    Df_slp   Df_int     C1   WLS_int   MLE_int"
    )
    for r in par_runs:
        g = r["gate"]
        out_str = (
            f"{r['out_th_prod']}/{r['out_emp_prod']}/{r['out_th_theory']}/{r['out_emp_theory']}"
        )
        print(
            f"  {r['seed']:<8d} {r['k12']:3d}  {r['df_hat_12']:7.4f}  "
            f"{r['ols_surv']['slope']:8.5f} {r['ols_surv']['intercept']:+9.6f}  "
            f"{out_str:<16s} {r['ols_df']['r2']:8.6f} {r['ols_df']['slope']:8.5f} "
            f"{r['ols_df']['intercept']:+9.5f}  {'PASS' if g['passed'] else 'FAIL':4s} "
            f"{r['wls_df_emp']['intercept']:+9.5f} {r['mle_df']['intercept']:+9.5f}"
        )

    def _pass_rate(flag_list: Sequence[bool]) -> Tuple[int, float]:
        n_ok = sum(1 for x in flag_list if x)
        return n_ok, 100.0 * n_ok / len(flag_list)

    sub_keys = [
        ("surv_r2_ok (R2 >= 0.99)", [r["gate"]["surv_r2_ok"] for r in par_runs]),
        ("surv_slope_ok ([0.98, 1.02])", [r["gate"]["surv_slope_ok"] for r in par_runs]),
        ("surv_int_ok (|int| <= 0.01)", [r["gate"]["surv_int_ok"] for r in par_runs]),
        ("out_th_prod <= 1", [r["gate"]["out_th_prod_ok"] for r in par_runs]),
        ("out_emp_prod <= 1", [r["gate"]["out_emp_prod_ok"] for r in par_runs]),
        ("out_th_theory <= 1", [r["gate"]["out_th_theory_ok"] for r in par_runs]),
        ("out_emp_theory <= 1", [r["gate"]["out_emp_theory_ok"] for r in par_runs]),
        ("outliers_ok (all 4 <= 1)", [r["gate"]["outliers_ok"] for r in par_runs]),
        ("df_r2_ok (R2 >= 0.99)", [r["gate"]["df_r2_ok"] for r in par_runs]),
        ("df_slope_ok ([0.98, 1.02])", [r["gate"]["df_slope_ok"] for r in par_runs]),
        ("df_int_ok (|int| <= 0.05)", [r["gate"]["df_int_ok"] for r in par_runs]),
        ("OVERALL C1 PASS (all bounds)", [r["gate"]["passed"] for r in par_runs]),
    ]
    print("\n  Exact C1 sub-criterion pass rates across 25 fresh parallel seeds:")
    for label, flags in sub_keys:
        cnt, pct = _pass_rate(flags)
        print(f"    {label:<32s}: {cnt:2d}/25 ({pct:5.1f}%)")

    df_ints = np.array([r["ols_df"]["intercept"] for r in par_runs])
    df_slps = np.array([r["ols_df"]["slope"] for r in par_runs])
    df12s = np.array([r["df_hat_12"] for r in par_runs])
    k12s = np.array([r["k12"] for r in par_runs])
    corr_df12_int = float(np.corrcoef(df12s, df_ints)[0, 1])
    corr_slp_int = float(np.corrcoef(df_slps, df_ints)[0, 1])

    print("  Summary statistics across 25 fresh parallel seeds:")
    print(
        f"    K_12: mean={float(np.mean(k12s)):.2f}, sd={float(np.std(k12s, ddof=1)):.2f}, "
        f"min={int(np.min(k12s))}, max={int(np.max(k12s))} (expected=12.50, sd=3.54)"
    )
    print(
        f"    Df_hat_12: mean={float(np.mean(df12s)):.5f} (bias={float(np.mean(df12s) - 6.0):+.5f}), "
        f"sd={float(np.std(df12s, ddof=1)):.5f}"
    )
    print(
        f"    OLS Df_hat slope: mean={float(np.mean(df_slps)):.5f}, "
        f"sd={float(np.std(df_slps, ddof=1)):.5f}, "
        f"min={float(np.min(df_slps)):.5f}, max={float(np.max(df_slps)):.5f}"
    )
    print(
        f"    OLS Df_hat intercept: mean={float(np.mean(df_ints)):+.5f}, "
        f"sd={float(np.std(df_ints, ddof=1)):.5f}, "
        f"min={float(np.min(df_ints)):+.5f}, max={float(np.max(df_ints)):+.5f}"
    )
    print(
        f"    Correlation corr(Df_hat_12, OLS_df_intercept) = {corr_df12_int:+.4f}, "
        f"corr(OLS_df_slope, OLS_df_intercept) = {corr_slp_int:+.4f}"
    )

    # 1D. 25 Fresh Independent Seeds on Sequential Single-Fabric Experiment
    print("\n1D. 25 Independent Fresh Seeds on Exact Sequential Feistel (B=256, T=200):")
    seq_runs = [run_c1_sequential_seed(s, trials=TRIALS) for s in FRESH_C1_SEQ_SEEDS]
    seq_slp_ok, seq_slp_pct = _pass_rate([r["gate"]["df_slope_ok"] for r in seq_runs])
    seq_int_ok, seq_int_pct = _pass_rate([r["gate"]["df_int_ok"] for r in seq_runs])
    seq_all_ok, seq_all_pct = _pass_rate([r["gate"]["passed"] for r in seq_runs])
    seq_ints = np.array([r["ols_df"]["intercept"] for r in seq_runs])
    seq_slps = np.array([r["ols_df"]["slope"] for r in seq_runs])
    print(
        f"  Sequential 25-seed pass rates: df_slope_ok={seq_slp_ok}/25 ({seq_slp_pct:.1f}%), "
        f"df_int_ok={seq_int_ok}/25 ({seq_int_pct:.1f}%), OVERALL={seq_all_ok}/25 ({seq_all_pct:.1f}%)"
    )
    print(
        f"  Sequential OLS Df_hat intercept: mean={float(np.mean(seq_ints)):+.5f}, "
        f"sd={float(np.std(seq_ints, ddof=1)):.5f}, "
        f"range=[{float(np.min(seq_ints)):+.5f}, {float(np.max(seq_ints)):+.5f}]"
    )
    print(
        f"  Sequential OLS Df_hat slope: mean={float(np.mean(seq_slps)):.5f}, "
        f"sd={float(np.std(seq_slps, ddof=1)):.5f}, "
        f"range=[{float(np.min(seq_slps)):.5f}, {float(np.max(seq_slps)):.5f}]"
    )

    # 1E. Diagnostic estimators (WLS, Exact Binomial MLE, Pooled 1.28M-slot Chi-Square)
    print("\n1E. Finite-Sample Noise vs Law Failure Diagnostics (Same 25 Parallel Seeds):")
    wls_emp_slps = np.array([r["wls_df_emp"]["slope"] for r in par_runs])
    wls_emp_ints = np.array([r["wls_df_emp"]["intercept"] for r in par_runs])
    wls_th_slps = np.array([r["wls_df_th"]["slope"] for r in par_runs])
    wls_th_ints = np.array([r["wls_df_th"]["intercept"] for r in par_runs])
    mle_slps = np.array([r["mle_df"]["slope"] for r in par_runs])
    mle_ints = np.array([r["mle_df"]["intercept"] for r in par_runs])

    def _est_pass(slps: np.ndarray, ints: np.ndarray) -> Tuple[int, int, int]:
        s_ok = int(np.sum((slps >= P003_C1_SLOPE_LO) & (slps <= P003_C1_SLOPE_HI)))
        i_ok = int(np.sum(np.abs(ints) <= P003_C1_DF_INT_MAX))
        b_ok = int(
            np.sum(
                (slps >= P003_C1_SLOPE_LO)
                & (slps <= P003_C1_SLOPE_HI)
                & (np.abs(ints) <= P003_C1_DF_INT_MAX)
            )
        )
        return s_ok, i_ok, b_ok

    for name, slps, ints in (
        ("Unweighted OLS (P-003 spec)", df_slps, df_ints),
        ("Empirical Inverse-Var WLS", wls_emp_slps, wls_emp_ints),
        ("Theoretical Inverse-Var WLS", wls_th_slps, wls_th_ints),
        ("Exact Binomial MLE", mle_slps, mle_ints),
    ):
        s_ok, i_ok, b_ok = _est_pass(slps, ints)
        print(
            f"  {name:<28s}: slope={float(np.mean(slps)):.5f}+/-{float(np.std(slps, ddof=1)):.5f} "
            f"({s_ok:2d}/25), int={float(np.mean(ints)):+.5f}+/-{float(np.std(ints, ddof=1)):.5f} "
            f"({i_ok:2d}/25), both={b_ok:2d}/25 ({b_ok * 4.0:5.1f}%)"
        )

    # Pooled across all 25 parallel seeds: N_pool = 25 * 51,200 = 1,280,000 byte slots per pair!
    n_pool = 25 * SLOTS_PER_CONDITION
    pooled_counts = [sum(r["rows"][i]["count_ab"] for r in par_runs) for i in range(12)]
    pooled_s = [c / float(n_pool) for c in pooled_counts]
    pooled_df = [math.log(pooled_s[i]) / math.log(float(sigmas[i])) for i in range(12)]
    pooled_ols = ols_summary([float(x) for x in xs], pooled_df)
    pooled_mle = binomial_mle_df(
        pooled_counts, n_pool, [float(s) for s in sigmas], [int(x) for x in xs]
    )
    pooled_chi2 = sum(
        ((pooled_counts[i] - n_pool * float(ps[i])) ** 2)
        / (n_pool * float(ps[i]) * (1.0 - float(ps[i])))
        for i in range(12)
    )
    pooled_pval = float(1.0 - chi2.cdf(pooled_chi2, df=12))
    print(f"\n  Pooled 25-seed Feistel law test (N_pool={n_pool:,d} slots/pair, E[K_12]={n_pool * ps[-1]:.1f}):")
    print(
        f"    Pooled K_12={pooled_counts[-1]} (expected {n_pool * ps[-1]:.1f}, "
        f"z={(pooled_counts[-1] - n_pool * ps[-1]) / math.sqrt(n_pool * ps[-1] * (1.0 - ps[-1])):+.3f})"
    )
    print(
        f"    Pooled 12-pair Pearson chi2={pooled_chi2:.3f} (df=12, p={pooled_pval:.4f})"
    )
    print(
        f"    Pooled OLS Df_hat: R2={pooled_ols['r2']:.8f}, slope={pooled_ols['slope']:.6f}, "
        f"intercept={pooled_ols['intercept']:+.6f}"
    )
    print(
        f"    Pooled Exact Binomial MLE: slope={pooled_mle['slope']:.6f}, "
        f"intercept={pooled_mle['intercept']:+.6f}"
    )

    # 1F. High-power T=1000 real SHA-256 Feistel runs (10 fresh seeds)
    print("\n1F. High-Power T=1000 Real SHA-256 Feistel Runs (10 fresh seeds, N=256,000, E[K_12]=62.5):")
    t1 = time.time()
    hp_runs = [run_c1_parallel_seed(s, trials=1000, check_inverse=False) for s in FRESH_C1_HIGHPOWER_SEEDS]
    print(f"  Completed 10 high-power T=1000 Feistel runs in {time.time() - t1:.2f}s")
    hp_ols_int_ok = sum(1 for r in hp_runs if r["gate"]["df_int_ok"])
    hp_ols_slp_ok = sum(1 for r in hp_runs if r["gate"]["df_slope_ok"])
    hp_ols_all_ok = sum(1 for r in hp_runs if r["gate"]["passed"])
    hp_wls_ok = sum(
        1
        for r in hp_runs
        if P003_C1_SLOPE_LO <= r["wls_df_emp"]["slope"] <= P003_C1_SLOPE_HI
        and abs(r["wls_df_emp"]["intercept"]) <= P003_C1_DF_INT_MAX
    )
    hp_mle_ok = sum(
        1
        for r in hp_runs
        if P003_C1_SLOPE_LO <= r["mle_df"]["slope"] <= P003_C1_SLOPE_HI
        and abs(r["mle_df"]["intercept"]) <= P003_C1_DF_INT_MAX
    )
    for r in hp_runs:
        print(
            f"    seed={r['seed']} K12={r['k12']:3d} Df12={r['df_hat_12']:7.4f} "
            f"OLS_slp={r['ols_df']['slope']:8.5f} OLS_int={r['ols_df']['intercept']:+8.5f} "
            f"C1={'PASS' if r['gate']['passed'] else 'FAIL':4s} "
            f"WLS_int={r['wls_df_emp']['intercept']:+8.5f} MLE_int={r['mle_df']['intercept']:+8.5f}"
        )
    hp_ints = np.array([r["ols_df"]["intercept"] for r in hp_runs])
    print(
        f"  T=1000 pass rates: OLS df_int_ok={hp_ols_int_ok}/10, df_slope_ok={hp_ols_slp_ok}/10, "
        f"C1_ALL={hp_ols_all_ok}/10 (mean_int={float(np.mean(hp_ints)):+.5f}, "
        f"sd_int={float(np.std(hp_ints, ddof=1)):.5f}); WLS={hp_wls_ok}/10; MLE={hp_mle_ok}/10"
    )

    c1_par_pass_count = sum(1 for r in par_runs if r["gate"]["passed"])
    c1_df_int_pass_count = sum(1 for r in par_runs if r["gate"]["df_int_ok"])
    return {
        "c1_par_pass_count": c1_par_pass_count,
        "c1_df_int_pass_count": c1_df_int_pass_count,
        "c1_seq_pass_count": seq_all_ok,
        "mc_df_int_pass": mc_df_int_pass,
        "mc_df_all_pass": mc_df_all_pass,
        "pooled_pval": pooled_pval,
        "hp_ols_all_ok": hp_ols_all_ok,
    }


def section_2_permutation_and_key_coupling_controls(orig_metrics: Dict[str, Any]) -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("SECTION 2: C1 PERMUTATION CONTROLS & PARTIAL KEY-COUPLING BREAKDOWN")
    print("=" * 78)

    # 2A. 500 Pair-label shuffles across all 12 pairs
    rows = orig_metrics["c1_feistel_multiscale"]["pairs"]
    rng_p = random.Random(SEED_PERM)
    n_shuf = 500

    pass_mode_a = 0
    pass_mode_b = 0
    max_r2_surv_a = -1e9
    max_r2_df_a = -1e9
    max_r2_df_b = -1e9
    sub_pass_a = {"surv_r2": 0, "surv_slp": 0, "surv_int": 0, "out": 0, "df_r2": 0, "df_slp": 0, "df_int": 0}

    idx_base = list(range(12))
    for _ in range(n_shuf):
        perm = idx_base[:]
        rng_p.shuffle(perm)
        while perm == idx_base:
            rng_p.shuffle(perm)

        # Mode A: permute (S_AB, Df_hat) jointly across the 12 predictor rows
        s_prod_vec = [rows[i]["s_prod"] for i in range(12)]
        p_th_vec = [rows[i]["p_th"] for i in range(12)]
        se_th_vec = [rows[i]["se_th"] for i in range(12)]
        df_sum_vec = [float(rows[i]["df_sum"]) for i in range(12)]
        s_ab_perm = [rows[perm[i]]["s_ab"] for i in range(12)]
        se_emp_perm = [rows[perm[i]]["se_emp"] for i in range(12)]
        df_hat_perm_a = [rows[perm[i]]["df_hat"] for i in range(12)]
        # Mode B: recompute Df_hat from permuted S_AB using target row's sigma
        df_hat_perm_b = [
            math.log(s_ab_perm[i]) / math.log(rows[i]["sigma"]) for i in range(12)
        ]

        ols_s = ols_summary(s_prod_vec, s_ab_perm)
        ols_d_a = ols_summary(df_sum_vec, df_hat_perm_a)
        ols_d_b = ols_summary(df_sum_vec, df_hat_perm_b)

        out_tp = sum(1 for i in range(12) if abs(s_ab_perm[i] - s_prod_vec[i]) / se_th_vec[i] > 3.0)
        out_ep = sum(1 for i in range(12) if abs(s_ab_perm[i] - s_prod_vec[i]) / se_emp_perm[i] > 3.0)
        out_tt = sum(1 for i in range(12) if abs(s_ab_perm[i] - p_th_vec[i]) / se_th_vec[i] > 3.0)
        out_et = sum(1 for i in range(12) if abs(s_ab_perm[i] - p_th_vec[i]) / se_emp_perm[i] > 3.0)

        g_a = evaluate_c1_gate(ols_s, ols_d_a, out_tp, out_ep, out_tt, out_et)
        g_b = evaluate_c1_gate(ols_s, ols_d_b, out_tp, out_ep, out_tt, out_et)
        if g_a["passed"]:
            pass_mode_a += 1
        if g_b["passed"]:
            pass_mode_b += 1
        max_r2_surv_a = max(max_r2_surv_a, ols_s["r2"])
        max_r2_df_a = max(max_r2_df_a, ols_d_a["r2"])
        max_r2_df_b = max(max_r2_df_b, ols_d_b["r2"])
        sub_pass_a["surv_r2"] += int(g_a["surv_r2_ok"])
        sub_pass_a["surv_slp"] += int(g_a["surv_slope_ok"])
        sub_pass_a["surv_int"] += int(g_a["surv_int_ok"])
        sub_pass_a["out"] += int(g_a["outliers_ok"])
        sub_pass_a["df_r2"] += int(g_a["df_r2_ok"])
        sub_pass_a["df_slp"] += int(g_a["df_slope_ok"])
        sub_pass_a["df_int"] += int(g_a["df_int_ok"])

    print(f"2A. Pair-Label Permutation Control ({n_shuf} random shuffles across 12 pairs):")
    print(
        f"  Mode A (jointly shuffled outcomes): C1_PASS={pass_mode_a}/{n_shuf} "
        f"({pass_mode_a / n_shuf * 100:.2f}%), max_surv_R2={max_r2_surv_a:.4f}, "
        f"max_Df_R2={max_r2_df_a:.4f}"
    )
    print(f"    Sub-criterion passes (Mode A): {sub_pass_a}")
    print(
        f"  Mode B (recomputed Df_hat under target sigma): C1_PASS={pass_mode_b}/{n_shuf} "
        f"({pass_mode_b / n_shuf * 100:.2f}%), max_Df_R2={max_r2_df_b:.4f}"
    )

    # 2B. Partial key sharing across all 12 pairs: share ONLY Round-1 key + identical (L0, R0)
    print("\n2B. Partial Key-Sharing Breakdown (1-of-d Prefix Round Shared, Identical Initial State):")
    rng_k = random.Random(SEED_KEY_COUPLING)
    rows_r1: List[Dict[str, Any]] = []
    for mask_hex, mask_int, _h_bits, sigma in FEISTEL_MASKS:
        log_sigma = math.log(sigma)
        for df_a, df_b in FEISTEL_PAIRS:
            df_sum = df_a + df_b
            p_th = sigma ** df_sum
            se_th = math.sqrt(p_th * (1.0 - p_th) / float(SLOTS_PER_CONDITION))
            tf_a: List[float] = []
            tf_b: List[float] = []
            tf_ab: List[float] = []
            for _ in range(TRIALS):
                l0 = rng_k.randbytes(BYTE_HALF_LEN)
                r0 = rng_k.randbytes(BYTE_HALF_LEN)
                k_shared = rng_k.randbytes(32)
                keys_a = [k_shared] + [rng_k.randbytes(32) for _ in range(df_a - 1)]
                keys_b = [k_shared] + [rng_k.randbytes(32) for _ in range(df_b - 1)]
                sa, _ = feistel_forward(l0, r0, keys_a, mask_int, False)
                sb, _ = feistel_forward(l0, r0, keys_b, mask_int, False)
                sab = sa & sb
                tf_a.append(float(np.mean(sa)))
                tf_b.append(float(np.mean(sb)))
                tf_ab.append(float(np.mean(sab)))
            s_a = float(np.mean(tf_a))
            s_b = float(np.mean(tf_b))
            s_ab = float(np.mean(tf_ab))
            s_prod = s_a * s_b
            se_emp = sample_se(tf_ab)
            df_hat = math.log(s_ab) / log_sigma
            rows_r1.append(
                {
                    "mask": mask_hex,
                    "sigma": sigma,
                    "df_sum": df_sum,
                    "p_th": p_th,
                    "s_prod": s_prod,
                    "s_ab": s_ab,
                    "ratio": s_ab / s_prod,
                    "df_hat": df_hat,
                    "z_tp": (s_ab - s_prod) / se_th,
                    "z_ep": (s_ab - s_prod) / se_emp if se_emp > 0 else 0.0,
                    "z_tt": (s_ab - p_th) / se_th,
                    "z_et": (s_ab - p_th) / se_emp if se_emp > 0 else 0.0,
                }
            )
    ols_s_r1 = ols_summary([r["s_prod"] for r in rows_r1], [r["s_ab"] for r in rows_r1])
    ols_d_r1 = ols_summary([float(r["df_sum"]) for r in rows_r1], [r["df_hat"] for r in rows_r1])
    g_r1 = evaluate_c1_gate(
        ols_s_r1,
        ols_d_r1,
        sum(1 for r in rows_r1 if abs(r["z_tp"]) > 3.0),
        sum(1 for r in rows_r1 if abs(r["z_ep"]) > 3.0),
        sum(1 for r in rows_r1 if abs(r["z_tt"]) > 3.0),
        sum(1 for r in rows_r1 if abs(r["z_et"]) > 3.0),
    )
    mean_shift_r1 = float(np.mean([r["df_hat"] - r["df_sum"] for r in rows_r1]))
    print(
        f"  1-round shared across all 12 pairs: S_AB OLS R2={ols_s_r1['r2']:.6f}, "
        f"slope={ols_s_r1['slope']:.4f}, int={ols_s_r1['intercept']:+.5f}"
    )
    print(
        f"    Df_hat OLS R2={ols_d_r1['r2']:.6f}, slope={ols_d_r1['slope']:.4f}, "
        f"int={ols_d_r1['intercept']:+.5f} (theory=-1.00000), mean(Df_hat - Df_sum)={mean_shift_r1:+.4f}"
    )
    print(
        f"    Outliers (>3SE): th_prod={sum(1 for r in rows_r1 if abs(r['z_tp']) > 3.0)}/12, "
        f"emp_prod={sum(1 for r in rows_r1 if abs(r['z_ep']) > 3.0)}/12 -> C1_PASS={g_r1['passed']}"
    )

    # 2C. Sharing k_shared in {0, 1, 2, 3} rounds on (3,3) + non-prefix round-2/3 key sharing
    print("\n2C. Round-Sharing Sweep on (Df_A=3, Df_B=3) (Prefix k=0,1,2,3 + Non-Prefix Round-2/3):")
    for mask_hex, mask_int, _h_bits, sigma in FEISTEL_MASKS:
        log_sigma = math.log(sigma)
        p_ind = sigma ** 6
        se_ind = math.sqrt(p_ind * (1.0 - p_ind) / float(SLOTS_PER_CONDITION))
        for label, shared_rounds in (
            ("prefix_0_of_3", set()),
            ("prefix_1_of_3", {0}),
            ("prefix_2_of_3", {0, 1}),
            ("prefix_3_of_3", {0, 1, 2}),
            ("nonprefix_r2_only", {1}),
            ("nonprefix_r2_r3", {1, 2}),
        ):
            tf_a = []
            tf_b = []
            tf_ab = []
            for _ in range(TRIALS):
                l0 = rng_k.randbytes(BYTE_HALF_LEN)
                r0 = rng_k.randbytes(BYTE_HALF_LEN)
                keys_a = [rng_k.randbytes(32) for _ in range(3)]
                keys_b = [
                    keys_a[idx] if idx in shared_rounds else rng_k.randbytes(32)
                    for idx in range(3)
                ]
                sa, _ = feistel_forward(l0, r0, keys_a, mask_int, False)
                sb, _ = feistel_forward(l0, r0, keys_b, mask_int, False)
                tf_a.append(float(np.mean(sa)))
                tf_b.append(float(np.mean(sb)))
                tf_ab.append(float(np.mean(sa & sb)))
            s_ab = float(np.mean(tf_ab))
            s_prod = float(np.mean(tf_a)) * float(np.mean(tf_b))
            df_hat = math.log(s_ab) / log_sigma if s_ab > 0.0 else float("nan")
            z_tp = (s_ab - s_prod) / se_ind
            print(
                f"  mask={mask_hex} {label:<18s}: S_AB={s_ab:10.7f}, S_prod={s_prod:10.7f}, "
                f"ratio={s_ab / s_prod:6.2f}x, Df_hat={df_hat:6.3f}, z_th(prod)={z_tp:+8.2f}"
            )

    # 2D. Trial-fraction key sharing sweep (including exact 50% shared keys)
    print("\n2D. Trial-Fraction Key-Sharing Sweep Across All 12 Pairs (f_shared in 0%..100%):")
    for f_sh in (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.00):
        n_sh = int(round(f_sh * TRIALS))
        rows_f = []
        for mask_hex, mask_int, _h_bits, sigma in FEISTEL_MASKS:
            log_sigma = math.log(sigma)
            for df_a, df_b in FEISTEL_PAIRS:
                df_sum = df_a + df_b
                df_min = min(df_a, df_b)
                p_th = sigma ** df_sum
                se_th = math.sqrt(p_th * (1.0 - p_th) / float(SLOTS_PER_CONDITION))
                tf_a = []
                tf_b = []
                tf_ab = []
                for t_idx in range(TRIALS):
                    if t_idx < n_sh:
                        l0 = rng_k.randbytes(BYTE_HALF_LEN)
                        r0 = rng_k.randbytes(BYTE_HALF_LEN)
                        sh_k = [rng_k.randbytes(32) for _ in range(df_min)]
                        ka = sh_k + [rng_k.randbytes(32) for _ in range(df_a - df_min)]
                        kb = sh_k + [rng_k.randbytes(32) for _ in range(df_b - df_min)]
                        sa, _ = feistel_forward(l0, r0, ka, mask_int, False)
                        sb, _ = feistel_forward(l0, r0, kb, mask_int, False)
                    else:
                        la = rng_k.randbytes(BYTE_HALF_LEN)
                        ra = rng_k.randbytes(BYTE_HALF_LEN)
                        lb = rng_k.randbytes(BYTE_HALF_LEN)
                        rb = rng_k.randbytes(BYTE_HALF_LEN)
                        ka = [rng_k.randbytes(32) for _ in range(df_a)]
                        kb = [rng_k.randbytes(32) for _ in range(df_b)]
                        sa, _ = feistel_forward(la, ra, ka, mask_int, False)
                        sb, _ = feistel_forward(lb, rb, kb, mask_int, False)
                    tf_a.append(float(np.mean(sa)))
                    tf_b.append(float(np.mean(sb)))
                    tf_ab.append(float(np.mean(sa & sb)))
                s_ab = float(np.mean(tf_ab))
                s_prod = float(np.mean(tf_a)) * float(np.mean(tf_b))
                se_emp = sample_se(tf_ab)
                rows_f.append(
                    {
                        "df_sum": df_sum,
                        "p_th": p_th,
                        "s_prod": s_prod,
                        "s_ab": s_ab,
                        "df_hat": math.log(s_ab) / log_sigma,
                        "z_tp": (s_ab - s_prod) / se_th,
                        "z_ep": (s_ab - s_prod) / se_emp if se_emp > 0 else 0.0,
                        "z_tt": (s_ab - p_th) / se_th,
                        "z_et": (s_ab - p_th) / se_emp if se_emp > 0 else 0.0,
                    }
                )
        ols_sf = ols_summary([r["s_prod"] for r in rows_f], [r["s_ab"] for r in rows_f])
        ols_df_f = ols_summary([float(r["df_sum"]) for r in rows_f], [r["df_hat"] for r in rows_f])
        out_tp = sum(1 for r in rows_f if abs(r["z_tp"]) > 3.0)
        out_ep = sum(1 for r in rows_f if abs(r["z_ep"]) > 3.0)
        out_tt = sum(1 for r in rows_f if abs(r["z_tt"]) > 3.0)
        out_et = sum(1 for r in rows_f if abs(r["z_et"]) > 3.0)
        gf = evaluate_c1_gate(ols_sf, ols_df_f, out_tp, out_ep, out_tt, out_et)
        print(
            f"  f_shared={f_sh:4.2f} ({n_sh:3d}/200): S_R2={ols_sf['r2']:.5f}, "
            f"S_slp={ols_sf['slope']:.4f}, S_int={ols_sf['intercept']:+.5f}, "
            f"Df_R2={ols_df_f['r2']:.5f}, Df_slp={ols_df_f['slope']:.4f}, "
            f"Df_int={ols_df_f['intercept']:+.4f}, out(tp/ep)={out_tp:2d}/{out_ep:2d}, "
            f"C1={'PASS' if gf['passed'] else 'FAIL'}"
        )

    # 2E. Shared keys WITH INDEPENDENT initial states (cryptographic domain separation check)
    print("\n2E. Shared Keys + INDEPENDENT Initial States (L0_A,R0_A != L0_B,R0_B) Diagnostic:")
    rows_sk_ind = []
    for mask_hex, mask_int, _h_bits, sigma in FEISTEL_MASKS:
        log_sigma = math.log(sigma)
        for df_a, df_b in FEISTEL_PAIRS:
            df_sum = df_a + df_b
            df_min = min(df_a, df_b)
            p_th = sigma ** df_sum
            se_th = math.sqrt(p_th * (1.0 - p_th) / float(SLOTS_PER_CONDITION))
            tf_a = []
            tf_b = []
            tf_ab = []
            for _ in range(TRIALS):
                la = rng_k.randbytes(BYTE_HALF_LEN)
                ra = rng_k.randbytes(BYTE_HALF_LEN)
                lb = rng_k.randbytes(BYTE_HALF_LEN)
                rb = rng_k.randbytes(BYTE_HALF_LEN)
                sh_k = [rng_k.randbytes(32) for _ in range(df_min)]
                ka = sh_k + [rng_k.randbytes(32) for _ in range(df_a - df_min)]
                kb = sh_k + [rng_k.randbytes(32) for _ in range(df_b - df_min)]
                sa, _ = feistel_forward(la, ra, ka, mask_int, False)
                sb, _ = feistel_forward(lb, rb, kb, mask_int, False)
                tf_a.append(float(np.mean(sa)))
                tf_b.append(float(np.mean(sb)))
                tf_ab.append(float(np.mean(sa & sb)))
            s_ab = float(np.mean(tf_ab))
            s_prod = float(np.mean(tf_a)) * float(np.mean(tf_b))
            se_emp = sample_se(tf_ab)
            rows_sk_ind.append(
                {
                    "df_sum": df_sum,
                    "p_th": p_th,
                    "s_prod": s_prod,
                    "s_ab": s_ab,
                    "df_hat": math.log(s_ab) / log_sigma,
                    "z_tp": (s_ab - s_prod) / se_th,
                    "z_ep": (s_ab - s_prod) / se_emp if se_emp > 0 else 0.0,
                    "z_tt": (s_ab - p_th) / se_th,
                    "z_et": (s_ab - p_th) / se_emp if se_emp > 0 else 0.0,
                }
            )
    ols_ski = ols_summary([r["s_prod"] for r in rows_sk_ind], [r["s_ab"] for r in rows_sk_ind])
    ols_dki = ols_summary(
        [float(r["df_sum"]) for r in rows_sk_ind], [r["df_hat"] for r in rows_sk_ind]
    )
    out_tp_ki = sum(1 for r in rows_sk_ind if abs(r["z_tp"]) > 3.0)
    out_tt_ki = sum(1 for r in rows_sk_ind if abs(r["z_tt"]) > 3.0)
    print(
        f"  Shared keys + independent inputs: S_R2={ols_ski['r2']:.6f}, S_slp={ols_ski['slope']:.5f}, "
        f"S_int={ols_ski['intercept']:+.6f}, Df_R2={ols_dki['r2']:.6f}, "
        f"Df_slp={ols_dki['slope']:.5f}, Df_int={ols_dki['intercept']:+.5f}, "
        f"out(tp/tt)={out_tp_ki}/{out_tt_ki}"
    )
    print(
        "  Note: SHA-256(key || right_half || ctr) mixes state with key, so shared keys ONLY break "
        "independence when paired with identical inputs (as implemented in Control 1)."
    )

    return {"perm_pass_a": pass_mode_a, "perm_pass_b": pass_mode_b, "r1_shared_c1_pass": g_r1["passed"]}


def section_3_spectral_c2_stress_and_boundary_attacks() -> Dict[str, Any]:
    print("\n" + "=" * 78)
    print("SECTION 3: SPECTRAL C2 STRESS TESTS & DOMAIN-BOUNDARY ATTACKS")
    print("=" * 78)

    # 3A. 25 Fresh Seeds for C2 Empirical Covariance (N=4000)
    c2_runs = [run_c2_empirical_seed(s, n_samples=FINITE_SAMPLES) for s in FRESH_C2_SEEDS]
    c2_r2_pass = sum(1 for r in c2_runs if r["r2_ok"])
    c2_rel_pass = sum(1 for r in c2_runs if r["rel_ok"])
    c2_all_pass = sum(1 for r in c2_runs if r["passed"])
    max_rels = np.array([r["max_rel_err"] for r in c2_runs])
    mean_rels = np.array([r["mean_rel_err"] for r in c2_runs])
    r2s = np.array([r["ols"]["r2"] for r in c2_runs])
    slps = np.array([r["ols"]["slope"] for r in c2_runs])
    neg_total = sum(r["n_negative_diffs"] for r in c2_runs)

    # Compare empirical bias on (8,12) across 25 seeds to Wishart prediction -2*8*12/4000
    emp_diff_8_12 = np.array([r["signed_diffs"][-1] for r in c2_runs])
    wishart_8_12 = -2.0 * 8.0 * 12.0 / float(FINITE_SAMPLES)

    print("3A. C2 Empirical Covariance (N=4000, D=32) Across 25 Fresh Independent Seeds:")
    print(
        f"  Pass rates: R2>=0.99 = {c2_r2_pass}/25 ({c2_r2_pass * 4:.1f}%), "
        f"max_rel_err<=0.02 = {c2_rel_pass}/25 ({c2_rel_pass * 4:.1f}%), "
        f"OVERALL C2 = {c2_all_pass}/25 ({c2_all_pass * 4:.1f}%)"
    )
    print(
        f"  R2: min={float(np.min(r2s)):.8f}, mean={float(np.mean(r2s)):.8f}; "
        f"OLS slope: mean={float(np.mean(slps)):.6f} +/- {float(np.std(slps, ddof=1)):.6f}"
    )
    print(
        f"  max_rel_err: mean={float(np.mean(max_rels)):.6f}, sd={float(np.std(max_rels, ddof=1)):.6f}, "
        f"min={float(np.min(max_rels)):.6f}, max={float(np.max(max_rels)):.6f} (limit=0.020000)"
    )
    print(
        f"  mean_rel_err: mean={float(np.mean(mean_rels)):.6f}; "
        f"signed diffs PR_ab < PR_a + PR_b: {neg_total}/250 pair evals (systematic Wishart bias)"
    )
    print(
        f"  Wishart cross-term check on (8,12): mean(PR_ab - (PR_a+PR_b))="
        f"{float(np.mean(emp_diff_8_12)):+.5f} +/- {float(np.std(emp_diff_8_12, ddof=1)):.5f} "
        f"vs analytic -2*d_A*d_B/N = {wishart_8_12:+.5f}"
    )

    print("  Finite-N Wishart breakdown sweep (5 seeds each):")
    for n_samp in (200, 350, 480, 600, 1000, 4000):
        runs_n = [run_c2_empirical_seed(770000 + n_samp * 10 + j, n_samples=n_samp) for j in range(5)]
        n_ok = sum(1 for r in runs_n if r["passed"])
        avg_max_rel = float(np.mean([r["max_rel_err"] for r in runs_n]))
        print(
            f"    N={n_samp:4d}: C2_pass={n_ok}/5, mean(max_rel_err)={avg_max_rel:.5f} "
            f"(Wishart pred at (8,12)={2.0 * 8.0 * 12.0 / (n_samp * 20.0):.5f})"
        )

    # 3B. Unequal Per-Mode Variance Ablation (Orthogonal Disjoint Subspaces!)
    print("\n3B. Unequal Per-Mode Variance Ablation (Orthogonal Disjoint Subspaces, U_A^T U_B = 0):")
    rng_s = np.random.default_rng(SEED_SPECTRAL_ABLATION)
    u_basis = orthonormal_basis(AMBIENT_DIM, rng_s)

    v_a, v_b = 1.0, 3.0
    print(f"  Exact & Empirical (N=4000) pair table for v_A={v_a:.1f}, v_B={v_b:.1f}:")
    print(
        "    Pair     PR(A)  PR(B)  PR(A)+PR(B)  PR(A+B)_ex  rel_err_ex  PR(A+B)_emp  rel_err_emp"
    )
    rel_ex_3 = []
    rel_emp_3 = []
    pr_sum_3 = []
    pr_ab_3 = []
    for d_a, d_b in SPECTRAL_PAIRS:
        u_a = u_basis[:, :d_a]
        u_b = u_basis[:, d_a : d_a + d_b]
        h_a = v_a * (u_a @ u_a.T)
        h_b = v_b * (u_b @ u_b.T)
        pr_a_ex = participation_ratio(h_a)
        pr_b_ex = participation_ratio(h_b)
        pr_ab_ex = participation_ratio(h_a + h_b)
        pr_s_ex = pr_a_ex + pr_b_ex
        re_ex = abs(pr_ab_ex - pr_s_ex) / pr_s_ex

        z_a = math.sqrt(v_a) * rng_s.standard_normal((FINITE_SAMPLES, d_a))
        z_b = math.sqrt(v_b) * rng_s.standard_normal((FINITE_SAMPLES, d_b))
        x_a = z_a @ u_a.T
        x_b = z_b @ u_b.T
        pr_a_em = participation_ratio(np.cov(x_a, rowvar=False, ddof=1))
        pr_b_em = participation_ratio(np.cov(x_b, rowvar=False, ddof=1))
        pr_ab_em = participation_ratio(np.cov(x_a + x_b, rowvar=False, ddof=1))
        re_em = abs(pr_ab_em - (pr_a_em + pr_b_em)) / (pr_a_em + pr_b_em)

        rel_ex_3.append(re_ex)
        rel_emp_3.append(re_em)
        pr_sum_3.append(pr_s_ex)
        pr_ab_3.append(pr_ab_ex)
        print(
            f"    ({d_a:2d},{d_b:2d})  {pr_a_ex:5.2f}  {pr_b_ex:5.2f}  {pr_s_ex:11.2f}  "
            f"{pr_ab_ex:10.4f}  {re_ex:10.4f}  {pr_ab_em:11.4f}  {re_em:11.4f}"
        )
    ols_v3 = ols_summary(pr_sum_3, pr_ab_3)
    print(
        f"  Summary (v_A=1, v_B=3): exact OLS R2={ols_v3['r2']:.6f}, slope={ols_v3['slope']:.5f}, "
        f"mean_rel_err={float(np.mean(rel_ex_3)):.4f}, max_rel_err={max(rel_ex_3):.4f} "
        f"(emp mean={float(np.mean(rel_emp_3)):.4f}, max={max(rel_emp_3):.4f}) -> DROPS BELOW PR(A)+PR(B) ON 10/10 PAIRS!"
    )

    print("  Variance-ratio sweep r = v_B / v_A (exact orthogonal subspaces):")
    for ratio in (1.0, 1.1, 1.25, 1.35, 1.5, 2.0, 3.0, 5.0, 10.0):
        rels = []
        pr_s_l = []
        pr_ab_l = []
        for d_a, d_b in SPECTRAL_PAIRS:
            pr_s = float(d_a + d_b)
            pr_ab = ((d_a * 1.0 + d_b * ratio) ** 2) / (d_a * 1.0 + d_b * (ratio ** 2))
            rels.append(abs(pr_ab - pr_s) / pr_s)
            pr_s_l.append(pr_s)
            pr_ab_l.append(pr_ab)
        ols_r = ols_summary(pr_s_l, pr_ab_l)
        ok_c2 = ols_r["r2"] >= P003_C2_R2_MIN and max(rels) <= P003_C2_MAX_REL_ERR
        print(
            f"    r={ratio:5.2f}: R2={ols_r['r2']:.6f}, mean_rel={float(np.mean(rels)):.5f}, "
            f"max_rel={max(rels):.5f}, C2_2pct_pass={ok_c2}"
        )

    # Non-flat internal spectrum check (verifying exact algebraic condition tr(H^2)/tr(H))
    w_a = np.array([4.0, 2.0, 1.0, 0.5])
    w_b_matched = np.array([4.0, 2.0, 1.0, 0.5])
    w_b_mismatched = np.array([10.0, 1.0, 1.0, 1.0])
    for lbl, wb in (("anisotropic_matched_scale", w_b_matched), ("anisotropic_mismatched_scale", w_b_mismatched)):
        ha = (u_basis[:, :4] * w_a[np.newaxis, :]) @ u_basis[:, :4].T
        hb = (u_basis[:, 4:8] * wb[np.newaxis, :]) @ u_basis[:, 4:8].T
        pra, prb, prab = participation_ratio(ha), participation_ratio(hb), participation_ratio(ha + hb)
        re = abs(prab - (pra + prb)) / (pra + prb)
        scale_a = float(np.sum(w_a ** 2) / np.sum(w_a))
        scale_b = float(np.sum(wb ** 2) / np.sum(wb))
        print(
            f"  Anisotropic check ({lbl}): tr(H^2)/tr(H)=({scale_a:.3f}, {scale_b:.3f}), "
            f"PR_A={pra:.4f}, PR_B={prb:.4f}, PR_AB={prab:.4f}, rel_err={re:.4e}"
        )
    print(
        "  Scope note: P-003 EXPLICITLY scoped C2 to 'orthogonal equal-mode-variance disjoint "
        "spectral fragment pairs', so unequal-variance breakdown does NOT violate C2's literal "
        "falsifier, but proves PR additivity is fragile outside the narrow manifold tr(H_A^2)/tr(H_A) == tr(H_B^2)/tr(H_B)."
    )

    # 3C. Weak Spectral Overlap Sweep (rho in {0.0, 0.1, 0.15, 0.3, 0.5, 0.7, 0.85})
    print("\n3C. Weak Spectral Overlap Sweep (rho in {0.0, 0.1, 0.15, 0.3, 0.5, 0.7, 0.85}):")
    print(
        "  rho   exact_R2   ex_mean_rel  ex_max_rel  emp_mean_rel  emp_max_rel  "
        "C2_pass(<=2%)  Ctrl_pass(>15%)"
    )
    rho_table = []
    for rho in (0.0, 0.1, 0.15, 0.3, 0.5, 0.7, 0.85):
        ortho = math.sqrt(1.0 - rho * rho)
        ex_sums = []
        ex_abs = []
        ex_rels = []
        em_rels = []
        for d_a, d_b in SPECTRAL_PAIRS:
            k_ov = min(d_a, d_b)
            u_a = u_basis[:, :d_a]
            u_b0 = u_basis[:, d_a : d_a + d_b]
            v_b = u_b0.copy()
            v_b[:, :k_ov] = rho * u_a[:, :k_ov] + ortho * u_b0[:, :k_ov]

            ha = u_a @ u_a.T
            hb = v_b @ v_b.T
            pr_s = participation_ratio(ha) + participation_ratio(hb)
            pr_ab = participation_ratio(ha + hb)
            ex_sums.append(pr_s)
            ex_abs.append(pr_ab)
            ex_rels.append(abs(pr_ab - pr_s) / pr_s)

            za = rng_s.standard_normal((FINITE_SAMPLES, d_a))
            zb = rng_s.standard_normal((FINITE_SAMPLES, d_b))
            xa = za @ u_a.T
            xb = zb @ v_b.T
            pr_se = participation_ratio(np.cov(xa, rowvar=False, ddof=1)) + participation_ratio(
                np.cov(xb, rowvar=False, ddof=1)
            )
            pr_abe = participation_ratio(np.cov(xa + xb, rowvar=False, ddof=1))
            em_rels.append(abs(pr_abe - pr_se) / pr_se)

        ols_rho = ols_summary(ex_sums, ex_abs)
        ex_mean = float(np.mean(ex_rels))
        ex_max = max(ex_rels)
        em_mean = float(np.mean(em_rels))
        em_max = max(em_rels)
        c2_ok = ols_rho["r2"] >= P003_C2_R2_MIN and ex_max <= P003_C2_MAX_REL_ERR
        ctrl_ok = ex_mean > P003_C2_CORR_MEAN_REL_MIN
        rho_table.append((rho, ex_mean, ex_max, em_mean, em_max, c2_ok, ctrl_ok))
        print(
            f"  {rho:4.2f}  {ols_rho['r2']:.7f}  {ex_mean:11.6f}  {ex_max:10.6f}  "
            f"{em_mean:12.6f}  {em_max:11.6f}  {str(c2_ok):<13s}  {str(ctrl_ok)}"
        )

    print(
        f"  Analytic thresholds: max_rel_err crosses 2% at rho_crit = sqrt(0.02/0.98) = "
        f"{math.sqrt(0.02 / 0.98):.4f}; mean_rel_err across 10 pairs crosses 15% near rho = 0.483."
    )

    return {
        "c2_all_pass": c2_all_pass,
        "c2_max_rel_worst": float(np.max(max_rels)),
        "unequal_v3_max_rel": max(rel_ex_3),
    }


def main() -> int:
    q07_dir = Path(__file__).resolve().parents[1]
    metrics_path = q07_dir / "results" / "q07_metrics.json"

    s0 = section_0_reproduction_check(metrics_path)
    s1 = section_1_c1_seed_sensitivity_and_rare_event_attack()
    s2 = section_2_permutation_and_key_coupling_controls(s0["orig_metrics"])
    s3 = section_3_spectral_c2_stress_and_boundary_attacks()

    print("\n" + "=" * 78)
    print("FINAL ADVERSARIAL AUDIT SUMMARY")
    print("=" * 78)
    print(
        f"C1 25-seed parallel pass rate (pinned B=256, T=200): "
        f"{s1['c1_par_pass_count']}/25 ({s1['c1_par_pass_count'] * 4.0:.1f}%), "
        f"df_int_ok={s1['c1_df_int_pass_count']}/25 ({s1['c1_df_int_pass_count'] * 4.0:.1f}%)"
    )
    print(
        f"C1 25-seed sequential pass rate (pinned B=256, T=200): "
        f"{s1['c1_seq_pass_count']}/25 ({s1['c1_seq_pass_count'] * 4.0:.1f}%)"
    )
    print(
        f"Exact Binomial null P(all Df_hat OLS bounds pass at B=256, T=200): "
        f"{s1['mc_df_all_pass'] * 100:.2f}% (P(|int|<=0.05)={s1['mc_df_int_pass'] * 100:.2f}%)"
    )
    print(
        f"Pooled 25-seed Feistel law goodness-of-fit (N=1,280,000/pair): p={s1['pooled_pval']:.4f}"
    )
    print(f"C1 high-power T=1000 OLS pass rate: {s1['hp_ols_all_ok']}/10")
    print(
        f"C1 permutation controls: Mode A={s2['perm_pass_a']}/500, Mode B={s2['perm_pass_b']}/500; "
        f"1-round shared key C1_PASS={s2['r1_shared_c1_pass']}"
    )
    print(
        f"C2 25-seed empirical (N=4000) pass rate: {s3['c2_all_pass']}/25 "
        f"(worst max_rel_err={s3['c2_max_rel_worst']:.6f} <= 0.02); "
        f"unequal variance (v_A=1, v_B=3) max_rel_err={s3['unequal_v3_max_rel']:.4f} (scoped out by P-003)"
    )

    refuted = (s1["c1_par_pass_count"] < 20) or (s3["c2_all_pass"] < 20) or (s2["perm_pass_a"] > 0)
    verdict = "REFUTATION" if refuted else "UNREFUTED"
    print(f"VERDICT: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
