#!/usr/bin/env python3
"""Fresh P-005 verification for Q7 (q07_multiscale) in Living Formula v2.3.

Implements from scratch:
  - C1: 12 independent Feistel (Df_A, Df_B) pairs across masks 0x01 (h=1,
    sigma=0.5) and 0x03 (h=2, sigma=0.25) at B=256 bytes/half, T=1000 trials
    (256,000 byte slots per pair), exact d-round invertibility on every trial,
    parallel AND sequential composition, OLS survival fit, 3-SE consistency,
    delta-method inverse-variance WLS (both empirical-variance and
    theoretical-variance weights), exact Binomial MLE, and unweighted OLS.
  - C2: 10 orthogonal equal-mode-variance disjoint spectral subspace pairs
    inside D=32 (both exact analytical and N_samples=4000 finite-sample
    empirical covariance) testing DF-EMB-01 participation-ratio additivity.
  - Controls & diagnostics:
      1. Shared-key correlated Feistel negative control (T=1000)
      2. Non-orthogonal spectral overlap negative control (rho=0.85)
      3. Tensor-product spectral scope diagnostic (rho_A kron rho_B)
  - FormalGen Lean 4.35.0 certification, chained evidence sealing against Q25
    upstream receipt, and zero-search q25_sigma -> q07_multiscale chain check.

ASCII only. Deterministic across repeat runs.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import statistics
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

# --------------------------------------------------------------------------- #
# Pinned P-005 constants & implementer seed choices
# --------------------------------------------------------------------------- #
B_BYTES = 256
T_TRIALS = 1000
N_SLOTS = B_BYTES * T_TRIALS  # 256,000 byte slots per pair

FEISTEL_MASKS: Tuple[Tuple[int, str, int, float], ...] = (
    (0x01, "0x01", 1, 0.5),
    (0x03, "0x03", 2, 0.25),
)
FEISTEL_PAIRS: Tuple[Tuple[int, int], ...] = (
    (1, 1),
    (1, 2),
    (1, 3),
    (2, 2),
    (2, 3),
    (3, 3),
)

SPECTRAL_DIM = 32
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
SPECTRAL_N_SAMPLES = 4000
SPECTRAL_CORR_RHO = 0.85

# Implementer-chosen deterministic seeds (documented in VERDICT.md Provenance)
SEED_C1_PARALLEL = 20260701
SEED_C1_SEQUENTIAL = 20260702
SEED_CTRL_SHARED_KEY = 20260703
SEED_C2_BASIS = 20260704
SEED_C2_EMPIRICAL = 20260705
SEED_CTRL_SPECTRAL_EMP = 20260706
SEED_DIAG_TENSOR = 20260707

UPSTREAM_Q25_RECEIPT_HASH = (
    "662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13"
)

# Precomputed big-endian uint32 counter words for B=256 (8 SHA-256 blocks)
_NUM_BLOCKS = (B_BYTES + 31) // 32
_CTR_WORDS: Tuple[bytes, ...] = tuple(
    struct.pack(">I", ctr) for ctr in range(_NUM_BLOCKS)
)


# --------------------------------------------------------------------------- #
# Atomic I/O and FormalGen bootstrap
# --------------------------------------------------------------------------- #
def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="ascii")
    os.replace(tmp_path, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _bootstrap_formalgen(script_path: Path) -> Path:
    for cand in script_path.resolve().parents:
        fg_dir = cand / "FORMALGEN"
        if (fg_dir / "formalgen" / "pipeline.py").is_file():
            if str(fg_dir) not in sys.path:
                sys.path.insert(0, str(fg_dir))
            return fg_dir
    raise RuntimeError(f"Cannot locate THOUGHT/LAB/FORMALGEN from {script_path}")


# --------------------------------------------------------------------------- #
# Cryptographic SHA-256 counter-mode masked Feistel substrate
# --------------------------------------------------------------------------- #
def sha256_ctr_stream(key: bytes, state: bytes, n_bytes: int = B_BYTES) -> bytes:
    """Deterministic SHA-256 counter-mode stream over key || state || uint32_be(ctr)."""
    base = hashlib.sha256()
    base.update(key)
    base.update(state)
    blocks: List[bytes] = []
    n_blocks = (n_bytes + 31) // 32
    for ctr in range(n_blocks):
        h = base.copy()
        h.update(_CTR_WORDS[ctr] if ctr < len(_CTR_WORDS) else struct.pack(">I", ctr))
        blocks.append(h.digest())
    return b"".join(blocks)[:n_bytes]


def _self_check_ctr_stream() -> None:
    """Confirm incremental-copy SHA-256 matches naive direct concatenation bit-for-bit."""
    k = hashlib.sha256(b"q07-ctr-check-key").digest()
    s = bytes((i * 37 + 11) & 0xFF for i in range(B_BYTES))
    fast = sha256_ctr_stream(k, s, B_BYTES)
    naive = b"".join(
        hashlib.sha256(k + s + struct.pack(">I", c)).digest()
        for c in range(_NUM_BLOCKS)
    )[:B_BYTES]
    if fast != naive:
        raise RuntimeError("SHA-256 counter-mode stream self-check failed")


def run_feistel_rounds(
    left_0: bytes,
    right_0: bytes,
    keys: Sequence[bytes],
    mask: int,
    split_at: int | None = None,
) -> Tuple[np.ndarray, int, np.ndarray | None, np.ndarray | None]:
    """Run len(keys) masked Feistel rounds and verify exact inverse recovery.

    Returns:
      surv_all: bool ndarray of length B (1 iff every round perturbation byte == 0)
      residual_bytes: total mismatching bytes after exact d-round inversion (must be 0)
      surv_prefix: optional bool ndarray for first `split_at` rounds
      surv_suffix: optional bool ndarray for remaining rounds after `split_at`
    """
    n_bytes = len(left_0)
    left_arr = np.frombuffer(left_0, dtype=np.uint8)
    right_bytes = right_0

    any_pert_all = np.zeros(n_bytes, dtype=np.uint8)
    any_pert_pre = np.zeros(n_bytes, dtype=np.uint8) if split_at is not None else None
    any_pert_post = np.zeros(n_bytes, dtype=np.uint8) if split_at is not None else None

    for r_idx, key in enumerate(keys):
        stream = sha256_ctr_stream(key, right_bytes, n_bytes)
        pert = np.bitwise_and(np.frombuffer(stream, dtype=np.uint8), mask)
        np.bitwise_or(any_pert_all, pert, out=any_pert_all)
        if split_at is not None:
            if r_idx < split_at:
                np.bitwise_or(any_pert_pre, pert, out=any_pert_pre)
            else:
                np.bitwise_or(any_pert_post, pert, out=any_pert_post)
        next_right = np.bitwise_xor(left_arr, pert)
        left_arr = np.frombuffer(right_bytes, dtype=np.uint8)
        right_bytes = next_right.tobytes()

    # Exact d-round inverse from (left_d, right_d) back to (left_0, right_0)
    inv_left = left_arr
    inv_right = np.frombuffer(right_bytes, dtype=np.uint8)
    for key in reversed(keys):
        prev_right_bytes = inv_left.tobytes()
        stream_inv = sha256_ctr_stream(key, prev_right_bytes, n_bytes)
        pert_inv = np.bitwise_and(np.frombuffer(stream_inv, dtype=np.uint8), mask)
        prev_left = np.bitwise_xor(inv_right, pert_inv)
        inv_right = inv_left
        inv_left = prev_left

    orig_left = np.frombuffer(left_0, dtype=np.uint8)
    orig_right = np.frombuffer(right_0, dtype=np.uint8)
    residual = int(np.count_nonzero(inv_left != orig_left)) + int(
        np.count_nonzero(inv_right != orig_right)
    )

    surv_all = any_pert_all == 0
    surv_pre = (any_pert_pre == 0) if any_pert_pre is not None else None
    surv_post = (any_pert_post == 0) if any_pert_post is not None else None
    return surv_all, residual, surv_pre, surv_post


# --------------------------------------------------------------------------- #
# Regression & statistical estimators
# --------------------------------------------------------------------------- #
def fit_ols(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float]:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    x_bar = float(np.mean(x))
    y_bar = float(np.mean(y))
    dx = x - x_bar
    dy = y - y_bar
    s_xx = float(np.dot(dx, dx))
    if s_xx <= 0.0:
        raise ValueError("Zero variance in OLS predictor x")
    slope = float(np.dot(dx, dy) / s_xx)
    intercept = float(y_bar - slope * x_bar)
    y_hat = slope * x + intercept
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum(dy ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    ss_id = float(np.sum((y - x) ** 2))
    r2_id = 1.0 - ss_id / ss_tot if ss_tot > 0.0 else 1.0
    rmse = float(math.sqrt(ss_res / len(y)))
    rmse_id = float(math.sqrt(ss_id / len(y)))
    max_abs_err = float(np.max(np.abs(y - x)))
    return {
        "r2": r2,
        "slope": slope,
        "intercept": intercept,
        "r2_identity": r2_id,
        "rmse_fit": rmse,
        "rmse_identity": rmse_id,
        "max_abs_err": max_abs_err,
    }


def fit_wls(
    xs: Sequence[float], ys: Sequence[float], weights: Sequence[float]
) -> Dict[str, Any]:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if np.any(w <= 0.0) or not np.all(np.isfinite(w)):
        raise ValueError("WLS weights must be strictly positive and finite")
    w_sum = float(np.sum(w))
    x_w = float(np.sum(w * x) / w_sum)
    y_w = float(np.sum(w * y) / w_sum)
    dx = x - x_w
    dy = y - y_w
    s_xx = float(np.sum(w * dx * dx))
    if s_xx <= 0.0:
        raise ValueError("Zero weighted variance in WLS predictor x")
    slope = float(np.sum(w * dx * dy) / s_xx)
    intercept = float(y_w - slope * x_w)
    y_hat = slope * x + intercept
    ss_res_w = float(np.sum(w * (y - y_hat) ** 2))
    ss_tot_w = float(np.sum(w * dy * dy))
    r2_w = 1.0 - ss_res_w / ss_tot_w if ss_tot_w > 0.0 else 1.0
    chi2_identity = float(np.sum(w * (y - x) ** 2))
    chi2_fit = ss_res_w
    # Asymptotic variance-covariance under known delta-method weights: (X^T W X)^(-1)
    xtx = np.array(
        [
            [w_sum, float(np.sum(w * x))],
            [float(np.sum(w * x)), float(np.sum(w * x * x))],
        ],
        dtype=np.float64,
    )
    cov = np.linalg.inv(xtx)
    se_intercept = float(math.sqrt(max(cov[0, 0], 0.0)))
    se_slope = float(math.sqrt(max(cov[1, 1], 0.0)))
    return {
        "r2_weighted": r2_w,
        "slope": slope,
        "intercept": intercept,
        "se_slope": se_slope,
        "se_intercept": se_intercept,
        "chi2_identity": chi2_identity,
        "chi2_fit": chi2_fit,
        "dof_identity": int(len(x)),
        "dof_fit": int(len(x) - 2),
        "weight_min": float(np.min(w)),
        "weight_max": float(np.max(w)),
        "weight_ratio_max_min": float(np.max(w) / np.min(w)),
    }


def fit_binomial_mle(
    xs: Sequence[float],
    sigmas: Sequence[float],
    k_counts: Sequence[int],
    n_slots: int,
) -> Dict[str, Any]:
    """Exact Binomial MLE for p_i(a, b) = sigma_i ** (a + b * x_i).

    Log-likelihood in (a, b) is globally strictly concave on {a + b * x_i > 0}.
    Uses exact analytical gradient + Hessian via damped Newton-Raphson, cross-checked
    against scipy L-BFGS-B.
    """
    x = np.asarray(xs, dtype=np.float64)
    log_s = np.log(np.asarray(sigmas, dtype=np.float64))
    k = np.asarray(k_counts, dtype=np.float64)
    n_val = float(n_slots)

    def _eval(params: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        eta = a + b * x
        if np.any(eta <= 1e-12):
            return -math.inf, np.zeros(2), np.zeros((2, 2))
        log_p = eta * log_s
        p = np.exp(log_p)
        if np.any(p >= 1.0 - 1e-15) or np.any(p <= 0.0):
            return -math.inf, np.zeros(2), np.zeros((2, 2))
        log_1mp = np.log1p(-p)
        ll = float(np.sum(k * log_p + (n_val - k) * log_1mp))
        # Exact gradient of LL wrt eta_i: L_i * (k_i - N * p_i) / (1 - p_i)
        d_eta = log_s * (k - n_val * p) / (1.0 - p)
        grad = np.array([float(np.sum(d_eta)), float(np.sum(d_eta * x))], dtype=np.float64)
        # Exact second derivative wrt eta_i: -L_i^2 * p_i * (N - k_i) / (1 - p_i)^2
        d2_eta = -(log_s ** 2) * p * (n_val - k) / ((1.0 - p) ** 2)
        h00 = float(np.sum(d2_eta))
        h01 = float(np.sum(d2_eta * x))
        h11 = float(np.sum(d2_eta * x * x))
        hess = np.array([[h00, h01], [h01, h11]], dtype=np.float64)
        return ll, grad, hess

    # Initialize from WLS-safe feasible point: fit unconstrained or start at (0, 1)
    # If empirical Df_hat suggests a better feasible starting point, use it.
    df_hat_init = np.log(np.clip(k / n_val, 1e-12, 1.0 - 1e-12)) / log_s
    ols_init = fit_ols(xs, df_hat_init.tolist())
    cand = np.array([ols_init["intercept"], ols_init["slope"]], dtype=np.float64)
    if np.all(cand[0] + cand[1] * x > 0.05):
        params = cand
    else:
        params = np.array([0.0, 1.0], dtype=np.float64)

    ll, grad, hess = _eval(params)
    converged = False
    for _ in range(100):
        grad_norm = float(np.linalg.norm(grad))
        if grad_norm < 1e-11:
            converged = True
            break
        # Maximize LL => step = -inv(H) @ grad (since H is negative definite)
        try:
            step = -np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        alpha = 1.0
        accepted_step = False
        while alpha >= 1e-12:
            trial = params + alpha * step
            ll_new, g_new, h_new = _eval(trial)
            if math.isfinite(ll_new) and ll_new >= ll - 1e-12:
                params = trial
                ll, grad, hess = ll_new, g_new, h_new
                accepted_step = True
                break
            alpha *= 0.5
        if not accepted_step:
            break

    # Cross-check with scipy BFGS if Newton did not reach tight gradient
    if not converged:
        res = minimize(
            lambda p: -_eval(p)[0] if math.isfinite(_eval(p)[0]) else 1e30,
            params,
            jac=lambda p: -_eval(p)[1],
            method="BFGS",
        )
        ll_b, g_b, h_b = _eval(res.x)
        if math.isfinite(ll_b) and ll_b >= ll:
            params, ll, grad, hess = res.x, ll_b, g_b, h_b
            converged = float(np.linalg.norm(grad)) < 1e-6

    # Observed Fisher information = -Hessian
    fisher_obs = -hess
    cov = np.linalg.inv(fisher_obs)
    se_intercept = float(math.sqrt(max(cov[0, 0], 0.0)))
    se_slope = float(math.sqrt(max(cov[1, 1], 0.0)))

    ll_null, _, _ = _eval(np.array([0.0, 1.0], dtype=np.float64))
    p_sat = np.clip(k / n_val, 1e-15, 1.0 - 1e-15)
    ll_sat = float(np.sum(k * np.log(p_sat) + (n_val - k) * np.log1p(-p_sat)))
    deviance = float(max(0.0, 2.0 * (ll_sat - ll)))
    lrt_vs_null = float(max(0.0, 2.0 * (ll - ll_null)))

    return {
        "intercept": float(params[0]),
        "slope": float(params[1]),
        "se_intercept": se_intercept,
        "se_slope": se_slope,
        "log_likelihood": ll,
        "null_log_likelihood": ll_null,
        "lrt_vs_identity": lrt_vs_null,
        "deviance": deviance,
        "deviance_dof": int(len(x) - 2),
        "grad_norm": float(np.linalg.norm(grad)),
        "converged": bool(converged),
    }


# --------------------------------------------------------------------------- #
# Experiment C1: Feistel multiscale composition (parallel, sequential, control)
# --------------------------------------------------------------------------- #
def _summarize_feistel_suite(
    suite_name: str,
    pair_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    s_prod = [r["S_prod"] for r in pair_rows]
    s_ab = [r["S_AB"] for r in pair_rows]
    p_th = [r["p_th"] for r in pair_rows]
    x_sum = [float(r["Df_sum"]) for r in pair_rows]
    df_hat = [r["Df_hat"] for r in pair_rows]
    sigmas = [r["sigma"] for r in pair_rows]
    k_counts = [int(r["k_AB"]) for r in pair_rows]
    w_emp = [r["w_delta_emp"] for r in pair_rows]
    w_th = [r["w_delta_th"] for r in pair_rows]

    ols_survival_vs_prod = fit_ols(s_prod, s_ab)
    ols_survival_vs_th = fit_ols(p_th, s_ab)
    wls_df_emp = fit_wls(x_sum, df_hat, w_emp)
    wls_df_th = fit_wls(x_sum, df_hat, w_th)
    mle_df = fit_binomial_mle(x_sum, sigmas, k_counts, N_SLOTS)
    ols_df_unweighted = fit_ols(x_sum, df_hat)

    out_th = sum(1 for r in pair_rows if abs(r["z_th"]) > 3.0)
    out_emp = sum(1 for r in pair_rows if abs(r["z_emp"]) > 3.0)
    out_prod_th = sum(1 for r in pair_rows if abs(r["z_prod_th"]) > 3.0)
    out_prod_emp = sum(1 for r in pair_rows if abs(r["z_prod_emp"]) > 3.0)
    out_prod_exact = sum(1 for r in pair_rows if abs(r["z_prod_exact"]) > 3.0)

    ols_surv_pass = (
        ols_survival_vs_prod["r2"] >= 0.99
        and 0.98 <= ols_survival_vs_prod["slope"] <= 1.02
        and abs(ols_survival_vs_prod["intercept"]) <= 0.01
        and out_th <= 1
        and out_emp <= 1
        and out_prod_th <= 1
        and out_prod_emp <= 1
    )
    wls_emp_pass = (
        wls_df_emp["r2_weighted"] >= 0.99
        and 0.98 <= wls_df_emp["slope"] <= 1.02
        and abs(wls_df_emp["intercept"]) <= 0.05
    )
    wls_th_pass = (
        wls_df_th["r2_weighted"] >= 0.99
        and 0.98 <= wls_df_th["slope"] <= 1.02
        and abs(wls_df_th["intercept"]) <= 0.05
    )

    total_residual = sum(int(r["residual_bytes"]) for r in pair_rows)
    total_trials_checked = sum(int(r["trials_checked"]) for r in pair_rows)

    return {
        "suite": suite_name,
        "B_bytes": B_BYTES,
        "T_trials": T_TRIALS,
        "N_slots_per_pair": N_SLOTS,
        "pairs": pair_rows,
        "ols_survival_vs_prod": ols_survival_vs_prod,
        "ols_survival_vs_theory": ols_survival_vs_th,
        "composed_R_E_FEISTEL_02": {
            "E": 1.0,
            "nabla_S": 1.0,
            "note": "Under E-FEISTEL-02 with E=1.0 and normalized nabla_S=1.0, R_A=S_A, R_B=S_B, R_AB=S_AB.",
            "ols_R_AB_vs_R_A_times_R_B": ols_survival_vs_prod,
            "max_abs_diff_R_AB_minus_R_A_R_B": ols_survival_vs_prod["max_abs_err"],
        },
        "outliers_3se": {
            "vs_theory_se_th": out_th,
            "vs_theory_se_emp": out_emp,
            "vs_prod_se_th": out_prod_th,
            "vs_prod_se_emp": out_prod_emp,
            "vs_prod_se_exact": out_prod_exact,
            "max_abs_z_th": float(max(abs(r["z_th"]) for r in pair_rows)),
            "max_abs_z_emp": float(max(abs(r["z_emp"]) for r in pair_rows)),
            "max_abs_z_prod_th": float(max(abs(r["z_prod_th"]) for r in pair_rows)),
            "max_abs_z_prod_emp": float(max(abs(r["z_prod_emp"]) for r in pair_rows)),
            "max_abs_z_prod_exact": float(max(abs(r["z_prod_exact"]) for r in pair_rows)),
        },
        "wls_df_empirical_var": wls_df_emp,
        "wls_df_theoretical_var": wls_df_th,
        "binomial_mle_df": mle_df,
        "ols_df_unweighted": ols_df_unweighted,
        "reversibility": {
            "trials_checked": total_trials_checked,
            "residual_bytes": total_residual,
            "all_exact": total_residual == 0,
        },
        "checks": {
            "ols_survival_pass": bool(ols_surv_pass),
            "wls_emp_pass": bool(wls_emp_pass),
            "wls_th_pass": bool(wls_th_pass),
            "c1_suite_pass": bool(
                ols_surv_pass and wls_emp_pass and wls_th_pass and total_residual == 0
            ),
        },
    }


def _build_pair_metrics(
    mask_hex: str,
    h_bits: int,
    sigma: float,
    df_a: int,
    df_b: int,
    f_a_trials: Sequence[float],
    f_b_trials: Sequence[float],
    f_ab_trials: Sequence[float],
    k_ab: int,
    residual_bytes: int,
    trials_checked: int,
) -> Dict[str, Any]:
    df_sum = df_a + df_b
    p_a_th = sigma ** df_a
    p_b_th = sigma ** df_b
    p_th = sigma ** df_sum

    s_a = float(sum(f_a_trials) / len(f_a_trials))
    s_b = float(sum(f_b_trials) / len(f_b_trials))
    s_ab = float(k_ab / N_SLOTS)
    s_prod = s_a * s_b

    se_th = math.sqrt(p_th * (1.0 - p_th) / N_SLOTS)
    se_emp = statistics.stdev(f_ab_trials) / math.sqrt(len(f_ab_trials))
    # Exact analytical SE of (S_AB - S_A * S_B) under independence:
    # Var(S_AB - S_A*S_B) = p_A*(1-p_A)*p_B*(1-p_B) / N_slots
    se_prod_exact = math.sqrt(
        p_a_th * (1.0 - p_a_th) * p_b_th * (1.0 - p_b_th) / N_SLOTS
    )

    z_th = (s_ab - p_th) / se_th
    z_emp = (s_ab - p_th) / se_emp if se_emp > 0.0 else math.copysign(math.inf, s_ab - p_th)
    z_prod_th = (s_ab - s_prod) / se_th
    z_prod_emp = (
        (s_ab - s_prod) / se_emp if se_emp > 0.0 else math.copysign(math.inf, s_ab - s_prod)
    )
    z_prod_exact = (s_ab - s_prod) / se_prod_exact

    if s_ab <= 0.0:
        raise RuntimeError(
            f"Zero surviving slots for mask={mask_hex} ({df_a},{df_b}); log(S_AB) undefined"
        )
    log_sigma = math.log(sigma)
    df_hat = math.log(s_ab) / log_sigma
    var_delta_emp = (1.0 - s_ab) / (N_SLOTS * s_ab * (log_sigma ** 2))
    var_delta_th = (1.0 - p_th) / (N_SLOTS * p_th * (log_sigma ** 2))
    w_delta_emp = 1.0 / var_delta_emp
    w_delta_th = 1.0 / var_delta_th

    return {
        "mask": mask_hex,
        "h": h_bits,
        "sigma": sigma,
        "Df_A": df_a,
        "Df_B": df_b,
        "Df_sum": df_sum,
        "p_th": p_th,
        "S_A": s_a,
        "S_B": s_b,
        "S_prod": s_prod,
        "S_AB": s_ab,
        "k_AB": int(k_ab),
        "R_A": s_a,
        "R_B": s_b,
        "R_AB": s_ab,
        "SE_th": se_th,
        "SE_emp": se_emp,
        "SE_prod_exact": se_prod_exact,
        "z_th": z_th,
        "z_emp": z_emp,
        "z_prod_th": z_prod_th,
        "z_prod_emp": z_prod_emp,
        "z_prod_exact": z_prod_exact,
        "Df_hat": df_hat,
        "Var_delta_emp": var_delta_emp,
        "Var_delta_th": var_delta_th,
        "SE_Df_emp": math.sqrt(var_delta_emp),
        "SE_Df_th": math.sqrt(var_delta_th),
        "w_delta_emp": w_delta_emp,
        "w_delta_th": w_delta_th,
        "residual_bytes": int(residual_bytes),
        "trials_checked": int(trials_checked),
    }


def run_c1_parallel(seed: int) -> Dict[str, Any]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for mask_val, mask_hex, h_bits, sigma in FEISTEL_MASKS:
        assert bin(mask_val).count("1") == h_bits and abs(2.0 ** (-h_bits) - sigma) < 1e-15
        for df_a, df_b in FEISTEL_PAIRS:
            f_a_trials: List[float] = []
            f_b_trials: List[float] = []
            f_ab_trials: List[float] = []
            k_ab_total = 0
            residual_total = 0
            for _ in range(T_TRIALS):
                l_a = rng.randbytes(B_BYTES)
                r_a = rng.randbytes(B_BYTES)
                keys_a = [rng.randbytes(32) for _ in range(df_a)]
                l_b = rng.randbytes(B_BYTES)
                r_b = rng.randbytes(B_BYTES)
                keys_b = [rng.randbytes(32) for _ in range(df_b)]

                surv_a, res_a, _, _ = run_feistel_rounds(l_a, r_a, keys_a, mask_val)
                surv_b, res_b, _, _ = run_feistel_rounds(l_b, r_b, keys_b, mask_val)
                residual_total += res_a + res_b

                surv_ab = np.logical_and(surv_a, surv_b)
                c_a = int(np.count_nonzero(surv_a))
                c_b = int(np.count_nonzero(surv_b))
                c_ab = int(np.count_nonzero(surv_ab))
                f_a_trials.append(c_a / B_BYTES)
                f_b_trials.append(c_b / B_BYTES)
                f_ab_trials.append(c_ab / B_BYTES)
                k_ab_total += c_ab

            rows.append(
                _build_pair_metrics(
                    mask_hex=mask_hex,
                    h_bits=h_bits,
                    sigma=sigma,
                    df_a=df_a,
                    df_b=df_b,
                    f_a_trials=f_a_trials,
                    f_b_trials=f_b_trials,
                    f_ab_trials=f_ab_trials,
                    k_ab=k_ab_total,
                    residual_bytes=residual_total,
                    trials_checked=2 * T_TRIALS,
                )
            )
    summary = _summarize_feistel_suite("c1_parallel_independent", rows)
    summary["seed"] = seed
    return summary


def run_c1_sequential(seed: int) -> Dict[str, Any]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for mask_val, mask_hex, h_bits, sigma in FEISTEL_MASKS:
        for df_a, df_b in FEISTEL_PAIRS:
            df_sum = df_a + df_b
            f_a_trials: List[float] = []
            f_b_trials: List[float] = []
            f_ab_trials: List[float] = []
            k_ab_total = 0
            residual_total = 0
            for _ in range(T_TRIALS):
                l_0 = rng.randbytes(B_BYTES)
                r_0 = rng.randbytes(B_BYTES)
                keys = [rng.randbytes(32) for _ in range(df_sum)]
                surv_all, res, surv_pre, surv_post = run_feistel_rounds(
                    l_0, r_0, keys, mask_val, split_at=df_a
                )
                assert surv_pre is not None and surv_post is not None
                residual_total += res
                c_a = int(np.count_nonzero(surv_pre))
                c_b = int(np.count_nonzero(surv_post))
                c_ab = int(np.count_nonzero(surv_all))
                f_a_trials.append(c_a / B_BYTES)
                f_b_trials.append(c_b / B_BYTES)
                f_ab_trials.append(c_ab / B_BYTES)
                k_ab_total += c_ab

            rows.append(
                _build_pair_metrics(
                    mask_hex=mask_hex,
                    h_bits=h_bits,
                    sigma=sigma,
                    df_a=df_a,
                    df_b=df_b,
                    f_a_trials=f_a_trials,
                    f_b_trials=f_b_trials,
                    f_ab_trials=f_ab_trials,
                    k_ab=k_ab_total,
                    residual_bytes=residual_total,
                    trials_checked=T_TRIALS,
                )
            )
    summary = _summarize_feistel_suite("c1_sequential_independent", rows)
    summary["seed"] = seed
    return summary


def compare_parallel_vs_sequential(
    parallel: Dict[str, Any], sequential: Dict[str, Any]
) -> Dict[str, Any]:
    comparisons: List[Dict[str, Any]] = []
    for rp, rs in zip(parallel["pairs"], sequential["pairs"]):
        se_diff_th = math.sqrt(rp["SE_th"] ** 2 + rs["SE_th"] ** 2)
        se_diff_emp = math.sqrt(rp["SE_emp"] ** 2 + rs["SE_emp"] ** 2)
        diff = rs["S_AB"] - rp["S_AB"]
        comparisons.append(
            {
                "mask": rp["mask"],
                "Df_A": rp["Df_A"],
                "Df_B": rp["Df_B"],
                "S_parallel": rp["S_AB"],
                "S_sequential": rs["S_AB"],
                "diff_seq_minus_par": diff,
                "z_diff_th": diff / se_diff_th,
                "z_diff_emp": diff / se_diff_emp,
                "Df_hat_parallel": rp["Df_hat"],
                "Df_hat_sequential": rs["Df_hat"],
            }
        )
    ols_par_vs_seq = fit_ols(
        [r["S_AB"] for r in parallel["pairs"]],
        [r["S_AB"] for r in sequential["pairs"]],
    )
    out_diff_th = sum(1 for c in comparisons if abs(c["z_diff_th"]) > 3.0)
    out_diff_emp = sum(1 for c in comparisons if abs(c["z_diff_emp"]) > 3.0)
    return {
        "ols_seq_vs_parallel_survival": ols_par_vs_seq,
        "outliers_3se_diff_th": out_diff_th,
        "outliers_3se_diff_emp": out_diff_emp,
        "max_abs_z_diff_th": float(max(abs(c["z_diff_th"]) for c in comparisons)),
        "max_abs_z_diff_emp": float(max(abs(c["z_diff_emp"]) for c in comparisons)),
        "wls_emp_slope_diff": float(
            sequential["wls_df_empirical_var"]["slope"]
            - parallel["wls_df_empirical_var"]["slope"]
        ),
        "wls_emp_intercept_diff": float(
            sequential["wls_df_empirical_var"]["intercept"]
            - parallel["wls_df_empirical_var"]["intercept"]
        ),
        "pairs": comparisons,
    }


def run_control_shared_key_feistel(seed: int) -> Dict[str, Any]:
    """Negative control 1: identical inputs and shared keys on first min(Df_A, Df_B) rounds."""
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for mask_val, mask_hex, h_bits, sigma in FEISTEL_MASKS:
        for df_a, df_b in FEISTEL_PAIRS:
            shared_rounds = min(df_a, df_b)
            f_a_trials: List[float] = []
            f_b_trials: List[float] = []
            f_ab_trials: List[float] = []
            k_ab_total = 0
            residual_total = 0
            for _ in range(T_TRIALS):
                l_shared = rng.randbytes(B_BYTES)
                r_shared = rng.randbytes(B_BYTES)
                keys_shared = [rng.randbytes(32) for _ in range(shared_rounds)]
                keys_a = keys_shared + [
                    rng.randbytes(32) for _ in range(df_a - shared_rounds)
                ]
                keys_b = keys_shared + [
                    rng.randbytes(32) for _ in range(df_b - shared_rounds)
                ]

                surv_a, res_a, _, _ = run_feistel_rounds(
                    l_shared, r_shared, keys_a, mask_val
                )
                surv_b, res_b, _, _ = run_feistel_rounds(
                    l_shared, r_shared, keys_b, mask_val
                )
                residual_total += res_a + res_b

                surv_ab = np.logical_and(surv_a, surv_b)
                c_a = int(np.count_nonzero(surv_a))
                c_b = int(np.count_nonzero(surv_b))
                c_ab = int(np.count_nonzero(surv_ab))
                f_a_trials.append(c_a / B_BYTES)
                f_b_trials.append(c_b / B_BYTES)
                f_ab_trials.append(c_ab / B_BYTES)
                k_ab_total += c_ab

            row = _build_pair_metrics(
                mask_hex=mask_hex,
                h_bits=h_bits,
                sigma=sigma,
                df_a=df_a,
                df_b=df_b,
                f_a_trials=f_a_trials,
                f_b_trials=f_b_trials,
                f_ab_trials=f_ab_trials,
                k_ab=k_ab_total,
                residual_bytes=residual_total,
                trials_checked=2 * T_TRIALS,
            )
            row["min_S_A_S_B"] = min(row["S_A"], row["S_B"])
            row["p_max_df_theory"] = sigma ** max(df_a, df_b)
            rows.append(row)

    summary = _summarize_feistel_suite("control_shared_key_feistel", rows)
    summary["seed"] = seed
    summary["control_passed_clean_failure"] = bool(
        (not summary["checks"]["ols_survival_pass"])
        and (not summary["checks"]["wls_emp_pass"])
        and (not summary["checks"]["wls_th_pass"])
        and summary["reversibility"]["all_exact"]
    )
    return summary


# --------------------------------------------------------------------------- #
# Experiment C2: Spectral participation-ratio composition + controls
# --------------------------------------------------------------------------- #
def participation_ratio(mat: np.ndarray, tol_scale: float = 1e-12) -> float:
    """DF-EMB-01: PR(H) = (sum lambda_i)^2 / sum(lambda_i^2) over positive eigenvalues."""
    sym = 0.5 * (mat + mat.T)
    eigs = np.linalg.eigvalsh(sym)
    max_eig = float(np.max(eigs))
    if max_eig <= 0.0:
        raise ValueError("Matrix has no positive eigenvalues")
    pos = eigs[eigs > tol_scale * max_eig]
    s1 = float(np.sum(pos))
    s2 = float(np.sum(pos * pos))
    return (s1 * s1) / s2


def build_deterministic_orthonormal_basis(dim: int, seed: int) -> Tuple[np.ndarray, float]:
    """Deterministic QR orthonormal basis U of shape (dim, dim) with fixed sign gauge."""
    rng = np.random.default_rng(seed)
    gauss = rng.standard_normal((dim, dim))
    q_mat, r_mat = np.linalg.qr(gauss)
    signs = np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)
    u_mat = q_mat * signs[np.newaxis, :]
    ortho_err = float(np.max(np.abs(u_mat.T @ u_mat - np.eye(dim))))
    if ortho_err > 1e-12:
        raise RuntimeError(f"QR basis orthonormality error too large: {ortho_err}")
    return u_mat, ortho_err


def _sample_cov(x_mat: np.ndarray) -> np.ndarray:
    centered = x_mat - np.mean(x_mat, axis=0, keepdims=True)
    return (centered.T @ centered) / float(x_mat.shape[0] - 1)


def run_c2_spectral(
    basis_seed: int, emp_seed: int, corr_emp_seed: int
) -> Dict[str, Any]:
    u_mat, ortho_err = build_deterministic_orthonormal_basis(SPECTRAL_DIM, basis_seed)
    rng_emp = np.random.default_rng(emp_seed)
    rng_corr = np.random.default_rng(corr_emp_seed)

    exact_rows: List[Dict[str, Any]] = []
    emp_rows: List[Dict[str, Any]] = []
    corr_exact_rows: List[Dict[str, Any]] = []
    corr_emp_rows: List[Dict[str, Any]] = []

    rho = SPECTRAL_CORR_RHO
    sqrt_1mrho2 = math.sqrt(1.0 - rho * rho)

    for d_a, d_b in SPECTRAL_PAIRS:
        u_a = u_mat[:, :d_a]
        u_b = u_mat[:, d_a : d_a + d_b]

        # 1. Exact analytical orthogonal disjoint direct sum
        h_a = u_a @ u_a.T
        h_b = u_b @ u_b.T
        h_ab = h_a + h_b
        pr_a = participation_ratio(h_a)
        pr_b = participation_ratio(h_b)
        pr_ab = participation_ratio(h_ab)
        pr_sum = pr_a + pr_b
        rel_err = abs(pr_ab - pr_sum) / pr_sum
        exact_rows.append(
            {
                "d_A": d_a,
                "d_B": d_b,
                "d_sum": d_a + d_b,
                "PR_A": pr_a,
                "PR_B": pr_b,
                "PR_sum": pr_sum,
                "PR_AB": pr_ab,
                "rel_err": rel_err,
            }
        )

        # 2. Finite-sample empirical covariance (N_samples = 4000 per subspace)
        z_a = rng_emp.standard_normal((SPECTRAL_N_SAMPLES, d_a))
        z_b = rng_emp.standard_normal((SPECTRAL_N_SAMPLES, d_b))
        x_a = z_a @ u_a.T
        x_b = z_b @ u_b.T
        x_ab = x_a + x_b

        h_a_emp = _sample_cov(x_a)
        h_b_emp = _sample_cov(x_b)
        h_ab_emp = _sample_cov(x_ab)
        h_ab_direct_emp = h_a_emp + h_b_emp

        pr_a_emp = participation_ratio(h_a_emp)
        pr_b_emp = participation_ratio(h_b_emp)
        pr_ab_emp = participation_ratio(h_ab_emp)
        pr_ab_dir_emp = participation_ratio(h_ab_direct_emp)
        pr_sum_emp = pr_a_emp + pr_b_emp
        rel_err_emp = abs(pr_ab_emp - pr_sum_emp) / pr_sum_emp
        rel_err_dir_emp = abs(pr_ab_dir_emp - pr_sum_emp) / pr_sum_emp
        emp_rows.append(
            {
                "d_A": d_a,
                "d_B": d_b,
                "d_sum": d_a + d_b,
                "PR_A_emp": pr_a_emp,
                "PR_B_emp": pr_b_emp,
                "PR_sum_emp": pr_sum_emp,
                "PR_AB_emp": pr_ab_emp,
                "rel_err_emp": rel_err_emp,
                "PR_AB_direct_sum_emp": pr_ab_dir_emp,
                "rel_err_direct_sum_emp": rel_err_dir_emp,
            }
        )

        # 3. Non-orthogonal / correlated spectral negative control (rho = 0.85)
        # Orthonormal columns for B with principal-angle cosines = rho on min(d_A, d_B) modes
        m_overlap = min(d_a, d_b)
        w_cols: List[np.ndarray] = []
        for idx in range(d_b):
            if idx < m_overlap:
                vec = rho * u_a[:, idx] + sqrt_1mrho2 * u_b[:, idx]
            else:
                vec = u_b[:, idx]
            w_cols.append(vec)
        w_b = np.column_stack(w_cols)
        # Verify W_B remains orthonormal so PR(H_B_corr) == d_B identically
        wb_ortho_err = float(np.max(np.abs(w_b.T @ w_b - np.eye(d_b))))
        if wb_ortho_err > 1e-12:
            raise RuntimeError(f"Correlated basis W_B not orthonormal: {wb_ortho_err}")

        h_b_corr = w_b @ w_b.T
        h_ab_corr = h_a + h_b_corr
        pr_b_corr = participation_ratio(h_b_corr)
        pr_ab_corr = participation_ratio(h_ab_corr)
        pr_sum_corr = pr_a + pr_b_corr
        rel_err_corr = abs(pr_ab_corr - pr_sum_corr) / pr_sum_corr
        # Closed-form analytic cross-check: (d_A+d_B)^2 / (d_A+d_B + 2*m*rho^2)
        pr_ab_corr_theory = ((d_a + d_b) ** 2) / (
            (d_a + d_b) + 2.0 * m_overlap * (rho ** 2)
        )
        corr_exact_rows.append(
            {
                "d_A": d_a,
                "d_B": d_b,
                "m_overlap": m_overlap,
                "PR_A": pr_a,
                "PR_B_corr": pr_b_corr,
                "PR_sum": pr_sum_corr,
                "PR_AB_corr": pr_ab_corr,
                "PR_AB_corr_theory": pr_ab_corr_theory,
                "rel_err": rel_err_corr,
            }
        )

        # Finite-sample correlated control check
        zc_a = rng_corr.standard_normal((SPECTRAL_N_SAMPLES, d_a))
        zc_b = rng_corr.standard_normal((SPECTRAL_N_SAMPLES, d_b))
        xc_a = zc_a @ u_a.T
        xc_b = zc_b @ w_b.T
        pr_ca_emp = participation_ratio(_sample_cov(xc_a))
        pr_cb_emp = participation_ratio(_sample_cov(xc_b))
        pr_cab_emp = participation_ratio(_sample_cov(xc_a + xc_b))
        pr_csum_emp = pr_ca_emp + pr_cb_emp
        rel_err_c_emp = abs(pr_cab_emp - pr_csum_emp) / pr_csum_emp
        corr_emp_rows.append(
            {
                "d_A": d_a,
                "d_B": d_b,
                "PR_A_emp": pr_ca_emp,
                "PR_B_corr_emp": pr_cb_emp,
                "PR_sum_emp": pr_csum_emp,
                "PR_AB_corr_emp": pr_cab_emp,
                "rel_err_emp": rel_err_c_emp,
            }
        )

    exact_ols = fit_ols(
        [r["PR_sum"] for r in exact_rows], [r["PR_AB"] for r in exact_rows]
    )
    exact_max_rel = float(max(r["rel_err"] for r in exact_rows))
    exact_mean_rel = float(statistics.mean(r["rel_err"] for r in exact_rows))

    emp_ols = fit_ols(
        [r["PR_sum_emp"] for r in emp_rows], [r["PR_AB_emp"] for r in emp_rows]
    )
    emp_max_rel = float(max(r["rel_err_emp"] for r in emp_rows))
    emp_mean_rel = float(statistics.mean(r["rel_err_emp"] for r in emp_rows))

    emp_dir_ols = fit_ols(
        [r["PR_sum_emp"] for r in emp_rows],
        [r["PR_AB_direct_sum_emp"] for r in emp_rows],
    )
    emp_dir_max_rel = float(max(r["rel_err_direct_sum_emp"] for r in emp_rows))

    corr_exact_mean_rel = float(statistics.mean(r["rel_err"] for r in corr_exact_rows))
    corr_exact_min_rel = float(min(r["rel_err"] for r in corr_exact_rows))
    corr_exact_max_rel = float(max(r["rel_err"] for r in corr_exact_rows))

    corr_emp_mean_rel = float(statistics.mean(r["rel_err_emp"] for r in corr_emp_rows))
    corr_emp_min_rel = float(min(r["rel_err_emp"] for r in corr_emp_rows))
    corr_emp_max_rel = float(max(r["rel_err_emp"] for r in corr_emp_rows))

    exact_pass = exact_ols["r2"] >= 0.99 and exact_max_rel <= 0.02
    emp_pass = emp_ols["r2"] >= 0.99 and emp_max_rel <= 0.02
    corr_control_pass = corr_exact_mean_rel > 0.15 and corr_emp_mean_rel > 0.15

    return {
        "ambient_dim": SPECTRAL_DIM,
        "N_samples": SPECTRAL_N_SAMPLES,
        "basis_seed": basis_seed,
        "emp_seed": emp_seed,
        "corr_emp_seed": corr_emp_seed,
        "basis_orthonormality_max_err": ortho_err,
        "exact_analytical": {
            "pairs": exact_rows,
            "ols": exact_ols,
            "max_rel_err": exact_max_rel,
            "mean_rel_err": exact_mean_rel,
            "pass": bool(exact_pass),
        },
        "finite_sample_empirical": {
            "pairs": emp_rows,
            "ols_superposition": emp_ols,
            "max_rel_err_superposition": emp_max_rel,
            "mean_rel_err_superposition": emp_mean_rel,
            "ols_cov_direct_sum": emp_dir_ols,
            "max_rel_err_cov_direct_sum": emp_dir_max_rel,
            "pass": bool(emp_pass),
        },
        "control_nonorthogonal_overlap": {
            "rho": rho,
            "exact_pairs": corr_exact_rows,
            "exact_mean_rel_err": corr_exact_mean_rel,
            "exact_min_rel_err": corr_exact_min_rel,
            "exact_max_rel_err": corr_exact_max_rel,
            "emp_pairs": corr_emp_rows,
            "emp_mean_rel_err": corr_emp_mean_rel,
            "emp_min_rel_err": corr_emp_min_rel,
            "emp_max_rel_err": corr_emp_max_rel,
            "control_passed_gt_15pct": bool(corr_control_pass),
        },
    }


def run_diagnostic_tensor_product(seed: int) -> Dict[str, Any]:
    """Scope diagnostic (non-gating): Kronecker tensor product rho_A kron rho_B."""
    rng = np.random.default_rng(seed)
    cases_spec = [
        ("uniform_2x3", np.array([0.5, 0.5]), np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])),
        ("nonuniform_3x4", np.array([0.6, 0.3, 0.1]), np.array([0.45, 0.25, 0.20, 0.10])),
        ("nonuniform_4x5", np.array([0.5, 0.25, 0.15, 0.10]), np.array([0.35, 0.25, 0.20, 0.12, 0.08])),
        ("random_rot_5x6", None, None),
    ]
    rows: List[Dict[str, Any]] = []
    for label, spec_a, spec_b in cases_spec:
        if spec_a is None or spec_b is None:
            raw_a = rng.exponential(scale=1.0, size=5)
            raw_b = rng.exponential(scale=1.0, size=6)
            spec_a = raw_a / np.sum(raw_a)
            spec_b = raw_b / np.sum(raw_b)
        u_a, _ = build_deterministic_orthonormal_basis(len(spec_a), seed + len(rows) * 17 + 1)
        u_b, _ = build_deterministic_orthonormal_basis(len(spec_b), seed + len(rows) * 17 + 2)
        rho_a = (u_a * spec_a[np.newaxis, :]) @ u_a.T
        rho_b = (u_b * spec_b[np.newaxis, :]) @ u_b.T
        rho_ab = np.kron(rho_a, rho_b)

        pr_a = participation_ratio(rho_a)
        pr_b = participation_ratio(rho_b)
        pr_ab = participation_ratio(rho_ab)
        pr_prod = pr_a * pr_b
        rel_err_mult = abs(pr_ab - pr_prod) / pr_prod
        log_pr_ab = math.log(pr_ab)
        log_pr_sum = math.log(pr_a) + math.log(pr_b)
        abs_err_log_add = abs(log_pr_ab - log_pr_sum)

        rows.append(
            {
                "case": label,
                "dim_A": int(len(spec_a)),
                "dim_B": int(len(spec_b)),
                "PR_A": pr_a,
                "PR_B": pr_b,
                "PR_A_times_PR_B": pr_prod,
                "PR_kron": pr_ab,
                "rel_err_mult": rel_err_mult,
                "log_PR_sum": log_pr_sum,
                "log_PR_kron": log_pr_ab,
                "abs_err_log_add": abs_err_log_add,
            }
        )

    max_rel_mult = float(max(r["rel_err_mult"] for r in rows))
    max_abs_log_add = float(max(r["abs_err_log_add"] for r in rows))
    return {
        "seed": seed,
        "cases": rows,
        "max_rel_err_PR_multiplicative": max_rel_mult,
        "max_abs_err_log_PR_additive": max_abs_log_add,
        "confirmed": bool(max_rel_mult < 1e-11 and max_abs_log_add < 1e-11),
    }


# --------------------------------------------------------------------------- #
# Main execution, FormalGen sealing, and clean reporting
# --------------------------------------------------------------------------- #
def main() -> int:
    script_path = Path(__file__).resolve()
    qdir = script_path.parents[1]
    v23_root = qdir.parent
    results_dir = qdir / "results"
    metrics_path = results_dir / "q07_metrics.json"
    evidence_path = results_dir / "evidence_q07.json"
    mech_path = qdir / "q07_multiscale.mechanism.json"
    q25_mech_path = v23_root / "q25_sigma" / "q25_sigma.mechanism.json"

    _self_check_ctr_stream()
    _bootstrap_formalgen(script_path)

    from formalgen.loader import mechanism_from_json
    from formalgen.pipeline import (
        FormalGenPipeline,
        NumericalTestSpec,
        certify_mechanism_with_evidence,
    )

    # 1. Run all pinned experiments and controls
    c1_par = run_c1_parallel(SEED_C1_PARALLEL)
    c1_seq = run_c1_sequential(SEED_C1_SEQUENTIAL)
    c1_par_vs_seq = compare_parallel_vs_sequential(c1_par, c1_seq)
    ctrl_shared_key = run_control_shared_key_feistel(SEED_CTRL_SHARED_KEY)
    c2_spectral = run_c2_spectral(
        SEED_C2_BASIS, SEED_C2_EMPIRICAL, SEED_CTRL_SPECTRAL_EMP
    )
    diag_tensor = run_diagnostic_tensor_product(SEED_DIAG_TENSOR)

    # 2. Evaluate preregistered P-005 claim statuses strictly
    c1_pass = bool(
        c1_par["checks"]["c1_suite_pass"]
        and c1_seq["checks"]["c1_suite_pass"]
        and c1_par_vs_seq["outliers_3se_diff_th"] <= 1
    )
    c2_pass = bool(
        c2_spectral["exact_analytical"]["pass"]
        and c2_spectral["finite_sample_empirical"]["pass"]
        and c2_spectral["control_nonorthogonal_overlap"]["control_passed_gt_15pct"]
        and ctrl_shared_key["control_passed_clean_failure"]
    )
    c1_status = "VERIFIED" if c1_pass else "FALSIFIED"
    c2_status = "VERIFIED" if c2_pass else "FALSIFIED"
    overall_status = "VERIFIED" if (c1_pass and c2_pass) else "FALSIFIED"

    total_rev_trials = (
        c1_par["reversibility"]["trials_checked"]
        + c1_seq["reversibility"]["trials_checked"]
        + ctrl_shared_key["reversibility"]["trials_checked"]
    )
    total_rev_residual = (
        c1_par["reversibility"]["residual_bytes"]
        + c1_seq["reversibility"]["residual_bytes"]
        + ctrl_shared_key["reversibility"]["residual_bytes"]
    )

    # 3. Verify zero-search chain q25_sigma -> q07_multiscale
    q25_mech = mechanism_from_json(q25_mech_path)
    q07_mech = mechanism_from_json(mech_path)
    chain_pipe = FormalGenPipeline()
    acc_q25 = chain_pipe.register_mechanism(q25_mech)
    acc_q07 = chain_pipe.register_mechanism(
        q07_mech, parent_receipt_hash=acc_q25.canonical_receipt["receipt_hash"]
    )
    chain_res = chain_pipe.certify_chain(("q25_sigma", "q07_multiscale"))

    # 4. Write deterministic raw metrics JSON
    metrics_payload: Dict[str, Any] = {
        "question": "Q7",
        "slug": "q07_multiscale",
        "prediction_id": "P-005",
        "registry_ids": [
            "SIGMA-FEISTEL-01",
            "DF-FEISTEL-01",
            "DF-EMB-01",
            "E-FEISTEL-02",
        ],
        "config": {
            "B_bytes": B_BYTES,
            "T_trials": T_TRIALS,
            "N_slots": N_SLOTS,
            "feistel_masks": [
                {"mask": m[1], "h": m[2], "sigma": m[3]} for m in FEISTEL_MASKS
            ],
            "feistel_pairs": [list(p) for p in FEISTEL_PAIRS],
            "spectral_dim": SPECTRAL_DIM,
            "spectral_pairs": [list(p) for p in SPECTRAL_PAIRS],
            "spectral_n_samples": SPECTRAL_N_SAMPLES,
            "spectral_corr_rho": SPECTRAL_CORR_RHO,
            "seeds": {
                "c1_parallel": SEED_C1_PARALLEL,
                "c1_sequential": SEED_C1_SEQUENTIAL,
                "ctrl_shared_key": SEED_CTRL_SHARED_KEY,
                "c2_basis": SEED_C2_BASIS,
                "c2_empirical": SEED_C2_EMPIRICAL,
                "ctrl_spectral_emp": SEED_CTRL_SPECTRAL_EMP,
                "diag_tensor": SEED_DIAG_TENSOR,
            },
        },
        "c1_parallel": c1_par,
        "c1_sequential": c1_seq,
        "c1_parallel_vs_sequential": c1_par_vs_seq,
        "control_shared_key_feistel": ctrl_shared_key,
        "c2_spectral": c2_spectral,
        "diagnostic_tensor_product": diag_tensor,
        "reversibility_total": {
            "trials_checked": total_rev_trials,
            "residual_bytes": total_rev_residual,
            "all_exact": total_rev_residual == 0,
        },
        "formalgen_chain_q25_to_q07": {
            "chain_id": chain_res["chain_id"],
            "certified": bool(chain_res["certified"]),
            "reason": chain_res["reason"],
            "lean_status": (chain_res.get("lean") or {}).get("status"),
            "lean_lock_sha256": (chain_res.get("lean") or {}).get("lock_sha256"),
            "chain_certificate_sha256": chain_res["chain_certificate_sha256"],
            "zero_search_assembled": bool(
                (chain_res.get("chain_proof") or {}).get("zero_search_assembled")
            ),
            "q25_accepted": bool(acc_q25.accepted),
            "q07_accepted": bool(acc_q07.accepted),
        },
        "statuses": {
            "C1": c1_status,
            "C2": c2_status,
            "overall": overall_status,
        },
    }
    _atomic_write_json(metrics_path, metrics_payload)
    metrics_sha256 = _sha256_file(metrics_path)

    # 5. Seal FormalGen evidence with strict NumericalTestSpec checks matching P-005
    par_ols = c1_par["ols_survival_vs_prod"]
    par_wls_emp = c1_par["wls_df_empirical_var"]
    par_wls_th = c1_par["wls_df_theoretical_var"]
    seq_ols = c1_seq["ols_survival_vs_prod"]
    seq_wls_emp = c1_seq["wls_df_empirical_var"]
    seq_wls_th = c1_seq["wls_df_theoretical_var"]
    spec_ex = c2_spectral["exact_analytical"]
    spec_em = c2_spectral["finite_sample_empirical"]
    spec_cr = c2_spectral["control_nonorthogonal_overlap"]

    numerical_tests = (
        NumericalTestSpec(
            test_id="c1_par_survival_ols_r2",
            description="C1 parallel S_AB vs S_A*S_B OLS R2 >= 0.99",
            evaluator=lambda: float(par_ols["r2"]),
            predicted=1.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c1_par_survival_ols_slope",
            description="C1 parallel S_AB vs S_A*S_B OLS slope in [0.98, 1.02]",
            evaluator=lambda: float(par_ols["slope"]),
            predicted=1.0,
            rel_tol=0.02,
        ),
        NumericalTestSpec(
            test_id="c1_par_survival_ols_intercept",
            description="C1 parallel S_AB vs S_A*S_B abs(intercept) <= 0.01",
            evaluator=lambda: float(par_ols["intercept"]),
            predicted=0.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c1_par_outliers_3se",
            description="C1 parallel <= 1 of 12 pairs deviates by > 3 SE (theory and empirical)",
            evaluator=lambda: float(
                max(
                    c1_par["outliers_3se"]["vs_theory_se_th"],
                    c1_par["outliers_3se"]["vs_theory_se_emp"],
                    c1_par["outliers_3se"]["vs_prod_se_th"],
                    c1_par["outliers_3se"]["vs_prod_se_emp"],
                )
            ),
            predicted=0.0,
            rel_tol=1.0,
        ),
        NumericalTestSpec(
            test_id="c1_par_wls_emp_r2",
            description="C1 parallel empirical-variance WLS Df_hat R2 >= 0.99",
            evaluator=lambda: float(par_wls_emp["r2_weighted"]),
            predicted=1.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c1_par_wls_emp_slope",
            description="C1 parallel empirical-variance WLS Df_hat slope in [0.98, 1.02]",
            evaluator=lambda: float(par_wls_emp["slope"]),
            predicted=1.0,
            rel_tol=0.02,
        ),
        NumericalTestSpec(
            test_id="c1_par_wls_emp_intercept",
            description="C1 parallel empirical-variance WLS Df_hat abs(intercept) <= 0.05",
            evaluator=lambda: float(par_wls_emp["intercept"]),
            predicted=0.0,
            rel_tol=0.05,
        ),
        NumericalTestSpec(
            test_id="c1_par_wls_th_r2",
            description="C1 parallel theoretical-variance WLS Df_hat R2 >= 0.99",
            evaluator=lambda: float(par_wls_th["r2_weighted"]),
            predicted=1.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c1_par_wls_th_slope",
            description="C1 parallel theoretical-variance WLS Df_hat slope in [0.98, 1.02]",
            evaluator=lambda: float(par_wls_th["slope"]),
            predicted=1.0,
            rel_tol=0.02,
        ),
        NumericalTestSpec(
            test_id="c1_par_wls_th_intercept",
            description="C1 parallel theoretical-variance WLS Df_hat abs(intercept) <= 0.05",
            evaluator=lambda: float(par_wls_th["intercept"]),
            predicted=0.0,
            rel_tol=0.05,
        ),
        NumericalTestSpec(
            test_id="c1_seq_survival_ols_r2",
            description="C1 sequential S_seq vs S_A*S_B OLS R2 >= 0.99",
            evaluator=lambda: float(seq_ols["r2"]),
            predicted=1.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c1_seq_survival_ols_slope",
            description="C1 sequential S_seq vs S_A*S_B OLS slope in [0.98, 1.02]",
            evaluator=lambda: float(seq_ols["slope"]),
            predicted=1.0,
            rel_tol=0.02,
        ),
        NumericalTestSpec(
            test_id="c1_seq_survival_ols_intercept",
            description="C1 sequential S_seq vs S_A*S_B abs(intercept) <= 0.01",
            evaluator=lambda: float(seq_ols["intercept"]),
            predicted=0.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c1_seq_wls_emp_r2",
            description="C1 sequential empirical-variance WLS Df_hat R2 >= 0.99",
            evaluator=lambda: float(seq_wls_emp["r2_weighted"]),
            predicted=1.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c1_seq_wls_emp_slope",
            description="C1 sequential empirical-variance WLS Df_hat slope in [0.98, 1.02]",
            evaluator=lambda: float(seq_wls_emp["slope"]),
            predicted=1.0,
            rel_tol=0.02,
        ),
        NumericalTestSpec(
            test_id="c1_seq_wls_emp_intercept",
            description="C1 sequential empirical-variance WLS Df_hat abs(intercept) <= 0.05",
            evaluator=lambda: float(seq_wls_emp["intercept"]),
            predicted=0.0,
            rel_tol=0.05,
        ),
        NumericalTestSpec(
            test_id="c1_seq_wls_th_slope",
            description="C1 sequential theoretical-variance WLS Df_hat slope in [0.98, 1.02]",
            evaluator=lambda: float(seq_wls_th["slope"]),
            predicted=1.0,
            rel_tol=0.02,
        ),
        NumericalTestSpec(
            test_id="feistel_reversibility_zero_residual",
            description="Exact d-round Feistel invertibility has 0 residual bytes across all trials",
            evaluator=lambda: float(total_rev_residual),
            predicted=0.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="c2_spectral_exact_ols_r2",
            description="C2 exact orthogonal spectral PR(A+B) vs PR(A)+PR(B) OLS R2 >= 0.99",
            evaluator=lambda: float(spec_ex["ols"]["r2"]),
            predicted=1.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c2_spectral_exact_max_rel_err",
            description="C2 exact orthogonal spectral PR max relative error <= 0.02",
            evaluator=lambda: float(spec_ex["max_rel_err"]),
            predicted=0.0,
            rel_tol=0.02,
        ),
        NumericalTestSpec(
            test_id="c2_spectral_emp_ols_r2",
            description="C2 empirical (N=4000) orthogonal spectral PR OLS R2 >= 0.99",
            evaluator=lambda: float(spec_em["ols_superposition"]["r2"]),
            predicted=1.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c2_spectral_emp_max_rel_err",
            description="C2 empirical (N=4000) orthogonal spectral PR max relative error <= 0.02",
            evaluator=lambda: float(spec_em["max_rel_err_superposition"]),
            predicted=0.0,
            rel_tol=0.02,
        ),
        NumericalTestSpec(
            test_id="control_shared_key_feistel_fails_c1",
            description="Control 1 (shared-key Feistel) breaks C1 cleanly under both OLS survival and WLS Df_hat",
            evaluator=lambda: 1.0 if ctrl_shared_key["control_passed_clean_failure"] else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="control_nonorthogonal_spectral_gt_15pct",
            description="Control 2 (rho=0.85 spectral overlap) violates PR additivity by > 15% mean relative error",
            evaluator=lambda: 1.0 if spec_cr["control_passed_gt_15pct"] else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="diagnostic_tensor_product_pr_multiplicative",
            description="Control 3 scope diagnostic: PR(rho_A kron rho_B) multiplies and log(PR) adds",
            evaluator=lambda: float(
                max(
                    diag_tensor["max_rel_err_PR_multiplicative"],
                    diag_tensor["max_abs_err_log_PR_additive"],
                )
            ),
            predicted=0.0,
            rel_tol=1e-9,
        ),
    )

    evidence_payload: Dict[str, Any] = {
        "question": "Q7",
        "slug": "q07_multiscale",
        "prediction_id": "P-005",
        "registry_ids": [
            "SIGMA-FEISTEL-01",
            "DF-FEISTEL-01",
            "DF-EMB-01",
            "E-FEISTEL-02",
        ],
        "metrics_file": "results/q07_metrics.json",
        "metrics_sha256": metrics_sha256,
        "upstream_premise": {
            "question": "Q25",
            "slug": "q25_sigma",
            "receipt_hash": UPSTREAM_Q25_RECEIPT_HASH,
        },
        "summary": {
            "c1_parallel_ols_survival": {
                "r2": par_ols["r2"],
                "slope": par_ols["slope"],
                "intercept": par_ols["intercept"],
                "r2_identity": par_ols["r2_identity"],
            },
            "c1_parallel_outliers_3se": c1_par["outliers_3se"],
            "c1_parallel_wls_emp": {
                "r2_weighted": par_wls_emp["r2_weighted"],
                "slope": par_wls_emp["slope"],
                "intercept": par_wls_emp["intercept"],
                "se_slope": par_wls_emp["se_slope"],
                "se_intercept": par_wls_emp["se_intercept"],
            },
            "c1_parallel_wls_th": {
                "r2_weighted": par_wls_th["r2_weighted"],
                "slope": par_wls_th["slope"],
                "intercept": par_wls_th["intercept"],
            },
            "c1_parallel_binomial_mle": {
                "slope": c1_par["binomial_mle_df"]["slope"],
                "intercept": c1_par["binomial_mle_df"]["intercept"],
                "se_slope": c1_par["binomial_mle_df"]["se_slope"],
                "se_intercept": c1_par["binomial_mle_df"]["se_intercept"],
                "deviance": c1_par["binomial_mle_df"]["deviance"],
            },
            "c1_parallel_ols_df_unweighted": {
                "r2": c1_par["ols_df_unweighted"]["r2"],
                "slope": c1_par["ols_df_unweighted"]["slope"],
                "intercept": c1_par["ols_df_unweighted"]["intercept"],
            },
            "c1_sequential_ols_survival": {
                "r2": seq_ols["r2"],
                "slope": seq_ols["slope"],
                "intercept": seq_ols["intercept"],
            },
            "c1_sequential_wls_emp": {
                "r2_weighted": seq_wls_emp["r2_weighted"],
                "slope": seq_wls_emp["slope"],
                "intercept": seq_wls_emp["intercept"],
            },
            "c1_sequential_wls_th": {
                "r2_weighted": seq_wls_th["r2_weighted"],
                "slope": seq_wls_th["slope"],
                "intercept": seq_wls_th["intercept"],
            },
            "c1_sequential_binomial_mle": {
                "slope": c1_seq["binomial_mle_df"]["slope"],
                "intercept": c1_seq["binomial_mle_df"]["intercept"],
                "deviance": c1_seq["binomial_mle_df"]["deviance"],
            },
            "c1_sequential_ols_df_unweighted": {
                "r2": c1_seq["ols_df_unweighted"]["r2"],
                "slope": c1_seq["ols_df_unweighted"]["slope"],
                "intercept": c1_seq["ols_df_unweighted"]["intercept"],
            },
            "control_shared_key": {
                "ols_r2": ctrl_shared_key["ols_survival_vs_prod"]["r2"],
                "ols_slope": ctrl_shared_key["ols_survival_vs_prod"]["slope"],
                "ols_intercept": ctrl_shared_key["ols_survival_vs_prod"]["intercept"],
                "wls_emp_r2": ctrl_shared_key["wls_df_empirical_var"]["r2_weighted"],
                "wls_emp_slope": ctrl_shared_key["wls_df_empirical_var"]["slope"],
                "wls_emp_intercept": ctrl_shared_key["wls_df_empirical_var"]["intercept"],
                "outliers_th": ctrl_shared_key["outliers_3se"]["vs_theory_se_th"],
                "clean_failure": ctrl_shared_key["control_passed_clean_failure"],
            },
            "c2_spectral_exact": {
                "ols_r2": spec_ex["ols"]["r2"],
                "slope": spec_ex["ols"]["slope"],
                "intercept": spec_ex["ols"]["intercept"],
                "max_rel_err": spec_ex["max_rel_err"],
            },
            "c2_spectral_empirical": {
                "ols_r2": spec_em["ols_superposition"]["r2"],
                "slope": spec_em["ols_superposition"]["slope"],
                "intercept": spec_em["ols_superposition"]["intercept"],
                "max_rel_err": spec_em["max_rel_err_superposition"],
            },
            "control_spectral_overlap": {
                "rho": spec_cr["rho"],
                "exact_mean_rel_err": spec_cr["exact_mean_rel_err"],
                "emp_mean_rel_err": spec_cr["emp_mean_rel_err"],
                "passed_gt_15pct": spec_cr["control_passed_gt_15pct"],
            },
            "diagnostic_tensor_product": {
                "max_rel_err_PR_multiplicative": diag_tensor[
                    "max_rel_err_PR_multiplicative"
                ],
                "max_abs_err_log_PR_additive": diag_tensor[
                    "max_abs_err_log_PR_additive"
                ],
                "confirmed": diag_tensor["confirmed"],
            },
            "reversibility_total": metrics_payload["reversibility_total"],
            "formalgen_chain_q25_to_q07": metrics_payload["formalgen_chain_q25_to_q07"],
            "statuses": metrics_payload["statuses"],
        },
    }

    sealed = certify_mechanism_with_evidence(
        mech_path,
        evidence_payload,
        numerical_tests=numerical_tests,
        upstream_receipt_hash=UPSTREAM_Q25_RECEIPT_HASH,
        operation="evidence_q07_multiscale_p005",
        fail_on_reject=False,
    )
    _atomic_write_json(evidence_path, sealed)

    fg_cert = sealed["formalgen_certification"]
    ev_receipt = sealed["receipt"]
    num_passed = sum(1 for r in fg_cert["numerical_results"] if r["passed"])
    num_total = len(fg_cert["numerical_results"])

    # 6. Deterministic ASCII stdout summary (verbatim-ready for VERDICT.md)
    print("=== Q7 (q07_multiscale) Multiscale Composition Verification (P-005) ===")
    print(
        f"Config: B={B_BYTES}, T={T_TRIALS}, N_slots={N_SLOTS}, "
        f"seeds=(par={SEED_C1_PARALLEL}, seq={SEED_C1_SEQUENTIAL}, "
        f"ctrl_key={SEED_CTRL_SHARED_KEY}, basis={SEED_C2_BASIS}, "
        f"spec_emp={SEED_C2_EMPIRICAL}, ctrl_spec={SEED_CTRL_SPECTRAL_EMP}, "
        f"tensor={SEED_DIAG_TENSOR})"
    )
    print("")
    print("--- C1 Parallel Independent Feistel Composition (12 pairs) ---")
    print(
        "Mask  Pair   Df  p_th        S_A       S_B       S_prod      S_AB        "
        "z_th      z_emp     z_prod_th  Df_hat    SE_Df_emp"
    )
    for r in c1_par["pairs"]:
        print(
            f"{r['mask']}  ({r['Df_A']},{r['Df_B']})  {r['Df_sum']}   "
            f"{r['p_th']:.8f}  {r['S_A']:.6f}  {r['S_B']:.6f}  "
            f"{r['S_prod']:.8f}  {r['S_AB']:.8f}  "
            f"{r['z_th']:+8.4f}  {r['z_emp']:+8.4f}  {r['z_prod_th']:+9.4f}  "
            f"{r['Df_hat']:8.5f}  {r['SE_Df_emp']:.6f}"
        )
    print(
        f"C1_par OLS survival (S_AB vs S_A*S_B): R2={par_ols['r2']:.8f}, "
        f"slope={par_ols['slope']:.6f}, intercept={par_ols['intercept']:+.6f}, "
        f"R2_id={par_ols['r2_identity']:.8f}"
    )
    print(
        f"C1_par 3-SE outliers: vs_th(th/emp)={c1_par['outliers_3se']['vs_theory_se_th']}/12/"
        f"{c1_par['outliers_3se']['vs_theory_se_emp']}/12, "
        f"vs_prod(th/emp/exact)={c1_par['outliers_3se']['vs_prod_se_th']}/12/"
        f"{c1_par['outliers_3se']['vs_prod_se_emp']}/12/"
        f"{c1_par['outliers_3se']['vs_prod_se_exact']}/12, "
        f"max|z_th|={c1_par['outliers_3se']['max_abs_z_th']:.4f}, "
        f"max|z_emp|={c1_par['outliers_3se']['max_abs_z_emp']:.4f}"
    )
    print(
        f"C1_par WLS_emp Df_hat: R2_w={par_wls_emp['r2_weighted']:.8f}, "
        f"slope={par_wls_emp['slope']:.6f} (SE={par_wls_emp['se_slope']:.6f}), "
        f"intercept={par_wls_emp['intercept']:+.6f} (SE={par_wls_emp['se_intercept']:.6f}), "
        f"chi2_id={par_wls_emp['chi2_identity']:.4f}/12"
    )
    print(
        f"C1_par WLS_th  Df_hat: R2_w={par_wls_th['r2_weighted']:.8f}, "
        f"slope={par_wls_th['slope']:.6f}, intercept={par_wls_th['intercept']:+.6f}, "
        f"chi2_id={par_wls_th['chi2_identity']:.4f}/12"
    )
    par_mle = c1_par["binomial_mle_df"]
    par_uols = c1_par["ols_df_unweighted"]
    print(
        f"C1_par Binomial_MLE  : slope={par_mle['slope']:.6f} (SE={par_mle['se_slope']:.6f}), "
        f"intercept={par_mle['intercept']:+.6f} (SE={par_mle['se_intercept']:.6f}), "
        f"deviance={par_mle['deviance']:.4f}/10, lrt_vs_id={par_mle['lrt_vs_identity']:.4f}"
    )
    print(
        f"C1_par OLS_unweighted: R2={par_uols['r2']:.8f}, "
        f"slope={par_uols['slope']:.6f}, intercept={par_uols['intercept']:+.6f}"
    )
    print(
        f"C1_par Composed R (E-FEISTEL-02, E=1, nabla_S=1): max|R_AB - R_A*R_B|="
        f"{par_ols['max_abs_err']:.8f}"
    )
    print("")
    print("--- C1 Sequential Independent Feistel Composition (12 pairs, T=1000) ---")
    for r in c1_seq["pairs"]:
        print(
            f"{r['mask']}  ({r['Df_A']},{r['Df_B']})  {r['Df_sum']}   "
            f"p_th={r['p_th']:.8f}  S_seq={r['S_AB']:.8f}  S_prod={r['S_prod']:.8f}  "
            f"z_th={r['z_th']:+7.4f}  Df_hat={r['Df_hat']:.5f}"
        )
    print(
        f"C1_seq OLS survival (S_seq vs S_A*S_B): R2={seq_ols['r2']:.8f}, "
        f"slope={seq_ols['slope']:.6f}, intercept={seq_ols['intercept']:+.6f}, "
        f"outliers_th={c1_seq['outliers_3se']['vs_theory_se_th']}/12, "
        f"outliers_emp={c1_seq['outliers_3se']['vs_theory_se_emp']}/12"
    )
    print(
        f"C1_seq WLS_emp Df_hat: R2_w={seq_wls_emp['r2_weighted']:.8f}, "
        f"slope={seq_wls_emp['slope']:.6f}, intercept={seq_wls_emp['intercept']:+.6f}, "
        f"chi2_id={seq_wls_emp['chi2_identity']:.4f}/12"
    )
    print(
        f"C1_seq WLS_th  Df_hat: R2_w={seq_wls_th['r2_weighted']:.8f}, "
        f"slope={seq_wls_th['slope']:.6f}, intercept={seq_wls_th['intercept']:+.6f}"
    )
    seq_mle = c1_seq["binomial_mle_df"]
    seq_uols = c1_seq["ols_df_unweighted"]
    print(
        f"C1_seq Binomial_MLE  : slope={seq_mle['slope']:.6f} (SE={seq_mle['se_slope']:.6f}), "
        f"intercept={seq_mle['intercept']:+.6f} (SE={seq_mle['se_intercept']:.6f}), "
        f"deviance={seq_mle['deviance']:.4f}/10"
    )
    print(
        f"C1_seq OLS_unweighted: R2={seq_uols['r2']:.8f}, "
        f"slope={seq_uols['slope']:.6f}, intercept={seq_uols['intercept']:+.6f}"
    )
    print(
        f"Parallel vs Sequential agreement: OLS R2={c1_par_vs_seq['ols_seq_vs_parallel_survival']['r2']:.8f}, "
        f"slope={c1_par_vs_seq['ols_seq_vs_parallel_survival']['slope']:.6f}, "
        f"outliers_diff(th/emp)={c1_par_vs_seq['outliers_3se_diff_th']}/12/"
        f"{c1_par_vs_seq['outliers_3se_diff_emp']}/12, "
        f"max|z_diff_th|={c1_par_vs_seq['max_abs_z_diff_th']:.4f}"
    )
    print("")
    print("--- Control 1: Shared-Key Correlated Feistel Negative Control (T=1000) ---")
    ck_ols = ctrl_shared_key["ols_survival_vs_prod"]
    ck_wls_e = ctrl_shared_key["wls_df_empirical_var"]
    ck_wls_t = ctrl_shared_key["wls_df_theoretical_var"]
    ck_mle = ctrl_shared_key["binomial_mle_df"]
    print(
        f"Ctrl1 OLS survival: R2={ck_ols['r2']:.6f}, slope={ck_ols['slope']:.6f}, "
        f"intercept={ck_ols['intercept']:+.6f}, "
        f"outliers_th={ctrl_shared_key['outliers_3se']['vs_theory_se_th']}/12, "
        f"OLS_pass={ctrl_shared_key['checks']['ols_survival_pass']}"
    )
    print(
        f"Ctrl1 WLS_emp Df_hat: R2_w={ck_wls_e['r2_weighted']:.6f}, "
        f"slope={ck_wls_e['slope']:.6f}, intercept={ck_wls_e['intercept']:+.6f}, "
        f"WLS_emp_pass={ctrl_shared_key['checks']['wls_emp_pass']}"
    )
    print(
        f"Ctrl1 WLS_th  Df_hat: R2_w={ck_wls_t['r2_weighted']:.6f}, "
        f"slope={ck_wls_t['slope']:.6f}, intercept={ck_wls_t['intercept']:+.6f}, "
        f"Binomial_MLE_slope={ck_mle['slope']:.6f}, "
        f"clean_failure={ctrl_shared_key['control_passed_clean_failure']}"
    )
    print("")
    print("--- C2 Spectral Participation-Ratio Composition (10 pairs, D=32) ---")
    print("Pair     PR_sum_ex  PR_AB_ex   rel_err_ex   PR_sum_emp  PR_AB_emp  rel_err_emp  corr_rel_ex  corr_rel_emp")
    for rx, re_row, rc_ex, rc_em in zip(
        spec_ex["pairs"],
        spec_em["pairs"],
        spec_cr["exact_pairs"],
        spec_cr["emp_pairs"],
    ):
        print(
            f"({rx['d_A']:2d},{rx['d_B']:2d})  "
            f"{rx['PR_sum']:9.5f}  {rx['PR_AB']:9.5f}  {rx['rel_err']:.3e}  "
            f"{re_row['PR_sum_emp']:10.5f}  {re_row['PR_AB_emp']:9.5f}  {re_row['rel_err_emp']:.6f}     "
            f"{rc_ex['rel_err']:.6f}     {rc_em['rel_err_emp']:.6f}"
        )
    print(
        f"C2 exact analytical: OLS R2={spec_ex['ols']['r2']:.8f}, "
        f"slope={spec_ex['ols']['slope']:.6f}, intercept={spec_ex['ols']['intercept']:+.6f}, "
        f"max_rel_err={spec_ex['max_rel_err']:.3e} -> pass={spec_ex['pass']}"
    )
    print(
        f"C2 empirical (N={SPECTRAL_N_SAMPLES}): OLS R2={spec_em['ols_superposition']['r2']:.8f}, "
        f"slope={spec_em['ols_superposition']['slope']:.6f}, "
        f"intercept={spec_em['ols_superposition']['intercept']:+.6f}, "
        f"max_rel_err={spec_em['max_rel_err_superposition']:.6f}, "
        f"direct_sum_max_rel_err={spec_em['max_rel_err_cov_direct_sum']:.6f} -> pass={spec_em['pass']}"
    )
    print(
        f"Ctrl2 non-orthogonal overlap (rho={SPECTRAL_CORR_RHO}): "
        f"exact_mean_rel_err={spec_cr['exact_mean_rel_err']:.6f} "
        f"(min={spec_cr['exact_min_rel_err']:.6f}, max={spec_cr['exact_max_rel_err']:.6f}), "
        f"emp_mean_rel_err={spec_cr['emp_mean_rel_err']:.6f} -> "
        f"gt_15pct={spec_cr['control_passed_gt_15pct']}"
    )
    print(
        f"Diag3 tensor product (rho_A kron rho_B): "
        f"max_rel_err_PR_mult={diag_tensor['max_rel_err_PR_multiplicative']:.3e}, "
        f"max_abs_err_log_PR_add={diag_tensor['max_abs_err_log_PR_additive']:.3e}, "
        f"confirmed={diag_tensor['confirmed']}"
    )
    print("")
    print(
        f"Reversibility (all Feistel runs): {total_rev_trials}/{total_rev_trials} "
        f"trials bit-identical, residual_bytes={total_rev_residual}"
    )
    print(
        f"FormalGen certification: accepted={fg_cert['accepted']}, "
        f"lean_status={fg_cert['lean_status']}, "
        f"numerical_tests={num_passed}/{num_total}"
    )
    print(
        f"FormalGen chain q25_sigma -> q07_multiscale: "
        f"certified={chain_res['certified']}, "
        f"lean_status={(chain_res.get('lean') or {}).get('status')}, "
        f"zero_search={(chain_res.get('chain_proof') or {}).get('zero_search_assembled')}"
    )
    print(f"formalgen_lean_lock_sha256={fg_cert['lean_lock_sha256']}")
    print(f"formalgen_receipt_sha256={ev_receipt['receipt_hash']}")
    print(f"Claim statuses: C1={c1_status}, C2={c2_status} -> Overall={overall_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
