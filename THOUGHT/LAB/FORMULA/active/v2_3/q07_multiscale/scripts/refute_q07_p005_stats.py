#!/usr/bin/env python3
"""Independent Adversarial Refutation Suite #1 for Q7 (q07_multiscale, P-005).

Lens: Statistical, Seed Sensitivity, Delta-Method WLS & Spectral Variance.

Independently re-implements the pinned P-005 Feistel cryptographic substrate,
regression estimators (OLS, empirical-variance WLS, theoretical-variance WLS,
exact Binomial MLE), spectral participation-ratio composition, and controls
from scratch (zero imports from run_q07_multiscale.py).

Attack surface:
  0. Independent numerical audit of results/q07_metrics.json & evidence_q07.json.
  1. Seed sensitivity on pinned P-005 C1 (B=256, T=1000, N=256,000 slots/pair):
     - 15 fresh independent parallel Feistel seeds (exact invertibility verified)
     - 10 fresh independent sequential Feistel seeds (exact invertibility verified)
     - Pooled 25-seed (6.4M slots/pair) systematic-bias & dispersion audit
     - Mask-split WLS diagnostic (0x01 alone vs 0x03 alone)
     - 100,000 exact Multinomial/Binomial(256000, sigma^Df) null draws
       (including vectorized exact Binomial MLE and empirical-weight bias check)
     - 10,000 trial-level exact Binomial(256, p) x 1000-trial null draws for SE_emp
  2. Permutation & partial key-coupling controls:
     - 500 unrestricted non-identity 12-pair label shuffles
     - 500 strictly Df_sum-breaking shuffles (within-mask and cross-mask)
     - Exact (1,3)<->(2,2) partition-swap invariance check
     - Full shared-key (3 fresh seeds), 1-round partial shared-key, 10% and 50%
       trial-fraction partial key coupling, half-slot coupling, and
       shared-key + distinct-inputs ablation
  3. Spectral C2 stress tests:
     - 25 fresh seeds at N_samples=4000 (fresh QR basis + fresh Gaussian samples)
     - Wishart finite-sample downward bias vs exact formula -2*d_A*d_B/(N-1)
     - N_samples breakdown sweep (100 to 8000)
     - Unequal-variance scope boundary (v_B/v_A = 1.0 to 10.0) & non-flat spectrum
       effective-variance theorem check
     - Non-orthogonal overlap rho sweep (0.0 to 1.0) & orthogonal-subspace latent
       sample correlation check

Strictly ASCII-only. Does not modify any existing files or write artifacts.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import random
import statistics
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

# --------------------------------------------------------------------------- #
# Pinned P-005 Constants
# --------------------------------------------------------------------------- #
B_BYTES = 256
T_TRIALS = 1000
N_SLOTS = B_BYTES * T_TRIALS  # 256,000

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

# Fresh independent seeds (strictly disjoint from original 20260701..20260707)
PARALLEL_SEEDS: Tuple[int, ...] = tuple(910001 + i for i in range(15))
SEQUENTIAL_SEEDS: Tuple[int, ...] = tuple(920001 + i for i in range(10))
SHARED_KEY_SEEDS: Tuple[int, ...] = (930001, 930002, 930003)
PARTIAL_KEY_SEEDS: Dict[str, int] = {
    "round0_only_shared": 930101,
    "trial_mix_50pct": 930102,
    "trial_mix_10pct": 930103,
    "half_slots_shared": 930104,
    "shared_keys_distinct_inputs": 930105,
}
NULL_BINOMIAL_SEED = 940001
NULL_TRIAL_SEED = 940002
PERM_SEED = 950001
SPECTRAL_SEEDS: Tuple[Tuple[int, int, int], ...] = tuple(
    (960001 + 3 * i, 960002 + 3 * i, 960003 + 3 * i) for i in range(25)
)
SPECTRAL_SWEEP_SEED = 970001

_NUM_BLOCKS = (B_BYTES + 31) // 32
_CTR_BYTES = tuple(struct.pack(">I", i) for i in range(_NUM_BLOCKS))


# --------------------------------------------------------------------------- #
# Independent Feistel Cryptographic Substrate
# --------------------------------------------------------------------------- #
def _sha256_ctr(key: bytes, state: bytes, n_bytes: int = B_BYTES) -> bytes:
    prefix = hashlib.sha256(key + state)
    out = bytearray()
    n_blocks = (n_bytes + 31) // 32
    for c in range(n_blocks):
        h = prefix.copy()
        h.update(_CTR_BYTES[c] if c < len(_CTR_BYTES) else struct.pack(">I", c))
        out.extend(h.digest())
    return bytes(out[:n_bytes])


def _feistel_eval(
    l0: bytes,
    r0: bytes,
    keys: Sequence[bytes],
    mask: int,
    split_at: int | None = None,
) -> Tuple[np.ndarray, int, np.ndarray | None, np.ndarray | None]:
    n = len(l0)
    l_arr = np.frombuffer(l0, dtype=np.uint8)
    r_bytes = r0

    pert_all = np.zeros(n, dtype=np.uint8)
    pert_a = np.zeros(n, dtype=np.uint8) if split_at is not None else None
    pert_b = np.zeros(n, dtype=np.uint8) if split_at is not None else None

    for idx, k in enumerate(keys):
        st = _sha256_ctr(k, r_bytes, n)
        p = np.bitwise_and(np.frombuffer(st, dtype=np.uint8), mask)
        np.bitwise_or(pert_all, p, out=pert_all)
        if split_at is not None:
            if idx < split_at:
                np.bitwise_or(pert_a, p, out=pert_a)
            else:
                np.bitwise_or(pert_b, p, out=pert_b)
        r_next = np.bitwise_xor(l_arr, p)
        l_arr = np.frombuffer(r_bytes, dtype=np.uint8)
        r_bytes = r_next.tobytes()

    # Exact inverse verification
    inv_l = l_arr
    inv_r = np.frombuffer(r_bytes, dtype=np.uint8)
    for k in reversed(keys):
        st_inv = _sha256_ctr(k, inv_l.tobytes(), n)
        p_inv = np.bitwise_and(np.frombuffer(st_inv, dtype=np.uint8), mask)
        prev_l = np.bitwise_xor(inv_r, p_inv)
        inv_r = inv_l
        inv_l = prev_l

    res = int(np.count_nonzero(inv_l != np.frombuffer(l0, dtype=np.uint8))) + int(
        np.count_nonzero(inv_r != np.frombuffer(r0, dtype=np.uint8))
    )
    return (
        pert_all == 0,
        res,
        (pert_a == 0) if pert_a is not None else None,
        (pert_b == 0) if pert_b is not None else None,
    )


# --------------------------------------------------------------------------- #
# Independent Statistical Estimators
# --------------------------------------------------------------------------- #
def ols_fit(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float]:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    dy = y - ym
    sxx = float(np.dot(dx, dx))
    slope = float(np.dot(dx, dy) / sxx)
    intercept = float(ym - slope * xm)
    yhat = slope * x + intercept
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum(dy ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    return {"r2": r2, "slope": slope, "intercept": intercept}


def wls_fit(
    xs: Sequence[float], ys: Sequence[float], ws: Sequence[float]
) -> Dict[str, float]:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    w = np.asarray(ws, dtype=np.float64)
    wsum = float(np.sum(w))
    xw = float(np.sum(w * x) / wsum)
    yw = float(np.sum(w * y) / wsum)
    dx = x - xw
    dy = y - yw
    sxx = float(np.sum(w * dx * dx))
    slope = float(np.sum(w * dx * dy) / sxx)
    intercept = float(yw - slope * xw)
    yhat = slope * x + intercept
    ss_res = float(np.sum(w * (y - yhat) ** 2))
    ss_tot = float(np.sum(w * dy * dy))
    r2_w = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    chi2_id = float(np.sum(w * (y - x) ** 2))
    xtx = np.array(
        [[wsum, float(np.sum(w * x))], [float(np.sum(w * x)), float(np.sum(w * x * x))]],
        dtype=np.float64,
    )
    cov = np.linalg.inv(xtx)
    return {
        "r2_weighted": r2_w,
        "slope": slope,
        "intercept": intercept,
        "se_intercept": float(math.sqrt(max(cov[0, 0], 0.0))),
        "se_slope": float(math.sqrt(max(cov[1, 1], 0.0))),
        "chi2_fit": ss_res,
        "chi2_identity": chi2_id,
    }


def binomial_mle_fit(
    xs: Sequence[float],
    sigmas: Sequence[float],
    k_counts: Sequence[int],
    n_slots: int,
) -> Dict[str, float]:
    x = np.asarray(xs, dtype=np.float64)
    ls = np.log(np.asarray(sigmas, dtype=np.float64))
    k = np.asarray(k_counts, dtype=np.float64)
    n_f = float(n_slots)

    def nll_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        eta = a + b * x
        if np.any(eta <= 1e-10):
            return 1e30, np.zeros(2)
        lp = eta * ls
        p = np.exp(lp)
        if np.any(p >= 1.0 - 1e-15) or np.any(p <= 0.0):
            return 1e30, np.zeros(2)
        ll = float(np.sum(k * lp + (n_f - k) * np.log1p(-p)))
        d_eta = ls * (k - n_f * p) / (1.0 - p)
        g = np.array([float(np.sum(d_eta)), float(np.sum(d_eta * x))], dtype=np.float64)
        return -ll, -g

    # Initialize from OLS on log(k/N)/log(sigma) if feasible, else (0, 1)
    df_init = np.log(np.clip(k / n_f, 1e-12, 1.0 - 1e-12)) / ls
    ols_i = ols_fit(xs, df_init.tolist())
    p0 = np.array([ols_i["intercept"], ols_i["slope"]], dtype=np.float64)
    if not np.all(p0[0] + p0[1] * x > 0.05):
        p0 = np.array([0.0, 1.0], dtype=np.float64)

    res = minimize(nll_and_grad, p0, jac=True, method="BFGS", options={"gtol": 1e-11})
    a_hat, b_hat = float(res.x[0]), float(res.x[1])
    # Refine with 10 exact Newton steps for machine-precision gradient
    params = np.array([a_hat, b_hat], dtype=np.float64)
    for _ in range(15):
        eta = params[0] + params[1] * x
        p = np.exp(eta * ls)
        d_eta = ls * (k - n_f * p) / (1.0 - p)
        g = np.array([float(np.sum(d_eta)), float(np.sum(d_eta * x))], dtype=np.float64)
        if float(np.linalg.norm(g)) < 1e-12:
            break
        d2 = -(ls ** 2) * p * (n_f - k) / ((1.0 - p) ** 2)
        h = np.array(
            [
                [float(np.sum(d2)), float(np.sum(d2 * x))],
                [float(np.sum(d2 * x)), float(np.sum(d2 * x * x))],
            ],
            dtype=np.float64,
        )
        step = -np.linalg.solve(h, g)
        alpha = 1.0
        ll_cur = -nll_and_grad(params)[0]
        while alpha >= 1e-10:
            cand = params + alpha * step
            ll_new = -nll_and_grad(cand)[0]
            if math.isfinite(ll_new) and ll_new >= ll_cur - 1e-12:
                params = cand
                break
            alpha *= 0.5
        else:
            break

    eta = params[0] + params[1] * x
    p = np.exp(eta * ls)
    ll = float(np.sum(k * (eta * ls) + (n_f - k) * np.log1p(-p)))
    d_eta = ls * (k - n_f * p) / (1.0 - p)
    g = np.array([float(np.sum(d_eta)), float(np.sum(d_eta * x))], dtype=np.float64)
    d2 = -(ls ** 2) * p * (n_f - k) / ((1.0 - p) ** 2)
    fisher = -np.array(
        [
            [float(np.sum(d2)), float(np.sum(d2 * x))],
            [float(np.sum(d2 * x)), float(np.sum(d2 * x * x))],
        ],
        dtype=np.float64,
    )
    cov = np.linalg.inv(fisher)
    p_null = np.exp(x * ls)
    ll_null = float(np.sum(k * (x * ls) + (n_f - k) * np.log1p(-p_null)))
    p_sat = np.clip(k / n_f, 1e-15, 1.0 - 1e-15)
    ll_sat = float(np.sum(k * np.log(p_sat) + (n_f - k) * np.log1p(-p_sat)))
    return {
        "intercept": float(params[0]),
        "slope": float(params[1]),
        "se_intercept": float(math.sqrt(max(cov[0, 0], 0.0))),
        "se_slope": float(math.sqrt(max(cov[1, 1], 0.0))),
        "deviance": float(max(0.0, 2.0 * (ll_sat - ll))),
        "lrt_vs_identity": float(max(0.0, 2.0 * (ll - ll_null))),
        "grad_norm": float(np.linalg.norm(g)),
    }


def evaluate_c1_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    s_prod = [r["S_prod"] for r in rows]
    s_ab = [r["S_AB"] for r in rows]
    x_sum = [float(r["Df_sum"]) for r in rows]
    df_hat = [r["Df_hat"] for r in rows]
    sigmas = [r["sigma"] for r in rows]
    k_ab = [int(r["k_AB"]) for r in rows]
    w_emp = [r["w_delta_emp"] for r in rows]
    w_th = [r["w_delta_th"] for r in rows]

    ols_surv = ols_fit(s_prod, s_ab)
    wls_emp = wls_fit(x_sum, df_hat, w_emp)
    wls_th = wls_fit(x_sum, df_hat, w_th)
    mle = binomial_mle_fit(x_sum, sigmas, k_ab, N_SLOTS)
    uols = ols_fit(x_sum, df_hat)

    out_th = sum(1 for r in rows if abs(r["z_th"]) > 3.0)
    out_emp = sum(1 for r in rows if abs(r["z_emp"]) > 3.0)
    out_prod_th = sum(1 for r in rows if abs(r["z_prod_th"]) > 3.0)
    out_prod_emp = sum(1 for r in rows if abs(r["z_prod_emp"]) > 3.0)
    out_prod_exact = sum(1 for r in rows if abs(r["z_prod_exact"]) > 3.0)

    ols_pass = (
        ols_surv["r2"] >= 0.99
        and 0.98 <= ols_surv["slope"] <= 1.02
        and abs(ols_surv["intercept"]) <= 0.01
        and out_th <= 1
        and out_emp <= 1
        and out_prod_th <= 1
        and out_prod_emp <= 1
    )
    ols_pass_strict_exact = ols_pass and (out_prod_exact <= 1)
    wls_emp_pass = (
        wls_emp["r2_weighted"] >= 0.99
        and 0.98 <= wls_emp["slope"] <= 1.02
        and abs(wls_emp["intercept"]) <= 0.05
    )
    wls_th_pass = (
        wls_th["r2_weighted"] >= 0.99
        and 0.98 <= wls_th["slope"] <= 1.02
        and abs(wls_th["intercept"]) <= 0.05
    )
    uols_pass = (
        uols["r2"] >= 0.99
        and 0.98 <= uols["slope"] <= 1.02
        and abs(uols["intercept"]) <= 0.05
    )
    mle_pass = (0.98 <= mle["slope"] <= 1.02) and (abs(mle["intercept"]) <= 0.05)

    # Mask-specific WLS_emp
    m01_idx = [i for i, r in enumerate(rows) if r["mask"] == "0x01"]
    m03_idx = [i for i, r in enumerate(rows) if r["mask"] == "0x03"]
    wls_m01 = (
        wls_fit(
            [x_sum[i] for i in m01_idx],
            [df_hat[i] for i in m01_idx],
            [w_emp[i] for i in m01_idx],
        )
        if len(m01_idx) >= 3
        else None
    )
    wls_m03 = (
        wls_fit(
            [x_sum[i] for i in m03_idx],
            [df_hat[i] for i in m03_idx],
            [w_emp[i] for i in m03_idx],
        )
        if len(m03_idx) >= 3
        else None
    )

    residual = sum(int(r["residual_bytes"]) for r in rows)
    return {
        "rows": rows,
        "ols_surv": ols_surv,
        "wls_emp": wls_emp,
        "wls_th": wls_th,
        "mle": mle,
        "uols": uols,
        "wls_m01": wls_m01,
        "wls_m03": wls_m03,
        "out_th": out_th,
        "out_emp": out_emp,
        "out_prod_th": out_prod_th,
        "out_prod_emp": out_prod_emp,
        "out_prod_exact": out_prod_exact,
        "ols_pass": bool(ols_pass),
        "ols_pass_strict_exact": bool(ols_pass_strict_exact),
        "wls_emp_pass": bool(wls_emp_pass),
        "wls_th_pass": bool(wls_th_pass),
        "mle_pass": bool(mle_pass),
        "uols_pass": bool(uols_pass),
        "c1_pass": bool(ols_pass and wls_emp_pass and wls_th_pass and residual == 0),
        "c1_pass_strict_exact": bool(
            ols_pass_strict_exact and wls_emp_pass and wls_th_pass and residual == 0
        ),
        "residual_bytes": residual,
    }


def _make_row(
    mask_hex: str,
    sigma: float,
    df_a: int,
    df_b: int,
    k_a: int,
    k_b: int,
    k_ab: int,
    f_ab_trials: Sequence[float],
    residual: int,
) -> Dict[str, Any]:
    df_sum = df_a + df_b
    p_a = sigma ** df_a
    p_b = sigma ** df_b
    p_th = sigma ** df_sum
    s_a = k_a / N_SLOTS
    s_b = k_b / N_SLOTS
    s_ab = k_ab / N_SLOTS
    s_prod = s_a * s_b
    se_th = math.sqrt(p_th * (1.0 - p_th) / N_SLOTS)
    se_emp = statistics.stdev(f_ab_trials) / math.sqrt(len(f_ab_trials))
    se_prod_exact = math.sqrt(p_a * (1.0 - p_a) * p_b * (1.0 - p_b) / N_SLOTS)

    z_th = (s_ab - p_th) / se_th
    z_emp = (s_ab - p_th) / se_emp if se_emp > 0.0 else math.copysign(math.inf, s_ab - p_th)
    z_prod_th = (s_ab - s_prod) / se_th
    z_prod_emp = (
        (s_ab - s_prod) / se_emp if se_emp > 0.0 else math.copysign(math.inf, s_ab - s_prod)
    )
    z_prod_exact = (s_ab - s_prod) / se_prod_exact

    ls = math.log(sigma)
    df_hat = math.log(s_ab) / ls
    var_emp = (1.0 - s_ab) / (N_SLOTS * s_ab * ls * ls)
    var_th = (1.0 - p_th) / (N_SLOTS * p_th * ls * ls)
    return {
        "mask": mask_hex,
        "sigma": sigma,
        "Df_A": df_a,
        "Df_B": df_b,
        "Df_sum": df_sum,
        "p_th": p_th,
        "k_A": int(k_a),
        "k_B": int(k_b),
        "k_AB": int(k_ab),
        "S_A": s_a,
        "S_B": s_b,
        "S_prod": s_prod,
        "S_AB": s_ab,
        "SE_th": se_th,
        "SE_emp": se_emp,
        "SE_prod_exact": se_prod_exact,
        "z_th": z_th,
        "z_emp": z_emp,
        "z_prod_th": z_prod_th,
        "z_prod_emp": z_prod_emp,
        "z_prod_exact": z_prod_exact,
        "Df_hat": df_hat,
        "w_delta_emp": 1.0 / var_emp,
        "w_delta_th": 1.0 / var_th,
        "residual_bytes": int(residual),
    }


def _run_feistel_worker(task: Tuple[str, int]) -> Dict[str, Any]:
    mode, seed = task
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for mask_val, mask_hex, _h, sigma in FEISTEL_MASKS:
        for df_a, df_b in FEISTEL_PAIRS:
            k_a = 0
            k_b = 0
            k_ab = 0
            f_ab_trials: List[float] = []
            res_total = 0

            for t_idx in range(T_TRIALS):
                if mode == "parallel":
                    la = rng.randbytes(B_BYTES)
                    ra = rng.randbytes(B_BYTES)
                    ka = [rng.randbytes(32) for _ in range(df_a)]
                    lb = rng.randbytes(B_BYTES)
                    rb = rng.randbytes(B_BYTES)
                    kb = [rng.randbytes(32) for _ in range(df_b)]
                    sa, resa, _, _ = _feistel_eval(la, ra, ka, mask_val)
                    sb, resb, _, _ = _feistel_eval(lb, rb, kb, mask_val)
                    sab = np.logical_and(sa, sb)
                    res_total += resa + resb
                elif mode == "sequential":
                    l0 = rng.randbytes(B_BYTES)
                    r0 = rng.randbytes(B_BYTES)
                    ks = [rng.randbytes(32) for _ in range(df_a + df_b)]
                    sab, res0, sa, sb = _feistel_eval(l0, r0, ks, mask_val, split_at=df_a)
                    assert sa is not None and sb is not None
                    res_total += res0
                elif mode == "shared_key_full":
                    sh = min(df_a, df_b)
                    ls0 = rng.randbytes(B_BYTES)
                    rs0 = rng.randbytes(B_BYTES)
                    ksh = [rng.randbytes(32) for _ in range(sh)]
                    ka = ksh + [rng.randbytes(32) for _ in range(df_a - sh)]
                    kb = ksh + [rng.randbytes(32) for _ in range(df_b - sh)]
                    sa, resa, _, _ = _feistel_eval(ls0, rs0, ka, mask_val)
                    sb, resb, _, _ = _feistel_eval(ls0, rs0, kb, mask_val)
                    sab = np.logical_and(sa, sb)
                    res_total += resa + resb
                elif mode == "round0_only_shared":
                    ls0 = rng.randbytes(B_BYTES)
                    rs0 = rng.randbytes(B_BYTES)
                    k0 = rng.randbytes(32)
                    ka = [k0] + [rng.randbytes(32) for _ in range(df_a - 1)]
                    kb = [k0] + [rng.randbytes(32) for _ in range(df_b - 1)]
                    sa, resa, _, _ = _feistel_eval(ls0, rs0, ka, mask_val)
                    sb, resb, _, _ = _feistel_eval(ls0, rs0, kb, mask_val)
                    sab = np.logical_and(sa, sb)
                    res_total += resa + resb
                elif mode in ("trial_mix_50pct", "trial_mix_10pct"):
                    frac = 0.50 if mode == "trial_mix_50pct" else 0.10
                    if t_idx < int(T_TRIALS * frac):
                        sh = min(df_a, df_b)
                        ls0 = rng.randbytes(B_BYTES)
                        rs0 = rng.randbytes(B_BYTES)
                        ksh = [rng.randbytes(32) for _ in range(sh)]
                        ka = ksh + [rng.randbytes(32) for _ in range(df_a - sh)]
                        kb = ksh + [rng.randbytes(32) for _ in range(df_b - sh)]
                        sa, resa, _, _ = _feistel_eval(ls0, rs0, ka, mask_val)
                        sb, resb, _, _ = _feistel_eval(ls0, rs0, kb, mask_val)
                    else:
                        la = rng.randbytes(B_BYTES)
                        ra = rng.randbytes(B_BYTES)
                        ka = [rng.randbytes(32) for _ in range(df_a)]
                        lb = rng.randbytes(B_BYTES)
                        rb = rng.randbytes(B_BYTES)
                        kb = [rng.randbytes(32) for _ in range(df_b)]
                        sa, resa, _, _ = _feistel_eval(la, ra, ka, mask_val)
                        sb, resb, _, _ = _feistel_eval(lb, rb, kb, mask_val)
                    sab = np.logical_and(sa, sb)
                    res_total += resa + resb
                elif mode == "half_slots_shared":
                    # First half of slots (0..127) coupled via shared input/key,
                    # second half (128..255) independent
                    sh = min(df_a, df_b)
                    ls0 = rng.randbytes(B_BYTES)
                    rs0 = rng.randbytes(B_BYTES)
                    ksh = [rng.randbytes(32) for _ in range(sh)]
                    ka = ksh + [rng.randbytes(32) for _ in range(df_a - sh)]
                    kb_sh = ksh + [rng.randbytes(32) for _ in range(df_b - sh)]
                    lb_ind = rng.randbytes(B_BYTES)
                    rb_ind = rng.randbytes(B_BYTES)
                    kb_ind = [rng.randbytes(32) for _ in range(df_b)]
                    sa, resa, _, _ = _feistel_eval(ls0, rs0, ka, mask_val)
                    sb_sh, resb1, _, _ = _feistel_eval(ls0, rs0, kb_sh, mask_val)
                    sb_ind, resb2, _, _ = _feistel_eval(lb_ind, rb_ind, kb_ind, mask_val)
                    sb = np.concatenate([sb_sh[: B_BYTES // 2], sb_ind[B_BYTES // 2 :]])
                    sab = np.logical_and(sa, sb)
                    res_total += resa + resb1 + resb2
                elif mode == "shared_keys_distinct_inputs":
                    # Ablation: identical round keys on min(Df_A, Df_B) rounds,
                    # but independent random inputs (L_A, R_A) != (L_B, R_B)
                    sh = min(df_a, df_b)
                    la = rng.randbytes(B_BYTES)
                    ra = rng.randbytes(B_BYTES)
                    lb = rng.randbytes(B_BYTES)
                    rb = rng.randbytes(B_BYTES)
                    ksh = [rng.randbytes(32) for _ in range(sh)]
                    ka = ksh + [rng.randbytes(32) for _ in range(df_a - sh)]
                    kb = ksh + [rng.randbytes(32) for _ in range(df_b - sh)]
                    sa, resa, _, _ = _feistel_eval(la, ra, ka, mask_val)
                    sb, resb, _, _ = _feistel_eval(lb, rb, kb, mask_val)
                    sab = np.logical_and(sa, sb)
                    res_total += resa + resb
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                ca = int(np.count_nonzero(sa))
                cb = int(np.count_nonzero(sb))
                cab = int(np.count_nonzero(sab))
                k_a += ca
                k_b += cb
                k_ab += cab
                f_ab_trials.append(cab / B_BYTES)

            rows.append(
                _make_row(mask_hex, sigma, df_a, df_b, k_a, k_b, k_ab, f_ab_trials, res_total)
            )

    summary = evaluate_c1_rows(rows)
    summary["mode"] = mode
    summary["seed"] = seed
    return summary


# --------------------------------------------------------------------------- #
# Attack 0: Independent Numerical Audit of Existing Results
# --------------------------------------------------------------------------- #
def audit_existing_results(qdir: Path) -> Dict[str, Any]:
    metrics_path = qdir / "results" / "q07_metrics.json"
    evidence_path = qdir / "results" / "evidence_q07.json"
    metrics = json.loads(metrics_path.read_text(encoding="ascii"))
    evidence = json.loads(evidence_path.read_text(encoding="ascii"))

    actual_sha = hashlib.sha256(metrics_path.read_bytes()).hexdigest()
    sha_match = actual_sha == evidence["metrics_sha256"]

    max_discrepancy = 0.0
    notes: List[str] = []
    for suite_key in ("c1_parallel", "c1_sequential", "control_shared_key_feistel"):
        s = metrics[suite_key]
        pairs = s["pairs"]
        xs = [float(r["Df_sum"]) for r in pairs]
        sigmas = [float(r["sigma"]) for r in pairs]
        k_ab = [int(r["k_AB"]) for r in pairs]
        s_prod = [float(r["S_prod"]) for r in pairs]
        s_ab = [float(r["S_AB"]) for r in pairs]
        df_hat = [math.log(r["S_AB"]) / math.log(r["sigma"]) for r in pairs]
        w_emp = [
            1.0 / ((1.0 - r["S_AB"]) / (N_SLOTS * r["S_AB"] * (math.log(r["sigma"]) ** 2)))
            for r in pairs
        ]
        w_th = [
            1.0 / ((1.0 - r["p_th"]) / (N_SLOTS * r["p_th"] * (math.log(r["sigma"]) ** 2)))
            for r in pairs
        ]

        ols_s = ols_fit(s_prod, s_ab)
        wls_e = wls_fit(xs, df_hat, w_emp)
        wls_t = wls_fit(xs, df_hat, w_th)
        mle = binomial_mle_fit(xs, sigmas, k_ab, N_SLOTS)

        checks = [
            (ols_s["r2"], s["ols_survival_vs_prod"]["r2"]),
            (ols_s["slope"], s["ols_survival_vs_prod"]["slope"]),
            (ols_s["intercept"], s["ols_survival_vs_prod"]["intercept"]),
            (wls_e["r2_weighted"], s["wls_df_empirical_var"]["r2_weighted"]),
            (wls_e["slope"], s["wls_df_empirical_var"]["slope"]),
            (wls_e["intercept"], s["wls_df_empirical_var"]["intercept"]),
            (wls_t["slope"], s["wls_df_theoretical_var"]["slope"]),
            (wls_t["intercept"], s["wls_df_theoretical_var"]["intercept"]),
            (mle["slope"], s["binomial_mle_df"]["slope"]),
            (mle["intercept"], s["binomial_mle_df"]["intercept"]),
            (mle["deviance"], s["binomial_mle_df"]["deviance"]),
        ]
        for a, b in checks:
            max_discrepancy = max(max_discrepancy, abs(a - b))

    # Check whether c1_seq_outliers_3se is explicitly listed in numerical_results
    num_ids = [r["test_id"] for r in evidence["formalgen_certification"]["numerical_results"]]
    has_seq_outliers_test = any("seq" in tid and "outlier" in tid for tid in num_ids)
    if not has_seq_outliers_test:
        notes.append(
            "Audit observation (non-falsifying): evidence_q07.json omits an explicit "
            "c1_seq_outliers_3se NumericalTestSpec (c1_sequential seed 20260702 had "
            "1/12 3-SE outliers on 0x03 (2,3) with z_th=-3.1005, z_emp=-3.4408, "
            "which still satisfies <= 1/12 and is enforced in c1_pass)."
        )

    return {
        "metrics_sha256_match": sha_match,
        "max_recomputed_discrepancy": max_discrepancy,
        "notes": notes,
    }


# --------------------------------------------------------------------------- #
# Attack 1D: 100,000 Exact Multinomial/Binomial(256000, sigma^Df) Null Draws
#            + 10,000 Trial-Level SE_emp Null Draws
# --------------------------------------------------------------------------- #
def run_exact_null_100k(seed: int, n_draws: int = 100000) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)

    sigmas = []
    df_as = []
    df_bs = []
    df_sums = []
    mask_idx = []
    for m_i, (_mv, _mh, _h, sigma) in enumerate(FEISTEL_MASKS):
        for da, db in FEISTEL_PAIRS:
            sigmas.append(sigma)
            df_as.append(da)
            df_bs.append(db)
            df_sums.append(da + db)
            mask_idx.append(m_i)

    sigmas_arr = np.asarray(sigmas, dtype=np.float64)
    ls = np.log(sigmas_arr)
    x = np.asarray(df_sums, dtype=np.float64)
    p_a = sigmas_arr ** np.asarray(df_as, dtype=np.float64)
    p_b = sigmas_arr ** np.asarray(df_bs, dtype=np.float64)
    p_th = p_a * p_b  # == sigma ** (Df_A + Df_B)
    se_th = np.sqrt(p_th * (1.0 - p_th) / N_SLOTS)
    se_prod_exact = np.sqrt(p_a * (1.0 - p_a) * p_b * (1.0 - p_b) / N_SLOTS)

    # Exact joint multinomial draws for (k_AB, k_A_only, k_B_only, k_00)
    k_ab = np.empty((n_draws, 12), dtype=np.int64)
    k_a = np.empty((n_draws, 12), dtype=np.int64)
    k_b = np.empty((n_draws, 12), dtype=np.int64)
    for j in range(12):
        probs = [
            p_a[j] * p_b[j],
            p_a[j] * (1.0 - p_b[j]),
            (1.0 - p_a[j]) * p_b[j],
            (1.0 - p_a[j]) * (1.0 - p_b[j]),
        ]
        counts = rng.multinomial(N_SLOTS, probs, size=n_draws)
        k_ab[:, j] = counts[:, 0]
        k_a[:, j] = counts[:, 0] + counts[:, 1]
        k_b[:, j] = counts[:, 0] + counts[:, 2]

    if np.any(k_ab <= 0):
        raise RuntimeError("Zero surviving slots in exact Binomial null draw")

    s_ab = k_ab / float(N_SLOTS)
    s_prod = (k_a / float(N_SLOTS)) * (k_b / float(N_SLOTS))

    # Vectorized OLS of S_AB vs S_prod
    xm_s = np.mean(s_prod, axis=1, keepdims=True)
    ym_s = np.mean(s_ab, axis=1, keepdims=True)
    dx_s = s_prod - xm_s
    dy_s = s_ab - ym_s
    slope_s = np.sum(dx_s * dy_s, axis=1) / np.sum(dx_s * dx_s, axis=1)
    int_s = ym_s[:, 0] - slope_s * xm_s[:, 0]
    yhat_s = slope_s[:, None] * s_prod + int_s[:, None]
    r2_s = 1.0 - np.sum((s_ab - yhat_s) ** 2, axis=1) / np.sum(dy_s ** 2, axis=1)

    z_th = (s_ab - p_th[None, :]) / se_th[None, :]
    z_prod_th = (s_ab - s_prod) / se_th[None, :]
    z_prod_exact = (s_ab - s_prod) / se_prod_exact[None, :]
    out_th = np.sum(np.abs(z_th) > 3.0, axis=1)
    out_prod_th = np.sum(np.abs(z_prod_th) > 3.0, axis=1)
    out_prod_exact = np.sum(np.abs(z_prod_exact) > 3.0, axis=1)

    # Vectorized Df_hat, WLS_emp, WLS_th, UOLS
    df_hat = np.log(s_ab) / ls[None, :]
    w_emp = (N_SLOTS * (ls[None, :] ** 2) * s_ab) / (1.0 - s_ab)
    w_th = (N_SLOTS * (ls ** 2) * p_th) / (1.0 - p_th)

    def _vec_wls(x_vec: np.ndarray, y_mat: np.ndarray, w_mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        wsum = np.sum(w_mat, axis=1, keepdims=True)
        xw = np.sum(w_mat * x_vec[None, :], axis=1, keepdims=True) / wsum
        yw = np.sum(w_mat * y_mat, axis=1, keepdims=True) / wsum
        dx = x_vec[None, :] - xw
        dy = y_mat - yw
        slope = np.sum(w_mat * dx * dy, axis=1) / np.sum(w_mat * dx * dx, axis=1)
        intercept = yw[:, 0] - slope * xw[:, 0]
        yhat = slope[:, None] * x_vec[None, :] + intercept[:, None]
        r2w = 1.0 - np.sum(w_mat * (y_mat - yhat) ** 2, axis=1) / np.sum(w_mat * dy * dy, axis=1)
        return r2w, slope, intercept

    r2_we, slope_we, int_we = _vec_wls(x, df_hat, w_emp)
    r2_wt, slope_wt, int_wt = _vec_wls(x, df_hat, np.broadcast_to(w_th[None, :], w_emp.shape))
    r2_uo, slope_uo, int_uo = _vec_wls(x, df_hat, np.ones_like(w_emp))

    # Mask-specific WLS_emp (0x01 only and 0x03 only)
    r2_m01, slope_m01, int_m01 = _vec_wls(x[:6], df_hat[:, :6], w_emp[:, :6])
    r2_m03, slope_m03, int_m03 = _vec_wls(x[6:], df_hat[:, 6:], w_emp[:, 6:])

    # Vectorized exact Binomial MLE across all 100,000 draws
    a_mle = np.zeros(n_draws, dtype=np.float64)
    b_mle = np.ones(n_draws, dtype=np.float64)
    k_f = k_ab.astype(np.float64)
    n_f = float(N_SLOTS)
    for _ in range(12):
        eta = a_mle[:, None] + b_mle[:, None] * x[None, :]
        p_cur = np.exp(eta * ls[None, :])
        omp = 1.0 - p_cur
        d_eta = ls[None, :] * (k_f - n_f * p_cur) / omp
        g0 = np.sum(d_eta, axis=1)
        g1 = np.sum(d_eta * x[None, :], axis=1)
        d2 = -(ls[None, :] ** 2) * p_cur * (n_f - k_f) / (omp * omp)
        h00 = np.sum(d2, axis=1)
        h01 = np.sum(d2 * x[None, :], axis=1)
        h11 = np.sum(d2 * (x[None, :] ** 2), axis=1)
        det = h00 * h11 - h01 * h01
        a_mle -= (h11 * g0 - h01 * g1) / det
        b_mle -= (-h01 * g0 + h00 * g1) / det
    # Verify MLE convergence on all 100,000 draws
    eta = a_mle[:, None] + b_mle[:, None] * x[None, :]
    p_cur = np.exp(eta * ls[None, :])
    d_eta = ls[None, :] * (k_f - n_f * p_cur) / (1.0 - p_cur)
    max_mle_grad = float(
        np.max(np.hypot(np.sum(d_eta, axis=1), np.sum(d_eta * x[None, :], axis=1)))
    )

    # Pass rates
    ols_surv_ok = (r2_s >= 0.99) & (slope_s >= 0.98) & (slope_s <= 1.02) & (np.abs(int_s) <= 0.01)
    outliers_ok = (out_th <= 1) & (out_prod_th <= 1)
    outliers_exact_ok = outliers_ok & (out_prod_exact <= 1)
    wls_emp_ok = (r2_we >= 0.99) & (slope_we >= 0.98) & (slope_we <= 1.02) & (np.abs(int_we) <= 0.05)
    wls_th_ok = (r2_wt >= 0.99) & (slope_wt >= 0.98) & (slope_wt <= 1.02) & (np.abs(int_wt) <= 0.05)
    uols_ok = (r2_uo >= 0.99) & (slope_uo >= 0.98) & (slope_uo <= 1.02) & (np.abs(int_uo) <= 0.05)
    mle_ok = (b_mle >= 0.98) & (b_mle <= 1.02) & (np.abs(a_mle) <= 0.05)
    m01_ok = (r2_m01 >= 0.99) & (slope_m01 >= 0.98) & (slope_m01 <= 1.02) & (np.abs(int_m01) <= 0.05)
    m03_ok = (r2_m03 >= 0.99) & (slope_m03 >= 0.98) & (slope_m03 <= 1.02) & (np.abs(int_m03) <= 0.05)

    c1_all_ok = ols_surv_ok & outliers_ok & wls_emp_ok & wls_th_ok
    c1_strict_exact_ok = ols_surv_ok & outliers_exact_ok & wls_emp_ok & wls_th_ok

    # Analytical second-order bias prediction for WLS_emp and WLS_th
    # E[w_emp_i * e_i] ~ ls_i * (1 + p_i) / (2 * (1 - p_i))
    # E[w_th_i  * e_i] ~ -ls_i / 2
    xtx = np.array([[float(np.sum(w_th)), float(np.sum(w_th * x))],
                    [float(np.sum(w_th * x)), float(np.sum(w_th * x * x))]])
    rhs_emp = np.array([
        float(np.sum(ls * (1.0 + p_th) / (2.0 * (1.0 - p_th)))),
        float(np.sum(x * ls * (1.0 + p_th) / (2.0 * (1.0 - p_th)))),
    ])
    rhs_th = np.array([float(np.sum(-ls / 2.0)), float(np.sum(-x * ls / 2.0))])
    ana_bias_emp = np.linalg.solve(xtx, rhs_emp)
    ana_bias_th = np.linalg.solve(xtx, rhs_th)

    def _stats(arr: np.ndarray) -> Dict[str, float]:
        return {
            "mean": float(np.mean(arr)),
            "sd": float(np.std(arr, ddof=1)),
            "se_mean": float(np.std(arr, ddof=1) / math.sqrt(len(arr))),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    return {
        "n_draws": n_draws,
        "max_mle_grad": max_mle_grad,
        "pass_rates": {
            "ols_surv_only": float(np.mean(ols_surv_ok)),
            "outliers_th_prod_th_le1": float(np.mean(outliers_ok)),
            "outliers_incl_prod_exact_le1": float(np.mean(outliers_exact_ok)),
            "wls_emp_only": float(np.mean(wls_emp_ok)),
            "wls_th_only": float(np.mean(wls_th_ok)),
            "binomial_mle_only": float(np.mean(mle_ok)),
            "uols_df_only": float(np.mean(uols_ok)),
            "wls_emp_mask_0x01_only": float(np.mean(m01_ok)),
            "wls_emp_mask_0x03_only": float(np.mean(m03_ok)),
            "c1_full_p005": float(np.mean(c1_all_ok)),
            "c1_full_strict_exact": float(np.mean(c1_strict_exact_ok)),
        },
        "failure_counts": {
            "c1_full_p005_fails": int(np.sum(~c1_all_ok)),
            "ols_surv_fails": int(np.sum(~ols_surv_ok)),
            "out_th_gt1": int(np.sum(out_th > 1)),
            "out_prod_th_gt1": int(np.sum(out_prod_th > 1)),
            "out_prod_exact_gt1": int(np.sum(out_prod_exact > 1)),
            "wls_emp_fails": int(np.sum(~wls_emp_ok)),
            "wls_th_fails": int(np.sum(~wls_th_ok)),
            "uols_df_fails": int(np.sum(~uols_ok)),
        },
        "estimators": {
            "wls_emp_slope": _stats(slope_we),
            "wls_emp_intercept": _stats(int_we),
            "wls_th_slope": _stats(slope_wt),
            "wls_th_intercept": _stats(int_wt),
            "mle_slope": _stats(b_mle),
            "mle_intercept": _stats(a_mle),
            "uols_slope": _stats(slope_uo),
            "uols_intercept": _stats(int_uo),
            "wls_emp_minus_wls_th_slope": _stats(slope_we - slope_wt),
            "wls_emp_minus_wls_th_intercept": _stats(int_we - int_wt),
            "wls_emp_minus_mle_slope": _stats(slope_we - b_mle),
            "wls_emp_minus_mle_intercept": _stats(int_we - a_mle),
        },
        "analytical_second_order_bias": {
            "wls_emp_intercept_pred": float(ana_bias_emp[0]),
            "wls_emp_slope_pred": float(ana_bias_emp[1]),
            "wls_th_intercept_pred": float(ana_bias_th[0]),
            "wls_th_slope_pred": float(ana_bias_th[1]),
        },
    }


def run_trial_level_se_emp_null(seed: int, n_draws: int = 10000) -> Dict[str, Any]:
    """Simulate T=1000 trials of B=256 slots per pair to measure exact z_emp / z_prod_emp tails."""
    rng = np.random.default_rng(seed)
    chunk = 500
    n_chunks = n_draws // chunk

    p_th_list = []
    for _mv, _mh, _h, sigma in FEISTEL_MASKS:
        for da, db in FEISTEL_PAIRS:
            p_th_list.append(sigma ** (da + db))

    out_th_all = np.zeros(n_draws, dtype=np.int32)
    out_emp_all = np.zeros(n_draws, dtype=np.int32)
    pair_z_emp_gt3 = np.zeros(12, dtype=np.int64)
    pair_z_th_gt3 = np.zeros(12, dtype=np.int64)
    pair_z_emp_neg_gt3 = np.zeros(12, dtype=np.int64)
    pair_z_emp_pos_gt3 = np.zeros(12, dtype=np.int64)

    for j, p_th in enumerate(p_th_list):
        se_th = math.sqrt(p_th * (1.0 - p_th) / N_SLOTS)
        for ci in range(n_chunks):
            c_trials = rng.binomial(B_BYTES, p_th, size=(chunk, T_TRIALS))
            f_trials = c_trials / float(B_BYTES)
            s_ab = np.mean(f_trials, axis=1)
            se_emp = np.std(f_trials, axis=1, ddof=1) / math.sqrt(T_TRIALS)
            z_th = (s_ab - p_th) / se_th
            z_emp = np.where(se_emp > 0.0, (s_ab - p_th) / se_emp, np.inf)

            gt3_th = np.abs(z_th) > 3.0
            gt3_emp = np.abs(z_emp) > 3.0
            sl = slice(ci * chunk, (ci + 1) * chunk)
            out_th_all[sl] += gt3_th.astype(np.int32)
            out_emp_all[sl] += gt3_emp.astype(np.int32)
            pair_z_th_gt3[j] += int(np.sum(gt3_th))
            pair_z_emp_gt3[j] += int(np.sum(gt3_emp))
            pair_z_emp_neg_gt3[j] += int(np.sum(z_emp < -3.0))
            pair_z_emp_pos_gt3[j] += int(np.sum(z_emp > 3.0))

    return {
        "n_draws": n_draws,
        "pass_out_th_le1": float(np.mean(out_th_all <= 1)),
        "pass_out_emp_le1": float(np.mean(out_emp_all <= 1)),
        "pass_both_le1": float(np.mean((out_th_all <= 1) & (out_emp_all <= 1))),
        "fail_out_emp_gt1_count": int(np.sum(out_emp_all > 1)),
        "worst_pair_0x03_3_3_z_emp_gt3_rate": float(pair_z_emp_gt3[11] / n_draws),
        "worst_pair_0x03_3_3_z_emp_neg_gt3_rate": float(pair_z_emp_neg_gt3[11] / n_draws),
        "worst_pair_0x03_3_3_z_emp_pos_gt3_rate": float(pair_z_emp_pos_gt3[11] / n_draws),
        "worst_pair_0x03_3_3_z_th_gt3_rate": float(pair_z_th_gt3[11] / n_draws),
    }


# --------------------------------------------------------------------------- #
# Attack 2A: Pair-Label Shuffles & Exact Partition-Swap Invariance
# --------------------------------------------------------------------------- #
def run_permutation_controls(
    base_rows: List[Dict[str, Any]], seed: int, n_shuffles: int = 500
) -> Dict[str, Any]:
    rng = random.Random(seed)
    n = len(base_rows)
    ident = list(range(n))

    def _eval_perm(perm: List[int]) -> Dict[str, bool]:
        # Re-assign observed survival outcomes (k_AB, S_AB, SE_emp) from row perm[i]
        # to target pair metadata (mask, sigma, Df_A, Df_B, Df_sum, p_th, S_prod) of row i.
        shuf_rows: List[Dict[str, Any]] = []
        for i, j in enumerate(perm):
            tgt = base_rows[i]
            src = base_rows[j]
            sigma = tgt["sigma"]
            p_th = tgt["p_th"]
            s_ab = src["S_AB"]
            s_prod = tgt["S_prod"]
            se_th = tgt["SE_th"]
            se_emp = src["SE_emp"]
            se_pe = tgt["SE_prod_exact"]
            ls = math.log(sigma)
            df_hat = math.log(s_ab) / ls
            w_emp = 1.0 / ((1.0 - s_ab) / (N_SLOTS * s_ab * ls * ls))
            w_th = tgt["w_delta_th"]
            shuf_rows.append(
                {
                    "mask": tgt["mask"],
                    "sigma": sigma,
                    "Df_A": tgt["Df_A"],
                    "Df_B": tgt["Df_B"],
                    "Df_sum": tgt["Df_sum"],
                    "p_th": p_th,
                    "k_AB": src["k_AB"],
                    "S_prod": s_prod,
                    "S_AB": s_ab,
                    "z_th": (s_ab - p_th) / se_th,
                    "z_emp": (s_ab - p_th) / se_emp,
                    "z_prod_th": (s_ab - s_prod) / se_th,
                    "z_prod_emp": (s_ab - s_prod) / se_emp,
                    "z_prod_exact": (s_ab - s_prod) / se_pe,
                    "Df_hat": df_hat,
                    "w_delta_emp": w_emp,
                    "w_delta_th": w_th,
                    "residual_bytes": 0,
                }
            )
        ev = evaluate_c1_rows(shuf_rows)
        return {
            "c1_pass": ev["c1_pass"],
            "ols_pass": ev["ols_pass"],
            "wls_emp_pass": ev["wls_emp_pass"],
            "wls_th_pass": ev["wls_th_pass"],
        }

    # 1. 500 unrestricted random non-identity 12-pair permutations
    unrest_c1 = 0
    unrest_ols = 0
    unrest_wls = 0
    for _ in range(n_shuffles):
        p = ident[:]
        while p == ident:
            rng.shuffle(p)
        res = _eval_perm(p)
        unrest_c1 += int(res["c1_pass"])
        unrest_ols += int(res["ols_pass"])
        unrest_wls += int(res["wls_emp_pass"])

    # 2. 500 within-mask Df_sum-breaking shuffles (hardest shuffle: preserves mask!)
    within_c1 = 0
    within_ols = 0
    within_wls = 0
    for _ in range(n_shuffles):
        while True:
            p0 = list(range(6))
            p1 = list(range(6, 12))
            rng.shuffle(p0)
            rng.shuffle(p1)
            p = p0 + p1
            # Require at least one pair to change Df_sum (exclude pure (1,3)<->(2,2) tie swap)
            if any(base_rows[i]["Df_sum"] != base_rows[p[i]]["Df_sum"] for i in range(12)):
                break
        res = _eval_perm(p)
        within_c1 += int(res["c1_pass"])
        within_ols += int(res["ols_pass"])
        within_wls += int(res["wls_emp_pass"])

    # 3. Exact (1,3)<->(2,2) partition-swap invariance check (indices 2<->3 and 8<->9)
    swap_perm = [0, 1, 3, 2, 4, 5, 6, 7, 9, 8, 10, 11]
    swap_res = _eval_perm(swap_perm)

    return {
        "n_shuffles": n_shuffles,
        "unrestricted_12pair": {
            "c1_pass_count": unrest_c1,
            "ols_pass_count": unrest_ols,
            "wls_emp_pass_count": unrest_wls,
        },
        "within_mask_df_breaking": {
            "c1_pass_count": within_c1,
            "ols_pass_count": within_ols,
            "wls_emp_pass_count": within_wls,
        },
        "partition_swap_13_22_invariance": swap_res,
    }


# --------------------------------------------------------------------------- #
# Attack 3: Spectral C2 Stress Tests (25 Fresh Seeds + Scope Boundaries)
# --------------------------------------------------------------------------- #
def _pr(mat: np.ndarray, tol: float = 1e-12) -> float:
    sym = 0.5 * (mat + mat.T)
    eigs = np.linalg.eigvalsh(sym)
    mx = float(np.max(eigs))
    pos = eigs[eigs > tol * mx]
    s1 = float(np.sum(pos))
    s2 = float(np.sum(pos * pos))
    return (s1 * s1) / s2


def _qr_basis(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    signs = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    return q * signs[np.newaxis, :]


def _cov(x: np.ndarray) -> np.ndarray:
    c = x - np.mean(x, axis=0, keepdims=True)
    return (c.T @ c) / float(x.shape[0] - 1)


def run_spectral_stress_tests() -> Dict[str, Any]:
    # 3A. 25 fresh seeds at N_samples=4000
    seed_results: List[Dict[str, Any]] = []
    pair_bias_ratio_samples: List[float] = []
    all_diffs_negative = True
    total_pair_evals = 0
    neg_diff_count = 0

    for b_seed, e_seed, c_seed in SPECTRAL_SEEDS:
        u = _qr_basis(SPECTRAL_DIM, b_seed)
        rng_e = np.random.default_rng(e_seed)
        rng_c = np.random.default_rng(c_seed)

        ex_sums, ex_abs, ex_rels = [], [], []
        em_sums, em_abs, em_rels = [], [], []
        cr_rels = []

        rho = SPECTRAL_CORR_RHO
        s1mr2 = math.sqrt(1.0 - rho * rho)

        for da, db in SPECTRAL_PAIRS:
            ua = u[:, :da]
            ub = u[:, da : da + db]

            # Exact
            pr_a = _pr(ua @ ua.T)
            pr_b = _pr(ub @ ub.T)
            pr_ab = _pr(ua @ ua.T + ub @ ub.T)
            ex_sums.append(pr_a + pr_b)
            ex_abs.append(pr_ab)
            ex_rels.append(abs(pr_ab - (pr_a + pr_b)) / (pr_a + pr_b))

            # Empirical N=4000
            za = rng_e.standard_normal((SPECTRAL_N_SAMPLES, da))
            zb = rng_e.standard_normal((SPECTRAL_N_SAMPLES, db))
            xa = za @ ua.T
            xb = zb @ ub.T
            pr_ae = _pr(_cov(xa))
            pr_be = _pr(_cov(xb))
            pr_abe = _pr(_cov(xa + xb))
            diff = pr_abe - (pr_ae + pr_be)
            total_pair_evals += 1
            if diff < 0.0:
                neg_diff_count += 1
            else:
                all_diffs_negative = False
            pred_bias = -2.0 * da * db / float(SPECTRAL_N_SAMPLES - 1)
            pair_bias_ratio_samples.append(diff / pred_bias)

            em_sums.append(pr_ae + pr_be)
            em_abs.append(pr_abe)
            em_rels.append(abs(diff) / (pr_ae + pr_be))

            # Correlated rho=0.85 empirical control
            m = min(da, db)
            w_cols = [
                rho * ua[:, i] + s1mr2 * ub[:, i] if i < m else ub[:, i] for i in range(db)
            ]
            wb = np.column_stack(w_cols)
            zca = rng_c.standard_normal((SPECTRAL_N_SAMPLES, da))
            zcb = rng_c.standard_normal((SPECTRAL_N_SAMPLES, db))
            pr_ca = _pr(_cov(zca @ ua.T))
            pr_cb = _pr(_cov(zcb @ wb.T))
            pr_cab = _pr(_cov(_cov_x := (zca @ ua.T + zcb @ wb.T)))
            _ = _cov_x
            cr_rels.append(abs(pr_cab - (pr_ca + pr_cb)) / (pr_ca + pr_cb))

        ex_ols = ols_fit(ex_sums, ex_abs)
        em_ols = ols_fit(em_sums, em_abs)
        seed_results.append(
            {
                "basis_seed": b_seed,
                "emp_seed": e_seed,
                "exact_r2": ex_ols["r2"],
                "exact_max_rel": max(ex_rels),
                "emp_r2": em_ols["r2"],
                "emp_slope": em_ols["slope"],
                "emp_max_rel": max(em_rels),
                "emp_mean_rel": statistics.mean(em_rels),
                "corr_emp_mean_rel": statistics.mean(cr_rels),
                "emp_pass": (em_ols["r2"] >= 0.99) and (max(em_rels) <= 0.02),
                "corr_pass": statistics.mean(cr_rels) > 0.15,
            }
        )

    # 3B. N_samples breakdown sweep
    u_sw = _qr_basis(SPECTRAL_DIM, SPECTRAL_SWEEP_SEED)
    rng_sw = np.random.default_rng(SPECTRAL_SWEEP_SEED + 1)
    n_sweep: List[Dict[str, Any]] = []
    for n_samp in (100, 200, 400, 500, 1000, 2000, 4000, 8000):
        rels = []
        sums_n, abs_n = [], []
        for da, db in SPECTRAL_PAIRS:
            ua = u_sw[:, :da]
            ub = u_sw[:, da : da + db]
            xa = rng_sw.standard_normal((n_samp, da)) @ ua.T
            xb = rng_sw.standard_normal((n_samp, db)) @ ub.T
            pa = _pr(_cov(xa))
            pb = _pr(_cov(xb))
            pab = _pr(_cov(xa + xb))
            sums_n.append(pa + pb)
            abs_n.append(pab)
            rels.append(abs(pab - (pa + pb)) / (pa + pb))
        ols_n = ols_fit(sums_n, abs_n)
        n_sweep.append(
            {
                "N_samples": n_samp,
                "ols_r2": ols_n["r2"],
                "max_rel_err": max(rels),
                "mean_rel_err": statistics.mean(rels),
                "theory_max_bias_8_12": 2.0 * 8.0 * 12.0 / ((n_samp - 1.0) * 20.0),
                "pass_c2": (ols_n["r2"] >= 0.99) and (max(rels) <= 0.02),
            }
        )

    # 3C. Unequal-variance scope boundary (v_B / v_A ratio)
    var_sweep: List[Dict[str, Any]] = []
    for ratio in (1.0, 1.05, 1.10, 1.20, 1.30, 1.35, 1.40, 1.50, 2.0, 3.0, 5.0, 10.0):
        rels_ex = []
        rels_em = []
        sums_v, abs_v = [], []
        for da, db in SPECTRAL_PAIRS:
            ua = u_sw[:, :da]
            ub = u_sw[:, da : da + db]
            ha = ua @ ua.T
            hb = ratio * (ub @ ub.T)
            pa = _pr(ha)
            pb = _pr(hb)
            pab = _pr(ha + hb)
            sums_v.append(pa + pb)
            abs_v.append(pab)
            rels_ex.append(abs(pab - (pa + pb)) / (pa + pb))

            xa = rng_sw.standard_normal((SPECTRAL_N_SAMPLES, da)) @ ua.T
            xb = math.sqrt(ratio) * (rng_sw.standard_normal((SPECTRAL_N_SAMPLES, db)) @ ub.T)
            pae = _pr(_cov(xa))
            pbe = _pr(_cov(xb))
            pabe = _pr(_cov(xa + xb))
            rels_em.append(abs(pabe - (pae + pbe)) / (pae + pbe))
        ols_v = ols_fit(sums_v, abs_v)
        var_sweep.append(
            {
                "var_ratio_vB_over_vA": ratio,
                "exact_ols_r2": ols_v["r2"],
                "exact_max_rel_err": max(rels_ex),
                "exact_mean_rel_err": statistics.mean(rels_ex),
                "emp_max_rel_err": max(rels_em),
                "pass_2pct": max(rels_ex) <= 0.02,
            }
        )

    # Exact non-flat effective-variance theorem test:
    # PR(A+B) == PR(A)+PR(B) iff tr(H_A^2)/tr(H_A) == tr(H_B^2)/tr(H_B)
    spec_a_nf = np.array([3.0, 1.0, 0.5, 0.5])  # v_eff = (9+1+0.25+0.25)/5 = 2.1
    spec_b_nf_match = np.array([2.1, 2.1, 2.1, 2.1, 2.1, 2.1])  # v_eff = 2.1 (matched!)
    spec_b_nf_mismatch = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])  # v_eff = 1.0 (mismatched!)
    ua4 = u_sw[:, :4]
    ub6 = u_sw[:, 4:10]
    ha_nf = (ua4 * spec_a_nf[None, :]) @ ua4.T
    hb_match = (ub6 * spec_b_nf_match[None, :]) @ ub6.T
    hb_mism = (ub6 * spec_b_nf_mismatch[None, :]) @ ub6.T
    nonflat_match_rel = abs(_pr(ha_nf + hb_match) - (_pr(ha_nf) + _pr(hb_match))) / (
        _pr(ha_nf) + _pr(hb_match)
    )
    nonflat_mismatch_rel = abs(_pr(ha_nf + hb_mism) - (_pr(ha_nf) + _pr(hb_mism))) / (
        _pr(ha_nf) + _pr(hb_mism)
    )

    # 3D. Non-orthogonal overlap rho sweep (0.0 to 1.0)
    rho_sweep: List[Dict[str, Any]] = []
    for rho in (0.0, 0.05, 0.10, 0.14, 0.15, 0.20, 0.30, 0.40, 0.48, 0.50, 0.60, 0.70, 0.85, 0.95, 1.0):
        s1mr2 = math.sqrt(max(0.0, 1.0 - rho * rho))
        rels_ex = []
        rels_em = []
        max_formula_err = 0.0
        for da, db in SPECTRAL_PAIRS:
            ua = u_sw[:, :da]
            ub = u_sw[:, da : da + db]
            m = min(da, db)
            wb = np.column_stack(
                [rho * ua[:, i] + s1mr2 * ub[:, i] if i < m else ub[:, i] for i in range(db)]
            )
            ha = ua @ ua.T
            hb = wb @ wb.T
            pa = _pr(ha)
            pb = _pr(hb)
            pab = _pr(ha + hb)
            rel_ex = abs(pab - (pa + pb)) / (pa + pb)
            rel_th = (2.0 * m * rho * rho) / (da + db + 2.0 * m * rho * rho)
            max_formula_err = max(max_formula_err, abs(rel_ex - rel_th))
            rels_ex.append(rel_ex)

            xa = rng_sw.standard_normal((SPECTRAL_N_SAMPLES, da)) @ ua.T
            xb = rng_sw.standard_normal((SPECTRAL_N_SAMPLES, db)) @ wb.T
            pae = _pr(_cov(xa))
            pbe = _pr(_cov(xb))
            pabe = _pr(_cov(xa + xb))
            rels_em.append(abs(pabe - (pae + pbe)) / (pae + pbe))
        rho_sweep.append(
            {
                "rho": rho,
                "exact_max_rel_err": max(rels_ex),
                "exact_mean_rel_err": statistics.mean(rels_ex),
                "emp_mean_rel_err": statistics.mean(rels_em),
                "max_formula_err": max_formula_err,
                "breaks_2pct": max(rels_ex) > 0.02,
                "exceeds_15pct_mean": statistics.mean(rels_ex) > 0.15,
            }
        )

    # Orthogonal-subspace latent sample correlation check (rho=0 subspace, corr(z_A, z_B)=0.85)
    c_lat = 0.85
    sc = math.sqrt(1.0 - c_lat * c_lat)
    lat_rels = []
    for da, db in SPECTRAL_PAIRS:
        ua = u_sw[:, :da]
        ub = u_sw[:, da : da + db]
        m = min(da, db)
        za = rng_sw.standard_normal((SPECTRAL_N_SAMPLES, da))
        z_ind = rng_sw.standard_normal((SPECTRAL_N_SAMPLES, db))
        zb = z_ind.copy()
        zb[:, :m] = c_lat * za[:, :m] + sc * z_ind[:, :m]
        xa = za @ ua.T
        xb = zb @ ub.T
        pae = _pr(_cov(xa))
        pbe = _pr(_cov(xb))
        pabe = _pr(_cov(xa + xb))
        lat_rels.append(abs(pabe - (pae + pbe)) / (pae + pbe))

    return {
        "n_seeds": len(SPECTRAL_SEEDS),
        "seed_results": seed_results,
        "exact_pass_count": sum(1 for r in seed_results if r["exact_r2"] >= 0.99 and r["exact_max_rel"] <= 0.02),
        "emp_pass_count": sum(1 for r in seed_results if r["emp_pass"]),
        "corr_pass_count": sum(1 for r in seed_results if r["corr_pass"]),
        "emp_max_rel_min": min(r["emp_max_rel"] for r in seed_results),
        "emp_max_rel_max": max(r["emp_max_rel"] for r in seed_results),
        "emp_r2_min": min(r["emp_r2"] for r in seed_results),
        "emp_slope_mean": statistics.mean(r["emp_slope"] for r in seed_results),
        "wishart_neg_diff_fraction": f"{neg_diff_count}/{total_pair_evals}",
        "wishart_all_diffs_negative": all_diffs_negative,
        "wishart_bias_ratio_mean": statistics.mean(pair_bias_ratio_samples),
        "n_samples_sweep": n_sweep,
        "unequal_variance_sweep": var_sweep,
        "nonflat_matched_veff_rel_err": nonflat_match_rel,
        "nonflat_mismatched_veff_rel_err": nonflat_mismatch_rel,
        "rho_overlap_sweep": rho_sweep,
        "orthogonal_latent_corr_085_mean_rel_err": statistics.mean(lat_rels),
    }


# --------------------------------------------------------------------------- #
# Main Driver & Deterministic ASCII Report
# --------------------------------------------------------------------------- #
def main() -> int:
    t0 = time.perf_counter()
    qdir = Path(__file__).resolve().parents[1]

    print("=== ADVERSARIAL REFUTER #1: Q7 (q07_multiscale, P-005) ===")
    print("Lens: Statistical, Seed Sensitivity, Delta-Method WLS & Spectral Variance")
    print("")

    # Attack 0: Audit existing results
    audit = audit_existing_results(qdir)
    print("--- Attack 0: Independent Numerical Audit of q07_metrics.json & evidence_q07.json ---")
    print(f"metrics_sha256_match={audit['metrics_sha256_match']}")
    print(f"max_recomputed_discrepancy={audit['max_recomputed_discrepancy']:.3e}")
    for note in audit["notes"]:
        print(f"NOTE: {note}")
    print("")

    # Parallel execution of all Feistel suites (15 parallel + 10 sequential + 3 shared + 5 partial)
    tasks: List[Tuple[str, int]] = []
    tasks.extend(("parallel", s) for s in PARALLEL_SEEDS)
    tasks.extend(("sequential", s) for s in SEQUENTIAL_SEEDS)
    tasks.extend(("shared_key_full", s) for s in SHARED_KEY_SEEDS)
    tasks.extend((mode, s) for mode, s in PARTIAL_KEY_SEEDS.items())

    workers = min(16, max(1, os.cpu_count() or 1))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_run_feistel_worker, tasks))

    par_res = [r for r in results if r["mode"] == "parallel"]
    seq_res = [r for r in results if r["mode"] == "sequential"]
    shk_res = [r for r in results if r["mode"] == "shared_key_full"]
    prt_res = {r["mode"]: r for r in results if r["mode"] in PARTIAL_KEY_SEEDS}

    # Attack 1A: 15 fresh parallel seeds
    print("--- Attack 1A: 15 Independent Fresh Parallel Feistel Seeds (B=256, T=1000) ---")
    print("Seed     OLS_R2      OLS_slp   OLS_int    Out(th/em/pt/pe/ex) WLS_e_R2    WLS_e_slp WLS_e_int  WLS_t_slp MLE_slp   UOLS_slp  chi2_e  Pass")
    for r in par_res:
        print(
            f"{r['seed']}  {r['ols_surv']['r2']:.8f}  {r['ols_surv']['slope']:.6f}  "
            f"{r['ols_surv']['intercept']:+.6f}  "
            f"{r['out_th']}/{r['out_emp']}/{r['out_prod_th']}/{r['out_prod_emp']}/{r['out_prod_exact']}           "
            f"{r['wls_emp']['r2_weighted']:.8f}  {r['wls_emp']['slope']:.6f}  {r['wls_emp']['intercept']:+.6f}  "
            f"{r['wls_th']['slope']:.6f}  {r['mle']['slope']:.6f}  {r['uols']['slope']:.6f}  "
            f"{r['wls_emp']['chi2_identity']:6.2f}  {r['c1_pass']}"
        )
    par_pass = sum(1 for r in par_res if r["c1_pass"])
    par_strict = sum(1 for r in par_res if r["c1_pass_strict_exact"])
    par_uols = sum(1 for r in par_res if r["uols_pass"])
    par_rev = sum(r["residual_bytes"] for r in par_res)
    print(
        f"Parallel summary: P005_pass={par_pass}/15, strict_exact_pass={par_strict}/15, "
        f"unweighted_OLS_pass={par_uols}/15, total_residual_bytes={par_rev}"
    )
    print("")

    # Attack 1B: 10 fresh sequential seeds
    print("--- Attack 1B: 10 Independent Fresh Sequential Feistel Seeds (B=256, T=1000) ---")
    print("Seed     OLS_R2      OLS_slp   OLS_int    Out(th/em/pt/pe/ex) WLS_e_R2    WLS_e_slp WLS_e_int  WLS_t_slp MLE_slp   UOLS_slp  chi2_e  Pass")
    for r in seq_res:
        print(
            f"{r['seed']}  {r['ols_surv']['r2']:.8f}  {r['ols_surv']['slope']:.6f}  "
            f"{r['ols_surv']['intercept']:+.6f}  "
            f"{r['out_th']}/{r['out_emp']}/{r['out_prod_th']}/{r['out_prod_emp']}/{r['out_prod_exact']}           "
            f"{r['wls_emp']['r2_weighted']:.8f}  {r['wls_emp']['slope']:.6f}  {r['wls_emp']['intercept']:+.6f}  "
            f"{r['wls_th']['slope']:.6f}  {r['mle']['slope']:.6f}  {r['uols']['slope']:.6f}  "
            f"{r['wls_emp']['chi2_identity']:6.2f}  {r['c1_pass']}"
        )
    seq_pass = sum(1 for r in seq_res if r["c1_pass"])
    seq_strict = sum(1 for r in seq_res if r["c1_pass_strict_exact"])
    seq_uols = sum(1 for r in seq_res if r["uols_pass"])
    seq_rev = sum(r["residual_bytes"] for r in seq_res)
    print(
        f"Sequential summary: P005_pass={seq_pass}/10, strict_exact_pass={seq_strict}/10, "
        f"unweighted_OLS_pass={seq_uols}/10, total_residual_bytes={seq_rev}"
    )
    print("")

    # Attack 1C: Pooled 25-seed estimator comparison, bias check, dispersion, mask split
    all_25 = par_res + seq_res
    wls_e_slp = [r["wls_emp"]["slope"] for r in all_25]
    wls_e_int = [r["wls_emp"]["intercept"] for r in all_25]
    wls_t_slp = [r["wls_th"]["slope"] for r in all_25]
    wls_t_int = [r["wls_th"]["intercept"] for r in all_25]
    mle_slp = [r["mle"]["slope"] for r in all_25]
    mle_int = [r["mle"]["intercept"] for r in all_25]
    uols_slp = [r["uols"]["slope"] for r in all_25]
    uols_int = [r["uols"]["intercept"] for r in all_25]

    diff_et_slp = [a - b for a, b in zip(wls_e_slp, wls_t_slp)]
    diff_et_int = [a - b for a, b in zip(wls_e_int, wls_t_int)]
    diff_em_slp = [a - b for a, b in zip(wls_e_slp, mle_slp)]
    diff_em_int = [a - b for a, b in zip(wls_e_int, mle_int)]

    se_ratios = [row["SE_emp"] / row["SE_th"] for r in all_25 for row in r["rows"]]
    z_th_all = [row["z_th"] for r in all_25 for row in r["rows"]]
    z_pe_all = [row["z_prod_exact"] for r in all_25 for row in r["rows"]]
    chi2_sum_emp = sum(r["wls_emp"]["chi2_identity"] for r in all_25)
    chi2_sum_th = sum(r["wls_th"]["chi2_identity"] for r in all_25)
    dev_sum = sum(r["mle"]["deviance"] for r in all_25)

    # Pooled 6.4M-slot per-pair z-scores
    pooled_z_th = []
    pooled_z_pe = []
    for pair_idx in range(12):
        k_ab_tot = sum(r["rows"][pair_idx]["k_AB"] for r in all_25)
        k_a_tot = sum(r["rows"][pair_idx]["k_A"] for r in all_25)
        k_b_tot = sum(r["rows"][pair_idx]["k_B"] for r in all_25)
        n_tot = 25 * N_SLOTS
        p_th = all_25[0]["rows"][pair_idx]["p_th"]
        sig = all_25[0]["rows"][pair_idx]["sigma"]
        pa = sig ** all_25[0]["rows"][pair_idx]["Df_A"]
        pb = sig ** all_25[0]["rows"][pair_idx]["Df_B"]
        s_ab_tot = k_ab_tot / n_tot
        s_prod_tot = (k_a_tot / n_tot) * (k_b_tot / n_tot)
        se_t = math.sqrt(p_th * (1.0 - p_th) / n_tot)
        se_p = math.sqrt(pa * (1.0 - pa) * pb * (1.0 - pb) / n_tot)
        pooled_z_th.append((s_ab_tot - p_th) / se_t)
        pooled_z_pe.append((s_ab_tot - s_prod_tot) / se_p)

    # Mask-specific WLS_emp pass rates across 25 seeds
    m01_pass_25 = sum(
        1
        for r in all_25
        if r["wls_m01"]["r2_weighted"] >= 0.99
        and 0.98 <= r["wls_m01"]["slope"] <= 1.02
        and abs(r["wls_m01"]["intercept"]) <= 0.05
    )
    m03_pass_25 = sum(
        1
        for r in all_25
        if r["wls_m03"]["r2_weighted"] >= 0.99
        and 0.98 <= r["wls_m03"]["slope"] <= 1.02
        and abs(r["wls_m03"]["intercept"]) <= 0.05
    )

    print("--- Attack 1C: 25-Seed Estimator Bias, Dispersion & 6.4M-Slot Pooled Audit ---")
    print(f"WLS_emp   slope: mean={statistics.mean(wls_e_slp):.6f}, sd={statistics.stdev(wls_e_slp):.6f}; int: mean={statistics.mean(wls_e_int):+.6f}, sd={statistics.stdev(wls_e_int):.6f}")
    print(f"WLS_th    slope: mean={statistics.mean(wls_t_slp):.6f}, sd={statistics.stdev(wls_t_slp):.6f}; int: mean={statistics.mean(wls_t_int):+.6f}, sd={statistics.stdev(wls_t_int):.6f}")
    print(f"Binom_MLE slope: mean={statistics.mean(mle_slp):.6f}, sd={statistics.stdev(mle_slp):.6f}; int: mean={statistics.mean(mle_int):+.6f}, sd={statistics.stdev(mle_int):.6f}")
    print(f"Unwt_OLS  slope: mean={statistics.mean(uols_slp):.6f}, sd={statistics.stdev(uols_slp):.6f}; int: mean={statistics.mean(uols_int):+.6f}, sd={statistics.stdev(uols_int):.6f}")
    print(f"Paired diff (WLS_emp - WLS_th): d_slope={statistics.mean(diff_et_slp):+.6f} (sd={statistics.stdev(diff_et_slp):.6f}), d_int={statistics.mean(diff_et_int):+.6f} (sd={statistics.stdev(diff_et_int):.6f})")
    print(f"Paired diff (WLS_emp - MLE)   : d_slope={statistics.mean(diff_em_slp):+.6f} (sd={statistics.stdev(diff_em_slp):.6f}), d_int={statistics.mean(diff_em_int):+.6f} (sd={statistics.stdev(diff_em_int):.6f})")
    print(f"Dispersion (300 pair-seeds): mean(SE_emp/SE_th)={statistics.mean(se_ratios):.6f}, sd={statistics.stdev(se_ratios):.6f}")
    print(f"Standardized z (300 pair-seeds): z_th mean={statistics.mean(z_th_all):+.4f} sd={statistics.stdev(z_th_all):.4f}; z_prod_exact mean={statistics.mean(z_pe_all):+.4f} sd={statistics.stdev(z_pe_all):.4f}")
    print(f"Goodness-of-fit sum (25 seeds): chi2_id_emp={chi2_sum_emp:.2f}/300, chi2_id_th={chi2_sum_th:.2f}/300, mle_deviance={dev_sum:.2f}/250")
    print(f"Pooled 6.4M slots/pair: max|z_th|={max(abs(z) for z in pooled_z_th):.4f}, max|z_prod_exact|={max(abs(z) for z in pooled_z_pe):.4f}")
    print(f"Mask-split WLS_emp pass (25 seeds): mask_0x01_only={m01_pass_25}/25, mask_0x03_only={m03_pass_25}/25")
    print("")

    # Attack 1D: 100,000 exact Binomial null draws + 10,000 trial-level draws
    null100k = run_exact_null_100k(NULL_BINOMIAL_SEED, n_draws=100000)
    null10k_trial = run_trial_level_se_emp_null(NULL_TRIAL_SEED, n_draws=10000)
    print("--- Attack 1D: 100,000 Exact Binomial(256000, sigma^Df) Null Draws ---")
    pr100 = null100k["pass_rates"]
    fc100 = null100k["failure_counts"]
    es100 = null100k["estimators"]
    ab100 = null100k["analytical_second_order_bias"]
    print(f"max_mle_grad_across_100k={null100k['max_mle_grad']:.3e}")
    print(
        f"Pass rates (100,000 exact draws): "
        f"c1_full_p005={pr100['c1_full_p005']*100:.4f}% ({fc100['c1_full_p005_fails']} fails), "
        f"c1_strict_exact={pr100['c1_full_strict_exact']*100:.4f}%"
    )
    print(
        f"Sub-criteria pass rates: "
        f"ols_surv={pr100['ols_surv_only']*100:.4f}%, "
        f"out_th_pt_le1={pr100['outliers_th_prod_th_le1']*100:.4f}%, "
        f"out_incl_exact_le1={pr100['outliers_incl_prod_exact_le1']*100:.4f}%, "
        f"wls_emp={pr100['wls_emp_only']*100:.4f}%, "
        f"wls_th={pr100['wls_th_only']*100:.4f}%, "
        f"mle={pr100['binomial_mle_only']*100:.4f}%"
    )
    print(
        f"Comparison vs naive unweighted OLS on Df_hat: "
        f"uols_df_pass={pr100['uols_df_only']*100:.4f}% ({fc100['uols_df_fails']} fails)!"
    )
    print(
        f"Mask-split WLS_emp pass (100k draws): "
        f"0x01_only={pr100['wls_emp_mask_0x01_only']*100:.4f}%, "
        f"0x03_only={pr100['wls_emp_mask_0x03_only']*100:.4f}%"
    )
    print(
        f"Null estimator means (100k draws): "
        f"WLS_emp(slp={es100['wls_emp_slope']['mean']:.6f}, int={es100['wls_emp_intercept']['mean']:+.6f}), "
        f"WLS_th(slp={es100['wls_th_slope']['mean']:.6f}, int={es100['wls_th_intercept']['mean']:+.6f}), "
        f"MLE(slp={es100['mle_slope']['mean']:.6f}, int={es100['mle_intercept']['mean']:+.6f}), "
        f"UOLS(slp={es100['uols_slope']['mean']:.6f}, int={es100['uols_intercept']['mean']:+.6f})"
    )
    print(
        f"Null estimator SDs   (100k draws): "
        f"WLS_emp(slp={es100['wls_emp_slope']['sd']:.6f}, int={es100['wls_emp_intercept']['sd']:.6f}), "
        f"WLS_th(slp={es100['wls_th_slope']['sd']:.6f}, int={es100['wls_th_intercept']['sd']:.6f}), "
        f"MLE(slp={es100['mle_slope']['sd']:.6f}, int={es100['mle_intercept']['sd']:.6f}), "
        f"UOLS(slp={es100['uols_slope']['sd']:.6f}, int={es100['uols_intercept']['sd']:.6f})"
    )
    print(
        f"Weight-residual bias check (WLS_emp - 1 / 0): "
        f"emp_slope_bias={es100['wls_emp_slope']['mean']-1.0:+.6f} (pred {ab100['wls_emp_slope_pred']:+.6f}, SE={es100['wls_emp_slope']['se_mean']:.6f}), "
        f"emp_int_bias={es100['wls_emp_intercept']['mean']:+.6f} (pred {ab100['wls_emp_intercept_pred']:+.6f}, SE={es100['wls_emp_intercept']['se_mean']:.6f})"
    )
    print(
        f"Jensen bias check          (WLS_th  - 1 / 0): "
        f"th_slope_bias={es100['wls_th_slope']['mean']-1.0:+.6f} (pred {ab100['wls_th_slope_pred']:+.6f}), "
        f"th_int_bias={es100['wls_th_intercept']['mean']:+.6f} (pred {ab100['wls_th_intercept_pred']:+.6f})"
    )
    print(
        f"Trial-level SE_emp null (10,000 draws x 1000 trials): "
        f"out_th<=1={null10k_trial['pass_out_th_le1']*100:.3f}%, "
        f"out_emp<=1={null10k_trial['pass_out_emp_le1']*100:.3f}% ({null10k_trial['fail_out_emp_gt1_count']} fails), "
        f"both<=1={null10k_trial['pass_both_le1']*100:.3f}%; "
        f"0x03(3,3) P(|z_emp|>3)={null10k_trial['worst_pair_0x03_3_3_z_emp_gt3_rate']*100:.3f}% "
        f"(neg={null10k_trial['worst_pair_0x03_3_3_z_emp_neg_gt3_rate']*100:.3f}%, "
        f"pos={null10k_trial['worst_pair_0x03_3_3_z_emp_pos_gt3_rate']*100:.3f}% vs "
        f"P(|z_th|>3)={null10k_trial['worst_pair_0x03_3_3_z_th_gt3_rate']*100:.3f}%)"
    )
    print("")

    # Attack 2A: 500 Pair-Label Shuffles
    perm = run_permutation_controls(par_res[0]["rows"], PERM_SEED, n_shuffles=500)
    print("--- Attack 2A: Pair-Label Shuffle Controls (500 Shuffles) ---")
    print(
        f"Unrestricted 12-pair shuffles (500): "
        f"c1_pass={perm['unrestricted_12pair']['c1_pass_count']}/500, "
        f"ols_pass={perm['unrestricted_12pair']['ols_pass_count']}/500, "
        f"wls_emp_pass={perm['unrestricted_12pair']['wls_emp_pass_count']}/500"
    )
    print(
        f"Within-mask Df_sum-breaking shuffles (500): "
        f"c1_pass={perm['within_mask_df_breaking']['c1_pass_count']}/500, "
        f"ols_pass={perm['within_mask_df_breaking']['ols_pass_count']}/500, "
        f"wls_emp_pass={perm['within_mask_df_breaking']['wls_emp_pass_count']}/500"
    )
    print(
        f"Exact (1,3)<->(2,2) partition-swap invariance (preserves Df_sum=4): "
        f"c1_pass={perm['partition_swap_13_22_invariance']['c1_pass']}"
    )
    print("")

    # Attack 2B: Shared-Key & Partial Key-Coupling Controls
    print("--- Attack 2B: Shared-Key & Partial Key-Coupling Controls ---")
    print("Control                      Seed    OLS_R2    OLS_slp   OLS_int   Out_th WLS_e_R2  WLS_e_slp WLS_e_int  OLS_pass WLS_pass C1_pass Rev_res")
    for r in shk_res + [prt_res[k] for k in PARTIAL_KEY_SEEDS]:
        label = r["mode"]
        print(
            f"{label:28s} {r['seed']}  {r['ols_surv']['r2']:.6f}  {r['ols_surv']['slope']:.6f}  "
            f"{r['ols_surv']['intercept']:+.6f}  {r['out_th']:2d}/12  "
            f"{r['wls_emp']['r2_weighted']:.6f}  {r['wls_emp']['slope']:.6f}  {r['wls_emp']['intercept']:+.6f}  "
            f"{str(r['ols_pass']):8s} {str(r['wls_emp_pass']):8s} {str(r['c1_pass']):7s} {r['residual_bytes']}"
        )
    print("")

    # Attack 3: Spectral C2 Stress Tests
    spec = run_spectral_stress_tests()
    print("--- Attack 3A: Spectral C2 Stress Tests (25 Fresh Seeds at N_samples=4000) ---")
    print(
        f"Exact analytical pass: {spec['exact_pass_count']}/25; "
        f"Empirical N=4000 pass: {spec['emp_pass_count']}/25; "
        f"Correlated rho=0.85 (>15%) pass: {spec['corr_pass_count']}/25"
    )
    print(
        f"Empirical N=4000 across 25 seeds: min(OLS_R2)={spec['emp_r2_min']:.8f}, "
        f"max_rel_err range=[{spec['emp_max_rel_min']:.6f}, {spec['emp_max_rel_max']:.6f}] (bound <= 0.02), "
        f"mean(slope)={spec['emp_slope_mean']:.6f}"
    )
    print(
        f"Wishart finite-sample downward bias: PR_AB_emp < PR_A_emp+PR_B_emp in "
        f"{spec['wishart_neg_diff_fraction']} pair-evals, "
        f"mean(observed / (-2*d_A*d_B/(N-1)))={spec['wishart_bias_ratio_mean']:.4f}"
    )
    print("")

    print("--- Attack 3B: Spectral C2 Finite-Sample N_samples Breakdown Sweep ---")
    print("N_samples  OLS_R2      max_rel_err  mean_rel_err  theory_bias(8,12)  pass_C2")
    for row in spec["n_samples_sweep"]:
        print(
            f"{row['N_samples']:9d}  {row['ols_r2']:.8f}  {row['max_rel_err']:.6f}     "
            f"{row['mean_rel_err']:.6f}      {row['theory_max_bias_8_12']:.6f}           {row['pass_c2']}"
        )
    print("")

    print("--- Attack 3C: Spectral C2 Unequal-Variance Scope Boundary (v_B / v_A) ---")
    print("v_B/v_A  exact_R2    exact_max_rel  exact_mean_rel  emp_max_rel  pass_2pct")
    for row in spec["unequal_variance_sweep"]:
        print(
            f"{row['var_ratio_vB_over_vA']:7.2f}  {row['exact_ols_r2']:.8f}  "
            f"{row['exact_max_rel_err']:.6f}       {row['exact_mean_rel_err']:.6f}        "
            f"{row['emp_max_rel_err']:.6f}     {row['pass_2pct']}"
        )
    print(
        f"Non-flat spectrum effective-variance theorem: "
        f"matched_v_eff rel_err={spec['nonflat_matched_veff_rel_err']:.3e}, "
        f"mismatched_v_eff rel_err={spec['nonflat_mismatched_veff_rel_err']:.6f}"
    )
    print("")

    print("--- Attack 3D: Spectral Overlap rho Sweep & Orthogonal Latent Correlation ---")
    print("rho   exact_max_rel  exact_mean_rel  emp_mean_rel  formula_err  >2pct  >15pct_mean")
    for row in spec["rho_overlap_sweep"]:
        print(
            f"{row['rho']:4.2f}  {row['exact_max_rel_err']:.6f}       {row['exact_mean_rel_err']:.6f}        "
            f"{row['emp_mean_rel_err']:.6f}      {row['max_formula_err']:.3e}    "
            f"{str(row['breaks_2pct']):5s}  {row['exceeds_15pct_mean']}"
        )
    print(
        f"Orthogonal subspaces (rho=0) with latent Gaussian corr c=0.85: "
        f"mean_rel_err={spec['orthogonal_latent_corr_085_mean_rel_err']:.6f} (>15%: "
        f"{spec['orthogonal_latent_corr_085_mean_rel_err'] > 0.15})"
    )
    print("")

    # Final Adversarial Verdict Evaluation
    refutation_triggers: List[str] = []
    if not audit["metrics_sha256_match"] or audit["max_recomputed_discrepancy"] > 1e-9:
        refutation_triggers.append("Existing metrics/evidence numerical integrity failure")
    if par_pass < 15 or seq_pass < 10 or par_rev != 0 or seq_rev != 0:
        refutation_triggers.append(
            f"Feistel seed-sensitivity failure (par={par_pass}/15, seq={seq_pass}/10, rev={par_rev + seq_rev})"
        )
    if pr100["c1_full_p005"] < 0.99 or null10k_trial["pass_both_le1"] < 0.99:
        refutation_triggers.append(
            f"Exact null pass rate below 99% (100k={pr100['c1_full_p005']:.5f}, trial={null10k_trial['pass_both_le1']:.5f})"
        )
    if perm["unrestricted_12pair"]["c1_pass_count"] > 0 or perm["within_mask_df_breaking"]["c1_pass_count"] > 0:
        refutation_triggers.append("Permutation control leaked C1 pass")
    for r in shk_res:
        if r["ols_pass"] or r["wls_emp_pass"] or r["c1_pass"]:
            refutation_triggers.append(f"Shared-key control seed {r['seed']} failed to break C1")
    for k in ("round0_only_shared", "trial_mix_50pct", "trial_mix_10pct", "half_slots_shared"):
        r = prt_res[k]
        if r["ols_pass"] or r["wls_emp_pass"] or r["c1_pass"]:
            refutation_triggers.append(f"Partial-key control {k} failed to break both OLS and WLS")
    if spec["exact_pass_count"] < 25 or spec["emp_pass_count"] < 25 or spec["corr_pass_count"] < 25:
        refutation_triggers.append(
            f"Spectral C2 25-seed stress failure (ex={spec['exact_pass_count']}/25, em={spec['emp_pass_count']}/25, cr={spec['corr_pass_count']}/25)"
        )

    elapsed = time.perf_counter() - t0
    verdict = "REFUTATION" if refutation_triggers else "UNREFUTED"
    print(f"Elapsed_seconds={elapsed:.2f}")
    if refutation_triggers:
        print("Triggered_refutations:")
        for trig in refutation_triggers:
            print(f"  - {trig}")
    print(f"FINAL_VERDICT={verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
