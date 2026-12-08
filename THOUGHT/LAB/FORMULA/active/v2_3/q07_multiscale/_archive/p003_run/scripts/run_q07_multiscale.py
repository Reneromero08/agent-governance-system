#!/usr/bin/env python3
"""Q7 (q07_multiscale): Multiscale composition of Df and sigma^Df across independent fragments.

Fresh deterministic implementation of the Living Formula v2.3 Q7 measurement specification:
  1. C1: Balanced 8-bit masked SHA-256 counter-mode Feistel multiscale composition across
     12 independent (Df_A, Df_B) pairs spanning M in {0x01, 0x03} (B=256, T=200), with
     exact d-round invertibility verification on every trial, parallel & sequential
     composition checks, E-FEISTEL-02 resonance mapping, and OLS/SE diagnostics.
  2. C2: Spectral participation-ratio (DF-EMB-01) direct-sum additivity across 10
     orthogonal equal-mode-variance disjoint subspace pairs in D=32 (exact analytical
     covariance and N=4000 finite-sample empirical Gaussian covariance).
  3. Required controls & scope diagnostics:
     - Control 1: Shared-key correlated Feistel negative control (breaks C1).
     - Control 2: Non-orthogonal correlated spectral overlap negative control (rho=0.85,
       breaks C2 additivity by > 15% mean relative error).
     - Control 3: Kronecker tensor-product spectral scope diagnostic (PR multiplies,
       log(PR) adds; non-gating).
  4. FormalGen Lean 4.35 certification, Q25 -> Q7 zero-search compositional chain proof,
     and chained evidence receipt sealing via certify_mechanism_with_evidence(...).

All outputs are deterministic, strictly ASCII-only, and written inside q07_multiscale/results/.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Pinned experiment constants and pre-committed deterministic PRNG seeds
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
CORR_RHO = 0.85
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

# Pre-committed deterministic seeds (date 2026-12-08 + question 7 offset)
SEED_C1_PARALLEL = 20261908
SEED_C1_SEQUENTIAL = 20261909
SEED_CTRL_SHARED_KEY = 20261910
SEED_C2_ORTHOGONAL = 20261911
SEED_CTRL_SPECTRAL_CORR = 20261912
SEED_DIAG_TENSOR_PROD = 20261913

# Verified upstream Q25 receipt hash (q25_sigma/VERDICT.md)
UPSTREAM_Q25_RECEIPT_HASH = "662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13"

# P-003 falsifier thresholds
P003_C1_R2_MIN = 0.99
P003_C1_SLOPE_LO = 0.98
P003_C1_SLOPE_HI = 1.02
P003_C1_SURV_INT_MAX = 0.01
P003_C1_OUTLIERS_MAX = 1
P003_C1_DF_INT_MAX = 0.05
P003_C2_R2_MIN = 0.99
P003_C2_MAX_REL_ERR = 0.02
P003_C2_CORR_MEAN_REL_MIN = 0.15


# --------------------------------------------------------------------------- #
# Path helpers and FormalGen loader
# --------------------------------------------------------------------------- #


def _locate_paths() -> Tuple[Path, Path, Path]:
    """Return (q07_dir, v2_3_root, formalgen_dir)."""
    q07_dir = Path(__file__).resolve().parents[1]
    v2_3_root = q07_dir.parent
    lab_root = None
    for cand in [q07_dir] + list(q07_dir.parents):
        if (cand / "FORMALGEN" / "formalgen" / "pipeline.py").is_file():
            lab_root = cand
            break
    if lab_root is None:
        raise RuntimeError("Could not locate THOUGHT/LAB/FORMALGEN from script directory")
    return q07_dir, v2_3_root, lab_root / "FORMALGEN"


def _write_canonical_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="ascii")


# --------------------------------------------------------------------------- #
# Statistical helpers
# --------------------------------------------------------------------------- #


def ols_summary(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float]:
    """Ordinary least squares fit y = slope * x + intercept with R2, R2_id, and RMSE."""
    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    if x_arr.size != y_arr.size or x_arr.size < 2:
        raise ValueError("ols_summary requires equal-length sequences of length >= 2")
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
    ss_id = float(np.sum((y_arr - x_arr) ** 2))
    r2_id = 1.0 - (ss_id / syy) if syy > 0.0 else 1.0
    rmse = math.sqrt(ss_id / float(x_arr.size))
    return {
        "slope": slope,
        "intercept": intercept,
        "r2": r2,
        "r2_identity": r2_id,
        "rmse_vs_identity": rmse,
    }


def sample_se(values: Sequence[float]) -> float:
    """Empirical standard error of the mean across trials (ddof=1)."""
    n = len(values)
    if n < 2:
        return 0.0
    return statistics.stdev(values) / math.sqrt(float(n))


# --------------------------------------------------------------------------- #
# Balanced 8-bit masked SHA-256 counter-mode Feistel fabric
# --------------------------------------------------------------------------- #


def sha256_ctr_stream(key: bytes, right_half: bytes, n_bytes: int) -> bytes:
    """Generate n_bytes pseudorandom stream via SHA-256(key || right_half || uint32_be(ctr))."""
    prefix = key + right_half
    chunks: List[bytes] = []
    generated = 0
    ctr = 0
    while generated < n_bytes:
        digest = hashlib.sha256(prefix + struct.pack(">I", ctr)).digest()
        chunks.append(digest)
        generated += 32
        ctr += 1
    return b"".join(chunks)[:n_bytes]


def feistel_forward_and_check(
    left0: bytes,
    right0: bytes,
    keys: Sequence[bytes],
    mask: int,
) -> Tuple[np.ndarray, int]:
    """Run d-round masked balanced Feistel forward + exact inverse check.

    Returns:
      - pathwise_surv: uint8 array of shape (B,) with 1 where every round perturbation
        byte on slot j is zero across all d rounds, else 0.
      - residual: total mismatched bytes across (left0, right0) after exact d-round inversion.
    """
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

    # Exact d-round inverse recovery
    l_inv = l_cur
    r_inv = r_cur
    for key in reversed(keys):
        r_prev = l_inv
        f_arr = np.frombuffer(sha256_ctr_stream(key, r_prev, n_bytes), dtype=np.uint8)
        pert = f_arr & mask
        r_cur_arr = np.frombuffer(r_inv, dtype=np.uint8)
        l_prev = np.bitwise_xor(r_cur_arr, pert).tobytes()
        l_inv = l_prev
        r_inv = r_prev

    if l_inv == left0 and r_inv == right0:
        residual = 0
    else:
        residual = int(
            np.count_nonzero(np.frombuffer(l_inv, dtype=np.uint8) != np.frombuffer(left0, dtype=np.uint8))
            + np.count_nonzero(np.frombuffer(r_inv, dtype=np.uint8) != np.frombuffer(right0, dtype=np.uint8))
        )
    return pathwise_surv, residual


def _evaluate_feistel_c1_gate(
    ols_surv: Dict[str, float],
    ols_df: Dict[str, float],
    outliers_th_prod: int,
    outliers_emp_prod: int,
    outliers_th_theory: int,
    outliers_emp_theory: int,
) -> Dict[str, Any]:
    surv_r2_ok = ols_surv["r2"] >= P003_C1_R2_MIN
    surv_slope_ok = P003_C1_SLOPE_LO <= ols_surv["slope"] <= P003_C1_SLOPE_HI
    surv_int_ok = abs(ols_surv["intercept"]) <= P003_C1_SURV_INT_MAX
    outliers_ok = (
        outliers_th_prod <= P003_C1_OUTLIERS_MAX
        and outliers_emp_prod <= P003_C1_OUTLIERS_MAX
        and outliers_th_theory <= P003_C1_OUTLIERS_MAX
        and outliers_emp_theory <= P003_C1_OUTLIERS_MAX
    )
    df_r2_ok = ols_df["r2"] >= P003_C1_R2_MIN
    df_slope_ok = P003_C1_SLOPE_LO <= ols_df["slope"] <= P003_C1_SLOPE_HI
    df_int_ok = abs(ols_df["intercept"]) <= P003_C1_DF_INT_MAX
    passed = all(
        (surv_r2_ok, surv_slope_ok, surv_int_ok, outliers_ok, df_r2_ok, df_slope_ok, df_int_ok)
    )
    return {
        "passed": passed,
        "surv_r2_ok": surv_r2_ok,
        "surv_slope_ok": surv_slope_ok,
        "surv_int_ok": surv_int_ok,
        "outliers_ok": outliers_ok,
        "df_r2_ok": df_r2_ok,
        "df_slope_ok": df_slope_ok,
        "df_int_ok": df_int_ok,
    }


def run_feistel_parallel_and_sequential() -> Dict[str, Any]:
    """Run C1 primary parallel independent composition + sequential composition check."""
    rng_par = random.Random(SEED_C1_PARALLEL)
    rng_seq = random.Random(SEED_C1_SEQUENTIAL)

    rows: List[Dict[str, Any]] = []
    total_trials = 0
    total_residuals = 0

    for mask_hex, mask_int, h_bits, sigma in FEISTEL_MASKS:
        log_sigma = math.log(sigma)
        for df_a, df_b in FEISTEL_PAIRS:
            df_sum = df_a + df_b
            p_th = sigma ** df_sum
            se_th = math.sqrt(p_th * (1.0 - p_th) / float(SLOTS_PER_CONDITION))

            # Parallel independent fragments A and B
            trial_f_a: List[float] = []
            trial_f_b: List[float] = []
            trial_f_ab: List[float] = []
            par_res = 0

            for _ in range(TRIALS):
                l_a = rng_par.randbytes(BYTE_HALF_LEN)
                r_a = rng_par.randbytes(BYTE_HALF_LEN)
                keys_a = [rng_par.randbytes(32) for _ in range(df_a)]
                surv_a, res_a = feistel_forward_and_check(l_a, r_a, keys_a, mask_int)

                l_b = rng_par.randbytes(BYTE_HALF_LEN)
                r_b = rng_par.randbytes(BYTE_HALF_LEN)
                keys_b = [rng_par.randbytes(32) for _ in range(df_b)]
                surv_b, res_b = feistel_forward_and_check(l_b, r_b, keys_b, mask_int)

                surv_ab = surv_a & surv_b
                trial_f_a.append(float(np.mean(surv_a)))
                trial_f_b.append(float(np.mean(surv_b)))
                trial_f_ab.append(float(np.mean(surv_ab)))
                par_res += res_a + res_b
                total_trials += 2

            s_a = float(np.mean(trial_f_a))
            s_b = float(np.mean(trial_f_b))
            s_ab = float(np.mean(trial_f_ab))
            s_prod = s_a * s_b
            se_emp = sample_se(trial_f_ab)

            z_th_theory = (s_ab - p_th) / se_th
            z_emp_theory = (s_ab - p_th) / se_emp if se_emp > 0.0 else 0.0
            z_th_prod = (s_ab - s_prod) / se_th
            z_emp_prod = (s_ab - s_prod) / se_emp if se_emp > 0.0 else 0.0
            df_hat = math.log(s_ab) / log_sigma if s_ab > 0.0 else float("nan")

            # Sequential single-fabric composition of Df_A + Df_B independent-key rounds
            trial_f_seq: List[float] = []
            seq_res = 0
            for _ in range(TRIALS):
                l_s = rng_seq.randbytes(BYTE_HALF_LEN)
                r_s = rng_seq.randbytes(BYTE_HALF_LEN)
                keys_s = [rng_seq.randbytes(32) for _ in range(df_sum)]
                surv_s, res_s = feistel_forward_and_check(l_s, r_s, keys_s, mask_int)
                trial_f_seq.append(float(np.mean(surv_s)))
                seq_res += res_s
                total_trials += 1

            s_seq = float(np.mean(trial_f_seq))
            se_emp_seq = sample_se(trial_f_seq)
            z_seq_theory = (s_seq - p_th) / se_th
            z_seq_vs_par = (s_seq - s_ab) / math.sqrt(2.0 * se_th * se_th)
            df_hat_seq = math.log(s_seq) / log_sigma if s_seq > 0.0 else float("nan")

            total_residuals += par_res + seq_res

            rows.append(
                {
                    "mask": mask_hex,
                    "h_bits": h_bits,
                    "sigma": sigma,
                    "df_a": df_a,
                    "df_b": df_b,
                    "df_sum": df_sum,
                    "p_th": p_th,
                    "s_a": s_a,
                    "s_b": s_b,
                    "s_prod": s_prod,
                    "s_ab": s_ab,
                    "r_a_efeistel02": s_a,
                    "r_b_efeistel02": s_b,
                    "r_prod_efeistel02": s_prod,
                    "r_ab_efeistel02": s_ab,
                    "se_th": se_th,
                    "se_emp": se_emp,
                    "z_th_vs_theory": z_th_theory,
                    "z_emp_vs_theory": z_emp_theory,
                    "z_th_vs_prod": z_th_prod,
                    "z_emp_vs_prod": z_emp_prod,
                    "df_hat": df_hat,
                    "s_seq": s_seq,
                    "se_emp_seq": se_emp_seq,
                    "z_seq_vs_theory": z_seq_theory,
                    "z_seq_vs_par": z_seq_vs_par,
                    "df_hat_seq": df_hat_seq,
                    "residual_bytes": par_res + seq_res,
                }
            )

    ols_s_ab_vs_prod = ols_summary([r["s_prod"] for r in rows], [r["s_ab"] for r in rows])
    ols_s_ab_vs_th = ols_summary([r["p_th"] for r in rows], [r["s_ab"] for r in rows])
    ols_df_hat = ols_summary([float(r["df_sum"]) for r in rows], [r["df_hat"] for r in rows])

    ols_seq_vs_par = ols_summary([r["s_ab"] for r in rows], [r["s_seq"] for r in rows])
    ols_seq_vs_th = ols_summary([r["p_th"] for r in rows], [r["s_seq"] for r in rows])
    ols_df_seq = ols_summary([float(r["df_sum"]) for r in rows], [r["df_hat_seq"] for r in rows])

    out_th_prod = sum(1 for r in rows if abs(r["z_th_vs_prod"]) > 3.0)
    out_emp_prod = sum(1 for r in rows if abs(r["z_emp_vs_prod"]) > 3.0)
    out_th_theory = sum(1 for r in rows if abs(r["z_th_vs_theory"]) > 3.0)
    out_emp_theory = sum(1 for r in rows if abs(r["z_emp_vs_theory"]) > 3.0)
    out_seq_vs_par = sum(1 for r in rows if abs(r["z_seq_vs_par"]) > 3.0)

    gate = _evaluate_feistel_c1_gate(
        ols_s_ab_vs_prod,
        ols_df_hat,
        out_th_prod,
        out_emp_prod,
        out_th_theory,
        out_emp_theory,
    )

    return {
        "seed_parallel": SEED_C1_PARALLEL,
        "seed_sequential": SEED_C1_SEQUENTIAL,
        "byte_half_len": BYTE_HALF_LEN,
        "trials_per_condition": TRIALS,
        "slots_per_condition": SLOTS_PER_CONDITION,
        "total_fabric_trials": total_trials,
        "total_residual_bytes": total_residuals,
        "pairs": rows,
        "ols_s_ab_vs_prod": ols_s_ab_vs_prod,
        "ols_s_ab_vs_theory": ols_s_ab_vs_th,
        "ols_df_hat_vs_sum": ols_df_hat,
        "outliers_th_vs_prod": out_th_prod,
        "outliers_emp_vs_prod": out_emp_prod,
        "outliers_th_vs_theory": out_th_theory,
        "outliers_emp_vs_theory": out_emp_theory,
        "max_abs_z_th_vs_prod": max(abs(r["z_th_vs_prod"]) for r in rows),
        "max_abs_z_emp_vs_prod": max(abs(r["z_emp_vs_prod"]) for r in rows),
        "max_abs_z_th_vs_theory": max(abs(r["z_th_vs_theory"]) for r in rows),
        "max_abs_z_emp_vs_theory": max(abs(r["z_emp_vs_theory"]) for r in rows),
        "sequential_check": {
            "ols_s_seq_vs_s_ab": ols_seq_vs_par,
            "ols_s_seq_vs_theory": ols_seq_vs_th,
            "ols_df_hat_seq_vs_sum": ols_df_seq,
            "outliers_seq_vs_par_3se": out_seq_vs_par,
            "max_abs_z_seq_vs_par": max(abs(r["z_seq_vs_par"]) for r in rows),
        },
        "c1_gate": gate,
    }


def run_feistel_shared_key_control() -> Dict[str, Any]:
    """Negative control 1: shared inputs and shared keys for first min(Df_A, Df_B) rounds."""
    rng = random.Random(SEED_CTRL_SHARED_KEY)
    rows: List[Dict[str, Any]] = []
    total_trials = 0
    total_residuals = 0

    for mask_hex, mask_int, h_bits, sigma in FEISTEL_MASKS:
        log_sigma = math.log(sigma)
        for df_a, df_b in FEISTEL_PAIRS:
            df_sum = df_a + df_b
            df_min = min(df_a, df_b)
            df_max = max(df_a, df_b)
            p_th_indep = sigma ** df_sum
            p_th_shared = sigma ** df_max
            se_th = math.sqrt(p_th_indep * (1.0 - p_th_indep) / float(SLOTS_PER_CONDITION))

            trial_f_a: List[float] = []
            trial_f_b: List[float] = []
            trial_f_ab: List[float] = []
            cond_res = 0

            for _ in range(TRIALS):
                # Identical inputs and identical round keys for first min(Df_A, Df_B) rounds
                l0 = rng.randbytes(BYTE_HALF_LEN)
                r0 = rng.randbytes(BYTE_HALF_LEN)
                shared_keys = [rng.randbytes(32) for _ in range(df_min)]
                extra_a = [rng.randbytes(32) for _ in range(df_a - df_min)]
                extra_b = [rng.randbytes(32) for _ in range(df_b - df_min)]
                keys_a = shared_keys + extra_a
                keys_b = shared_keys + extra_b

                surv_a, res_a = feistel_forward_and_check(l0, r0, keys_a, mask_int)
                surv_b, res_b = feistel_forward_and_check(l0, r0, keys_b, mask_int)
                surv_ab = surv_a & surv_b

                trial_f_a.append(float(np.mean(surv_a)))
                trial_f_b.append(float(np.mean(surv_b)))
                trial_f_ab.append(float(np.mean(surv_ab)))
                cond_res += res_a + res_b
                total_trials += 2

            s_a = float(np.mean(trial_f_a))
            s_b = float(np.mean(trial_f_b))
            s_ab = float(np.mean(trial_f_ab))
            s_prod = s_a * s_b
            min_s = min(s_a, s_b)
            se_emp = sample_se(trial_f_ab)

            z_th_theory = (s_ab - p_th_indep) / se_th
            z_emp_theory = (s_ab - p_th_indep) / se_emp if se_emp > 0.0 else 0.0
            z_th_prod = (s_ab - s_prod) / se_th
            z_emp_prod = (s_ab - s_prod) / se_emp if se_emp > 0.0 else 0.0
            df_hat = math.log(s_ab) / log_sigma if s_ab > 0.0 else float("nan")
            total_residuals += cond_res

            rows.append(
                {
                    "mask": mask_hex,
                    "h_bits": h_bits,
                    "sigma": sigma,
                    "df_a": df_a,
                    "df_b": df_b,
                    "df_sum": df_sum,
                    "df_max": df_max,
                    "p_th_indep": p_th_indep,
                    "p_th_shared": p_th_shared,
                    "s_a": s_a,
                    "s_b": s_b,
                    "min_s": min_s,
                    "s_prod": s_prod,
                    "s_ab": s_ab,
                    "ratio_s_ab_over_s_prod": s_ab / s_prod if s_prod > 0.0 else float("nan"),
                    "abs_diff_s_ab_min_s": abs(s_ab - min_s),
                    "z_th_vs_theory": z_th_theory,
                    "z_emp_vs_theory": z_emp_theory,
                    "z_th_vs_prod": z_th_prod,
                    "z_emp_vs_prod": z_emp_prod,
                    "df_hat": df_hat,
                    "residual_bytes": cond_res,
                }
            )

    ols_s_ab_vs_prod = ols_summary([r["s_prod"] for r in rows], [r["s_ab"] for r in rows])
    ols_df_hat = ols_summary([float(r["df_sum"]) for r in rows], [r["df_hat"] for r in rows])
    out_th_prod = sum(1 for r in rows if abs(r["z_th_vs_prod"]) > 3.0)
    out_emp_prod = sum(1 for r in rows if abs(r["z_emp_vs_prod"]) > 3.0)
    out_th_theory = sum(1 for r in rows if abs(r["z_th_vs_theory"]) > 3.0)
    out_emp_theory = sum(1 for r in rows if abs(r["z_emp_vs_theory"]) > 3.0)
    c1_gate = _evaluate_feistel_c1_gate(
        ols_s_ab_vs_prod,
        ols_df_hat,
        out_th_prod,
        out_emp_prod,
        out_th_theory,
        out_emp_theory,
    )

    return {
        "seed": SEED_CTRL_SHARED_KEY,
        "total_fabric_trials": total_trials,
        "total_residual_bytes": total_residuals,
        "pairs": rows,
        "ols_s_ab_vs_prod": ols_s_ab_vs_prod,
        "ols_df_hat_vs_sum": ols_df_hat,
        "outliers_th_vs_prod": out_th_prod,
        "outliers_emp_vs_prod": out_emp_prod,
        "outliers_th_vs_theory": out_th_theory,
        "outliers_emp_vs_theory": out_emp_theory,
        "max_abs_diff_s_ab_vs_min_s": max(r["abs_diff_s_ab_min_s"] for r in rows),
        "c1_pass": c1_gate["passed"],
        "control_pass": not c1_gate["passed"],
        "c1_gate_detail": c1_gate,
    }


# --------------------------------------------------------------------------- #
# Spectral participation ratio (DF-EMB-01) experiments & controls
# --------------------------------------------------------------------------- #


def participation_ratio(matrix: np.ndarray, eig_tol: float = 1e-12) -> float:
    """DF-EMB-01: PR(H) = (sum lambda_i)^2 / sum(lambda_i^2) over positive eigenvalues."""
    sym = 0.5 * (matrix + matrix.T)
    evals = np.linalg.eigvalsh(sym)
    pos = evals[evals > eig_tol]
    if pos.size == 0:
        raise ValueError("PSD matrix has no positive eigenvalues above eig_tol")
    s1 = float(np.sum(pos))
    s2 = float(np.sum(pos * pos))
    return (s1 * s1) / s2


def deterministic_orthonormal_basis(dim: int, rng: np.random.Generator) -> Tuple[np.ndarray, float]:
    """Build a deterministic D x D orthonormal basis via QR decomposition with positive R diag."""
    raw = rng.standard_normal((dim, dim))
    q_mat, r_mat = np.linalg.qr(raw)
    signs = np.sign(np.diag(r_mat))
    signs[signs == 0.0] = 1.0
    q_mat = q_mat * signs[np.newaxis, :]
    orth_err = float(np.max(np.abs(q_mat.T @ q_mat - np.eye(dim))))
    return q_mat, orth_err


def run_spectral_orthogonal() -> Dict[str, Any]:
    """Run C2 exact analytical and N=4000 finite-sample orthogonal spectral PR composition."""
    rng = np.random.default_rng(SEED_C2_ORTHOGONAL)
    u_basis, orth_err = deterministic_orthonormal_basis(AMBIENT_DIM, rng)

    rows: List[Dict[str, Any]] = []
    for d_a, d_b in SPECTRAL_PAIRS:
        u_a = u_basis[:, :d_a]
        u_b = u_basis[:, d_a : d_a + d_b]

        # Exact analytical equal-mode-variance (v = 1.0) disjoint orthogonal covariances
        h_a = u_a @ u_a.T
        h_b = u_b @ u_b.T
        h_ab = h_a + h_b
        pr_a_ex = participation_ratio(h_a)
        pr_b_ex = participation_ratio(h_b)
        pr_sum_ex = pr_a_ex + pr_b_ex
        pr_ab_ex = participation_ratio(h_ab)
        rel_err_ex = abs(pr_ab_ex - pr_sum_ex) / pr_sum_ex

        # Finite-sample empirical Gaussian covariance (N_samples = 4000)
        z_a = rng.standard_normal((FINITE_SAMPLES, d_a))
        z_b = rng.standard_normal((FINITE_SAMPLES, d_b))
        x_a = z_a @ u_a.T
        x_b = z_b @ u_b.T
        x_ab = x_a + x_b

        h_a_emp = np.cov(x_a, rowvar=False, ddof=1)
        h_b_emp = np.cov(x_b, rowvar=False, ddof=1)
        h_ab_emp = np.cov(x_ab, rowvar=False, ddof=1)
        pr_a_emp = participation_ratio(h_a_emp)
        pr_b_emp = participation_ratio(h_b_emp)
        pr_sum_emp = pr_a_emp + pr_b_emp
        pr_ab_emp = participation_ratio(h_ab_emp)
        rel_err_emp = abs(pr_ab_emp - pr_sum_emp) / pr_sum_emp

        rows.append(
            {
                "d_a": d_a,
                "d_b": d_b,
                "d_sum": d_a + d_b,
                "pr_a_exact": pr_a_ex,
                "pr_b_exact": pr_b_ex,
                "pr_sum_exact": pr_sum_ex,
                "pr_ab_exact": pr_ab_ex,
                "rel_err_exact": rel_err_ex,
                "pr_a_emp": pr_a_emp,
                "pr_b_emp": pr_b_emp,
                "pr_sum_emp": pr_sum_emp,
                "pr_ab_emp": pr_ab_emp,
                "rel_err_emp": rel_err_emp,
            }
        )

    ols_exact = ols_summary([r["pr_sum_exact"] for r in rows], [r["pr_ab_exact"] for r in rows])
    ols_emp = ols_summary([r["pr_sum_emp"] for r in rows], [r["pr_ab_emp"] for r in rows])
    max_rel_exact = max(r["rel_err_exact"] for r in rows)
    mean_rel_exact = float(np.mean([r["rel_err_exact"] for r in rows]))
    max_rel_emp = max(r["rel_err_emp"] for r in rows)
    mean_rel_emp = float(np.mean([r["rel_err_emp"] for r in rows]))

    return {
        "seed": SEED_C2_ORTHOGONAL,
        "ambient_dim": AMBIENT_DIM,
        "finite_samples": FINITE_SAMPLES,
        "basis_orthonormality_max_err": orth_err,
        "pairs": rows,
        "exact_summary": {
            "ols": ols_exact,
            "max_rel_err": max_rel_exact,
            "mean_rel_err": mean_rel_exact,
            "passed": (ols_exact["r2"] >= P003_C2_R2_MIN and max_rel_exact <= P003_C2_MAX_REL_ERR),
        },
        "empirical_summary": {
            "ols": ols_emp,
            "max_rel_err": max_rel_emp,
            "mean_rel_err": mean_rel_emp,
            "passed": (ols_emp["r2"] >= P003_C2_R2_MIN and max_rel_emp <= P003_C2_MAX_REL_ERR),
        },
    }


def run_spectral_correlated_control() -> Dict[str, Any]:
    """Negative control 2: non-orthogonal subspace overlap (rho = 0.85) breaks PR additivity."""
    rng = np.random.default_rng(SEED_CTRL_SPECTRAL_CORR)
    u_basis, orth_err = deterministic_orthonormal_basis(AMBIENT_DIM, rng)
    ortho_comp = math.sqrt(1.0 - CORR_RHO * CORR_RHO)

    rows: List[Dict[str, Any]] = []
    max_vb_orth_err = 0.0

    for d_a, d_b in SPECTRAL_PAIRS:
        k_ov = min(d_a, d_b)
        u_a = u_basis[:, :d_a]
        u_b_orth = u_basis[:, d_a : d_a + d_b]

        # Rotate first k_ov basis vectors of B onto A with overlap cosine rho = 0.85
        v_b = u_b_orth.copy()
        v_b[:, :k_ov] = CORR_RHO * u_a[:, :k_ov] + ortho_comp * u_b_orth[:, :k_ov]
        vb_err = float(np.max(np.abs(v_b.T @ v_b - np.eye(d_b))))
        max_vb_orth_err = max(max_vb_orth_err, vb_err)

        # Exact analytical overlapped covariance
        h_a = u_a @ u_a.T
        h_b = v_b @ v_b.T
        h_ab = h_a + h_b
        pr_a_ex = participation_ratio(h_a)
        pr_b_ex = participation_ratio(h_b)
        pr_sum_ex = pr_a_ex + pr_b_ex
        pr_ab_ex = participation_ratio(h_ab)
        rel_err_ex = abs(pr_ab_ex - pr_sum_ex) / pr_sum_ex
        pr_ab_analytic = float(d_a + d_b) / (
            1.0 + 2.0 * float(k_ov) * (CORR_RHO ** 2) / float(d_a + d_b)
        )

        # Finite-sample empirical overlapped covariance (N = 4000)
        z_a = rng.standard_normal((FINITE_SAMPLES, d_a))
        z_b = rng.standard_normal((FINITE_SAMPLES, d_b))
        x_a = z_a @ u_a.T
        x_b = z_b @ v_b.T
        x_ab = x_a + x_b
        pr_a_emp = participation_ratio(np.cov(x_a, rowvar=False, ddof=1))
        pr_b_emp = participation_ratio(np.cov(x_b, rowvar=False, ddof=1))
        pr_sum_emp = pr_a_emp + pr_b_emp
        pr_ab_emp = participation_ratio(np.cov(x_ab, rowvar=False, ddof=1))
        rel_err_emp = abs(pr_ab_emp - pr_sum_emp) / pr_sum_emp

        rows.append(
            {
                "d_a": d_a,
                "d_b": d_b,
                "d_sum": d_a + d_b,
                "overlap_modes": k_ov,
                "pr_a_exact": pr_a_ex,
                "pr_b_exact": pr_b_ex,
                "pr_sum_exact": pr_sum_ex,
                "pr_ab_exact": pr_ab_ex,
                "pr_ab_analytic": pr_ab_analytic,
                "rel_err_exact": rel_err_ex,
                "pr_a_emp": pr_a_emp,
                "pr_b_emp": pr_b_emp,
                "pr_sum_emp": pr_sum_emp,
                "pr_ab_emp": pr_ab_emp,
                "rel_err_emp": rel_err_emp,
            }
        )

    mean_rel_ex = float(np.mean([r["rel_err_exact"] for r in rows]))
    min_rel_ex = min(r["rel_err_exact"] for r in rows)
    max_rel_ex = max(r["rel_err_exact"] for r in rows)
    mean_rel_emp = float(np.mean([r["rel_err_emp"] for r in rows]))
    min_rel_emp = min(r["rel_err_emp"] for r in rows)
    max_rel_emp = max(r["rel_err_emp"] for r in rows)

    return {
        "seed": SEED_CTRL_SPECTRAL_CORR,
        "rho": CORR_RHO,
        "ambient_dim": AMBIENT_DIM,
        "finite_samples": FINITE_SAMPLES,
        "basis_orthonormality_max_err": orth_err,
        "v_b_orthonormality_max_err": max_vb_orth_err,
        "pairs": rows,
        "mean_rel_err_exact": mean_rel_ex,
        "min_rel_err_exact": min_rel_ex,
        "max_rel_err_exact": max_rel_ex,
        "mean_rel_err_emp": mean_rel_emp,
        "min_rel_err_emp": min_rel_emp,
        "max_rel_err_emp": max_rel_emp,
        "control_pass": (mean_rel_ex > P003_C2_CORR_MEAN_REL_MIN and mean_rel_emp > P003_C2_CORR_MEAN_REL_MIN),
    }


def run_tensor_product_diagnostic() -> Dict[str, Any]:
    """Scope diagnostic 3 (non-gating): Kronecker rho_A kron rho_B -> PR multiplies, log(PR) adds."""
    rng = np.random.default_rng(SEED_DIAG_TENSOR_PROD)
    d_sub = 16
    u_tp, orth_err = deterministic_orthonormal_basis(d_sub, rng)

    rows: List[Dict[str, Any]] = []
    for d_a, d_b in SPECTRAL_PAIRS:
        u_a = u_tp[:, :d_a]
        u_b = u_tp[:, :d_b]
        rho_a = (u_a @ u_a.T) / float(d_a)
        rho_b = (u_b @ u_b.T) / float(d_b)
        rho_ab = np.kron(rho_a, rho_b)

        pr_a = participation_ratio(rho_a)
        pr_b = participation_ratio(rho_b)
        pr_kron = participation_ratio(rho_ab)
        pr_prod = pr_a * pr_b
        pr_sum = pr_a + pr_b
        rel_err_mult = abs(pr_kron - pr_prod) / pr_prod
        abs_err_log = abs(math.log(pr_kron) - (math.log(pr_a) + math.log(pr_b)))
        rel_err_add = abs(pr_kron - pr_sum) / pr_sum

        rows.append(
            {
                "d_a": d_a,
                "d_b": d_b,
                "pr_a": pr_a,
                "pr_b": pr_b,
                "pr_kron": pr_kron,
                "pr_prod": pr_prod,
                "pr_sum": pr_sum,
                "rel_err_mult": rel_err_mult,
                "abs_err_log_add": abs_err_log,
                "rel_err_add": rel_err_add,
            }
        )

    # Extra non-uniform spectrum pair to verify multiplicativity holds generally
    w_a = np.array([0.50, 0.30, 0.15, 0.05], dtype=np.float64)
    w_b = np.array([0.45, 0.25, 0.20, 0.10], dtype=np.float64)
    rho_nu_a = (u_tp[:, :4] * w_a[np.newaxis, :]) @ u_tp[:, :4].T
    rho_nu_b = (u_tp[:, 4:8] * w_b[np.newaxis, :]) @ u_tp[:, 4:8].T
    rho_nu_ab = np.kron(rho_nu_a, rho_nu_b)
    pr_nu_a = participation_ratio(rho_nu_a)
    pr_nu_b = participation_ratio(rho_nu_b)
    pr_nu_kron = participation_ratio(rho_nu_ab)
    nonuniform = {
        "weights_a": w_a.tolist(),
        "weights_b": w_b.tolist(),
        "pr_a": pr_nu_a,
        "pr_b": pr_nu_b,
        "pr_kron": pr_nu_kron,
        "pr_prod": pr_nu_a * pr_nu_b,
        "rel_err_mult": abs(pr_nu_kron - pr_nu_a * pr_nu_b) / (pr_nu_a * pr_nu_b),
        "abs_err_log_add": abs(math.log(pr_nu_kron) - (math.log(pr_nu_a) + math.log(pr_nu_b))),
    }

    return {
        "seed": SEED_DIAG_TENSOR_PROD,
        "subspace_ambient_dim": d_sub,
        "basis_orthonormality_max_err": orth_err,
        "pairs": rows,
        "max_rel_err_mult": max(r["rel_err_mult"] for r in rows),
        "max_abs_err_log_add": max(r["abs_err_log_add"] for r in rows),
        "mean_rel_err_vs_additive": float(np.mean([r["rel_err_add"] for r in rows])),
        "nonuniform_spectrum_check": nonuniform,
    }


# --------------------------------------------------------------------------- #
# Main execution + FormalGen Lean 4.35 certification & receipt sealing
# --------------------------------------------------------------------------- #


def main() -> int:
    q07_dir, v2_3_root, fg_dir = _locate_paths()
    if str(fg_dir) not in sys.path:
        sys.path.insert(0, str(fg_dir))

    from formalgen.composer import assemble_domain_chain_proof
    from formalgen.loader import mechanism_from_json
    from formalgen.pipeline import (
        FormalGenPipeline,
        NumericalTestSpec,
        certify_mechanism_with_evidence,
    )

    c1_res = run_feistel_parallel_and_sequential()
    ctrl_shared = run_feistel_shared_key_control()
    c2_orth = run_spectral_orthogonal()
    ctrl_spec_corr = run_spectral_correlated_control()
    diag_kron = run_tensor_product_diagnostic()

    total_feistel_trials = c1_res["total_fabric_trials"] + ctrl_shared["total_fabric_trials"]
    total_residual_bytes = c1_res["total_residual_bytes"] + ctrl_shared["total_residual_bytes"]

    c1_verified = bool(c1_res["c1_gate"]["passed"] and total_residual_bytes == 0)
    c2_verified = bool(
        c2_orth["exact_summary"]["passed"]
        and c2_orth["empirical_summary"]["passed"]
        and ctrl_spec_corr["control_pass"]
        and ctrl_shared["control_pass"]
    )
    c1_status = "VERIFIED" if c1_verified else "FALSIFIED"
    c2_status = "VERIFIED" if c2_verified else "FALSIFIED"
    overall_status = "VERIFIED" if (c1_verified and c2_verified) else "FALSIFIED"

    # Verify zero-search compositional chain q25_sigma -> q07_multiscale
    q25_mech_path = v2_3_root / "q25_sigma" / "q25_sigma.mechanism.json"
    q07_mech_path = q07_dir / "q07_multiscale.mechanism.json"
    q25_mech = mechanism_from_json(q25_mech_path)
    q07_mech = mechanism_from_json(q07_mech_path)

    chain_proof = assemble_domain_chain_proof([q25_mech, q07_mech])
    chain_pipe = FormalGenPipeline()
    chain_pipe.register_mechanism(q25_mech)
    chain_pipe.register_mechanism(q07_mech, parent_receipt_hash=UPSTREAM_Q25_RECEIPT_HASH)
    chain_cert = chain_pipe.certify_chain(("q25_sigma", "q07_multiscale"))

    # Strict P-003 matched NumericalTestSpec checks
    ols_s = c1_res["ols_s_ab_vs_prod"]
    ols_d = c1_res["ols_df_hat_vs_sum"]
    ex_s = c2_orth["exact_summary"]
    em_s = c2_orth["empirical_summary"]

    numerical_tests = [
        NumericalTestSpec(
            test_id="c1_survival_ols_r2",
            description="C1 P-003: OLS R2 of S_AB vs S_A*S_B >= 0.99",
            evaluator=lambda v=ols_s["r2"]: min(v, 1.0),
            predicted=1.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c1_survival_ols_slope",
            description="C1 P-003: OLS slope of S_AB vs S_A*S_B in [0.98, 1.02]",
            evaluator=lambda v=ols_s["slope"]: v,
            predicted=1.0,
            rel_tol=0.02,
        ),
        NumericalTestSpec(
            test_id="c1_survival_ols_intercept",
            description="C1 P-003: abs(intercept) of S_AB vs S_A*S_B <= 0.01",
            evaluator=lambda v=ols_s["intercept"]: v,
            predicted=0.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c1_survival_outliers_th_prod",
            description="C1 P-003: <= 1/12 pairs > 3 theoretical SE vs S_A*S_B",
            evaluator=lambda v=float(c1_res["outliers_th_vs_prod"]): v,
            predicted=0.0,
            rel_tol=1.0,
        ),
        NumericalTestSpec(
            test_id="c1_survival_outliers_emp_prod",
            description="C1 P-003: <= 1/12 pairs > 3 empirical SE vs S_A*S_B",
            evaluator=lambda v=float(c1_res["outliers_emp_vs_prod"]): v,
            predicted=0.0,
            rel_tol=1.0,
        ),
        NumericalTestSpec(
            test_id="c1_survival_outliers_th_theory",
            description="C1 P-003: <= 1/12 pairs > 3 theoretical SE vs sigma^(Df_A+Df_B)",
            evaluator=lambda v=float(c1_res["outliers_th_vs_theory"]): v,
            predicted=0.0,
            rel_tol=1.0,
        ),
        NumericalTestSpec(
            test_id="c1_survival_outliers_emp_theory",
            description="C1 P-003: <= 1/12 pairs > 3 empirical SE vs sigma^(Df_A+Df_B)",
            evaluator=lambda v=float(c1_res["outliers_emp_vs_theory"]): v,
            predicted=0.0,
            rel_tol=1.0,
        ),
        NumericalTestSpec(
            test_id="c1_df_ols_r2",
            description="C1 P-003: OLS R2 of Df_hat vs (Df_A + Df_B) >= 0.99",
            evaluator=lambda v=ols_d["r2"]: min(v, 1.0),
            predicted=1.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c1_df_ols_slope",
            description="C1 P-003: OLS slope of Df_hat vs (Df_A + Df_B) in [0.98, 1.02]",
            evaluator=lambda v=ols_d["slope"]: v,
            predicted=1.0,
            rel_tol=0.02,
        ),
        NumericalTestSpec(
            test_id="c1_df_ols_intercept",
            description="C1 P-003: abs(intercept) of Df_hat vs (Df_A + Df_B) <= 0.05",
            evaluator=lambda v=ols_d["intercept"]: v,
            predicted=0.0,
            rel_tol=0.05,
        ),
        NumericalTestSpec(
            test_id="c2_spectral_exact_r2",
            description="C2 P-003: exact orthogonal PR(A+B) vs PR(A)+PR(B) OLS R2 >= 0.99",
            evaluator=lambda v=ex_s["ols"]["r2"]: min(v, 1.0),
            predicted=1.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c2_spectral_exact_max_rel_err",
            description="C2 P-003: exact orthogonal PR max relative error <= 0.02",
            evaluator=lambda v=ex_s["max_rel_err"]: v,
            predicted=0.0,
            rel_tol=0.02,
        ),
        NumericalTestSpec(
            test_id="c2_spectral_emp_r2",
            description="C2 P-003: empirical (N=4000) orthogonal PR OLS R2 >= 0.99",
            evaluator=lambda v=em_s["ols"]["r2"]: min(v, 1.0),
            predicted=1.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c2_spectral_emp_max_rel_err",
            description="C2 P-003: empirical (N=4000) orthogonal PR max relative error <= 0.02",
            evaluator=lambda v=em_s["max_rel_err"]: v,
            predicted=0.0,
            rel_tol=0.02,
        ),
        NumericalTestSpec(
            test_id="control_spectral_corr_violation",
            description="C2 P-003: correlated spectral control (rho=0.85) mean rel err > 15%",
            evaluator=lambda ok=ctrl_spec_corr["control_pass"]: 1.0 if ok else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="control_feistel_shared_key_violation",
            description="C2 P-003: shared-key correlated Feistel control breaks C1",
            evaluator=lambda ok=ctrl_shared["control_pass"]: 1.0 if ok else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="feistel_reversibility_residual_bytes",
            description="Exact d-round Feistel invertibility: 0 residual bytes across all trials",
            evaluator=lambda v=float(total_residual_bytes): v,
            predicted=0.0,
            rel_tol=0.0,
        ),
    ]

    metrics_payload: Dict[str, Any] = {
        "question": "Q7",
        "slug": "q07_multiscale",
        "prediction_id": "P-003",
        "registry_ids": ["SIGMA-FEISTEL-01", "DF-FEISTEL-01", "DF-EMB-01", "E-FEISTEL-02"],
        "upstream_q25_receipt_hash": UPSTREAM_Q25_RECEIPT_HASH,
        "c1_feistel_multiscale": c1_res,
        "control_1_feistel_shared_key": ctrl_shared,
        "c2_spectral_orthogonal": c2_orth,
        "control_2_spectral_correlated": ctrl_spec_corr,
        "diagnostic_3_tensor_product": diag_kron,
        "reversibility": {
            "total_fabric_trials": total_feistel_trials,
            "total_residual_bytes": total_residual_bytes,
            "bit_identical_all_trials": total_residual_bytes == 0,
        },
        "compositional_chain_q25_to_q07": {
            "chain_id": chain_proof.chain_id,
            "zero_search_assembled": chain_proof.zero_search_assembled,
            "morphism_steps": list(chain_proof.morphism_steps),
            "reused_proof_ids": list(chain_proof.reused_proof_ids),
            "chain_certificate_sha256": chain_proof.certificate_sha256,
            "certified": chain_cert["certified"],
            "lean_status": chain_cert["lean"]["status"] if chain_cert.get("lean") else None,
            "lean_lock_sha256": chain_cert["lean"]["lock_sha256"] if chain_cert.get("lean") else None,
        },
        "earned_status": {
            "C1": c1_status,
            "C2": c2_status,
            "overall": overall_status,
        },
    }

    metrics_path = q07_dir / "results" / "q07_metrics.json"
    _write_canonical_json(metrics_path, metrics_payload)
    metrics_sha256 = hashlib.sha256(metrics_path.read_bytes()).hexdigest()

    evidence_payload: Dict[str, Any] = {
        "question": "Q7",
        "slug": "q07_multiscale",
        "prediction_id": "P-003",
        "registry_ids": ["SIGMA-FEISTEL-01", "DF-FEISTEL-01", "DF-EMB-01", "E-FEISTEL-02"],
        "metrics_file": "results/q07_metrics.json",
        "metrics_sha256": metrics_sha256,
        "earned_status": {
            "C1": c1_status,
            "C2": c2_status,
            "overall": overall_status,
        },
        "summary_metrics": {
            "c1_survival_r2": ols_s["r2"],
            "c1_survival_slope": ols_s["slope"],
            "c1_survival_intercept": ols_s["intercept"],
            "c1_outliers_th_vs_prod": c1_res["outliers_th_vs_prod"],
            "c1_outliers_emp_vs_prod": c1_res["outliers_emp_vs_prod"],
            "c1_outliers_th_vs_theory": c1_res["outliers_th_vs_theory"],
            "c1_outliers_emp_vs_theory": c1_res["outliers_emp_vs_theory"],
            "c1_df_r2": ols_d["r2"],
            "c1_df_slope": ols_d["slope"],
            "c1_df_intercept": ols_d["intercept"],
            "c1_seq_vs_par_r2": c1_res["sequential_check"]["ols_s_seq_vs_s_ab"]["r2"],
            "c1_seq_vs_par_outliers": c1_res["sequential_check"]["outliers_seq_vs_par_3se"],
            "c2_exact_r2": ex_s["ols"]["r2"],
            "c2_exact_max_rel_err": ex_s["max_rel_err"],
            "c2_emp_r2": em_s["ols"]["r2"],
            "c2_emp_max_rel_err": em_s["max_rel_err"],
            "ctrl1_shared_key_c1_pass": ctrl_shared["c1_pass"],
            "ctrl1_shared_key_outliers_th_prod": ctrl_shared["outliers_th_vs_prod"],
            "ctrl2_corr_mean_rel_err_exact": ctrl_spec_corr["mean_rel_err_exact"],
            "ctrl2_corr_mean_rel_err_emp": ctrl_spec_corr["mean_rel_err_emp"],
            "diag3_kron_max_rel_err_mult": diag_kron["max_rel_err_mult"],
            "diag3_kron_max_abs_err_log_add": diag_kron["max_abs_err_log_add"],
            "reversibility_total_trials": total_feistel_trials,
            "reversibility_residual_bytes": total_residual_bytes,
            "chain_q25_q07_certified": chain_cert["certified"],
            "chain_q25_q07_certificate_sha256": chain_proof.certificate_sha256,
        },
    }

    sealed = certify_mechanism_with_evidence(
        q07_mech_path,
        evidence_payload,
        numerical_tests=numerical_tests,
        upstream_receipt_hash=UPSTREAM_Q25_RECEIPT_HASH,
        operation="evidence_q07_multiscale",
        fail_on_reject=False,
    )
    evidence_path = q07_dir / "results" / "evidence_q07.json"
    _write_canonical_json(evidence_path, sealed)

    fg_cert = sealed["formalgen_certification"]
    rcpt = sealed["receipt"]
    num_passed = sum(1 for r in fg_cert["numerical_results"] if r["passed"])
    num_total = len(fg_cert["numerical_results"])

    # ----------------------------------------------------------------------- #
    # Verbatim stdout report (ASCII-only, deterministic)
    # ----------------------------------------------------------------------- #
    print("=== Q7 (q07_multiscale) Multiscale Composition Verification ===")
    print(
        f"C1 Feistel config: B={BYTE_HALF_LEN}, T={TRIALS}, slots={SLOTS_PER_CONDITION}, "
        f"seeds=(par={SEED_C1_PARALLEL}, seq={SEED_C1_SEQUENTIAL})"
    )
    print(
        "Mask  Pair   Df  p_th        S_A       S_B       S_A*S_B     S_AB        "
        "S_seq       Df_hat   z_th(prod) z_emp(prod) z_th(th)  z_emp(th)"
    )
    for r in c1_res["pairs"]:
        pair_str = f"({r['df_a']},{r['df_b']})"
        print(
            f"{r['mask']:<5s} {pair_str:<6s} {r['df_sum']:<3d} {r['p_th']:10.8f}  "
            f"{r['s_a']:8.6f}  {r['s_b']:8.6f}  {r['s_prod']:10.8f}  {r['s_ab']:10.8f}  "
            f"{r['s_seq']:10.8f}  {r['df_hat']:7.4f}  {r['z_th_vs_prod']:+10.4f} "
            f"{r['z_emp_vs_prod']:+11.4f} {r['z_th_vs_theory']:+9.4f} {r['z_emp_vs_theory']:+9.4f}"
        )
    print(
        f"C1 Survival OLS (S_AB vs S_A*S_B, R_AB vs R_A*R_B under E-FEISTEL-02): "
        f"R2={ols_s['r2']:.8f}, slope={ols_s['slope']:.6f}, intercept={ols_s['intercept']:+.6f}, "
        f"R2_id={ols_s['r2_identity']:.8f}"
    )
    print(
        f"C1 Outliers (>3SE): prod(th/emp)={c1_res['outliers_th_vs_prod']}/12,"
        f"{c1_res['outliers_emp_vs_prod']}/12; theory(th/emp)={c1_res['outliers_th_vs_theory']}/12,"
        f"{c1_res['outliers_emp_vs_theory']}/12; "
        f"max|z_th(prod)|={c1_res['max_abs_z_th_vs_prod']:.4f}, "
        f"max|z_emp(prod)|={c1_res['max_abs_z_emp_vs_prod']:.4f}, "
        f"max|z_th(th)|={c1_res['max_abs_z_th_vs_theory']:.4f}, "
        f"max|z_emp(th)|={c1_res['max_abs_z_emp_vs_theory']:.4f}"
    )
    print(
        f"C1 Exponent OLS (Df_hat vs Df_A+Df_B): "
        f"R2={ols_d['r2']:.8f}, slope={ols_d['slope']:.6f}, intercept={ols_d['intercept']:+.6f}, "
        f"R2_id={ols_d['r2_identity']:.8f} -> {c1_status}"
    )
    sq = c1_res["sequential_check"]
    print(
        f"C1 Sequential check (S_seq vs S_AB): "
        f"R2={sq['ols_s_seq_vs_s_ab']['r2']:.8f}, slope={sq['ols_s_seq_vs_s_ab']['slope']:.6f}, "
        f"intercept={sq['ols_s_seq_vs_s_ab']['intercept']:+.6f}, "
        f"outliers_seq_vs_par={sq['outliers_seq_vs_par_3se']}/12, "
        f"max|z_seq_vs_par|={sq['max_abs_z_seq_vs_par']:.4f}"
    )
    print(
        f"Control 1 (Shared-key Feistel, seed={SEED_CTRL_SHARED_KEY}): "
        f"S_AB vs S_A*S_B R2={ctrl_shared['ols_s_ab_vs_prod']['r2']:.6f}, "
        f"slope={ctrl_shared['ols_s_ab_vs_prod']['slope']:.6f}, "
        f"intercept={ctrl_shared['ols_s_ab_vs_prod']['intercept']:+.6f}; "
        f"Df_hat R2={ctrl_shared['ols_df_hat_vs_sum']['r2']:.6f}, "
        f"slope={ctrl_shared['ols_df_hat_vs_sum']['slope']:.6f}, "
        f"intercept={ctrl_shared['ols_df_hat_vs_sum']['intercept']:+.6f}; "
        f"outliers_prod(th/emp)={ctrl_shared['outliers_th_vs_prod']}/12,{ctrl_shared['outliers_emp_vs_prod']}/12; "
        f"max|S_AB - min(S_A,S_B)|={ctrl_shared['max_abs_diff_s_ab_vs_min_s']:.6f}; "
        f"C1_pass={ctrl_shared['c1_pass']} -> {'PASS (failed cleanly)' if ctrl_shared['control_pass'] else 'FAIL'}"
    )
    print(
        f"C2 Spectral PR config: D={AMBIENT_DIM}, N_samples={FINITE_SAMPLES}, "
        f"seed={SEED_C2_ORTHOGONAL}, orth_err={c2_orth['basis_orthonormality_max_err']:.2e}"
    )
    print(
        "Pair     d_sum  PR_A(ex) PR_B(ex) PR_AB(ex) rel_err(ex)  "
        "PR_A(emp) PR_B(emp) PR_AB(emp) rel_err(emp)"
    )
    for r in c2_orth["pairs"]:
        pstr = f"({r['d_a']},{r['d_b']})"
        print(
            f"{pstr:<8s} {r['d_sum']:<6d} {r['pr_a_exact']:8.4f} {r['pr_b_exact']:8.4f} "
            f"{r['pr_ab_exact']:9.4f} {r['rel_err_exact']:11.2e}  "
            f"{r['pr_a_emp']:9.4f} {r['pr_b_emp']:9.4f} {r['pr_ab_emp']:10.4f} {r['rel_err_emp']:12.6f}"
        )
    print(
        f"C2 Exact orthogonal PR: R2={ex_s['ols']['r2']:.12f}, slope={ex_s['ols']['slope']:.10f}, "
        f"intercept={ex_s['ols']['intercept']:+.2e}, max_rel_err={ex_s['max_rel_err']:.2e}"
    )
    print(
        f"C2 Empirical (N={FINITE_SAMPLES}) orthogonal PR: R2={em_s['ols']['r2']:.8f}, "
        f"slope={em_s['ols']['slope']:.6f}, intercept={em_s['ols']['intercept']:+.6f}, "
        f"max_rel_err={em_s['max_rel_err']:.6f}, mean_rel_err={em_s['mean_rel_err']:.6f}"
    )
    print(
        f"Control 2 (Correlated spectral rho={CORR_RHO}, seed={SEED_CTRL_SPECTRAL_CORR}): "
        f"exact mean_rel_err={ctrl_spec_corr['mean_rel_err_exact']:.6f} "
        f"(min={ctrl_spec_corr['min_rel_err_exact']:.6f}, max={ctrl_spec_corr['max_rel_err_exact']:.6f}), "
        f"emp mean_rel_err={ctrl_spec_corr['mean_rel_err_emp']:.6f} "
        f"(min={ctrl_spec_corr['min_rel_err_emp']:.6f}, max={ctrl_spec_corr['max_rel_err_emp']:.6f}) "
        f"-> {'PASS (>15% violation)' if ctrl_spec_corr['control_pass'] else 'FAIL'}"
    )
    print(f"C2 Overall -> {c2_status}")
    nu = diag_kron["nonuniform_spectrum_check"]
    print(
        f"Diagnostic 3 (Tensor product rho_A kron rho_B, non-gating, seed={SEED_DIAG_TENSOR_PROD}): "
        f"max_rel_err_mult={diag_kron['max_rel_err_mult']:.2e}, "
        f"max_abs_err_log_add={diag_kron['max_abs_err_log_add']:.2e}, "
        f"mean_rel_err_vs_add={diag_kron['mean_rel_err_vs_additive']:.6f}; "
        f"nonuniform PR_A={nu['pr_a']:.6f}, PR_B={nu['pr_b']:.6f}, "
        f"PR_kron={nu['pr_kron']:.6f} (mult_err={nu['rel_err_mult']:.2e}, log_err={nu['abs_err_log_add']:.2e})"
    )
    print(
        f"Reversibility (all Feistel experiments): {total_feistel_trials}/{total_feistel_trials} "
        f"trials bit-identical, residual_bytes={total_residual_bytes}"
    )
    print(
        f"Compositional chain q25_sigma -> q07_multiscale: certified={chain_cert['certified']}, "
        f"zero_search={chain_proof.zero_search_assembled}, "
        f"lean_status={chain_cert['lean']['status']}, "
        f"chain_cert_sha256={chain_proof.certificate_sha256}"
    )
    print(
        f"FormalGen certification: accepted={fg_cert['accepted']}, "
        f"lean_status={fg_cert['lean_status']}, numerical_tests={num_passed}/{num_total}"
    )
    if num_passed < num_total:
        failed_ids = [r["test_id"] for r in fg_cert["numerical_results"] if not r["passed"]]
        print(f"FormalGen failed numerical tests: {failed_ids}")
    print(f"formalgen_lean_lock_sha256={fg_cert['lean_lock_sha256']}")
    print(f"formalgen_receipt_sha256={rcpt['receipt_hash']}")
    print(f"Overall earned status: {overall_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
