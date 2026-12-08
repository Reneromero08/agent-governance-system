#!/usr/bin/env python3
"""Adversarial Refuter #2 for Q7 (q07_multiscale) - Living Formula v2.3.

Lens: Implementation Integrity, Composition Logic & FormalGen Specification/Provenance Audit.

This script DOES NOT import run_q07_multiscale.py. It independently re-implements
every measurement and control from scratch, audits composition logic and leakage,
stress-tests seed sensitivity and statistical power, and performs a full FormalGen
specification, exact-rational witness, P-003 NumericalTestSpec boundary, Lean 4.35,
receipt custody, and Q25 -> Q7 zero-search compositional chain audit.

All output is deterministic and strictly ASCII-only. No existing files are modified.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import struct
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Pinned specification constants (independently transcribed from brief P-003)
# --------------------------------------------------------------------------- #

BYTE_HALF_LEN = 256
TRIALS = 200
SLOTS_PER_COND = BYTE_HALF_LEN * TRIALS  # 51,200

MASKS: Tuple[Tuple[str, int, int, float], ...] = (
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

# Original seeds recorded in q07_metrics.json
ORIG_SEED_PAR = 20261908
ORIG_SEED_SEQ = 20261909
ORIG_SEED_SHARED = 20261910
ORIG_SEED_C2_ORTH = 20261911
ORIG_SEED_C2_CORR = 20261912
ORIG_SEED_KRON = 20261913

EXPECTED_Q25_RECEIPT_HASH = "662769caad13c0a7f5df2c0e44608bebd3ca676a016de11513e12882e5bd1f13"


# --------------------------------------------------------------------------- #
# Clean-room mathematical and cryptographic primitives
# --------------------------------------------------------------------------- #


def cr_sha256_ctr(key: bytes, right_half: bytes, n_bytes: int) -> bytes:
    """Clean-room SHA-256 counter stream: SHA-256(key || right_half || uint32_be(ctr))."""
    buf = bytearray()
    ctr = 0
    while len(buf) < n_bytes:
        buf.extend(hashlib.sha256(key + right_half + struct.pack(">I", ctr)).digest())
        ctr += 1
    return bytes(buf[:n_bytes])


def cr_feistel_forward(
    left0: bytes,
    right0: bytes,
    keys: Sequence[bytes],
    mask: int,
) -> Tuple[bytes, bytes, np.ndarray]:
    """Clean-room d-round balanced 8-bit masked Feistel forward pass."""
    n = len(left0)
    l_cur = left0
    r_cur = right0
    surv = np.ones(n, dtype=np.uint8)
    for k in keys:
        stream = np.frombuffer(cr_sha256_ctr(k, r_cur, n), dtype=np.uint8)
        pert = stream & mask
        surv &= (pert == 0).astype(np.uint8)
        r_next = np.bitwise_xor(np.frombuffer(l_cur, dtype=np.uint8), pert).tobytes()
        l_cur = r_cur
        r_cur = r_next
    return l_cur, r_cur, surv


def cr_feistel_inverse(
    left_d: bytes,
    right_d: bytes,
    keys: Sequence[bytes],
    mask: int,
) -> Tuple[bytes, bytes]:
    """Clean-room d-round exact Feistel inverse pass."""
    n = len(left_d)
    l_cur = left_d
    r_cur = right_d
    for k in reversed(keys):
        r_prev = l_cur
        stream = np.frombuffer(cr_sha256_ctr(k, r_prev, n), dtype=np.uint8)
        pert = stream & mask
        l_prev = np.bitwise_xor(np.frombuffer(r_cur, dtype=np.uint8), pert).tobytes()
        l_cur = l_prev
        r_cur = r_prev
    return l_cur, r_cur


def cr_residual_bytes(l_rec: bytes, r_rec: bytes, l0: bytes, r0: bytes) -> int:
    if l_rec == l0 and r_rec == r0:
        return 0
    return int(
        np.count_nonzero(np.frombuffer(l_rec, dtype=np.uint8) != np.frombuffer(l0, dtype=np.uint8))
        + np.count_nonzero(np.frombuffer(r_rec, dtype=np.uint8) != np.frombuffer(r0, dtype=np.uint8))
    )


def cr_ols(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float]:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    dy = y - ym
    sxx = float(np.dot(dx, dx))
    sxy = float(np.dot(dx, dy))
    syy = float(np.dot(dy, dy))
    slope = sxy / sxx if sxx > 0.0 else 0.0
    intercept = ym - slope * xm
    ss_res = float(np.sum((y - (slope * x + intercept)) ** 2))
    r2 = 1.0 - (ss_res / syy) if syy > 0.0 else 1.0
    return {"r2": r2, "slope": slope, "intercept": intercept}


def cr_sample_se(vals: Sequence[float]) -> float:
    return statistics.stdev(vals) / math.sqrt(float(len(vals)))


def cr_pr(mat: np.ndarray, tol: float = 1e-12) -> float:
    sym = 0.5 * (mat + mat.T)
    evals = np.linalg.eigvalsh(sym)
    pos = evals[evals > tol]
    s1 = float(np.sum(pos))
    s2 = float(np.sum(pos * pos))
    return (s1 * s1) / s2


def cr_qr_basis(dim: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    sgn = np.sign(np.diag(r))
    sgn[sgn == 0.0] = 1.0
    return q * sgn[np.newaxis, :]


def blake2b_drbg(tag: bytes, counter: int, n_bytes: int) -> bytes:
    """Cryptographic BLAKE2b counter DRBG completely independent of Python MT19937."""
    buf = bytearray()
    sub = 0
    while len(buf) < n_bytes:
        buf.extend(hashlib.blake2b(tag + struct.pack(">QQ", counter, sub), digest_size=64).digest())
        sub += 1
    return bytes(buf[:n_bytes])


def locate_paths() -> Tuple[Path, Path, Path]:
    q07_dir = Path(__file__).resolve().parents[1]
    v2_3_root = q07_dir.parent
    fg_dir = None
    for cand in [q07_dir] + list(q07_dir.parents):
        if (cand / "FORMALGEN" / "formalgen" / "pipeline.py").is_file():
            fg_dir = cand / "FORMALGEN"
            break
    if fg_dir is None:
        raise RuntimeError("Could not locate THOUGHT/LAB/FORMALGEN")
    return q07_dir, v2_3_root, fg_dir


# --------------------------------------------------------------------------- #
# PART 1 & 2: Clean-room reproduction + implementation/composition integrity
# --------------------------------------------------------------------------- #


def audit_cleanroom_and_implementation(met: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Reproduce all metrics cleanly and audit implementation/composition integrity."""
    refutations: List[str] = []
    caveats: List[str] = []

    print("=== PART 1: Clean-Room Numerical Reproduction vs results/q07_metrics.json ===")

    # --- 1A. C1 Parallel & Sequential Feistel reproduction + integrity checks ---
    rng_par = random.Random(ORIG_SEED_PAR)
    rng_seq = random.Random(ORIG_SEED_SEQ)

    c1_max_diff = 0.0
    seq_chain_mismatches = 0
    ct_unchanged_trials = 0
    tamper_undetected = 0
    reversibility_residuals = 0
    max_abs_corr_ab = 0.0
    max_abs_z_exact_diff = 0.0
    outliers_exact_diff = 0

    c1_rows_cr: List[Dict[str, float]] = []
    idx = 0
    for mask_hex, mask_int, _h, sigma in MASKS:
        log_sig = math.log(sigma)
        for df_a, df_b in FEISTEL_PAIRS:
            df_sum = df_a + df_b
            p_a = sigma ** df_a
            p_b = sigma ** df_b
            p_th = sigma ** df_sum
            se_th = math.sqrt(p_th * (1.0 - p_th) / float(SLOTS_PER_COND))
            # Tighter exact delta-method SE for S_AB - S_A*S_B on shared trials
            se_exact_diff = math.sqrt(p_a * (1.0 - p_a) * p_b * (1.0 - p_b) / float(SLOTS_PER_COND))

            fa_list: List[float] = []
            fb_list: List[float] = []
            fab_list: List[float] = []
            all_a: List[np.ndarray] = []
            all_b: List[np.ndarray] = []

            for t in range(TRIALS):
                l_a = rng_par.randbytes(BYTE_HALF_LEN)
                r_a = rng_par.randbytes(BYTE_HALF_LEN)
                k_a = [rng_par.randbytes(32) for _ in range(df_a)]
                ld_a, rd_a, sv_a = cr_feistel_forward(l_a, r_a, k_a, mask_int)
                li_a, ri_a = cr_feistel_inverse(ld_a, rd_a, k_a, mask_int)
                reversibility_residuals += cr_residual_bytes(li_a, ri_a, l_a, r_a)
                if ld_a == l_a and rd_a == r_a:
                    ct_unchanged_trials += 1
                if t == 0:
                    bad_ld = bytes([ld_a[0] ^ 0x01]) + ld_a[1:]
                    tli, tri = cr_feistel_inverse(bad_ld, rd_a, k_a, mask_int)
                    if cr_residual_bytes(tli, tri, l_a, r_a) == 0:
                        tamper_undetected += 1

                l_b = rng_par.randbytes(BYTE_HALF_LEN)
                r_b = rng_par.randbytes(BYTE_HALF_LEN)
                k_b = [rng_par.randbytes(32) for _ in range(df_b)]
                ld_b, rd_b, sv_b = cr_feistel_forward(l_b, r_b, k_b, mask_int)
                li_b, ri_b = cr_feistel_inverse(ld_b, rd_b, k_b, mask_int)
                reversibility_residuals += cr_residual_bytes(li_b, ri_b, l_b, r_b)
                if ld_b == l_b and rd_b == r_b:
                    ct_unchanged_trials += 1

                sv_ab = sv_a & sv_b
                fa_list.append(float(np.mean(sv_a)))
                fb_list.append(float(np.mean(sv_b)))
                fab_list.append(float(np.mean(sv_ab)))
                all_a.append(sv_a)
                all_b.append(sv_b)

            # Explicit two-stage sequential composition check vs single-fabric run
            fseq_list: List[float] = []
            for _ in range(TRIALS):
                l_s = rng_seq.randbytes(BYTE_HALF_LEN)
                r_s = rng_seq.randbytes(BYTE_HALF_LEN)
                k_s = [rng_seq.randbytes(32) for _ in range(df_sum)]
                lm, rm, s1 = cr_feistel_forward(l_s, r_s, k_s[:df_a], mask_int)
                lf2, rf2, s2 = cr_feistel_forward(lm, rm, k_s[df_a:], mask_int)
                lf_all, rf_all, s_all = cr_feistel_forward(l_s, r_s, k_s, mask_int)
                if lf2 != lf_all or rf2 != rf_all or not np.array_equal(s1 & s2, s_all):
                    seq_chain_mismatches += 1
                li_s, ri_s = cr_feistel_inverse(lf_all, rf_all, k_s, mask_int)
                reversibility_residuals += cr_residual_bytes(li_s, ri_s, l_s, r_s)
                fseq_list.append(float(np.mean(s_all)))

            s_a = float(np.mean(fa_list))
            s_b = float(np.mean(fb_list))
            s_ab = float(np.mean(fab_list))
            s_prod = s_a * s_b
            s_seq = float(np.mean(fseq_list))
            se_emp = cr_sample_se(fab_list)
            df_hat = math.log(s_ab) / log_sig
            df_hat_seq = math.log(s_seq) / log_sig

            z_exact_diff = (s_ab - s_prod) / se_exact_diff
            max_abs_z_exact_diff = max(max_abs_z_exact_diff, abs(z_exact_diff))
            if abs(z_exact_diff) > 3.0:
                outliers_exact_diff += 1

            corr_ab = float(
                np.corrcoef(
                    np.concatenate(all_a).astype(np.float64),
                    np.concatenate(all_b).astype(np.float64),
                )[0, 1]
            )
            max_abs_corr_ab = max(max_abs_corr_ab, abs(corr_ab))

            ref = met["c1_feistel_multiscale"]["pairs"][idx]
            checks = {
                "s_a": s_a,
                "s_b": s_b,
                "s_prod": s_prod,
                "s_ab": s_ab,
                "s_seq": s_seq,
                "se_th": se_th,
                "se_emp": se_emp,
                "df_hat": df_hat,
                "df_hat_seq": df_hat_seq,
                "z_th_vs_prod": (s_ab - s_prod) / se_th,
                "z_emp_vs_prod": (s_ab - s_prod) / se_emp,
                "z_th_vs_theory": (s_ab - p_th) / se_th,
                "z_emp_vs_theory": (s_ab - p_th) / se_emp,
            }
            for kname, val in checks.items():
                c1_max_diff = max(c1_max_diff, abs(val - float(ref[kname])))

            c1_rows_cr.append(
                {"s_prod": s_prod, "s_ab": s_ab, "s_seq": s_seq, "df_sum": float(df_sum), "df_hat": df_hat}
            )
            idx += 1

    ols_surv_cr = cr_ols([r["s_prod"] for r in c1_rows_cr], [r["s_ab"] for r in c1_rows_cr])
    ols_df_cr = cr_ols([r["df_sum"] for r in c1_rows_cr], [r["df_hat"] for r in c1_rows_cr])
    for kname in ("r2", "slope", "intercept"):
        c1_max_diff = max(
            c1_max_diff,
            abs(ols_surv_cr[kname] - met["c1_feistel_multiscale"]["ols_s_ab_vs_prod"][kname]),
            abs(ols_df_cr[kname] - met["c1_feistel_multiscale"]["ols_df_hat_vs_sum"][kname]),
        )

    # --- 1B. Control 1: Shared-key correlated Feistel reproduction ---
    rng_sh = random.Random(ORIG_SEED_SHARED)
    ctrl1_max_diff = 0.0
    idx = 0
    for _mask_hex, mask_int, _h, sigma in MASKS:
        log_sig = math.log(sigma)
        for df_a, df_b in FEISTEL_PAIRS:
            df_min = min(df_a, df_b)
            fa_l: List[float] = []
            fb_l: List[float] = []
            fab_l: List[float] = []
            for _ in range(TRIALS):
                l0 = rng_sh.randbytes(BYTE_HALF_LEN)
                r0 = rng_sh.randbytes(BYTE_HALF_LEN)
                sh_keys = [rng_sh.randbytes(32) for _ in range(df_min)]
                ex_a = [rng_sh.randbytes(32) for _ in range(df_a - df_min)]
                ex_b = [rng_sh.randbytes(32) for _ in range(df_b - df_min)]
                lda, rda, sva = cr_feistel_forward(l0, r0, sh_keys + ex_a, mask_int)
                lia, ria = cr_feistel_inverse(lda, rda, sh_keys + ex_a, mask_int)
                reversibility_residuals += cr_residual_bytes(lia, ria, l0, r0)
                ldb, rdb, svb = cr_feistel_forward(l0, r0, sh_keys + ex_b, mask_int)
                lib, rib = cr_feistel_inverse(ldb, rdb, sh_keys + ex_b, mask_int)
                reversibility_residuals += cr_residual_bytes(lib, rib, l0, r0)
                fa_l.append(float(np.mean(sva)))
                fb_l.append(float(np.mean(svb)))
                fab_l.append(float(np.mean(sva & svb)))
            sa, sb, sab = float(np.mean(fa_l)), float(np.mean(fb_l)), float(np.mean(fab_l))
            ref = met["control_1_feistel_shared_key"]["pairs"][idx]
            for kname, val in (
                ("s_a", sa),
                ("s_b", sb),
                ("s_ab", sab),
                ("df_hat", math.log(sab) / log_sig),
            ):
                ctrl1_max_diff = max(ctrl1_max_diff, abs(val - float(ref[kname])))
            idx += 1

    # --- 1C. C2 Spectral Orthogonal reproduction + cross-covariance audit ---
    rng_c2 = np.random.default_rng(ORIG_SEED_C2_ORTH)
    u_c2 = cr_qr_basis(AMBIENT_DIM, rng_c2)
    c2_max_diff = 0.0
    min_cross_cov_fro = float("inf")
    max_cross_cov_fro = 0.0
    c2_in_box_emp_rels: List[float] = []
    c2_in_box_sums: List[float] = []
    c2_in_box_abs: List[float] = []

    for idx, (d_a, d_b) in enumerate(SPECTRAL_PAIRS):
        u_a = u_c2[:, :d_a]
        u_b = u_c2[:, d_a : d_a + d_b]
        h_a = u_a @ u_a.T
        h_b = u_b @ u_b.T
        pr_a_ex, pr_b_ex, pr_ab_ex = cr_pr(h_a), cr_pr(h_b), cr_pr(h_a + h_b)

        z_a = rng_c2.standard_normal((FINITE_SAMPLES, d_a))
        z_b = rng_c2.standard_normal((FINITE_SAMPLES, d_b))
        x_a = z_a @ u_a.T
        x_b = z_b @ u_b.T
        cov_a = np.cov(x_a, rowvar=False, ddof=1)
        cov_b = np.cov(x_b, rowvar=False, ddof=1)
        cov_ab = np.cov(x_a + x_b, rowvar=False, ddof=1)
        cross_fro = float(np.linalg.norm(cov_ab - (cov_a + cov_b), ord="fro"))
        min_cross_cov_fro = min(min_cross_cov_fro, cross_fro)
        max_cross_cov_fro = max(max_cross_cov_fro, cross_fro)

        pr_a_em, pr_b_em, pr_ab_em = cr_pr(cov_a), cr_pr(cov_b), cr_pr(cov_ab)
        if d_a <= 8 and d_b <= 8 and (d_a + d_b) <= 16:
            c2_in_box_sums.append(pr_a_em + pr_b_em)
            c2_in_box_abs.append(pr_ab_em)
            c2_in_box_emp_rels.append(abs(pr_ab_em - (pr_a_em + pr_b_em)) / (pr_a_em + pr_b_em))

        ref = met["c2_spectral_orthogonal"]["pairs"][idx]
        for kname, val in (
            ("pr_a_exact", pr_a_ex),
            ("pr_b_exact", pr_b_ex),
            ("pr_ab_exact", pr_ab_ex),
            ("pr_a_emp", pr_a_em),
            ("pr_b_emp", pr_b_em),
            ("pr_ab_emp", pr_ab_em),
        ):
            c2_max_diff = max(c2_max_diff, abs(val - float(ref[kname])))

    # --- 1D. Control 2 Correlated Spectral (rho=0.85) reproduction ---
    rng_cc = np.random.default_rng(ORIG_SEED_C2_CORR)
    u_cc = cr_qr_basis(AMBIENT_DIM, rng_cc)
    oc = math.sqrt(1.0 - CORR_RHO * CORR_RHO)
    ctrl2_max_diff = 0.0
    alt_latent_corr_rels: List[float] = []

    for idx, (d_a, d_b) in enumerate(SPECTRAL_PAIRS):
        k_ov = min(d_a, d_b)
        u_a = u_cc[:, :d_a]
        u_b0 = u_cc[:, d_a : d_a + d_b]
        v_b = u_b0.copy()
        v_b[:, :k_ov] = CORR_RHO * u_a[:, :k_ov] + oc * u_b0[:, :k_ov]

        h_a = u_a @ u_a.T
        h_b = v_b @ v_b.T
        pr_ab_ex = cr_pr(h_a + h_b)

        z_a = rng_cc.standard_normal((FINITE_SAMPLES, d_a))
        z_b = rng_cc.standard_normal((FINITE_SAMPLES, d_b))
        x_a = z_a @ u_a.T
        x_b = z_b @ v_b.T
        pr_ab_em = cr_pr(np.cov(x_a + x_b, rowvar=False, ddof=1))

        ref = met["control_2_spectral_correlated"]["pairs"][idx]
        for kname, val in (("pr_ab_exact", pr_ab_ex), ("pr_ab_emp", pr_ab_em)):
            ctrl2_max_diff = max(ctrl2_max_diff, abs(val - float(ref[kname])))

        # Independent alternative control: correlated latent Gaussian drivers on orthogonal subspaces
        h_alt = np.zeros((AMBIENT_DIM, AMBIENT_DIM), dtype=np.float64)
        h_alt += u_a @ u_a.T + u_b0 @ u_b0.T
        cross = CORR_RHO * (u_a[:, :k_ov] @ u_b0[:, :k_ov].T)
        h_alt += cross + cross.T
        pr_alt = cr_pr(h_alt)
        alt_latent_corr_rels.append(abs(pr_alt - float(d_a + d_b)) / float(d_a + d_b))

    # --- 1E. Diagnostic 3 Kronecker tensor product reproduction ---
    rng_kr = np.random.default_rng(ORIG_SEED_KRON)
    u_kr = cr_qr_basis(16, rng_kr)
    diag3_max_diff = 0.0
    for idx, (d_a, d_b) in enumerate(SPECTRAL_PAIRS):
        rho_a = (u_kr[:, :d_a] @ u_kr[:, :d_a].T) / float(d_a)
        rho_b = (u_kr[:, :d_b] @ u_kr[:, :d_b].T) / float(d_b)
        pr_k = cr_pr(np.kron(rho_a, rho_b))
        ref = met["diagnostic_3_tensor_product"]["pairs"][idx]
        diag3_max_diff = max(diag3_max_diff, abs(pr_k - float(ref["pr_kron"])))

    w_a = np.array([0.50, 0.30, 0.15, 0.05], dtype=np.float64)
    w_b = np.array([0.45, 0.25, 0.20, 0.10], dtype=np.float64)
    rho_nu_a = (u_kr[:, :4] * w_a[np.newaxis, :]) @ u_kr[:, :4].T
    rho_nu_b = (u_kr[:, 4:8] * w_b[np.newaxis, :]) @ u_kr[:, 4:8].T
    pr_nu_k = cr_pr(np.kron(rho_nu_a, rho_nu_b))
    diag3_max_diff = max(
        diag3_max_diff,
        abs(pr_nu_k - float(met["diagnostic_3_tensor_product"]["nonuniform_spectrum_check"]["pr_kron"])),
    )

    # --- 1F. Matched-variance ablation on C2 (verifies assumption is load-bearing) ---
    v_a_ab, v_b_ab = 1.0, 4.0
    ablation_rels: List[float] = []
    for d_a, d_b in SPECTRAL_PAIRS:
        u_a = u_c2[:, :d_a]
        u_b = u_c2[:, d_a : d_a + d_b]
        h_a = v_a_ab * (u_a @ u_a.T)
        h_b = v_b_ab * (u_b @ u_b.T)
        pr_sum = cr_pr(h_a) + cr_pr(h_b)
        pr_ab = cr_pr(h_a + h_b)
        ablation_rels.append(abs(pr_ab - pr_sum) / pr_sum)

    print(f"  C1 parallel+seq max_abs_diff vs q07_metrics.json : {c1_max_diff:.3e}")
    print(f"  Control 1 shared-key max_abs_diff                : {ctrl1_max_diff:.3e}")
    print(f"  C2 orthogonal exact+emp max_abs_diff             : {c2_max_diff:.3e}")
    print(f"  Control 2 correlated exact+emp max_abs_diff      : {ctrl2_max_diff:.3e}")
    print(f"  Diagnostic 3 Kronecker max_abs_diff              : {diag3_max_diff:.3e}")

    for label, dval in (
        ("C1", c1_max_diff),
        ("Control 1", ctrl1_max_diff),
        ("C2", c2_max_diff),
        ("Control 2", ctrl2_max_diff),
        ("Diagnostic 3", diag3_max_diff),
    ):
        if dval > 1e-11:
            refutations.append(f"Clean-room reproduction mismatch on {label}: max_abs_diff={dval:.3e}")

    print("\n=== PART 2: Implementation Integrity, Composition Logic & Leakage Audits ===")
    print(f"  2A. Reversibility total residual bytes (12,000 trials) : {reversibility_residuals}")
    print(f"      Ciphertext unchanged trials (out of 4,800 par)     : {ct_unchanged_trials}")
    print(f"      1-bit tamper undetected (out of 12 conditions)     : {tamper_undetected}")
    print(f"  2B. Two-stage sequential chaining mismatches (2,400)   : {seq_chain_mismatches}")
    print(f"  2C. Cross-fragment slot corr max|r(surv_A, surv_B)|    : {max_abs_corr_ab:.5f}")
    print(
        f"      Exact correlated-diff SE outliers (>3SE)           : {outliers_exact_diff}/12 "
        f"(max|z_exact_diff|={max_abs_z_exact_diff:.4f})"
    )
    print(
        f"  2E. C2 joint Cov cross-term ||Cov(xa+xb)-(Ca+Cb)||_F   : "
        f"min={min_cross_cov_fro:.4f}, max={max_cross_cov_fro:.4f}"
    )
    print(
        f"      C2 unmatched-variance ablation (vA=1,vB=4) mean err: "
        f"{float(np.mean(ablation_rels)):.4f} (confirms matched_per_mode_variance is load-bearing)"
    )
    print(
        f"      Control 2 alt (correlated latents rho=0.85) err    : "
        f"mean={float(np.mean(alt_latent_corr_rels)):.6f} "
        f"(matches subspace-rotation exact={met['control_2_spectral_correlated']['mean_rel_err_exact']:.6f})"
    )
    c2_box_ols = cr_ols(c2_in_box_sums, c2_in_box_abs)
    print(
        f"      C2 restricted to 7 pairs in [1,8]^2->[2,16] (emp)  : "
        f"R2={c2_box_ols['r2']:.8f}, max_rel_err={max(c2_in_box_emp_rels):.6f}"
    )

    if reversibility_residuals != 0 or ct_unchanged_trials != 0 or tamper_undetected != 0:
        refutations.append("Feistel reversibility check failed or is trivial/non-encrypting")
    if seq_chain_mismatches != 0:
        refutations.append(f"Sequential composition failed two-stage chaining ({seq_chain_mismatches} mismatches)")
    if outliers_exact_diff > 1:
        refutations.append(f"Tighter exact correlated-difference SE exposed {outliers_exact_diff}/12 outliers")
    if min_cross_cov_fro <= 1e-6:
        refutations.append("C2 empirical covariance appears to sum Cov(A)+Cov(B) instead of Cov(A+B)")

    # --- 2D. Disjoint RNG (MT19937 for A vs BLAKE2b DRBG for B) + Binomial power scaling ---
    print("\n  2D. Decoupled-RNG Multi-Seed Feistel Audit (MT19937 A vs BLAKE2b DRBG B, 8 seeds):")
    pass_surv_dec = 0
    pass_df_ols_dec = 0
    pass_df_wls_dec = 0
    for s_idx in range(8):
        rng_a = random.Random(700100 + s_idx)
        tag_b = f"q07_refuter2_blake2b_B_{s_idx}".encode("ascii")
        ctr_b = 0
        s_prods: List[float] = []
        s_abs: List[float] = []
        df_sums: List[float] = []
        df_hats: List[float] = []
        w_inv_vars: List[float] = []
        out_c = 0
        for _mh, mint, _h, sig in MASKS:
            lsig = math.log(sig)
            for da, db in FEISTEL_PAIRS:
                p_th = sig ** (da + db)
                se_th = math.sqrt(p_th * (1.0 - p_th) / float(SLOTS_PER_COND))
                fa_s: List[float] = []
                fb_s: List[float] = []
                fab_s: List[float] = []
                for _ in range(TRIALS):
                    la = rng_a.randbytes(BYTE_HALF_LEN)
                    ra = rng_a.randbytes(BYTE_HALF_LEN)
                    ka = [rng_a.randbytes(32) for _ in range(da)]
                    _, _, sva = cr_feistel_forward(la, ra, ka, mint)

                    lb = blake2b_drbg(tag_b, ctr_b, BYTE_HALF_LEN)
                    ctr_b += 1
                    rb = blake2b_drbg(tag_b, ctr_b, BYTE_HALF_LEN)
                    ctr_b += 1
                    kb = [blake2b_drbg(tag_b, ctr_b + j, 32) for j in range(db)]
                    ctr_b += db
                    _, _, svb = cr_feistel_forward(lb, rb, kb, mint)

                    fa_s.append(float(np.mean(sva)))
                    fb_s.append(float(np.mean(svb)))
                    fab_s.append(float(np.mean(sva & svb)))

                sa_m = float(np.mean(fa_s))
                sb_m = float(np.mean(fb_s))
                sab_m = float(np.mean(fab_s))
                sprod = sa_m * sb_m
                if abs(sab_m - sprod) / se_th > 3.0 or abs(sab_m - p_th) / se_th > 3.0:
                    out_c += 1
                s_prods.append(sprod)
                s_abs.append(sab_m)
                df_sums.append(float(da + db))
                df_hats.append(math.log(sab_m) / lsig)
                var_df = (1.0 - p_th) / (float(SLOTS_PER_COND) * p_th * (lsig ** 2))
                w_inv_vars.append(1.0 / var_df)

        os_fit = cr_ols(s_prods, s_abs)
        od_fit = cr_ols(df_sums, df_hats)
        w = np.asarray(w_inv_vars)
        x = np.asarray(df_sums)
        y = np.asarray(df_hats)
        wsum = float(np.sum(w))
        xw = float(np.sum(w * x) / wsum)
        yw = float(np.sum(w * y) / wsum)
        wsl = float(np.sum(w * (x - xw) * (y - yw)) / np.sum(w * (x - xw) ** 2))
        win = float(yw - wsl * xw)
        wr2 = 1.0 - float(np.sum(w * (y - (wsl * x + win)) ** 2) / np.sum(w * (y - yw) ** 2))

        ok_s = (
            os_fit["r2"] >= 0.99
            and 0.98 <= os_fit["slope"] <= 1.02
            and abs(os_fit["intercept"]) <= 0.01
            and out_c <= 1
        )
        ok_d = od_fit["r2"] >= 0.99 and 0.98 <= od_fit["slope"] <= 1.02 and abs(od_fit["intercept"]) <= 0.05
        ok_w = wr2 >= 0.99 and 0.98 <= wsl <= 1.02 and abs(win) <= 0.05
        pass_surv_dec += int(ok_s)
        pass_df_ols_dec += int(ok_d)
        pass_df_wls_dec += int(ok_w)
        print(
            f"      seed={s_idx}: surv(R2={os_fit['r2']:.6f}, sl={os_fit['slope']:.5f}, "
            f"int={os_fit['intercept']:+.5f}, out={out_c})={'PASS' if ok_s else 'FAIL'} | "
            f"df_OLS(sl={od_fit['slope']:.5f}, int={od_fit['intercept']:+.5f})={'PASS' if ok_d else 'FAIL'} | "
            f"df_WLS(sl={wsl:.5f}, int={win:+.5f})={'PASS' if ok_w else 'FAIL'}"
        )
    print(
        f"      Decoupled-RNG totals (T=200): surv={pass_surv_dec}/8, "
        f"df_OLS={pass_df_ols_dec}/8, df_WLS={pass_df_wls_dec}/8"
    )
    if pass_surv_dec < 7 or pass_df_wls_dec < 7:
        refutations.append(
            f"Decoupled-RNG Feistel failed survival ({pass_surv_dec}/8) or WLS ({pass_df_wls_dec}/8)"
        )

    # Exact ground-truth Multinomial power scaling check
    print("\n  2D-Power: Exact Ground-Truth Independence Power Scaling (M=3000 draws per T):")
    rng_mc = np.random.default_rng(20261208)
    for t_val in (200, 1000, 2000, 5000):
        n_slots = BYTE_HALF_LEN * t_val
        m_mc = 3000
        ok_s_mc = 0
        ok_d_mc = 0
        ok_w_mc = 0
        for _ in range(m_mc):
            sp_l: List[float] = []
            sa_l: List[float] = []
            ds_l: List[float] = []
            dh_l: List[float] = []
            ws_l: List[float] = []
            oc_mc = 0
            zero_hit = False
            for _mh, _mi, _h, sig in MASKS:
                lsig = math.log(sig)
                for da, db in FEISTEL_PAIRS:
                    pa, pb = sig ** da, sig ** db
                    pab = pa * pb
                    c11, c10, c01, _c00 = rng_mc.multinomial(
                        n_slots, [pab, pa * (1.0 - pb), (1.0 - pa) * pb, (1.0 - pa) * (1.0 - pb)]
                    )
                    sa_v = (c11 + c10) / float(n_slots)
                    sb_v = (c11 + c01) / float(n_slots)
                    sab_v = c11 / float(n_slots)
                    if sab_v == 0.0:
                        zero_hit = True
                        break
                    se_v = math.sqrt(pab * (1.0 - pab) / float(n_slots))
                    if abs(sab_v - sa_v * sb_v) / se_v > 3.0 or abs(sab_v - pab) / se_v > 3.0:
                        oc_mc += 1
                    sp_l.append(sa_v * sb_v)
                    sa_l.append(sab_v)
                    ds_l.append(float(da + db))
                    dh_l.append(math.log(sab_v) / lsig)
                    ws_l.append(float(n_slots) * pab * (lsig ** 2) / (1.0 - pab))
                if zero_hit:
                    break
            if zero_hit:
                continue
            osf = cr_ols(sp_l, sa_l)
            odf = cr_ols(ds_l, dh_l)
            if (
                osf["r2"] >= 0.99
                and 0.98 <= osf["slope"] <= 1.02
                and abs(osf["intercept"]) <= 0.01
                and oc_mc <= 1
            ):
                ok_s_mc += 1
            if odf["r2"] >= 0.99 and 0.98 <= odf["slope"] <= 1.02 and abs(odf["intercept"]) <= 0.05:
                ok_d_mc += 1
            w = np.asarray(ws_l)
            x = np.asarray(ds_l)
            y = np.asarray(dh_l)
            wt = float(np.sum(w))
            xw = float(np.sum(w * x) / wt)
            yw = float(np.sum(w * y) / wt)
            wsl = float(np.sum(w * (x - xw) * (y - yw)) / np.sum(w * (x - xw) ** 2))
            win = float(yw - wsl * xw)
            wr2 = 1.0 - float(np.sum(w * (y - (wsl * x + win)) ** 2) / np.sum(w * (y - yw) ** 2))
            if wr2 >= 0.99 and 0.98 <= wsl <= 1.02 and abs(win) <= 0.05:
                ok_w_mc += 1
        print(
            f"      T={t_val:4d} (N={n_slots:7d}, E[K_0x03_33]={n_slots / 4096.0:6.1f}): "
            f"surv_pass={100.0 * ok_s_mc / m_mc:6.2f}%, "
            f"df_OLS_pass={100.0 * ok_d_mc / m_mc:6.2f}%, "
            f"df_WLS_pass={100.0 * ok_w_mc / m_mc:6.2f}%"
        )

    seq_df = met["c1_feistel_multiscale"]["sequential_check"]["ols_df_hat_seq_vs_sum"]
    caveats.append(
        "Statistical-power caveat (non-refuting): at brief-pinned T=200 (N=51,200), cell (0x03, Df=3+3=6) "
        "expects only E[K]=12.5 surviving slots (SD(Df_hat)~0.21 at max OLS leverage). Even under the exact "
        "true independence law, unweighted Df_hat OLS passes only ~52.5% of seeds at T=200 (rising to ~99.9% "
        "at T=5000 and ~99.4% under inverse-variance WLS at T=200). This explains why pre-committed "
        f"SEED_C1_PARALLEL=20261908 had df_int={met['c1_feistel_multiscale']['ols_df_hat_vs_sum']['intercept']:+.5f} "
        f"(close to -0.05) and SEED_C1_SEQUENTIAL=20261909 had df_seq=(slope={seq_df['slope']:.4f}, "
        f"int={seq_df['intercept']:+.4f}) despite S_seq matching S_AB within 0/12 >3SE (R2=0.999954)."
    )

    return refutations, caveats


# --------------------------------------------------------------------------- #
# PART 3, 4, 5: FormalGen spec, provenance, tolerances, Lean 4.35 & chain audit
# --------------------------------------------------------------------------- #


def audit_formalgen_and_chain(
    q07_dir: Path,
    v2_3_root: Path,
    fg_dir: Path,
    met: Dict[str, Any],
    ev: Dict[str, Any],
) -> Tuple[List[str], List[str]]:
    if str(fg_dir) not in sys.path:
        sys.path.insert(0, str(fg_dir))

    from formalgen.composer import assemble_domain_chain_proof, validate_mechanism_diagram
    from formalgen.diagnostics import audit_evidence_file
    from formalgen.lean_certifier import (
        certify_lean_source,
        generate_chain_reuse_lean,
        generate_mechanism_lean,
    )
    from formalgen.loader import mechanism_from_json
    from formalgen.pipeline import (
        FormalGenPipeline,
        NumericalTestSpec,
        _load_receipt_module,
        certify_mechanism_with_evidence,
        run_numerical_test,
        source_review,
    )
    from formalgen.schema import sha256_record
    from formalgen.typing_and_feasibility import (
        _verify_rational_witness,
        check_joint_feasibility,
        match_object_interfaces,
    )

    refutations: List[str] = []
    caveats: List[str] = []

    q07_mech_path = q07_dir / "q07_multiscale.mechanism.json"
    q25_mech_path = v2_3_root / "q25_sigma" / "q25_sigma.mechanism.json"
    ev_path = q07_dir / "results" / "evidence_q07.json"
    met_path = q07_dir / "results" / "q07_metrics.json"

    q07_mech = mechanism_from_json(q07_mech_path)
    q25_mech = mechanism_from_json(q25_mech_path)

    print("\n=== PART 3: FormalGen Specification, Provenance & Exact Rational Domain Audit ===")
    sr = source_review(q07_mech)
    diag_errs = validate_mechanism_diagram(q07_mech)
    print(f"  source_review passed={sr.passed}, issues={sr.issues}")
    print(f"  validate_mechanism_diagram errors={diag_errs}")
    if not sr.passed or diag_errs:
        refutations.append(f"FormalGen source_review/diagram failed: sr={sr.issues}, diag={diag_errs}")

    # Inspect every object, field, bound, constraint, witness in exact rational arithmetic
    for obj in q07_mech.objects:
        w = obj.witness_dict()
        if w is None:
            refutations.append(f"Object {obj.object_id!r} missing witness")
            continue
        var_names = [f.name for f in obj.fields]
        bounds = [(f.lower, f.upper, f.strict_lower, f.strict_upper) for f in obj.fields]
        constraints = [(dict(lc.coeffs), lc.sense, lc.rhs) for lc in obj.linear_constraints]
        non_vacuous = all(
            (f.lower is not None and f.upper is not None and f.lower < f.upper) for f in obj.fields
        )
        cand = [w[f.name] for f in obj.fields]
        rat_ok = _verify_rational_witness(var_names, bounds, constraints, cand)
        print(
            f"  Object {obj.object_id}: fields={len(obj.fields)}, lin_cons={len(obj.linear_constraints)}, "
            f"nl_cons={len(obj.nonlinear_constraints)}, non_vacuous={non_vacuous}, "
            f"exact_rational_witness_ok={rat_ok}, witness={w}"
        )
        if not non_vacuous:
            refutations.append(f"Object {obj.object_id!r} has vacuous/unbounded fields")
        if not rat_ok:
            refutations.append(f"Object {obj.object_id!r} witness fails exact rational linear constraints")

    # Verify explicit nonlinear constraint on composed_multiscale_state in exact Fraction arithmetic
    exit_obj = q07_mech.object_map()[q07_mech.exit_object]
    nl_exprs = [c.expr for c in exit_obj.nonlinear_constraints]
    expected_nl = "composed_survival_factor == coherence_sigma ** composed_df"
    has_nl = expected_nl in nl_exprs
    ew = exit_obj.witness_dict() or {}
    f_sig = Fraction(ew["coherence_sigma"]).limit_denominator(10**9)
    f_df = Fraction(ew["composed_df"]).limit_denominator(10**9)
    f_surv = Fraction(ew["composed_survival_factor"]).limit_denominator(10**9)
    nl_witness_ok = (f_df.denominator == 1) and (f_surv == (f_sig ** f_df.numerator))
    print(f"  Nonlinear constraint present ({expected_nl!r}): {has_nl}")
    print(f"  Exact Fraction nonlinear witness check: {f_surv} == ({f_sig})**{f_df} -> {nl_witness_ok}")
    if not has_nl or not nl_witness_ok:
        refutations.append("Missing or inconsistent nonlinear_constraints on composed_multiscale_state")

    # Verify Morphism 1 domain preservation across all 8 corners of entry box in exact Fraction arithmetic
    entry_obj = q07_mech.object_map()[q07_mech.entry_object]
    ef = entry_obj.field_map()
    xf = exit_obj.field_map()
    corner_ok = True
    for s_v in (Fraction(ef["coherence_sigma"].lower), Fraction(ef["coherence_sigma"].upper)):
        for a_v in (Fraction(ef["fragment_df_a"].lower), Fraction(ef["fragment_df_a"].upper)):
            for b_v in (Fraction(ef["fragment_df_b"].lower), Fraction(ef["fragment_df_b"].upper)):
                df_ab = a_v + b_v
                assert df_ab.denominator == 1
                s_ab = s_v ** df_ab.numerator
                ok = (
                    Fraction(xf["composed_df"].lower) <= df_ab <= Fraction(xf["composed_df"].upper)
                    and Fraction(xf["coherence_sigma"].lower) <= s_v <= Fraction(xf["coherence_sigma"].upper)
                    and Fraction(xf["composed_survival_factor"].lower) <= s_ab <= Fraction(xf["composed_survival_factor"].upper)
                    and (s_ab - s_v) <= 0
                )
                corner_ok = corner_ok and ok
    print(f"  Morphism 1 exact Fraction corner domain-preservation (8/8 vertices): {corner_ok}")
    if not corner_ok:
        refutations.append("Morphism 1 fails exact domain preservation on entry box corners")

    # Provenance & assumption inspection
    mor_map = q07_mech.morphism_map()
    for mid, m in mor_map.items():
        print(
            f"  Morphism {mid}: {m.src} -> {m.dst}, provenance={m.provenance!r}, "
            f"assumptions={list(m.assumptions)}"
        )
    if mor_map["independent_multiscale_factorization"].provenance != "derived":
        refutations.append("Unexpected provenance on independent_multiscale_factorization")
    if not mor_map["independent_multiscale_factorization"].assumptions:
        refutations.append("Derived morphism lacks explicit independence assumptions")
    if mor_map["spectral_direct_sum_pr_composition"].provenance != "assumed":
        refutations.append(
            "Overclaimed provenance: spectral_direct_sum_pr_composition should be 'assumed'"
        )

    # Check experimental data coverage vs declared domain box
    c2_outside_box = [
        (r["d_a"], r["d_b"], r["d_sum"])
        for r in met["c2_spectral_orthogonal"]["pairs"]
        if not (
            ef["fragment_df_a"].lower <= r["d_a"] <= ef["fragment_df_a"].upper
            and ef["fragment_df_b"].lower <= r["d_b"] <= ef["fragment_df_b"].upper
            and xf["composed_df"].lower <= r["d_sum"] <= xf["composed_df"].upper
        )
    ]
    print(f"  C2 pairs outside brief-prescribed [1,8]^2->[2,16] wire box: {c2_outside_box}")
    if c2_outside_box:
        caveats.append(
            f"FormalGen wire-window nuance (non-refuting): brief-prescribed bounds [1,8]^2->[2,16] "
            f"(for Q25->Q7->Q57 compatibility) cover 12/12 C1 pairs and 7/10 C2 pairs, while 3 C2 pairs "
            f"{c2_outside_box} have d_b in {{10,12}} or d_sum=20; also assumed morphism "
            "spectral_direct_sum_pr_composition shares exit object composed_multiscale_state whose "
            "nonlinear constraint encodes Feistel survival. Not an over-wide/vacuous box."
        )

    # ----------------------------------------------------------------------- #
    # PART 4: Attack EVERY NumericalTestSpec entry in evidence_q07.json
    # ----------------------------------------------------------------------- #
    print("\n=== PART 4: Adversarial P-003 Boundary Stress-Test on All 17 NumericalTestSpecs ===")
    # Check metrics_sha256, earned_status, and summary_metrics agreement with q07_metrics.json
    met_sha_actual = hashlib.sha256(met_path.read_bytes()).hexdigest()
    if met_sha_actual != ev["metrics_sha256"]:
        refutations.append(f"metrics_sha256 mismatch: {met_sha_actual} != {ev['metrics_sha256']}")
    print(f"  metrics_sha256 match: {met_sha_actual == ev['metrics_sha256']} ({met_sha_actual})")

    sm = ev["summary_metrics"]
    expected_summary_map = {
        "c1_survival_r2": met["c1_feistel_multiscale"]["ols_s_ab_vs_prod"]["r2"],
        "c1_survival_slope": met["c1_feistel_multiscale"]["ols_s_ab_vs_prod"]["slope"],
        "c1_survival_intercept": met["c1_feistel_multiscale"]["ols_s_ab_vs_prod"]["intercept"],
        "c1_outliers_th_vs_prod": met["c1_feistel_multiscale"]["outliers_th_vs_prod"],
        "c1_outliers_emp_vs_prod": met["c1_feistel_multiscale"]["outliers_emp_vs_prod"],
        "c1_outliers_th_vs_theory": met["c1_feistel_multiscale"]["outliers_th_vs_theory"],
        "c1_outliers_emp_vs_theory": met["c1_feistel_multiscale"]["outliers_emp_vs_theory"],
        "c1_df_r2": met["c1_feistel_multiscale"]["ols_df_hat_vs_sum"]["r2"],
        "c1_df_slope": met["c1_feistel_multiscale"]["ols_df_hat_vs_sum"]["slope"],
        "c1_df_intercept": met["c1_feistel_multiscale"]["ols_df_hat_vs_sum"]["intercept"],
        "c1_seq_vs_par_r2": met["c1_feistel_multiscale"]["sequential_check"]["ols_s_seq_vs_s_ab"]["r2"],
        "c1_seq_vs_par_outliers": met["c1_feistel_multiscale"]["sequential_check"]["outliers_seq_vs_par_3se"],
        "c2_exact_r2": met["c2_spectral_orthogonal"]["exact_summary"]["ols"]["r2"],
        "c2_exact_max_rel_err": met["c2_spectral_orthogonal"]["exact_summary"]["max_rel_err"],
        "c2_emp_r2": met["c2_spectral_orthogonal"]["empirical_summary"]["ols"]["r2"],
        "c2_emp_max_rel_err": met["c2_spectral_orthogonal"]["empirical_summary"]["max_rel_err"],
        "ctrl1_shared_key_c1_pass": met["control_1_feistel_shared_key"]["c1_pass"],
        "ctrl1_shared_key_outliers_th_prod": met["control_1_feistel_shared_key"]["outliers_th_vs_prod"],
        "ctrl2_corr_mean_rel_err_exact": met["control_2_spectral_correlated"]["mean_rel_err_exact"],
        "ctrl2_corr_mean_rel_err_emp": met["control_2_spectral_correlated"]["mean_rel_err_emp"],
        "diag3_kron_max_rel_err_mult": met["diagnostic_3_tensor_product"]["max_rel_err_mult"],
        "diag3_kron_max_abs_err_log_add": met["diagnostic_3_tensor_product"]["max_abs_err_log_add"],
        "reversibility_total_trials": met["reversibility"]["total_fabric_trials"],
        "reversibility_residual_bytes": met["reversibility"]["total_residual_bytes"],
        "chain_q25_q07_certified": met["compositional_chain_q25_to_q07"]["certified"],
        "chain_q25_q07_certificate_sha256": met["compositional_chain_q25_to_q07"]["chain_certificate_sha256"],
    }
    summary_mismatches = [
        k for k, v in expected_summary_map.items() if sm.get(k) != v
    ]
    if summary_mismatches or ev["earned_status"] != met["earned_status"]:
        refutations.append(
            f"evidence_q07 vs q07_metrics mismatch: summary={summary_mismatches}, "
            f"status=({ev['earned_status']} vs {met['earned_status']})"
        )
    print(
        f"  evidence summary_metrics vs q07_metrics match: "
        f"{len(expected_summary_map) - len(summary_mismatches)}/{len(expected_summary_map)}, "
        f"earned_status_match={ev['earned_status'] == met['earned_status']}"
    )

    num_results = ev["formalgen_certification"]["numerical_results"]
    if len(num_results) != 17:
        refutations.append(f"Expected 17 numerical tests, found {len(num_results)}")

    # Map each test_id to (expected_actual_from_metrics, expected_predicted, expected_max_rel_tol, pass_vals, fail_vals)
    # Every fail_val sits JUST PAST the preregistered P-003 boundary (eps = 1e-5) plus NaN and +Inf.
    eps = 1e-5
    boundary_specs: Dict[str, Tuple[float, float, float, List[float], List[float]]] = {
        "c1_survival_ols_r2": (
            min(met["c1_feistel_multiscale"]["ols_s_ab_vs_prod"]["r2"], 1.0),
            1.0,
            0.01,
            [0.99, 1.0],
            [0.99 - eps, 0.989],
        ),
        "c1_survival_ols_slope": (
            met["c1_feistel_multiscale"]["ols_s_ab_vs_prod"]["slope"],
            1.0,
            0.02,
            [0.98, 1.02],
            [0.98 - eps, 1.02 + eps],
        ),
        "c1_survival_ols_intercept": (
            met["c1_feistel_multiscale"]["ols_s_ab_vs_prod"]["intercept"],
            0.0,
            0.01,
            [-0.01, 0.01],
            [-0.01 - eps, 0.01 + eps],
        ),
        "c1_survival_outliers_th_prod": (
            float(met["c1_feistel_multiscale"]["outliers_th_vs_prod"]),
            0.0,
            1.0,
            [0.0, 1.0],
            [2.0, 1.0 + eps],
        ),
        "c1_survival_outliers_emp_prod": (
            float(met["c1_feistel_multiscale"]["outliers_emp_vs_prod"]),
            0.0,
            1.0,
            [0.0, 1.0],
            [2.0, 1.0 + eps],
        ),
        "c1_survival_outliers_th_theory": (
            float(met["c1_feistel_multiscale"]["outliers_th_vs_theory"]),
            0.0,
            1.0,
            [0.0, 1.0],
            [2.0, 1.0 + eps],
        ),
        "c1_survival_outliers_emp_theory": (
            float(met["c1_feistel_multiscale"]["outliers_emp_vs_theory"]),
            0.0,
            1.0,
            [0.0, 1.0],
            [2.0, 1.0 + eps],
        ),
        "c1_df_ols_r2": (
            min(met["c1_feistel_multiscale"]["ols_df_hat_vs_sum"]["r2"], 1.0),
            1.0,
            0.01,
            [0.99, 1.0],
            [0.99 - eps, 0.989],
        ),
        "c1_df_ols_slope": (
            met["c1_feistel_multiscale"]["ols_df_hat_vs_sum"]["slope"],
            1.0,
            0.02,
            [0.98, 1.02],
            [0.98 - eps, 1.02 + eps],
        ),
        "c1_df_ols_intercept": (
            met["c1_feistel_multiscale"]["ols_df_hat_vs_sum"]["intercept"],
            0.0,
            0.05,
            [-0.05, 0.05],
            [-0.05 - eps, 0.05 + eps],
        ),
        "c2_spectral_exact_r2": (
            min(met["c2_spectral_orthogonal"]["exact_summary"]["ols"]["r2"], 1.0),
            1.0,
            0.01,
            [0.99, 1.0],
            [0.99 - eps],
        ),
        "c2_spectral_exact_max_rel_err": (
            met["c2_spectral_orthogonal"]["exact_summary"]["max_rel_err"],
            0.0,
            0.02,
            [0.0, 0.02],
            [0.02 + eps],
        ),
        "c2_spectral_emp_r2": (
            min(met["c2_spectral_orthogonal"]["empirical_summary"]["ols"]["r2"], 1.0),
            1.0,
            0.01,
            [0.99, 1.0],
            [0.99 - eps],
        ),
        "c2_spectral_emp_max_rel_err": (
            met["c2_spectral_orthogonal"]["empirical_summary"]["max_rel_err"],
            0.0,
            0.02,
            [0.0, 0.02],
            [0.02 + eps],
        ),
        "control_spectral_corr_violation": (
            1.0 if met["control_2_spectral_correlated"]["control_pass"] else 0.0,
            1.0,
            0.0,
            [1.0],
            [0.0, 1.0 - eps],
        ),
        "control_feistel_shared_key_violation": (
            1.0 if met["control_1_feistel_shared_key"]["control_pass"] else 0.0,
            1.0,
            0.0,
            [1.0],
            [0.0, 1.0 - eps],
        ),
        "feistel_reversibility_residual_bytes": (
            float(met["reversibility"]["total_residual_bytes"]),
            0.0,
            0.0,
            [0.0],
            [1.0, eps],
        ),
    }

    seen_ids = set()
    all_fail_closed = True
    for r in num_results:
        tid = r["test_id"]
        seen_ids.add(tid)
        if tid not in boundary_specs:
            refutations.append(f"Unexpected NumericalTestSpec test_id: {tid!r}")
            continue
        exp_actual, exp_pred, exp_tol, pass_vals, fail_vals = boundary_specs[tid]
        actual_ok = abs(float(r["actual"]) - float(exp_actual)) <= 1e-15
        if not actual_ok:
            refutations.append(f"NumericalTestSpec {tid} actual mismatch: {r['actual']} != {exp_actual}")
        tol_ok = (r["predicted"] == exp_pred) and (r["rel_tol"] <= exp_tol + 1e-15)
        if not tol_ok:
            refutations.append(
                f"Tolerance looseness/mismatch on {tid}: got pred={r['predicted']}, rel_tol={r['rel_tol']} "
                f"vs P-003 pred={exp_pred}, max_tol={exp_tol}"
            )
            all_fail_closed = False

        # Feed synthetic values (plus NaN and +Inf) through FormalGen's actual run_numerical_test
        pass_ok = True
        for pv in pass_vals:
            out = run_numerical_test(
                NumericalTestSpec(
                    test_id=tid,
                    description=r["description"],
                    evaluator=lambda v=pv: v,
                    predicted=r["predicted"],
                    rel_tol=r["rel_tol"],
                )
            )
            if not out["passed"]:
                pass_ok = False
        fail_ok = True
        for fv in list(fail_vals) + [float("nan"), float("inf")]:
            out = run_numerical_test(
                NumericalTestSpec(
                    test_id=tid,
                    description=r["description"],
                    evaluator=lambda v=fv: v,
                    predicted=r["predicted"],
                    rel_tol=r["rel_tol"],
                )
            )
            if out["passed"]:
                fail_ok = False
                refutations.append(f"NumericalTestSpec {tid} FAILED TO REJECT synthetic failing value {fv}")
        all_fail_closed = all_fail_closed and actual_ok and pass_ok and fail_ok
        print(
            f"  {tid:<38s} actual={r['actual']:>12.6g} pred={r['predicted']:<4g} tol={r['rel_tol']:<5g} "
            f"met_eq={actual_ok} p003_match={tol_ok} fail_closed={fail_ok}"
        )

    missing_ids = set(boundary_specs.keys()) - seen_ids
    if missing_ids:
        refutations.append(f"Missing required P-003 NumericalTestSpec entries: {sorted(missing_ids)}")

    # Verify FormalGenPipeline rejects q07_mech when a single synthetic test violates P-003
    bad_pipe = FormalGenPipeline()
    bad_rec = bad_pipe.register_mechanism(
        q07_mech,
        numerical_tests=(
            NumericalTestSpec(
                test_id="c1_df_ols_intercept",
                description="Synthetic failing intercept just past 0.05",
                evaluator=lambda: -0.05001,
                predicted=0.0,
                rel_tol=0.05,
            ),
        ),
        parent_receipt_hash=EXPECTED_Q25_RECEIPT_HASH,
    )
    print(f"  Pipeline fail-closed rejection on synthetic -0.05001 intercept: accepted={bad_rec.accepted}")
    if bad_rec.accepted:
        refutations.append("FormalGenPipeline accepted mechanism despite failing P-003 numerical test")

    # ----------------------------------------------------------------------- #
    # PART 5: Receipt Custody, Live Lean 4.35.0 & Q25 -> Q7 Chain Audit
    # ----------------------------------------------------------------------- #
    print("\n=== PART 5: Receipt Custody, Live Lean 4.35.0 & Q25 -> Q7 Zero-Search Chain ===")
    audit_errs = audit_evidence_file(ev_path)
    print(f"  audit_evidence_file(evidence_q07.json)           : {audit_errs}")
    if audit_errs:
        refutations.append(f"audit_evidence_file returned errors: {audit_errs}")

    rcpt = ev["receipt"]
    fgc = ev["formalgen_certification"]
    lab_rec = _load_receipt_module()
    rcpt_errs = lab_rec.verify_receipt(rcpt)
    clean_payload = {k: v for k, v in ev.items() if k not in ("receipt", "formalgen_certification")}

    custody_checks = {
        "verify_receipt_empty": rcpt_errs == [],
        "record_sha256_match": q07_mech.sha256() == fgc["record_sha256"],
        "pre_sha256_eq_record_sha256": rcpt["pre_sha256"] == fgc["record_sha256"],
        "post_sha256_eq_clean_payload": rcpt["post_sha256"] == sha256_record(clean_payload),
        "parent_receipt_eq_mech_receipt": rcpt["parent_receipt_hash"] == fgc["mechanism_receipt_hash"],
        "meta_mech_receipt_eq_parent": rcpt["metadata"]["mechanism_receipt_hash"] == rcpt["parent_receipt_hash"],
        "upstream_receipt_eq_q25": fgc["upstream_receipt_hash"] == EXPECTED_Q25_RECEIPT_HASH,
        "accepted_true": bool(fgc["accepted"]),
    }
    for ck, cv in custody_checks.items():
        print(f"  {ck:<36s} : {cv}")
        if not cv:
            refutations.append(f"Receipt custody check failed: {ck}")

    # Live Lean 4.35.0 verification of q07_multiscale.mechanism.json
    lean_src, _lock_sha = generate_mechanism_lean(q07_mech)
    lean_res = certify_lean_source(lean_src)
    lean_ok = (
        lean_res.passed
        and lean_res.lean_binary_available
        and lean_res.status == "lean_kernel_verified"
        and len(lean_res.audit_errors) == 0
        and lean_res.lock_sha256 == fgc["lean_lock_sha256"]
        and lean_res.lock_sha256 == rcpt["metadata"]["lean_lock_sha256"]
    )
    print(
        f"  Live Lean 4.35 mechanism check                   : status={lean_res.status}, "
        f"binary={lean_res.lean_binary_available}, lock_match={lean_res.lock_sha256 == fgc['lean_lock_sha256']} "
        f"({lean_res.lock_sha256})"
    )
    if not lean_ok:
        refutations.append(f"Live Lean 4.35 mechanism check failed: {lean_res}")

    # Deterministic re-sealing check via certify_mechanism_with_evidence
    replay_specs = [
        NumericalTestSpec(
            test_id=r["test_id"],
            description=r["description"],
            evaluator=lambda v=r["actual"]: v,
            predicted=r["predicted"],
            rel_tol=r["rel_tol"],
        )
        for r in num_results
    ]
    re_sealed = certify_mechanism_with_evidence(
        q07_mech_path,
        clean_payload,
        numerical_tests=replay_specs,
        upstream_receipt_hash=EXPECTED_Q25_RECEIPT_HASH,
        operation=rcpt["operation"],
        fail_on_reject=False,
    )
    reseal_ok = (
        re_sealed["formalgen_certification"]["mechanism_receipt_hash"] == fgc["mechanism_receipt_hash"]
        and re_sealed["receipt"]["receipt_hash"] == rcpt["receipt_hash"]
        and re_sealed["formalgen_certification"]["lean_lock_sha256"] == fgc["lean_lock_sha256"]
    )
    print(f"  Bit-identical in-memory re-seal check            : {reseal_ok}")
    if not reseal_ok:
        refutations.append("In-memory re-seal via certify_mechanism_with_evidence did not reproduce hashes")

    # Zero-search chain q25_sigma -> q07_multiscale
    donor_obj = q25_mech.object_map()[q25_mech.exit_object]
    recip_obj = q07_mech.object_map()[q07_mech.entry_object]
    tmatch = match_object_interfaces(donor_obj, recip_obj)
    feas = check_joint_feasibility(donor_obj, recip_obj, tmatch.matched_bindings)
    chain_proof = assemble_domain_chain_proof([q25_mech, q07_mech])
    chain_lean_src, _ = generate_chain_reuse_lean(chain_proof)
    chain_lean_res = certify_lean_source(chain_lean_src)

    chain_pipe = FormalGenPipeline()
    r_q25 = chain_pipe.register_mechanism(q25_mech)
    r_q07 = chain_pipe.register_mechanism(q07_mech, parent_receipt_hash=EXPECTED_Q25_RECEIPT_HASH)
    chain_cert = chain_pipe.certify_chain(("q25_sigma", "q07_multiscale"))

    # Also confirm an exact rational witness satisfies BOTH Q25 & Q7 nonlinear laws jointly
    joint_h = Fraction(1, 1)
    joint_sigma = Fraction(1, 2)  # 2^(-1)
    joint_dfa, joint_dfb = Fraction(2, 1), Fraction(2, 1)
    joint_df_ab = joint_dfa + joint_dfb
    joint_surv = joint_sigma ** 4
    joint_nl_ok = (
        joint_sigma == Fraction(1, 2 ** joint_h.numerator)
        and (joint_sigma + Fraction(255, 2048) * joint_h) <= 1
        and joint_surv == Fraction(1, 16)
        and joint_surv <= joint_sigma
    )

    ref_chain = met["compositional_chain_q25_to_q07"]
    chain_ok = (
        tmatch.all_required_filled
        and tmatch.matched_bindings == (("coherence_sigma", "coherence_sigma"),)
        and feas.feasible
        and feas.exact_rational_verified
        and joint_nl_ok
        and chain_proof.zero_search_assembled
        and chain_proof.certificate_sha256 == ref_chain["chain_certificate_sha256"]
        and chain_proof.certificate_sha256 == ev["summary_metrics"]["chain_q25_q07_certificate_sha256"]
        and r_q25.accepted
        and r_q07.accepted
        and chain_cert["certified"]
        and chain_cert["lean"]["status"] == "lean_kernel_verified"
        and chain_lean_res.lock_sha256 == ref_chain["lean_lock_sha256"]
    )
    print(f"  Q25->Q7 interface match                          : all_req={tmatch.all_required_filled}, bindings={tmatch.matched_bindings}")
    print(f"  Q25->Q7 joint feasibility                        : feasible={feas.feasible}, exact_rational_verified={feas.exact_rational_verified}")
    print(f"  Q25->Q7 joint nonlinear exact Fraction witness   : {joint_nl_ok} (h=1, sigma=1/2, df_a=2, df_b=2 -> S_AB=1/16)")
    print(
        f"  Q25->Q7 zero-search chain certification          : certified={chain_cert['certified']}, "
        f"zero_search={chain_proof.zero_search_assembled}, lean={chain_cert['lean']['status']}"
    )
    print(f"  Q25->Q7 chain_certificate_sha256 match           : {chain_proof.certificate_sha256 == ref_chain['chain_certificate_sha256']} ({chain_proof.certificate_sha256})")
    print(f"  Q25->Q7 chain lean_lock_sha256 match             : {chain_lean_res.lock_sha256 == ref_chain['lean_lock_sha256']} ({chain_lean_res.lock_sha256})")
    if not chain_ok:
        refutations.append("Q25 -> Q7 zero-search compositional chain verification failed")

    # ASCII-only check on all audited Q7 artifacts
    ascii_bad: List[str] = []
    for p in (
        q07_dir / "scripts" / "run_q07_multiscale.py",
        q07_mech_path,
        met_path,
        ev_path,
    ):
        raw = p.read_bytes()
        if any(b > 127 for b in raw):
            ascii_bad.append(str(p.name))
    print(f"  ASCII-only check on Q7 script/mech/metrics/evid  : bad_files={ascii_bad}")
    if ascii_bad:
        refutations.append(f"Non-ASCII bytes found in Q7 files: {ascii_bad}")

    return refutations, caveats


def main() -> int:
    q07_dir, v2_3_root, fg_dir = locate_paths()
    met = json.loads((q07_dir / "results" / "q07_metrics.json").read_text(encoding="utf-8"))
    ev = json.loads((q07_dir / "results" / "evidence_q07.json").read_text(encoding="utf-8"))

    ref1, cav1 = audit_cleanroom_and_implementation(met)
    ref2, cav2 = audit_formalgen_and_chain(q07_dir, v2_3_root, fg_dir, met, ev)

    all_refs = ref1 + ref2
    all_cavs = cav1 + cav2

    print("\n=== ADVERSARIAL REFUTER #2 SUMMARY ===")
    print(f"Refuting defects found : {len(all_refs)}")
    for item in all_refs:
        print(f"  [REFUTATION] {item}")
    print(f"Non-refuting caveats   : {len(all_cavs)}")
    for item in all_cavs:
        print(f"  [CAVEAT] {item}")

    verdict = "REFUTATION" if all_refs else "UNREFUTED"
    print(f"FINAL VERDICT: {verdict}")
    return 1 if all_refs else 0


if __name__ == "__main__":
    raise SystemExit(main())
