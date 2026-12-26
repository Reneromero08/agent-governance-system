#!/usr/bin/env python
"""Q51 (P-013) independent verifier: C2 on frozen Qwen2.5-7B-Instruct.

Strict 7-bit ASCII. Pure NumPy/SciPy in parent (safe fork for chunked BLAS
workers with OPENBLAS_NUM_THREADS=1). BF16 decoding verified against
torch.bfloat16 in a clean isolated subprocess before running.
Full 3584D ambient space, N = 50,000 regular tokens (25,000 / 25,000 split),
zero dimension truncation.
"""

import json
import math
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


MODEL_DIR = Path("LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model")
META_PATH = MODEL_DIR / "qwen7b_catos_meta.json"
BIN_PATH = MODEL_DIR / "qwen7b_catos_packed.bin"
OUT_PATH = Path(
    "THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/results/q51_c2_metrics.json"
)

N_REGULAR_MAX = 151643
N_TOTAL = 50000
N_HALF = 25000
N_SHUF = 100
N_SHUF_EXACT_NUC = 5
N_HAAR = 20
N_WORKERS = 10
CHUNK_ROWS = 2500

SEED_SAMPLE = 2026122602
SEED_SHUF = 2026122620
SEED_HAAR = 2026122630
SEED_POS = 2026122640

# Shared read-only globals for forked worker processes (copy-on-write)
_G_EB = None
_G_LB = None
_G_KA = None
_G_SA = None
_G_JA = None
_G_KB = None
_G_SB = None
_G_NORM_KA = None
_G_NORM_SA = None
_G_NUC_KB = None
_G_DIM = None
_G_SVD_MATS = None


def bf16_to_f64(u16_arr):
    """Exact little-endian uint16 BF16 -> float64 bit shift."""
    return (u16_arr.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def verify_bf16_against_torch(bin_path, embed_off, lm_off, vocab, d_model):
    """Run torch.bfloat16 cross-check in a fresh subprocess (never import torch before fork)."""
    sample_rows = [0, 1, 100, 1000, 12345, 50000, 100000, 151642]
    code = (
        "import json, numpy as np, torch\n"
        f"bin_path = {str(bin_path)!r}\n"
        f"rows = {sample_rows!r}\n"
        f"vocab, d = {vocab}, {d_model}\n"
        f"offs = {{'embed_tokens': {embed_off}, 'lm_head': {lm_off}}}\n"
        "out = {}\n"
        "for name, off in offs.items():\n"
        "    mm = np.memmap(bin_path, dtype='<u2', mode='r', offset=off, shape=(vocab, d))\n"
        "    u16 = np.array(mm[rows], copy=True)\n"
        "    f_shift = (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)\n"
        "    t_bf16 = torch.from_numpy(u16.view(np.int16)).view(torch.bfloat16)\n"
        "    f_torch = t_bf16.to(torch.float64).numpy()\n"
        "    diff = np.abs(f_shift - f_torch)\n"
        "    out[name] = {\n"
        "        'n_rows': len(rows),\n"
        "        'max_abs_diff': float(np.max(diff)),\n"
        "        'nan_count': int(np.sum(~np.isfinite(f_shift))),\n"
        "        'bit_exact': bool(np.array_equal(f_shift, f_torch)),\n"
        "    }\n"
        "print(json.dumps(out))\n"
    )
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    res = json.loads(proc.stdout.strip())
    for k, v in res.items():
        if not v["bit_exact"] or v["max_abs_diff"] != 0.0 or v["nan_count"] != 0:
            raise RuntimeError(f"BF16 check failed for {k}: {v}")
    return res


def spectral_metrics_from_eigvals(ev):
    """Compute DF-EMB-01, SIGMA-EMB-01, NABLA_S-EMB-01 from nonnegative eigenvalues."""
    ev = np.asarray(ev, dtype=np.float64)
    ev_max = float(np.max(ev)) if ev.size else 0.0
    pos = ev[ev > 1e-30 * ev_max] if ev_max > 0.0 else np.array([], dtype=np.float64)
    if pos.size == 0:
        return {
            "df_emb_01": 0.0,
            "sigma_emb_01": 0.0,
            "nabla_s_emb_01": 0.0,
            "n_pos_ev": 0,
            "identity_err": 0.0,
        }
    p = pos / np.sum(pos)
    sigma = float(np.sum(p * p))
    df = float(1.0 / sigma)
    nabla_s = float(-np.sum(p * np.log(p)))
    return {
        "df_emb_01": df,
        "sigma_emb_01": sigma,
        "nabla_s_emb_01": nabla_s,
        "n_pos_ev": int(pos.size),
        "identity_err": float(abs(sigma - 1.0 / df)),
    }


def matrix_cov_spectral_stats(X, name):
    """Compute exact covariance eigenvalues ev of (X^T X) / N and verify full rank."""
    n, d = X.shape
    G = (X.T @ X) / float(n)
    G = 0.5 * (G + G.T)
    ev = np.linalg.eigvalsh(G)
    ev = np.sort(ev)[::-1]
    ev_max = float(ev[0])
    ev_min = float(ev[-1])
    method = "eigvalsh_gram"
    if ev_min <= 1e-10 * ev_max:
        s = np.linalg.svd(X, compute_uv=False) / math.sqrt(float(n))
        ev = s * s
        ev_max = float(ev[0])
        ev_min = float(ev[-1])
        method = "svd_direct"
    rank_tol = 1e-12 * ev_max
    rank = int(np.sum(ev > rank_tol))
    cond = float(math.sqrt(ev_max / max(ev_min, 1e-300)))
    spec = spectral_metrics_from_eigvals(np.maximum(ev, 0.0))
    return {
        "name": name,
        "shape": [int(n), int(d)],
        "method": method,
        "rank": rank,
        "full_rank": bool(rank == d),
        "ev_max": ev_max,
        "ev_min": ev_min,
        "cond_num": cond,
        "df_emb_01": spec["df_emb_01"],
        "sigma_emb_01": spec["sigma_emb_01"],
        "nabla_s_emb_01": spec["nabla_s_emb_01"],
        "identity_err": spec["identity_err"],
    }


def sv_concentration_stats(s):
    """Check if skew matrix K is full-rank or outlier-mode dominated."""
    s = np.asarray(s, dtype=np.float64)
    s_max = float(s[0])
    rank = int(np.sum(s > 1e-10 * s_max))
    ev = s * s
    ev_sum = float(np.sum(ev))
    nuc = float(np.sum(s))
    ks = [2, 10, 20, 50, 100, 200, 500, 1000, 2000, len(s)]
    topk_energy = {}
    topk_nuc = {}
    for k in ks:
        if k <= len(s):
            topk_energy[str(k)] = float(np.sum(ev[:k]) / ev_sum)
            topk_nuc[str(k)] = float(np.sum(s[:k]) / nuc)
    pair_diffs = np.abs(s[0::2] - s[1::2]) / s_max
    spec = spectral_metrics_from_eigvals(ev)
    return {
        "dim": int(len(s)),
        "rank_gt_1e10": rank,
        "full_rank": bool(rank == len(s)),
        "nuclear_norm": nuc,
        "frob_norm": float(math.sqrt(ev_sum)),
        "cond_num": float(s_max / max(float(s[-1]), 1e-300)),
        "max_pair_rel_diff": float(np.max(pair_diffs)),
        "top20_sv": [float(x) for x in s[:20]],
        "bottom5_sv": [float(x) for x in s[-5:]],
        "topk_energy_frac": topk_energy,
        "topk_nuclear_frac": topk_nuc,
        "df_emb_01": spec["df_emb_01"],
        "sigma_emb_01": spec["sigma_emb_01"],
        "nabla_s_emb_01": spec["nabla_s_emb_01"],
        "identity_err": spec["identity_err"],
    }


def preprocess_rows(raw):
    """Row L2-normalize then column-center in float64."""
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    if np.any(norms <= 0.0) or not np.all(np.isfinite(norms)):
        raise ValueError("Invalid row norm detected during normalization")
    X = raw / norms
    X -= np.mean(X, axis=0, keepdims=True)
    return X


def polar_J_from_svd(U, Vt, name):
    """Form polar almost-complex operator J = U @ Vt and verify J^T=-J, J^2=-I."""
    d = U.shape[0]
    J = U @ Vt
    sqrt_d = math.sqrt(float(d))
    skew_err = float(np.linalg.norm(J + J.T, "fro") / sqrt_d)
    sq_err = float(np.linalg.norm(J @ J + np.eye(d), "fro") / sqrt_d)
    ortho_err = float(np.linalg.norm(J.T @ J - np.eye(d), "fro") / sqrt_d)
    return J, {
        "name": name,
        "skew_err_fro_over_sqrtd": skew_err,
        "sq_err_fro_over_sqrtd": sq_err,
        "ortho_err_fro_over_sqrtd": ortho_err,
    }


def _svd_worker(key):
    M = _G_SVD_MATS[key]
    U, s, Vt = np.linalg.svd(M, full_matrices=True)
    return key, U, s, Vt


def _shuf_worker(args):
    trial_idx, seed_int = args
    rng = np.random.default_rng(seed_int)
    n = _G_EB.shape[0]
    d = _G_EB.shape[1]
    perm = rng.permutation(n)
    C_s = np.zeros((d, d), dtype=np.float64)
    for start in range(0, n, CHUNK_ROWS):
        end = min(start + CHUNK_ROWS, n)
        C_s += _G_EB[start:end].T @ _G_LB[perm[start:end]]
    C_s /= float(n)
    K_s = 0.5 * (C_s - C_s.T)
    S_s = 0.5 * (C_s + C_s.T)
    norm_Ks = float(np.linalg.norm(K_s, "fro"))
    norm_Ss = float(np.linalg.norm(S_s, "fro"))
    norm_Cs = float(np.linalg.norm(C_s, "fro"))
    cos_K = float(np.sum(_G_KA * K_s) / (_G_NORM_KA * norm_Ks))
    cos_S = float(np.sum(_G_SA * S_s) / (_G_NORM_SA * norm_Ss))
    tr_J = float(np.sum(_G_JA * K_s))
    alpha_denom_KB = float(tr_J / _G_NUC_KB)
    f_skew_s = float((norm_Ks * norm_Ks) / (norm_Cs * norm_Cs))
    nuc_ratio = None
    alpha_exact_nuc = None
    if trial_idx < N_SHUF_EXACT_NUC:
        s_shuf = np.linalg.svd(K_s, compute_uv=False)
        nuc_s = float(np.sum(s_shuf))
        nuc_ratio = float(nuc_s / _G_NUC_KB)
        alpha_exact_nuc = float(tr_J / nuc_s)
    return {
        "trial": int(trial_idx),
        "cos_K": cos_K,
        "cos_S": cos_S,
        "alpha_denom_KB": alpha_denom_KB,
        "f_skew": f_skew_s,
        "frob_K_ratio": float(norm_Ks / float(np.linalg.norm(_G_KB, "fro"))),
        "nuc_ratio": nuc_ratio,
        "alpha_exact_nuc": alpha_exact_nuc,
    }


def _haar_J_from_rng(rng, d):
    """Exact Mezzadri Haar-random skew-orthogonal J = Q J_0 Q^T in O(d)."""
    G = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(G)
    diag_r = np.diag(R)
    signs = np.where(diag_r < 0.0, -1.0, 1.0)
    Q *= signs[None, :]
    # Apply J_0 = block_diag([[0, -1], [1, 0]]) on right: cols (2k, 2k+1) -> (col_{2k+1}, -col_{2k})
    QJ0 = np.empty_like(Q)
    QJ0[:, 0::2] = Q[:, 1::2]
    QJ0[:, 1::2] = -Q[:, 0::2]
    J_rand = QJ0 @ Q.T
    return J_rand


def _haar_worker(args):
    trial_idx, seed_int = args
    rng = np.random.default_rng(seed_int)
    d = _G_DIM
    J_rand = _haar_J_from_rng(rng, d)
    alpha_K = float(np.sum(J_rand * _G_KB) / _G_NUC_KB)
    alpha_S = float(np.sum(J_rand * _G_SB) / _G_NUC_KB)
    sqrt_d = math.sqrt(float(d))
    skew_err = float(np.linalg.norm(J_rand + J_rand.T, "fro") / sqrt_d)
    sq_err = float(np.linalg.norm(J_rand @ J_rand + np.eye(d), "fro") / sqrt_d)
    return {
        "trial": int(trial_idx),
        "alpha_K": alpha_K,
        "alpha_S": alpha_S,
        "skew_err": skew_err,
        "sq_err": sq_err,
    }


def run_positive_control():
    """Synthetic full-rank symplectic positive control (D=256, N=4096)."""
    rng = np.random.default_rng(SEED_POS)
    d = 256
    n_tot = 4096
    n_half = 2048
    gamma = 1.0
    noise_scale = 0.2
    J_true = _haar_J_from_rng(rng, d)
    E_raw = rng.standard_normal((n_tot, d))
    L_raw = E_raw @ (np.eye(d) + gamma * J_true) + noise_scale * rng.standard_normal((n_tot, d))
    E_A = preprocess_rows(E_raw[:n_half])
    L_A = preprocess_rows(L_raw[:n_half])
    E_B = preprocess_rows(E_raw[n_half:])
    L_B = preprocess_rows(L_raw[n_half:])
    C_A = (E_A.T @ L_A) / float(n_half)
    C_B = (E_B.T @ L_B) / float(n_half)
    K_A = 0.5 * (C_A - C_A.T)
    K_B = 0.5 * (C_B - C_B.T)
    f_skew_A = float(np.sum(K_A * K_A) / np.sum(C_A * C_A))
    f_skew_B = float(np.sum(K_B * K_B) / np.sum(C_B * C_B))
    cos_K = float(np.sum(K_A * K_B) / (np.linalg.norm(K_A, "fro") * np.linalg.norm(K_B, "fro")))
    U_A, s_A, Vt_A = np.linalg.svd(K_A, full_matrices=True)
    J_A, j_err = polar_J_from_svd(U_A, Vt_A, "pos_ctrl_J_A")
    s_B = np.linalg.svd(K_B, compute_uv=False)
    alpha_in = float(np.sum(J_A * K_A) / np.sum(s_A))
    alpha_out = float(np.sum(J_A * K_B) / np.sum(s_B))
    return {
        "D": d,
        "N": n_tot,
        "N_half": n_half,
        "gamma": gamma,
        "noise": noise_scale,
        "f_skew_A": f_skew_A,
        "f_skew_B": f_skew_B,
        "cos_K_AB": cos_K,
        "alpha_in_A": alpha_in,
        "alpha_out_A2B": alpha_out,
        "J_A_errors": j_err,
    }


def scan_valid_regular_tokens(mm_e, mm_l, n_reg, d):
    """Find all regular token IDs in [0, n_reg) with finite nonzero norms in both E and L."""
    valid = []
    block = 16384
    for start in range(0, n_reg, block):
        end = min(start + block, n_reg)
        e_f = bf16_to_f64(mm_e[start:end])
        l_f = bf16_to_f64(mm_l[start:end])
        e_ok = np.all(np.isfinite(e_f), axis=1) & (np.linalg.norm(e_f, axis=1) > 0.0)
        l_ok = np.all(np.isfinite(l_f), axis=1) & (np.linalg.norm(l_f, axis=1) > 0.0)
        keep = np.nonzero(e_ok & l_ok)[0] + start
        valid.append(keep)
    return np.concatenate(valid)


def mode_slice_alpha(J_A, U_B, s_B, Vt_B, nuc_B, start_k, end_k):
    """Exact contribution of singular-mode slice [start_k:end_k] of K_B to Tr(J_A^T K_B) / ||K_B||_*."""
    U_s = U_B[:, start_k:end_k]
    V_s = Vt_B[start_k:end_k, :].T
    sv = s_B[start_k:end_k]
    # Tr(J_A^T U_s diag(sv) V_s^T) = sum_k sv_k * (U_s[:,k]^T J_A V_s[:,k])
    proj = np.sum(U_s * (J_A @ V_s), axis=0)
    contrib = float(np.sum(sv * proj))
    nuc_slice = float(np.sum(sv))
    return {
        "range": [int(start_k), int(end_k)],
        "contrib_to_alpha_out": float(contrib / nuc_B),
        "within_slice_alignment": float(contrib / max(nuc_slice, 1e-30)),
        "nuclear_share": float(nuc_slice / nuc_B),
    }


def main():
    global _G_EB, _G_LB, _G_KA, _G_SA, _G_JA, _G_KB, _G_SB
    global _G_NORM_KA, _G_NORM_SA, _G_NUC_KB, _G_DIM, _G_SVD_MATS

    t_all = time.time()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    vocab = int(meta["vocab"])
    d = int(meta["d_model"])
    embed_off = int(meta["offsets"]["embed_tokens_bf16"])
    lm_off = int(meta["offsets"]["lm_head_bf16"])
    assert d == 3584 and vocab == 152064
    assert embed_off == 0 and lm_off == 1089994752

    print("STEP 1: verifying bit-exact BF16 decode against torch.bfloat16...", flush=True)
    bf16_check = verify_bf16_against_torch(BIN_PATH, embed_off, lm_off, vocab, d)
    print(f"BF16_CHECK_OK {bf16_check}", flush=True)

    mm_e = np.memmap(str(BIN_PATH), dtype="<u2", mode="r", offset=embed_off, shape=(vocab, d))
    mm_l = np.memmap(str(BIN_PATH), dtype="<u2", mode="r", offset=lm_off, shape=(vocab, d))

    print("STEP 2: scanning regular tokens [0, 151643) for finite nonzero norms...", flush=True)
    valid_ids = scan_valid_regular_tokens(mm_e, mm_l, N_REGULAR_MAX, d)
    n_valid = int(valid_ids.size)
    assert n_valid >= N_TOTAL

    rng = np.random.default_rng(SEED_SAMPLE)
    sampled = rng.choice(valid_ids, size=N_TOTAL, replace=False)
    ids_A = sampled[:N_HALF]
    ids_B = sampled[N_HALF:]
    assert len(set(ids_A.tolist()) & set(ids_B.tolist())) == 0
    print(f"TOKENS valid={n_valid}/{N_REGULAR_MAX} sampled={N_TOTAL} split={N_HALF}/{N_HALF} disjoint=True", flush=True)

    # ---- Half A (load, compute stats, free E_A/L_A to keep RAM modest) ----
    t0 = time.time()
    print("STEP 3: loading and processing half A...", flush=True)
    E_raw = bf16_to_f64(mm_e[ids_A])
    L_raw = bf16_to_f64(mm_l[ids_A])
    e_row_norms_A = np.linalg.norm(E_raw, axis=1)
    l_row_norms_A = np.linalg.norm(L_raw, axis=1)
    E_raw_c = E_raw - np.mean(E_raw, axis=0, keepdims=True)
    L_raw_c = L_raw - np.mean(L_raw, axis=0, keepdims=True)
    C_A_unnorm = (E_raw_c.T @ L_raw_c) / float(N_HALF)
    K_A_unnorm = 0.5 * (C_A_unnorm - C_A_unnorm.T)
    S_A_unnorm = 0.5 * (C_A_unnorm + C_A_unnorm.T)
    del E_raw_c, L_raw_c

    E_A = preprocess_rows(E_raw)
    L_A = preprocess_rows(L_raw)
    del E_raw, L_raw

    spec_EA = matrix_cov_spectral_stats(E_A, "E_A")
    spec_LA = matrix_cov_spectral_stats(L_A, "L_A")
    C_A = (E_A.T @ L_A) / float(N_HALF)
    K_A = 0.5 * (C_A - C_A.T)
    S_A = 0.5 * (C_A + C_A.T)
    del E_A, L_A
    print(f"HALF_A_DONE {time.time() - t0:.2f}s rank_E={spec_EA['rank']}/{d} rank_L={spec_LA['rank']}/{d}", flush=True)

    # ---- Half B (keep E_B, L_B for 100 token-shuffled controls) ----
    t0 = time.time()
    print("STEP 4: loading and processing half B...", flush=True)
    E_raw = bf16_to_f64(mm_e[ids_B])
    L_raw = bf16_to_f64(mm_l[ids_B])
    e_row_norms_B = np.linalg.norm(E_raw, axis=1)
    l_row_norms_B = np.linalg.norm(L_raw, axis=1)
    E_raw_c = E_raw - np.mean(E_raw, axis=0, keepdims=True)
    L_raw_c = L_raw - np.mean(L_raw, axis=0, keepdims=True)
    C_B_unnorm = (E_raw_c.T @ L_raw_c) / float(N_HALF)
    K_B_unnorm = 0.5 * (C_B_unnorm - C_B_unnorm.T)
    S_B_unnorm = 0.5 * (C_B_unnorm + C_B_unnorm.T)
    del E_raw_c, L_raw_c

    E_B = preprocess_rows(E_raw)
    L_B = preprocess_rows(L_raw)
    del E_raw, L_raw
    spec_EB = matrix_cov_spectral_stats(E_B, "E_B")
    spec_LB = matrix_cov_spectral_stats(L_B, "L_B")
    C_B = (E_B.T @ L_B) / float(N_HALF)
    K_B = 0.5 * (C_B - C_B.T)
    S_B = 0.5 * (C_B + C_B.T)
    print(f"HALF_B_DONE {time.time() - t0:.2f}s rank_E={spec_EB['rank']}/{d} rank_L={spec_LB['rank']}/{d}", flush=True)

    # ---- Basic Frobenius and cosine statistics ----
    norm_CA = float(np.linalg.norm(C_A, "fro"))
    norm_CB = float(np.linalg.norm(C_B, "fro"))
    norm_KA = float(np.linalg.norm(K_A, "fro"))
    norm_KB = float(np.linalg.norm(K_B, "fro"))
    norm_SA = float(np.linalg.norm(S_A, "fro"))
    norm_SB = float(np.linalg.norm(S_B, "fro"))

    f_skew_A = float((norm_KA * norm_KA) / (norm_CA * norm_CA))
    f_skew_B = float((norm_KB * norm_KB) / (norm_CB * norm_CB))
    cos_K_AB = float(np.sum(K_A * K_B) / (norm_KA * norm_KB))
    cos_S_AB = float(np.sum(S_A * S_B) / (norm_SA * norm_SB))
    cos_C_AB = float(np.sum(C_A * C_B) / (norm_CA * norm_CB))

    f_skew_A_un = float(np.sum(K_A_unnorm * K_A_unnorm) / np.sum(C_A_unnorm * C_A_unnorm))
    f_skew_B_un = float(np.sum(K_B_unnorm * K_B_unnorm) / np.sum(C_B_unnorm * C_B_unnorm))
    cos_K_AB_un = float(
        np.sum(K_A_unnorm * K_B_unnorm)
        / (np.linalg.norm(K_A_unnorm, "fro") * np.linalg.norm(K_B_unnorm, "fro"))
    )
    cos_S_AB_un = float(
        np.sum(S_A_unnorm * S_B_unnorm)
        / (np.linalg.norm(S_A_unnorm, "fro") * np.linalg.norm(S_B_unnorm, "fro"))
    )

    # Check exact C = S + K orthogonality
    ortho_CA = float(abs((norm_SA**2 + norm_KA**2) - norm_CA**2) / (norm_CA**2))
    ortho_CB = float(abs((norm_SB**2 + norm_KB**2) - norm_CB**2) / (norm_CB**2))
    print(f"ORTHO_CHECK ortho_CA={ortho_CA:.3e} ortho_CB={ortho_CB:.3e}", flush=True)
    assert ortho_CA < 1e-12 and ortho_CB < 1e-12, f"ortho err CA={ortho_CA} CB={ortho_CB}"
    del C_A, C_B, C_A_unnorm, C_B_unnorm, S_A_unnorm, S_B_unnorm

    # ---- Parallel exact full-3584D SVDs for K_A, K_B, K_A_unnorm, K_B_unnorm ----
    t0 = time.time()
    print("STEP 5: running exact full-3584D SVDs of K_A, K_B, K_A_unnorm, K_B_unnorm in parallel...", flush=True)
    _G_SVD_MATS = {
        "KA": K_A,
        "KB": K_B,
        "KA_un": K_A_unnorm,
        "KB_un": K_B_unnorm,
    }
    ctx = mp.get_context("fork")
    svd_out = {}
    with ctx.Pool(processes=4) as pool:
        for key, U, s, Vt in pool.imap_unordered(_svd_worker, ["KA", "KB", "KA_un", "KB_un"]):
            svd_out[key] = (U, s, Vt)
    _G_SVD_MATS = None

    U_A, s_A, Vt_A = svd_out["KA"]
    U_B, s_B, Vt_B = svd_out["KB"]
    U_Au, s_Au, Vt_Au = svd_out["KA_un"]
    U_Bu, s_Bu, Vt_Bu = svd_out["KB_un"]
    del svd_out
    print(f"SVDS_DONE {time.time() - t0:.2f}s", flush=True)

    J_A, j_err_A = polar_J_from_svd(U_A, Vt_A, "J_A")
    J_B, j_err_B = polar_J_from_svd(U_B, Vt_B, "J_B")
    J_Au, j_err_Au = polar_J_from_svd(U_Au, Vt_Au, "J_A_unnorm")
    del U_A, Vt_A, U_Au, Vt_Au, U_Bu, Vt_Bu

    assert j_err_A["skew_err_fro_over_sqrtd"] <= 1e-10
    assert j_err_A["sq_err_fro_over_sqrtd"] <= 1e-10

    nuc_KA = float(np.sum(s_A))
    nuc_KB = float(np.sum(s_B))
    nuc_KBu = float(np.sum(s_Bu))
    alpha_in_A = float(np.sum(J_A * K_A) / nuc_KA)
    alpha_in_B = float(np.sum(J_B * K_B) / nuc_KB)
    alpha_out_A2B = float(np.sum(J_A * K_B) / nuc_KB)
    alpha_out_B2A = float(np.sum(J_B * K_A) / nuc_KA)
    alpha_out_un_A2B = float(np.sum(J_Au * K_B_unnorm) / nuc_KBu)
    alpha_JA_on_KBu = float(np.sum(J_A * K_B_unnorm) / nuc_KBu)
    cos_J_AB = float(np.sum(J_A * J_B) / float(d))

    # Mode-slice breakdown of alpha_out_A2B (checks outlier vs bulk contribution!)
    slices = [
        mode_slice_alpha(J_A, U_B, s_B, Vt_B, nuc_KB, 0, 20),
        mode_slice_alpha(J_A, U_B, s_B, Vt_B, nuc_KB, 20, 200),
        mode_slice_alpha(J_A, U_B, s_B, Vt_B, nuc_KB, 200, 1000),
        mode_slice_alpha(J_A, U_B, s_B, Vt_B, nuc_KB, 1000, d),
    ]
    del U_B, Vt_B, J_B, J_Au

    conc_KA = sv_concentration_stats(s_A)
    conc_KB = sv_concentration_stats(s_B)
    conc_KAu = sv_concentration_stats(s_Au)
    conc_KBu = sv_concentration_stats(s_Bu)

    # ---- Set up read-only globals for forked control pools ----
    _G_EB = E_B
    _G_LB = L_B
    _G_KA = K_A
    _G_SA = S_A
    _G_JA = J_A
    _G_KB = K_B
    _G_SB = S_B
    _G_NORM_KA = norm_KA
    _G_NORM_SA = norm_SA
    _G_NUC_KB = nuc_KB
    _G_DIM = d

    # ---- Control (a): 100 token-shuffled (E_B, L_B[perm]) trials ----
    t0 = time.time()
    print(f"STEP 6: running {N_SHUF} token-shuffled controls across {N_WORKERS} chunked workers...", flush=True)
    ss_shuf = np.random.SeedSequence(SEED_SHUF)
    shuf_seeds = [int(s.generate_state(1, dtype=np.uint64)[0]) for s in ss_shuf.spawn(N_SHUF)]
    shuf_results = []
    with ctx.Pool(processes=N_WORKERS) as pool:
        for res in pool.imap_unordered(_shuf_worker, list(enumerate(shuf_seeds))):
            shuf_results.append(res)
    shuf_results.sort(key=lambda r: r["trial"])
    print(f"SHUF_DONE {time.time() - t0:.2f}s", flush=True)

    shuf_cos_K = np.array([r["cos_K"] for r in shuf_results], dtype=np.float64)
    shuf_cos_S = np.array([r["cos_S"] for r in shuf_results], dtype=np.float64)
    shuf_alpha = np.array([r["alpha_denom_KB"] for r in shuf_results], dtype=np.float64)
    shuf_fskew = np.array([r["f_skew"] for r in shuf_results], dtype=np.float64)
    shuf_nuc_ratios = [r["nuc_ratio"] for r in shuf_results if r["nuc_ratio"] is not None]
    shuf_alpha_exact_nuc = [r["alpha_exact_nuc"] for r in shuf_results if r["alpha_exact_nuc"] is not None]

    hits_cos_K = int(np.sum(shuf_cos_K >= cos_K_AB))
    p_cos_K = float((1 + hits_cos_K) / (N_SHUF + 1))
    hits_alpha_shuf = int(np.sum(shuf_alpha >= alpha_out_A2B))
    p_alpha_shuf = float((1 + hits_alpha_shuf) / (N_SHUF + 1))
    hits_cos_S = int(np.sum(shuf_cos_S >= cos_S_AB))
    p_cos_S = float((1 + hits_cos_S) / (N_SHUF + 1))

    # ---- Control (b): 20 exact Haar-random skew-orthogonal J_rand in O(3584) ----
    t0 = time.time()
    print(f"STEP 7: running {N_HAAR} exact Haar-random O(3584) J_rand controls...", flush=True)
    ss_haar = np.random.SeedSequence(SEED_HAAR)
    haar_seeds = [int(s.generate_state(1, dtype=np.uint64)[0]) for s in ss_haar.spawn(N_HAAR)]
    haar_results = []
    with ctx.Pool(processes=N_WORKERS) as pool:
        for res in pool.imap_unordered(_haar_worker, list(enumerate(haar_seeds))):
            haar_results.append(res)
    haar_results.sort(key=lambda r: r["trial"])
    print(f"HAAR_DONE {time.time() - t0:.2f}s", flush=True)

    haar_alpha = np.array([r["alpha_K"] for r in haar_results], dtype=np.float64)
    haar_alpha_mean = float(np.mean(haar_alpha))
    haar_alpha_std = float(np.std(haar_alpha, ddof=1))
    z_haar_emp = float((alpha_out_A2B - haar_alpha_mean) / max(haar_alpha_std, 1e-15))
    # Exact O(D) Weingarten std: sqrt(2/(D-1)) * (||K_B||_F / ||K_B||_*)
    weingarten_std = float(math.sqrt(2.0 / float(d - 1)) * (norm_KB / nuc_KB))
    z_haar_weingarten = float(alpha_out_A2B / max(weingarten_std, 1e-15))
    max_haar_skew_err = float(max(r["skew_err"] for r in haar_results))
    max_haar_sq_err = float(max(r["sq_err"] for r in haar_results))

    # ---- Control (c): Synthetic full-rank symplectic positive control ----
    print("STEP 8: running synthetic full-rank symplectic positive control (D=256, N=4096)...", flush=True)
    pos_ctrl = run_positive_control()

    # ---- Preregistered C2 falsifier checks ----
    cond_fskew = f_skew_A >= 0.10
    cond_cosK = cos_K_AB >= 0.50
    cond_p_cosK = p_cos_K < 0.01
    cond_alpha = alpha_out_A2B >= 0.25
    cond_z_haar = z_haar_emp > 10.0
    cond_p_alpha = p_alpha_shuf < 0.01
    cond_pos = (pos_ctrl["f_skew_A"] >= 0.25) and (pos_ctrl["alpha_out_A2B"] >= 0.80)
    c2_pass = bool(
        cond_fskew and cond_cosK and cond_p_cosK and cond_alpha
        and cond_z_haar and cond_p_alpha and cond_pos
    )

    payload = {
        "question": "Q51",
        "prediction": "P-013",
        "model_dir": str(MODEL_DIR),
        "runtime_s": float(time.time() - t_all),
        "seeds": {
            "sample": SEED_SAMPLE,
            "shuf": SEED_SHUF,
            "haar": SEED_HAAR,
            "pos_ctrl": SEED_POS,
        },
        "n_regular_max": N_REGULAR_MAX,
        "n_valid_regular": n_valid,
        "n_total": N_TOTAL,
        "n_half": N_HALF,
        "d_model": d,
        "disjoint_split": True,
        "bf16_torch_crosscheck": bf16_check,
        "raw_row_norm_stats": {
            "E_A_mean": float(np.mean(e_row_norms_A)),
            "E_A_std": float(np.std(e_row_norms_A, ddof=1)),
            "L_A_mean": float(np.mean(l_row_norms_A)),
            "L_A_std": float(np.std(l_row_norms_A, ddof=1)),
            "E_B_mean": float(np.mean(e_row_norms_B)),
            "E_B_std": float(np.std(e_row_norms_B, ddof=1)),
            "L_B_mean": float(np.mean(l_row_norms_B)),
            "L_B_std": float(np.std(l_row_norms_B, ddof=1)),
        },
        "spectral_inputs": {
            "E_A": spec_EA,
            "L_A": spec_LA,
            "E_B": spec_EB,
            "L_B": spec_LB,
        },
        "real": {
            "f_skew_A": f_skew_A,
            "f_skew_B": f_skew_B,
            "ortho_err_CA": ortho_CA,
            "ortho_err_CB": ortho_CB,
            "norm_CA": norm_CA,
            "norm_CB": norm_CB,
            "norm_KA": norm_KA,
            "norm_KB": norm_KB,
            "norm_SA": norm_SA,
            "norm_SB": norm_SB,
            "cos_K_AB": cos_K_AB,
            "cos_S_AB": cos_S_AB,
            "cos_C_AB": cos_C_AB,
            "alpha_in_A": alpha_in_A,
            "alpha_in_B": alpha_in_B,
            "alpha_out_A2B": alpha_out_A2B,
            "alpha_out_B2A": alpha_out_B2A,
            "cos_J_AB": cos_J_AB,
            "J_A_errors": j_err_A,
            "J_B_errors": j_err_B,
            "alpha_out_mode_slices": slices,
        },
        "unnormalized_sensitivity": {
            "f_skew_A": f_skew_A_un,
            "f_skew_B": f_skew_B_un,
            "cos_K_AB": cos_K_AB_un,
            "cos_S_AB": cos_S_AB_un,
            "alpha_out_A2B_with_J_A_unnorm": alpha_out_un_A2B,
            "alpha_out_A2B_with_norm_J_A": alpha_JA_on_KBu,
            "J_A_unnorm_errors": j_err_Au,
            "K_A_unnorm_sv_stats": conc_KAu,
            "K_B_unnorm_sv_stats": conc_KBu,
        },
        "skew_sv_concentration": {
            "K_A": conc_KA,
            "K_B": conc_KB,
        },
        "token_shuffle_null": {
            "n_trials": N_SHUF,
            "cos_K_mean": float(np.mean(shuf_cos_K)),
            "cos_K_std": float(np.std(shuf_cos_K, ddof=1)),
            "cos_K_max": float(np.max(shuf_cos_K)),
            "cos_K_hits_ge": hits_cos_K,
            "cos_K_empirical_p": p_cos_K,
            "cos_S_mean": float(np.mean(shuf_cos_S)),
            "cos_S_std": float(np.std(shuf_cos_S, ddof=1)),
            "cos_S_hits_ge": hits_cos_S,
            "cos_S_empirical_p": p_cos_S,
            "alpha_mean": float(np.mean(shuf_alpha)),
            "alpha_std": float(np.std(shuf_alpha, ddof=1)),
            "alpha_max": float(np.max(shuf_alpha)),
            "alpha_hits_ge": hits_alpha_shuf,
            "alpha_empirical_p": p_alpha_shuf,
            "f_skew_mean": float(np.mean(shuf_fskew)),
            "f_skew_std": float(np.std(shuf_fskew, ddof=1)),
            "frob_K_ratio_mean": float(np.mean([r["frob_K_ratio"] for r in shuf_results])),
            "first5_nuc_ratios": shuf_nuc_ratios,
            "first5_alpha_exact_nuc": shuf_alpha_exact_nuc,
        },
        "haar_J_null": {
            "n_trials": N_HAAR,
            "alpha_mean": haar_alpha_mean,
            "alpha_std_emp": haar_alpha_std,
            "alpha_min": float(np.min(haar_alpha)),
            "alpha_max": float(np.max(haar_alpha)),
            "z_haar_emp": z_haar_emp,
            "weingarten_std_analytical": weingarten_std,
            "z_haar_weingarten": z_haar_weingarten,
            "alpha_S_abs_max": float(np.max(np.abs([r["alpha_S"] for r in haar_results]))),
            "max_skew_err": max_haar_skew_err,
            "max_sq_err": max_haar_sq_err,
        },
        "positive_control_symplectic": pos_ctrl,
        "checks": {
            "f_skew_A_ge_010": bool(cond_fskew),
            "cos_K_AB_ge_050": bool(cond_cosK),
            "p_cos_K_lt_001": bool(cond_p_cosK),
            "alpha_out_ge_025": bool(cond_alpha),
            "z_haar_emp_gt_10": bool(cond_z_haar),
            "p_alpha_shuf_lt_001": bool(cond_p_alpha),
            "pos_ctrl_pass": bool(cond_pos),
            "status": "VERIFIED" if c2_pass else "FALSIFIED",
        },
    }

    OUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="ascii")

    r = payload["real"]
    u = payload["unnormalized_sensitivity"]
    sn = payload["token_shuffle_null"]
    hn = payload["haar_J_null"]
    print(f"C2_COMPLETE runtime_s={payload['runtime_s']:.2f} status={payload['checks']['status']}")
    print(
        f"C2_REAL f_skew_A={r['f_skew_A']:.6f} f_skew_B={r['f_skew_B']:.6f} "
        f"cos_K_AB={r['cos_K_AB']:.6f} cos_S_AB={r['cos_S_AB']:.6f} cos_C_AB={r['cos_C_AB']:.6f}"
    )
    print(
        f"C2_ALPHA in_A={r['alpha_in_A']:.6f} in_B={r['alpha_in_B']:.6f} "
        f"out_A2B={r['alpha_out_A2B']:.6f} out_B2A={r['alpha_out_B2A']:.6f} cos_J_AB={r['cos_J_AB']:.6f}"
    )
    print(
        f"C2_J_ERR A_skew={j_err_A['skew_err_fro_over_sqrtd']:.3e} A_sq={j_err_A['sq_err_fro_over_sqrtd']:.3e} "
        f"B_skew={j_err_B['skew_err_fro_over_sqrtd']:.3e} B_sq={j_err_B['sq_err_fro_over_sqrtd']:.3e}"
    )
    print(
        f"C2_UNNORM f_skew_A={u['f_skew_A']:.6f} f_skew_B={u['f_skew_B']:.6f} "
        f"cos_K_AB={u['cos_K_AB']:.6f} cos_S_AB={u['cos_S_AB']:.6f} "
        f"alpha_out_un={u['alpha_out_A2B_with_J_A_unnorm']:.6f} alpha_normJ_on_un={u['alpha_out_A2B_with_norm_J_A']:.6f}"
    )
    print(
        f"C2_SPECTRAL_EA DF={spec_EA['df_emb_01']:.3f} SIGMA={spec_EA['sigma_emb_01']:.6f} H={spec_EA['nabla_s_emb_01']:.4f} rank={spec_EA['rank']}/{d} | "
        f"LA DF={spec_LA['df_emb_01']:.3f} SIGMA={spec_LA['sigma_emb_01']:.6f} H={spec_LA['nabla_s_emb_01']:.4f} rank={spec_LA['rank']}/{d} | "
        f"KA DF={conc_KA['df_emb_01']:.3f} SIGMA={conc_KA['sigma_emb_01']:.6f} H={conc_KA['nabla_s_emb_01']:.4f} rank={conc_KA['rank_gt_1e10']}/{d}"
    )
    print(f"C2_KA_TOPK_ENERGY {conc_KA['topk_energy_frac']}")
    print(f"C2_KA_TOPK_NUC {conc_KA['topk_nuclear_frac']}")
    print(f"C2_ALPHA_SLICES {slices}")
    print(
        f"C2_SHUF cos_K_mean={sn['cos_K_mean']:.6f} std={sn['cos_K_std']:.6f} p={sn['cos_K_empirical_p']:.6f} | "
        f"alpha_mean={sn['alpha_mean']:.6f} std={sn['alpha_std']:.6f} p={sn['alpha_empirical_p']:.6f} | "
        f"f_skew_mean={sn['f_skew_mean']:.6f} frob_ratio={sn['frob_K_ratio_mean']:.6f}"
    )
    print(
        f"C2_SHUF_FIRST5 nuc_ratios={sn['first5_nuc_ratios']} alpha_exact={sn['first5_alpha_exact_nuc']}"
    )
    print(
        f"C2_HAAR mean={hn['alpha_mean']:.6e} std_emp={hn['alpha_std_emp']:.6e} z_emp={hn['z_haar_emp']:.3f} | "
        f"std_weingarten={hn['weingarten_std_analytical']:.6e} z_weingarten={hn['z_haar_weingarten']:.3f}"
    )
    print(f"C2_POS {pos_ctrl}")
    print(f"C2_CHECKS {payload['checks']}")
    print(f"OUT_PATH={OUT_PATH}")


if __name__ == "__main__":
    main()
