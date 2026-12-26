#!/usr/bin/env python
"""Q51 (P-013) independent verifier: C1 and C3 on frozen Qwen2.5-1.5B.

Strict 7-bit ASCII. Deterministic single-thread BLAS execution.
Full 1536D ambient space, zero dimension truncation, zero nonzero modes dropped.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


MODEL_PATH = Path("LAW/CONTRACTS/_runs/_tmp/v27_qwen_model/model.safetensors")
OUT_PATH = Path(
    "THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/results/q51_c1_c3_metrics.json"
)

N_LAYERS = 28
HIDDEN_SIZE = 1536
N_Q_HEADS = 12
N_KV_HEADS = 2
HEAD_DIM = 128
GQA_GROUP = N_Q_HEADS // N_KV_HEADS  # 6
C3_LAYERS = [0, 4, 8, 12, 16, 20, 24, 27]
N_NULL = 100

SEED_C1 = 2026122601
SEED_C3 = 2026122603


def spectral_metrics(singular_values):
    """Compute DF-EMB-01, SIGMA-EMB-01, NABLA_S-EMB-01 on Gram eigenvalues s^2."""
    s = np.asarray(singular_values, dtype=np.float64)
    ev = s * s
    ev_max = float(np.max(ev)) if ev.size else 0.0
    if ev_max <= 0.0:
        return {
            "df_emb_01": 0.0,
            "sigma_emb_01": 0.0,
            "nabla_s_emb_01": 0.0,
            "n_pos_ev": 0,
            "identity_err": 0.0,
        }
    pos = ev[ev > 1e-30 * ev_max]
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


def bf16_bitshift_to_f64(u16_arr):
    """Exact little-endian uint16 BF16 -> float64 bit shift."""
    return (u16_arr.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def block_decomp(M, idx_a, idx_b):
    """Exact 2x2 J_2-equivariant decomposition over disjoint pairs (a_k, b_k).

    For B = [[b11, b12], [b21, b22]] and J_2 = [[0, -1], [1, 0]]:
      B^+ = 0.5*(B - J_2 B J_2) = 0.5*(b11+b22)*I_2 + 0.5*(b21-b12)*J_2
      B^- = 0.5*(B + J_2 B J_2) = 0.5*(b11-b22)*sigma_z + 0.5*(b12+b21)*sigma_x
    All four terms are mutually Frobenius-orthogonal.
    """
    b11 = M[idx_a, idx_a]
    b12 = M[idx_a, idx_b]
    b21 = M[idx_b, idx_a]
    b22 = M[idx_b, idx_b]
    e_tot = float(np.sum(b11 * b11 + b12 * b12 + b21 * b21 + b22 * b22))
    e_I2 = float(0.5 * np.sum((b11 + b22) ** 2))
    e_J2 = float(0.5 * np.sum((b21 - b12) ** 2))
    e_sz = float(0.5 * np.sum((b11 - b22) ** 2))
    e_sx = float(0.5 * np.sum((b12 + b21) ** 2))
    e_plus = e_I2 + e_J2
    e_minus = e_sz + e_sx
    ortho_err = abs((e_plus + e_minus) - e_tot) / max(e_tot, 1e-30)
    return {
        "e_tot": e_tot,
        "e_I2": e_I2,
        "e_J2": e_J2,
        "e_sz": e_sz,
        "e_sx": e_sx,
        "f_C": e_plus / e_tot,
        "f_anti": e_minus / e_tot,
        "f_I2": e_I2 / e_tot,
        "f_J2": e_J2 / e_tot,
        "f_sz": e_sz / e_tot,
        "f_sx": e_sx / e_tot,
        "ortho_err": float(ortho_err),
        "signed_J2_mean": float(np.mean(0.5 * (b21 - b12))),
        "signed_I2_mean": float(np.mean(0.5 * (b11 + b22))),
    }


def block_energy_batch(M_stack, idx_a, idx_b):
    """Vectorized f_C, f_I2, f_J2 across stack of (H, 128, 128) matrices."""
    b11 = M_stack[:, idx_a, idx_a]
    b12 = M_stack[:, idx_a, idx_b]
    b21 = M_stack[:, idx_b, idx_a]
    b22 = M_stack[:, idx_b, idx_b]
    e_tot = np.sum(b11 * b11 + b12 * b12 + b21 * b21 + b22 * b22, axis=1)
    e_I2 = 0.5 * np.sum((b11 + b22) ** 2, axis=1)
    e_J2 = 0.5 * np.sum((b21 - b12) ** 2, axis=1)
    e_plus = e_I2 + e_J2
    return e_plus / e_tot, e_I2 / e_tot, e_J2 / e_tot


def full_J_decomp(M, J_head):
    """Full 128x128 J_head-commuting decomposition + sym/skew split of M^+."""
    M_plus = 0.5 * (M - J_head @ M @ J_head)
    M_minus = 0.5 * (M + J_head @ M @ J_head)
    e_tot = float(np.sum(M * M))
    e_plus = float(np.sum(M_plus * M_plus))
    e_minus = float(np.sum(M_minus * M_minus))
    M_plus_sym = 0.5 * (M_plus + M_plus.T)
    M_plus_skew = 0.5 * (M_plus - M_plus.T)
    e_plus_sym = float(np.sum(M_plus_sym * M_plus_sym))
    e_plus_skew = float(np.sum(M_plus_skew * M_plus_skew))
    return {
        "f_C_full": e_plus / e_tot,
        "f_anti_full": e_minus / e_tot,
        "f_C_full_sym": e_plus_sym / e_tot,
        "f_C_full_skew": e_plus_skew / e_tot,
        "ortho_err": float(abs((e_plus + e_minus) - e_tot) / max(e_tot, 1e-30)),
        "sym_skew_err": float(abs((e_plus_sym + e_plus_skew) - e_plus) / max(e_tot, 1e-30)),
    }


def make_half_split_J(dim):
    half = dim // 2
    J = np.zeros((dim, dim), dtype=np.float64)
    idx = np.arange(half)
    J[idx, idx + half] = -1.0
    J[idx + half, idx] = 1.0
    return J


def haar_stiefel(rng, n, k):
    """Mezzadri Haar-random orthonormal frame U in R^{n x k} with positive diag R."""
    G = rng.standard_normal((n, k))
    Q, R = np.linalg.qr(G, mode="reduced")
    d = np.diag(R)
    signs = np.where(d < 0.0, -1.0, 1.0)
    return Q * signs[None, :]


def two_sided_emp_p(real_val, null_arr):
    arr = np.asarray(null_arr, dtype=np.float64)
    n = arr.size
    p_hi = float((1 + np.sum(arr >= real_val)) / (n + 1))
    p_lo = float((1 + np.sum(arr <= real_val)) / (n + 1))
    mu = float(np.mean(arr))
    p_cent = float((1 + np.sum(np.abs(arr - mu) >= abs(real_val - mu))) / (n + 1))
    p_two_tail = float(min(1.0, 2.0 * min(p_hi, p_lo)))
    return p_hi, p_lo, p_two_tail, p_cent


def run_c1(sf):
    t0 = time.time()
    rng = np.random.default_rng(SEED_C1)

    J_head = make_half_split_J(HEAD_DIM)
    J_2 = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=np.float64)
    j_skew_err = float(np.linalg.norm(J_head + J_head.T, "fro"))
    j_sq_err = float(np.linalg.norm(J_head @ J_head + np.eye(HEAD_DIM), "fro"))
    assert j_skew_err == 0.0 and j_sq_err == 0.0

    # Half-split RoPE pairing (i, i+64), i=0..63
    a_half = np.arange(64)
    b_half = np.arange(64, 128)
    a_high = np.arange(32)
    b_high = np.arange(64, 96)
    a_low = np.arange(32, 64)
    b_low = np.arange(96, 128)
    a_consec = np.arange(0, 128, 2)
    b_consec = np.arange(1, 128, 2)

    # Bit-shift BF16 check on layer 0 q_proj
    t_q0 = sf.get_tensor("model.layers.0.self_attn.q_proj.weight")
    arr_torch = t_q0.to(torch.float64).numpy()
    arr_u16 = t_q0.view(torch.uint16).numpy()
    arr_shift = bf16_bitshift_to_f64(arr_u16)
    bf16_max_diff = float(np.max(np.abs(arr_torch - arr_shift)))
    assert bf16_max_diff == 0.0

    M_qk_all = np.empty((N_LAYERS * N_Q_HEADS, HEAD_DIM, HEAD_DIM), dtype=np.float64)
    M_vo_all = np.empty((N_LAYERS * N_Q_HEADS, HEAD_DIM, HEAD_DIM), dtype=np.float64)

    max_ortho_err_qk = 0.0
    max_ortho_err_full_qk = 0.0
    max_transpose_err_vo = 0.0
    literal_2x2_max_err = 0.0

    per_head_qk = []
    per_head_vo = []
    layer_summaries_qk = []
    layer_summaries_vo = []
    qk_spectral_dfs = []
    qk_spectral_sigmas = []
    qk_spectral_entropies = []

    for layer in range(N_LAYERS):
        Wq = sf.get_tensor(f"model.layers.{layer}.self_attn.q_proj.weight").to(torch.float64).numpy()
        Wk = sf.get_tensor(f"model.layers.{layer}.self_attn.k_proj.weight").to(torch.float64).numpy()
        Wv = sf.get_tensor(f"model.layers.{layer}.self_attn.v_proj.weight").to(torch.float64).numpy()
        Wo = sf.get_tensor(f"model.layers.{layer}.self_attn.o_proj.weight").to(torch.float64).numpy()

        assert Wq.shape == (HIDDEN_SIZE, HIDDEN_SIZE)
        assert Wk.shape == (N_KV_HEADS * HEAD_DIM, HIDDEN_SIZE)
        assert Wv.shape == (N_KV_HEADS * HEAD_DIM, HIDDEN_SIZE)
        assert Wo.shape == (HIDDEN_SIZE, HIDDEN_SIZE)

        l_fc = []
        l_fi2 = []
        l_fj2 = []
        l_fsz = []
        l_fsx = []
        l_fc_full = []
        l_fc_full_sym = []
        l_fc_full_skew = []
        l_diag_frac = []
        l_consec_fc = []
        l_high_fc = []
        l_low_fc = []
        l_vo_fc = []
        l_vo_fi2 = []
        l_vo_fj2 = []
        l_vo_fc_full = []
        l_vo_consec_fc = []

        for h in range(N_Q_HEADS):
            g = h // GQA_GROUP
            idx = layer * N_Q_HEADS + h
            Wq_h = Wq[h * HEAD_DIM:(h + 1) * HEAD_DIM, :]
            Wk_g = Wk[g * HEAD_DIM:(g + 1) * HEAD_DIM, :]
            M_qk = Wq_h @ Wk_g.T
            M_qk_all[idx] = M_qk

            d_half = block_decomp(M_qk, a_half, b_half)
            d_high = block_decomp(M_qk, a_high, b_high)
            d_low = block_decomp(M_qk, a_low, b_low)
            d_consec = block_decomp(M_qk, a_consec, b_consec)
            d_full = full_J_decomp(M_qk, J_head)

            if layer == 0 and h == 0:
                e_plus_lit = 0.0
                e_minus_lit = 0.0
                e_tot_lit = 0.0
                e_i2_lit = 0.0
                e_j2_lit = 0.0
                for i in range(64):
                    B = np.array(
                        [
                            [M_qk[i, i], M_qk[i, i + 64]],
                            [M_qk[i + 64, i], M_qk[i + 64, i + 64]],
                        ],
                        dtype=np.float64,
                    )
                    Bp = 0.5 * (B - J_2 @ B @ J_2)
                    Bm = 0.5 * (B + J_2 @ B @ J_2)
                    b_iso = 0.5 * (B[0, 0] + B[1, 1]) * np.eye(2)
                    b_rot = 0.5 * (B[1, 0] - B[0, 1]) * J_2
                    literal_2x2_max_err = max(
                        literal_2x2_max_err,
                        float(np.linalg.norm(Bp - (b_iso + b_rot), "fro")),
                    )
                    e_plus_lit += float(np.sum(Bp * Bp))
                    e_minus_lit += float(np.sum(Bm * Bm))
                    e_tot_lit += float(np.sum(B * B))
                    e_i2_lit += float(np.sum(b_iso * b_iso))
                    e_j2_lit += float(np.sum(b_rot * b_rot))
                assert abs((e_plus_lit + e_minus_lit) - e_tot_lit) / e_tot_lit < 1e-14
                assert abs(e_plus_lit / e_tot_lit - d_half["f_C"]) < 1e-14
                assert abs(e_i2_lit / e_tot_lit - d_half["f_I2"]) < 1e-14
                assert abs(e_j2_lit / e_tot_lit - d_half["f_J2"]) < 1e-14

            max_ortho_err_qk = max(max_ortho_err_qk, d_half["ortho_err"])
            max_ortho_err_full_qk = max(max_ortho_err_full_qk, d_full["ortho_err"])

            m_norm_sq = float(np.sum(M_qk * M_qk))
            diag_frac = d_half["e_tot"] / m_norm_sq

            s_qk = np.linalg.svd(M_qk, compute_uv=False)
            spec = spectral_metrics(s_qk)
            qk_spectral_dfs.append(spec["df_emb_01"])
            qk_spectral_sigmas.append(spec["sigma_emb_01"])
            qk_spectral_entropies.append(spec["nabla_s_emb_01"])

            l_fc.append(d_half["f_C"])
            l_fi2.append(d_half["f_I2"])
            l_fj2.append(d_half["f_J2"])
            l_fsz.append(d_half["f_sz"])
            l_fsx.append(d_half["f_sx"])
            l_fc_full.append(d_full["f_C_full"])
            l_fc_full_sym.append(d_full["f_C_full_sym"])
            l_fc_full_skew.append(d_full["f_C_full_skew"])
            l_diag_frac.append(diag_frac)
            l_consec_fc.append(d_consec["f_C"])
            l_high_fc.append(d_high["f_C"])
            l_low_fc.append(d_low["f_C"])

            per_head_qk.append({
                "layer": layer,
                "head": h,
                "gqa_group": g,
                "f_C": d_half["f_C"],
                "f_I2": d_half["f_I2"],
                "f_J2": d_half["f_J2"],
                "f_sz": d_half["f_sz"],
                "f_sx": d_half["f_sx"],
                "f_C_full": d_full["f_C_full"],
                "f_C_full_sym": d_full["f_C_full_sym"],
                "f_C_full_skew": d_full["f_C_full_skew"],
                "diag_block_energy_frac": diag_frac,
                "consec_f_C": d_consec["f_C"],
                "high_freq_f_C": d_high["f_C"],
                "high_freq_f_I2": d_high["f_I2"],
                "high_freq_f_J2": d_high["f_J2"],
                "low_freq_f_C": d_low["f_C"],
                "low_freq_f_I2": d_low["f_I2"],
                "low_freq_f_J2": d_low["f_J2"],
                "signed_J2_mean": d_half["signed_J2_mean"],
                "signed_I2_mean": d_half["signed_I2_mean"],
                "df_emb_01": spec["df_emb_01"],
                "sigma_emb_01": spec["sigma_emb_01"],
                "nabla_s_emb_01": spec["nabla_s_emb_01"],
            })

            # Within-model non-RoPE negative control:
            # W_{O,h} is (1536, 128), W_{V,g} is (128, 1536),
            # so M_ov_head = W_{O,h}^T @ W_{V,g}^T = (W_{V,g} @ W_{O,h})^T is (128, 128).
            Wo_h = Wo[:, h * HEAD_DIM:(h + 1) * HEAD_DIM]
            Wv_g = Wv[g * HEAD_DIM:(g + 1) * HEAD_DIM, :]
            M_ov_h = Wo_h.T @ Wv_g.T
            M_vo_all[idx] = M_ov_h
            d_vo = block_decomp(M_ov_h, a_half, b_half)
            d_vo_t = block_decomp(M_ov_h.T, a_half, b_half)
            max_transpose_err_vo = max(
                max_transpose_err_vo, abs(d_vo["f_C"] - d_vo_t["f_C"])
            )
            d_vo_consec = block_decomp(M_ov_h, a_consec, b_consec)
            d_vo_full = full_J_decomp(M_ov_h, J_head)

            l_vo_fc.append(d_vo["f_C"])
            l_vo_fi2.append(d_vo["f_I2"])
            l_vo_fj2.append(d_vo["f_J2"])
            l_vo_fc_full.append(d_vo_full["f_C_full"])
            l_vo_consec_fc.append(d_vo_consec["f_C"])
            per_head_vo.append({
                "layer": layer,
                "head": h,
                "f_C": d_vo["f_C"],
                "f_I2": d_vo["f_I2"],
                "f_J2": d_vo["f_J2"],
                "f_sz": d_vo["f_sz"],
                "f_sx": d_vo["f_sx"],
                "f_C_full": d_vo_full["f_C_full"],
                "consec_f_C": d_vo_consec["f_C"],
            })

        layer_summaries_qk.append({
            "layer": layer,
            "mean_f_C": float(np.mean(l_fc)),
            "mean_f_I2": float(np.mean(l_fi2)),
            "mean_f_J2": float(np.mean(l_fj2)),
            "mean_f_sz": float(np.mean(l_fsz)),
            "mean_f_sx": float(np.mean(l_fsx)),
            "mean_f_C_full": float(np.mean(l_fc_full)),
            "mean_f_C_full_sym": float(np.mean(l_fc_full_sym)),
            "mean_f_C_full_skew": float(np.mean(l_fc_full_skew)),
            "mean_diag_block_energy_frac": float(np.mean(l_diag_frac)),
            "mean_consec_f_C": float(np.mean(l_consec_fc)),
            "mean_high_freq_f_C": float(np.mean(l_high_fc)),
            "mean_low_freq_f_C": float(np.mean(l_low_fc)),
            "passes_055": bool(np.mean(l_fc) > 0.55),
        })
        layer_summaries_vo.append({
            "layer": layer,
            "mean_f_C": float(np.mean(l_vo_fc)),
            "mean_f_I2": float(np.mean(l_vo_fi2)),
            "mean_f_J2": float(np.mean(l_vo_fj2)),
            "mean_f_C_full": float(np.mean(l_vo_fc_full)),
            "mean_consec_f_C": float(np.mean(l_vo_consec_fc)),
        })

    # Verify batch matches per-head loop exactly
    real_fc_arr, real_fi2_arr, real_fj2_arr = block_energy_batch(M_qk_all, a_half, b_half)
    real_fc_loop = np.array([r["f_C"] for r in per_head_qk], dtype=np.float64)
    assert np.max(np.abs(real_fc_arr - real_fc_loop)) < 1e-14

    mean_f_C = float(np.mean(real_fc_arr))
    mean_f_I2 = float(np.mean(real_fi2_arr))
    mean_f_J2 = float(np.mean(real_fj2_arr))
    mean_f_sz = float(np.mean([r["f_sz"] for r in per_head_qk]))
    mean_f_sx = float(np.mean([r["f_sx"] for r in per_head_qk]))
    mean_f_C_full = float(np.mean([r["f_C_full"] for r in per_head_qk]))
    mean_f_C_full_sym = float(np.mean([r["f_C_full_sym"] for r in per_head_qk]))
    mean_f_C_full_skew = float(np.mean([r["f_C_full_skew"] for r in per_head_qk]))
    mean_diag_frac = float(np.mean([r["diag_block_energy_frac"] for r in per_head_qk]))
    mean_consec_f_C = float(np.mean([r["consec_f_C"] for r in per_head_qk]))
    mean_high_f_C = float(np.mean([r["high_freq_f_C"] for r in per_head_qk]))
    mean_high_f_I2 = float(np.mean([r["high_freq_f_I2"] for r in per_head_qk]))
    mean_high_f_J2 = float(np.mean([r["high_freq_f_J2"] for r in per_head_qk]))
    mean_low_f_C = float(np.mean([r["low_freq_f_C"] for r in per_head_qk]))
    mean_low_f_I2 = float(np.mean([r["low_freq_f_I2"] for r in per_head_qk]))
    mean_low_f_J2 = float(np.mean([r["low_freq_f_J2"] for r in per_head_qk]))

    n_layers_gt_055 = int(sum(1 for ls in layer_summaries_qk if ls["passes_055"]))
    n_heads_ge_060 = int(np.sum(real_fc_arr >= 0.60))
    n_heads_gt_055 = int(np.sum(real_fc_arr > 0.55))
    n_heads_gt_050 = int(np.sum(real_fc_arr > 0.50))

    # 100 random fixed-point-free involutive channel-pairing permutations on exact learned M_{QK,h}
    null_fc_means = []
    null_fi2_means = []
    null_fj2_means = []
    vo_null_fc_means = []
    vo_null_fi2_means = []
    vo_null_fj2_means = []
    for _ in range(N_NULL):
        p = rng.permutation(HEAD_DIM)
        a_n = p[:64]
        b_n = p[64:]
        nfc, nfi2, nfj2 = block_energy_batch(M_qk_all, a_n, b_n)
        null_fc_means.append(float(np.mean(nfc)))
        null_fi2_means.append(float(np.mean(nfi2)))
        null_fj2_means.append(float(np.mean(nfj2)))
        vnfc, vnfi2, vnfj2 = block_energy_batch(M_vo_all, a_n, b_n)
        vo_null_fc_means.append(float(np.mean(vnfc)))
        vo_null_fi2_means.append(float(np.mean(vnfi2)))
        vo_null_fj2_means.append(float(np.mean(vnfj2)))

    null_fc_arr = np.asarray(null_fc_means, dtype=np.float64)
    null_fc_mean = float(np.mean(null_fc_arr))
    null_fc_std = float(np.std(null_fc_arr, ddof=1))
    hits_ge = int(np.sum(null_fc_arr >= mean_f_C))
    emp_p = float((1 + hits_ge) / (N_NULL + 1))
    delta_f_C = float(mean_f_C - null_fc_mean)
    z_f_C = float(delta_f_C / max(null_fc_std, 1e-15))

    null_fi2_arr = np.asarray(null_fi2_means, dtype=np.float64)
    null_fj2_arr = np.asarray(null_fj2_means, dtype=np.float64)
    p_i2_hi, _, p_i2_two, _ = two_sided_emp_p(mean_f_I2, null_fi2_arr)
    p_j2_hi, _, p_j2_two, _ = two_sided_emp_p(mean_f_J2, null_fj2_arr)

    # Non-RoPE V/O negative control summary
    vo_fc_arr = np.array([r["f_C"] for r in per_head_vo], dtype=np.float64)
    vo_fi2_arr = np.array([r["f_I2"] for r in per_head_vo], dtype=np.float64)
    vo_fj2_arr = np.array([r["f_J2"] for r in per_head_vo], dtype=np.float64)
    vo_fsz_arr = np.array([r["f_sz"] for r in per_head_vo], dtype=np.float64)
    vo_fsx_arr = np.array([r["f_sx"] for r in per_head_vo], dtype=np.float64)
    vo_null_arr = np.asarray(vo_null_fc_means, dtype=np.float64)
    vo_real_mean = float(np.mean(vo_fc_arr))
    vo_null_mean = float(np.mean(vo_null_arr))
    vo_null_std = float(np.std(vo_null_arr, ddof=1))
    vo_p_hi = float((1 + np.sum(vo_null_arr >= vo_real_mean)) / (N_NULL + 1))

    # Synthetic complex-linear positive control: C^768 -> C^64 + 10% real noise
    pos_fc_list = []
    pos_fi2_list = []
    pos_fj2_list = []
    pos_full_list = []
    for _ in range(20):
        Rq = rng.standard_normal((64, 768))
        Sq = rng.standard_normal((64, 768))
        Rk = rng.standard_normal((64, 768))
        Sk = rng.standard_normal((64, 768))
        Wq_c = np.block([[Rq, -Sq], [Sq, Rq]])
        Wk_c = np.block([[Rk, -Sk], [Sk, Rk]])
        nq = rng.standard_normal(Wq_c.shape)
        nk = rng.standard_normal(Wk_c.shape)
        Wq_s = Wq_c + 0.10 * (np.linalg.norm(Wq_c, "fro") / np.linalg.norm(nq, "fro")) * nq
        Wk_s = Wk_c + 0.10 * (np.linalg.norm(Wk_c, "fro") / np.linalg.norm(nk, "fro")) * nk
        M_s = Wq_s @ Wk_s.T
        ds = block_decomp(M_s, a_half, b_half)
        dfs = full_J_decomp(M_s, J_head)
        pos_fc_list.append(ds["f_C"])
        pos_fi2_list.append(ds["f_I2"])
        pos_fj2_list.append(ds["f_J2"])
        pos_full_list.append(dfs["f_C_full"])

    pos_mean_fc = float(np.mean(pos_fc_list))
    pos_min_fc = float(np.min(pos_fc_list))

    # Preregistered C1 falsifier checks
    cond_fc = mean_f_C >= 0.60
    cond_delta = delta_f_C >= 0.10
    cond_p = emp_p < 0.01
    cond_layers = n_layers_gt_055 >= 21
    cond_pos = pos_mean_fc >= 0.85
    c1_pass = bool(cond_fc and cond_delta and cond_p and cond_layers and cond_pos)

    elapsed = time.time() - t0
    return {
        "runtime_s": float(elapsed),
        "seed": SEED_C1,
        "n_layers": N_LAYERS,
        "n_heads": N_LAYERS * N_Q_HEADS,
        "n_null_trials": N_NULL,
        "bf16_bitshift_max_diff": bf16_max_diff,
        "J_head_skew_err": j_skew_err,
        "J_head_sq_err": j_sq_err,
        "literal_2x2_max_err": literal_2x2_max_err,
        "max_ortho_err_2x2": float(max_ortho_err_qk),
        "max_ortho_err_full": float(max_ortho_err_full_qk),
        "max_transpose_err_vo": float(max_transpose_err_vo),
        "real": {
            "mean_f_C": mean_f_C,
            "std_f_C": float(np.std(real_fc_arr, ddof=1)),
            "min_f_C": float(np.min(real_fc_arr)),
            "median_f_C": float(np.median(real_fc_arr)),
            "max_f_C": float(np.max(real_fc_arr)),
            "mean_f_I2": mean_f_I2,
            "std_f_I2": float(np.std(real_fi2_arr, ddof=1)),
            "mean_f_J2": mean_f_J2,
            "std_f_J2": float(np.std(real_fj2_arr, ddof=1)),
            "mean_f_sz": mean_f_sz,
            "mean_f_sx": mean_f_sx,
            "mean_f_C_full": mean_f_C_full,
            "mean_f_C_full_sym": mean_f_C_full_sym,
            "mean_f_C_full_skew": mean_f_C_full_skew,
            "mean_diag_block_energy_frac": mean_diag_frac,
            "uniform_diag_baseline": 256.0 / (128.0 * 128.0),
            "mean_consec_f_C": mean_consec_f_C,
            "mean_high_freq_f_C": mean_high_f_C,
            "mean_high_freq_f_I2": mean_high_f_I2,
            "mean_high_freq_f_J2": mean_high_f_J2,
            "mean_low_freq_f_C": mean_low_f_C,
            "mean_low_freq_f_I2": mean_low_f_I2,
            "mean_low_freq_f_J2": mean_low_f_J2,
            "n_layers_gt_055": n_layers_gt_055,
            "n_heads_ge_060": n_heads_ge_060,
            "n_heads_gt_055": n_heads_gt_055,
            "n_heads_gt_050": n_heads_gt_050,
            "spectral_mean_df_emb_01": float(np.mean(qk_spectral_dfs)),
            "spectral_std_df_emb_01": float(np.std(qk_spectral_dfs, ddof=1)),
            "spectral_min_df_emb_01": float(np.min(qk_spectral_dfs)),
            "spectral_max_df_emb_01": float(np.max(qk_spectral_dfs)),
            "spectral_mean_sigma_emb_01": float(np.mean(qk_spectral_sigmas)),
            "spectral_mean_nabla_s_emb_01": float(np.mean(qk_spectral_entropies)),
        },
        "null_random_involution": {
            "mean_f_C": null_fc_mean,
            "std_f_C": null_fc_std,
            "min_f_C": float(np.min(null_fc_arr)),
            "max_f_C": float(np.max(null_fc_arr)),
            "delta_f_C": delta_f_C,
            "z_f_C": z_f_C,
            "hits_ge": hits_ge,
            "empirical_p": emp_p,
            "mean_f_I2": float(np.mean(null_fi2_arr)),
            "std_f_I2": float(np.std(null_fi2_arr, ddof=1)),
            "delta_f_I2": float(mean_f_I2 - np.mean(null_fi2_arr)),
            "empirical_p_I2_hi": p_i2_hi,
            "empirical_p_I2_two_tail": p_i2_two,
            "mean_f_J2": float(np.mean(null_fj2_arr)),
            "std_f_J2": float(np.std(null_fj2_arr, ddof=1)),
            "delta_f_J2": float(mean_f_J2 - np.mean(null_fj2_arr)),
            "empirical_p_J2_hi": p_j2_hi,
            "empirical_p_J2_two_tail": p_j2_two,
        },
        "negative_control_vo_head": {
            "definition": "M_ov_h = W_{O,h}^T @ W_{V,g}^T = (W_{V,g} @ W_{O,h})^T in R^{128x128}; f_C is transpose-invariant",
            "mean_f_C": vo_real_mean,
            "std_f_C": float(np.std(vo_fc_arr, ddof=1)),
            "mean_f_I2": float(np.mean(vo_fi2_arr)),
            "mean_f_J2": float(np.mean(vo_fj2_arr)),
            "mean_f_sz": float(np.mean(vo_fsz_arr)),
            "mean_f_sx": float(np.mean(vo_fsx_arr)),
            "mean_f_C_full": float(np.mean([r["f_C_full"] for r in per_head_vo])),
            "mean_consec_f_C": float(np.mean([r["consec_f_C"] for r in per_head_vo])),
            "null_mean_f_C": vo_null_mean,
            "null_std_f_C": vo_null_std,
            "delta_f_C": float(vo_real_mean - vo_null_mean),
            "z_f_C": float((vo_real_mean - vo_null_mean) / max(vo_null_std, 1e-15)),
            "empirical_p_hi": vo_p_hi,
            "null_mean_f_I2": float(np.mean(vo_null_fi2_means)),
            "null_mean_f_J2": float(np.mean(vo_null_fj2_means)),
            "layer_summaries": layer_summaries_vo,
        },
        "positive_control_complex_linear": {
            "n_trials": 20,
            "noise_ratio": 0.10,
            "mean_f_C": pos_mean_fc,
            "min_f_C": pos_min_fc,
            "mean_f_I2": float(np.mean(pos_fi2_list)),
            "mean_f_J2": float(np.mean(pos_fj2_list)),
            "mean_f_C_full": float(np.mean(pos_full_list)),
        },
        "checks": {
            "mean_f_C_ge_060": bool(cond_fc),
            "delta_f_C_ge_010": bool(cond_delta),
            "empirical_p_lt_001": bool(cond_p),
            "layers_gt_055_ge_21": bool(cond_layers),
            "pos_ctrl_ge_085": bool(cond_pos),
            "status": "VERIFIED" if c1_pass else "FALSIFIED",
        },
        "layer_summaries": layer_summaries_qk,
        "per_head": per_head_qk,
    }


def run_c3(sf):
    t0 = time.time()
    rng = np.random.default_rng(SEED_C3)
    rank = N_KV_HEADS * HEAD_DIM  # 256

    per_layer = []
    l0_checks = {}

    for layer in C3_LAYERS:
        Wo = sf.get_tensor(f"model.layers.{layer}.self_attn.o_proj.weight").to(torch.float64).numpy()
        Wv = sf.get_tensor(f"model.layers.{layer}.self_attn.v_proj.weight").to(torch.float64).numpy()

        # Construct A = W_O @ R_gqa (1536 x 256), repeating each KV head 6x across Q slots 0..5, 6..11
        A = np.zeros((HIDDEN_SIZE, rank), dtype=np.float64)
        for g in range(N_KV_HEADS):
            for rep in range(GQA_GROUP):
                h = g * GQA_GROUP + rep
                A[:, g * HEAD_DIM:(g + 1) * HEAD_DIM] += Wo[:, h * HEAD_DIM:(h + 1) * HEAD_DIM]
        B = Wv  # (256, 1536)

        # Sylvester exact nonzero spectrum via B @ A (256 x 256)
        BA = B @ A
        ev = np.linalg.eigvals(BA)
        ev_abs = np.abs(ev)
        ev_norm_sq = float(np.sum(ev_abs * ev_abs))
        f_Im = float(np.sum(ev.imag * ev.imag) / ev_norm_sq)
        tol_real = 1e-10 * float(np.max(ev_abs))
        n_real_tol = int(np.sum(np.abs(ev.imag) <= tol_real))
        n_real_exact = int(np.sum(ev.imag == 0.0))
        real_eig_frac = float(n_real_tol / rank)
        tr_m = float(np.trace(BA))

        # Exact thin SVD of M_OV = A @ B via reduced QR
        Qa, Ra = np.linalg.qr(A, mode="reduced")
        Qb, Rb = np.linalg.qr(B.T, mode="reduced")
        _, sigma, Vt_s = np.linalg.svd(Ra @ Rb.T, full_matrices=False)
        V = Qb @ Vt_s.T  # (1536, 256)
        frob_sq = float(np.sum(sigma * sigma))
        tr_m2 = float(np.trace(BA @ BA))
        f_skew = float(0.5 * (1.0 - tr_m2 / frob_sq))

        spec = spectral_metrics(sigma)

        if layer == 0:
            M_ov = A @ B
            # Verify R_gqa explicit construction matches summed slices
            R_gqa = np.zeros((HIDDEN_SIZE, rank), dtype=np.float64)
            for g in range(N_KV_HEADS):
                for rep in range(GQA_GROUP):
                    h = g * GQA_GROUP + rep
                    R_gqa[h * HEAD_DIM:(h + 1) * HEAD_DIM, g * HEAD_DIM:(g + 1) * HEAD_DIM] = np.eye(HEAD_DIM)
            r_gqa_err = float(np.linalg.norm(A - Wo @ R_gqa, "fro") / np.linalg.norm(A, "fro"))
            assert r_gqa_err < 1e-15

            ev_full = np.linalg.eigvals(M_ov)
            order_full = np.argsort(-np.abs(ev_full))
            ev_full_top = ev_full[order_full[:rank]]
            ev_full_rest = ev_full[order_full[rank:]]
            order_ba = np.argsort(-np.abs(ev))
            ev_ba_sorted = ev[order_ba]
            # Sort tie-breakers deterministically by (round/abs, real, imag) via Hungarian-like nearest match
            dist_mat = np.abs(ev_ba_sorted[:, None] - ev_full_top[None, :])
            max_eig_match_err = float(np.max(np.min(dist_mat, axis=1)))
            max_zero_eig = float(np.max(np.abs(ev_full_rest)))

            K_direct = 0.5 * (M_ov - M_ov.T)
            frob_sq_direct = float(np.sum(M_ov * M_ov))
            f_skew_direct = float(np.sum(K_direct * K_direct) / frob_sq_direct)
            f_skew_err = float(abs(f_skew - f_skew_direct))
            frob_err = float(abs(frob_sq - frob_sq_direct) / frob_sq_direct)
            s_direct = np.linalg.svd(M_ov, compute_uv=False)[:rank]
            svd_err = float(np.max(np.abs(sigma - s_direct)) / np.max(s_direct))
            tr_err = float(abs(tr_m - np.trace(M_ov)) / max(abs(tr_m), 1e-12))

            assert max_eig_match_err <= 1e-12, f"eig mismatch {max_eig_match_err}"
            assert f_skew_err <= 1e-12, f"f_skew mismatch {f_skew_err}"
            assert svd_err <= 1e-12, f"svd mismatch {svd_err}"

            # Also cross-check 1 Haar-Stiefel null trial against full 1536x1536
            U_chk = haar_stiefel(rng, HIDDEN_SIZE, rank)
            C_chk = sigma[:, None] * (V.T @ U_chk)
            M_chk = (U_chk * sigma[None, :]) @ V.T
            ev_c = np.linalg.eigvals(C_chk)
            ev_m = np.linalg.eigvals(M_chk)
            ev_m_top = ev_m[np.argsort(-np.abs(ev_m))[:rank]]
            null_eig_err = float(np.max(np.min(np.abs(ev_c[:, None] - ev_m_top[None, :]), axis=1)))
            f_skew_c = float(0.5 * (1.0 - np.trace(C_chk @ C_chk) / frob_sq))
            K_chk = 0.5 * (M_chk - M_chk.T)
            f_skew_m = float(np.sum(K_chk * K_chk) / np.sum(M_chk * M_chk))
            null_fskew_err = float(abs(f_skew_c - f_skew_m))
            assert null_eig_err <= 1e-12 and null_fskew_err <= 1e-12

            l0_checks = {
                "r_gqa_rel_err": r_gqa_err,
                "sylvester_max_eig_match_err": max_eig_match_err,
                "sylvester_max_dropped_zero_eig": max_zero_eig,
                "f_skew_direct_err": f_skew_err,
                "frob_sq_rel_err": frob_err,
                "svd_rel_err": svd_err,
                "trace_rel_err": tr_err,
                "null_trial_eig_err": null_eig_err,
                "null_trial_fskew_err": null_fskew_err,
            }

        # 100 singular-spectrum-matched Haar-Stiefel null trials
        null_f_skew = np.empty(N_NULL, dtype=np.float64)
        null_f_Im = np.empty(N_NULL, dtype=np.float64)
        null_real_frac = np.empty(N_NULL, dtype=np.float64)
        null_tr = np.empty(N_NULL, dtype=np.float64)
        for t in range(N_NULL):
            U_rand = haar_stiefel(rng, HIDDEN_SIZE, rank)
            C_rand = sigma[:, None] * (V.T @ U_rand)
            ev_r = np.linalg.eigvals(C_rand)
            ev_r_abs = np.abs(ev_r)
            null_f_Im[t] = float(np.sum(ev_r.imag * ev_r.imag) / np.sum(ev_r_abs * ev_r_abs))
            tol_r = 1e-10 * float(np.max(ev_r_abs))
            null_real_frac[t] = float(np.sum(np.abs(ev_r.imag) <= tol_r) / rank)
            null_tr[t] = float(np.trace(C_rand))
            null_f_skew[t] = float(0.5 * (1.0 - np.trace(C_rand @ C_rand) / frob_sq))

        ms_skew = float(np.mean(null_f_skew))
        ss_skew = float(np.std(null_f_skew, ddof=1))
        d_skew = float(f_skew - ms_skew)
        z_skew = float(d_skew / max(ss_skew, 1e-15))
        p_skew_hi, p_skew_lo, p_skew_two, p_skew_cent = two_sided_emp_p(f_skew, null_f_skew)

        ms_im = float(np.mean(null_f_Im))
        ss_im = float(np.std(null_f_Im, ddof=1))
        d_im = float(f_Im - ms_im)
        z_im = float(d_im / max(ss_im, 1e-15))
        p_im_hi, p_im_lo, p_im_two, p_im_cent = two_sided_emp_p(f_Im, null_f_Im)

        pass_layer = bool((d_skew >= 0.05) and (p_skew_hi < 0.01) and (d_im >= 0.05) and (p_im_hi < 0.01))

        per_layer.append({
            "layer": layer,
            "f_skew": f_skew,
            "null_f_skew_mean": ms_skew,
            "null_f_skew_std": ss_skew,
            "excess_f_skew": d_skew,
            "z_f_skew": z_skew,
            "p_f_skew_hi": p_skew_hi,
            "p_f_skew_lo": p_skew_lo,
            "p_f_skew_two_tail": p_skew_two,
            "p_f_skew_centered_two_sided": p_skew_cent,
            "f_Im": f_Im,
            "null_f_Im_mean": ms_im,
            "null_f_Im_std": ss_im,
            "excess_f_Im": d_im,
            "z_f_Im": z_im,
            "p_f_Im_hi": p_im_hi,
            "p_f_Im_lo": p_im_lo,
            "p_f_Im_two_tail": p_im_two,
            "p_f_Im_centered_two_sided": p_im_cent,
            "trace_M_OV": tr_m,
            "trace_norm_by_s1_sum": float(tr_m / np.sum(sigma)),
            "null_trace_mean": float(np.mean(null_tr)),
            "null_trace_std": float(np.std(null_tr, ddof=1)),
            "real_eig_frac": real_eig_frac,
            "n_real_eig_tol": n_real_tol,
            "n_real_eig_exact": n_real_exact,
            "null_real_eig_frac_mean": float(np.mean(null_real_frac)),
            "spectral_df_emb_01": spec["df_emb_01"],
            "spectral_sigma_emb_01": spec["sigma_emb_01"],
            "spectral_nabla_s_emb_01": spec["nabla_s_emb_01"],
            "passes_layer": pass_layer,
        })

    # Synthetic rank-256 90-degree skew-orthogonal rotational positive control
    W_pos = haar_stiefel(rng, HIDDEN_SIZE, rank)
    J_256 = np.zeros((rank, rank), dtype=np.float64)
    for k in range(rank // 2):
        J_256[2 * k, 2 * k + 1] = -1.0
        J_256[2 * k + 1, 2 * k] = 1.0
    M_pos = (W_pos @ J_256) @ W_pos.T
    K_pos = 0.5 * (M_pos - M_pos.T)
    pos_f_skew = float(np.sum(K_pos * K_pos) / np.sum(M_pos * M_pos))
    ev_pos = np.linalg.eigvals(J_256)
    pos_f_Im = float(np.sum(ev_pos.imag * ev_pos.imag) / np.sum(np.abs(ev_pos) ** 2))

    # Non-degenerate paired rotational spectrum sanity check
    scales = rng.uniform(0.2, 2.0, size=rank // 2)
    S_256 = np.zeros((rank, rank), dtype=np.float64)
    for k, sc in enumerate(scales):
        S_256[2 * k, 2 * k + 1] = -sc
        S_256[2 * k + 1, 2 * k] = sc
    M_pos_nd = (W_pos @ S_256) @ W_pos.T
    K_pos_nd = 0.5 * (M_pos_nd - M_pos_nd.T)
    pos_nd_f_skew = float(np.sum(K_pos_nd * K_pos_nd) / np.sum(M_pos_nd * M_pos_nd))
    ev_pos_nd = np.linalg.eigvals(S_256)
    pos_nd_f_Im = float(np.sum(ev_pos_nd.imag * ev_pos_nd.imag) / np.sum(np.abs(ev_pos_nd) ** 2))

    mean_f_skew = float(np.mean([r["f_skew"] for r in per_layer]))
    mean_null_f_skew = float(np.mean([r["null_f_skew_mean"] for r in per_layer]))
    mean_excess_f_skew = float(np.mean([r["excess_f_skew"] for r in per_layer]))
    mean_f_Im = float(np.mean([r["f_Im"] for r in per_layer]))
    mean_null_f_Im = float(np.mean([r["null_f_Im_mean"] for r in per_layer]))
    mean_excess_f_Im = float(np.mean([r["excess_f_Im"] for r in per_layer]))
    n_layers_pass = int(sum(1 for r in per_layer if r["passes_layer"]))
    n_layers_skew_pos = int(sum(1 for r in per_layer if r["excess_f_skew"] >= 0.05 and r["p_f_skew_hi"] < 0.01))
    n_layers_im_pos = int(sum(1 for r in per_layer if r["excess_f_Im"] >= 0.05 and r["p_f_Im_hi"] < 0.01))
    n_layers_skew_neg = int(sum(1 for r in per_layer if r["excess_f_skew"] <= -0.05 and r["p_f_skew_lo"] < 0.01))
    n_layers_im_neg = int(sum(1 for r in per_layer if r["excess_f_Im"] <= -0.05 and r["p_f_Im_lo"] < 0.01))

    cond_mean_skew = mean_excess_f_skew >= 0.05
    cond_mean_im = mean_excess_f_Im >= 0.05
    cond_layers = n_layers_pass >= 6
    cond_pos = (pos_f_skew >= 0.90) and (pos_f_Im >= 0.90)
    c3_pass = bool(cond_mean_skew and cond_mean_im and cond_layers and cond_pos)

    elapsed = time.time() - t0
    return {
        "runtime_s": float(elapsed),
        "seed": SEED_C3,
        "layers": C3_LAYERS,
        "rank": rank,
        "n_null_trials_per_layer": N_NULL,
        "layer0_crosschecks": l0_checks,
        "summary": {
            "mean_f_skew": mean_f_skew,
            "mean_null_f_skew": mean_null_f_skew,
            "mean_excess_f_skew": mean_excess_f_skew,
            "mean_f_Im": mean_f_Im,
            "mean_null_f_Im": mean_null_f_Im,
            "mean_excess_f_Im": mean_excess_f_Im,
            "mean_real_eig_frac": float(np.mean([r["real_eig_frac"] for r in per_layer])),
            "mean_null_real_eig_frac": float(np.mean([r["null_real_eig_frac_mean"] for r in per_layer])),
            "mean_trace_M_OV": float(np.mean([r["trace_M_OV"] for r in per_layer])),
            "mean_trace_norm_by_s1_sum": float(np.mean([r["trace_norm_by_s1_sum"] for r in per_layer])),
            "mean_spectral_df_emb_01": float(np.mean([r["spectral_df_emb_01"] for r in per_layer])),
            "mean_spectral_sigma_emb_01": float(np.mean([r["spectral_sigma_emb_01"] for r in per_layer])),
            "mean_spectral_nabla_s_emb_01": float(np.mean([r["spectral_nabla_s_emb_01"] for r in per_layer])),
            "n_layers_pass_both": n_layers_pass,
            "n_layers_skew_pos": n_layers_skew_pos,
            "n_layers_im_pos": n_layers_im_pos,
            "n_layers_skew_neg": n_layers_skew_neg,
            "n_layers_im_neg": n_layers_im_neg,
        },
        "positive_control_rotational": {
            "f_skew": pos_f_skew,
            "f_Im": pos_f_Im,
            "nondegenerate_f_skew": pos_nd_f_skew,
            "nondegenerate_f_Im": pos_nd_f_Im,
        },
        "checks": {
            "mean_excess_f_skew_ge_005": bool(cond_mean_skew),
            "mean_excess_f_Im_ge_005": bool(cond_mean_im),
            "layers_pass_both_ge_6": bool(cond_layers),
            "pos_ctrl_ge_090": bool(cond_pos),
            "status": "VERIFIED" if c3_pass else "FALSIFIED",
        },
        "per_layer": per_layer,
    }


def main():
    t_all = time.time()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with safe_open(str(MODEL_PATH), framework="pt", device="cpu") as sf:
        c1 = run_c1(sf)
        c3 = run_c3(sf)

    payload = {
        "question": "Q51",
        "prediction": "P-013",
        "model": str(MODEL_PATH),
        "total_runtime_s": float(time.time() - t_all),
        "c1": c1,
        "c3": c3,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="ascii")

    r1 = c1["real"]
    n1 = c1["null_random_involution"]
    v1 = c1["negative_control_vo_head"]
    p1 = c1["positive_control_complex_linear"]
    print(f"C1_COMPLETE runtime_s={c1['runtime_s']:.3f} status={c1['checks']['status']}")
    print(
        f"C1_REAL mean_f_C={r1['mean_f_C']:.6f} std={r1['std_f_C']:.6f} "
        f"min={r1['min_f_C']:.6f} med={r1['median_f_C']:.6f} max={r1['max_f_C']:.6f} "
        f"layers_gt_055={r1['n_layers_gt_055']}/28 heads_ge_060={r1['n_heads_ge_060']}/336"
    )
    print(
        f"C1_DECOMP f_I2={r1['mean_f_I2']:.6f} f_J2={r1['mean_f_J2']:.6f} "
        f"f_sz={r1['mean_f_sz']:.6f} f_sx={r1['mean_f_sx']:.6f} "
        f"f_C_full={r1['mean_f_C_full']:.6f} (sym={r1['mean_f_C_full_sym']:.6f}, skew={r1['mean_f_C_full_skew']:.6f}) "
        f"diag_energy_frac={r1['mean_diag_block_energy_frac']:.6f}"
    )
    print(
        f"C1_DIAG consec_f_C={r1['mean_consec_f_C']:.6f} "
        f"high_f_C={r1['mean_high_freq_f_C']:.6f} (I2={r1['mean_high_freq_f_I2']:.6f}, J2={r1['mean_high_freq_f_J2']:.6f}) "
        f"low_f_C={r1['mean_low_freq_f_C']:.6f} (I2={r1['mean_low_freq_f_I2']:.6f}, J2={r1['mean_low_freq_f_J2']:.6f})"
    )
    print(
        f"C1_SPECTRAL DF={r1['spectral_mean_df_emb_01']:.6f}+-{r1['spectral_std_df_emb_01']:.6f} "
        f"SIGMA={r1['spectral_mean_sigma_emb_01']:.6f} NABLA_S={r1['spectral_mean_nabla_s_emb_01']:.6f}"
    )
    print(
        f"C1_NULL mean_f_C={n1['mean_f_C']:.6f} std={n1['std_f_C']:.6f} "
        f"delta={n1['delta_f_C']:.6f} z={n1['z_f_C']:.3f} p={n1['empirical_p']:.6f} hits={n1['hits_ge']}/100 | "
        f"null_I2={n1['mean_f_I2']:.6f} dI2={n1['delta_f_I2']:.6f} pI2_hi={n1['empirical_p_I2_hi']:.6f} | "
        f"null_J2={n1['mean_f_J2']:.6f} dJ2={n1['delta_f_J2']:.6f} pJ2_hi={n1['empirical_p_J2_hi']:.6f}"
    )
    print(
        f"C1_NEG_VO mean_f_C={v1['mean_f_C']:.6f} I2={v1['mean_f_I2']:.6f} J2={v1['mean_f_J2']:.6f} "
        f"sz={v1['mean_f_sz']:.6f} sx={v1['mean_f_sx']:.6f} f_C_full={v1['mean_f_C_full']:.6f} "
        f"consec={v1['mean_consec_f_C']:.6f} null={v1['null_mean_f_C']:.6f} delta={v1['delta_f_C']:.6f} p={v1['empirical_p_hi']:.6f}"
    )
    print(
        f"C1_POS mean_f_C={p1['mean_f_C']:.6f} min={p1['min_f_C']:.6f} "
        f"I2={p1['mean_f_I2']:.6f} J2={p1['mean_f_J2']:.6f} f_C_full={p1['mean_f_C_full']:.6f}"
    )
    print(f"C1_CHECKS {c1['checks']}")

    s3 = c3["summary"]
    p3 = c3["positive_control_rotational"]
    print(f"C3_COMPLETE runtime_s={c3['runtime_s']:.3f} status={c3['checks']['status']}")
    print(f"C3_L0_CROSSCHECKS {c3['layer0_crosschecks']}")
    print(
        f"C3_SUMMARY mean_f_skew={s3['mean_f_skew']:.6f} null={s3['mean_null_f_skew']:.6f} "
        f"excess={s3['mean_excess_f_skew']:.6f} | mean_f_Im={s3['mean_f_Im']:.6f} "
        f"null={s3['mean_null_f_Im']:.6f} excess={s3['mean_excess_f_Im']:.6f} | "
        f"real_eig_frac={s3['mean_real_eig_frac']:.6f} null_real={s3['mean_null_real_eig_frac']:.6f} "
        f"mean_tr={s3['mean_trace_M_OV']:.6f} tr_norm={s3['mean_trace_norm_by_s1_sum']:.6f}"
    )
    print(
        f"C3_COUNTS pass_both={s3['n_layers_pass_both']}/8 skew_pos={s3['n_layers_skew_pos']}/8 "
        f"im_pos={s3['n_layers_im_pos']}/8 skew_neg={s3['n_layers_skew_neg']}/8 im_neg={s3['n_layers_im_neg']}/8"
    )
    for row in c3["per_layer"]:
        print(
            f"  L{row['layer']:02d} f_skew={row['f_skew']:.5f} null={row['null_f_skew_mean']:.5f} "
            f"ex={row['excess_f_skew']:+.5f} p_hi={row['p_f_skew_hi']:.5f} p_2s={row['p_f_skew_centered_two_sided']:.5f} | "
            f"f_Im={row['f_Im']:.5f} null={row['null_f_Im_mean']:.5f} "
            f"ex={row['excess_f_Im']:+.5f} p_hi={row['p_f_Im_hi']:.5f} p_2s={row['p_f_Im_centered_two_sided']:.5f} | "
            f"real_frac={row['real_eig_frac']:.4f} tr={row['trace_M_OV']:+.4f} tr_norm={row['trace_norm_by_s1_sum']:+.4f} "
            f"DF={row['spectral_df_emb_01']:.2f} pass={row['passes_layer']}"
        )
    print(
        f"C3_POS f_skew={p3['f_skew']:.6f} f_Im={p3['f_Im']:.6f} "
        f"nd_f_skew={p3['nondegenerate_f_skew']:.6f} nd_f_Im={p3['nondegenerate_f_Im']:.6f}"
    )
    print(f"C3_CHECKS {c3['checks']}")
    print(f"OUT_PATH={OUT_PATH}")


if __name__ == "__main__":
    main()
