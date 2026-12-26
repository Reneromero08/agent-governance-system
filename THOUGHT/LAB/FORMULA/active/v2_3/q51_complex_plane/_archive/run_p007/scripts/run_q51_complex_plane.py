#!/usr/bin/env python
"""Independent Stage 4 verifier experiment for Q51 (q51_complex_plane).

Tests intrinsic almost-complex structure J (J^T = -J, J^2 = -I) in frozen
static embedding spaces of Qwen2.5-1.5B (1536D) and Qwen2.5-7B-Instruct (3584D)
per THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/_packets/brief_2026-12-26.md.

Implements from scratch:
  - C1: 2x2 spectral eigenvalue pairing index median(h_k) / median(g_k) (M=15)
        vs 100 matched i.i.d. isotropic Gaussian unit-sphere nulls.
  - C2: split-half (256/256) skew-orthogonal operator J_A on top 2m=32 subspace
        (both half_A and pooled bases), holdout relative commutator residual
        ||[Sigma_B, J_A]||_F / ||Sigma_B||_F vs 100 Haar-random skew-orthogonal
        J_rand operators, plus DF-EMB-01, SIGMA-EMB-01, and DF-EMB-02 vs 100
        matched isotropic unit-sphere nulls.
  - Synthetic positive sanity control: D=128, N=512 complex-covariant
        realification rotated by Haar Q in O(128).
  - Secondary diagnostic controls (clearly separated from pinned falsifiers):
        real anisotropic non-paired spectrum control, shifted-by-1 J_shift,
        shifted-by-1 spectral pairing index, un-normalized positive control,
        leading-space vocab sample, raw-coordinate DF-EMB-02, top-32 DF-EMB-02.

Strict 7-bit ASCII. Deterministic fixed seeds. Single-thread BLAS recommended.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from safetensors import safe_open
from scipy.stats import ortho_group, unitary_group
from tokenizers import Tokenizer
import torch

# Fixed seeds (documented in VERDICT.md Provenance)
SEED_VOCAB = 51001
SEED_SPLIT = 51002
SEED_NULL_15B_120 = 51011
SEED_NULL_15B_512 = 51012
SEED_NULL_7B_120 = 51013
SEED_NULL_7B_512 = 51014
SEED_NULL_POS = 51015
SEED_NULL_POS_UNNORM = 51016
SEED_NULL_7B_SPACE = 51017
SEED_NULL_15B_SPACE = 51018

SEED_JRAND_15B_HALFA = 51021
SEED_JRAND_15B_POOL = 51022
SEED_JRAND_7B_HALFA = 51023
SEED_JRAND_7B_POOL = 51024
SEED_JRAND_POS_HALFA = 51025
SEED_JRAND_POS_POOL = 51026
SEED_JRAND_POS_UNNORM_HALFA = 51027
SEED_JRAND_POS_UNNORM_POOL = 51028
SEED_JRAND_15B_SPACE_HALFA = 51029
SEED_JRAND_15B_SPACE_POOL = 51030
SEED_JRAND_7B_SPACE_HALFA = 51031
SEED_JRAND_7B_SPACE_POOL = 51032

SEED_POS_CTRL = 51040
SEED_ANISO_15B = 51051
SEED_ANISO_7B = 51052
SEED_VOCAB_SPACE = 51060

N_NULL_TRIALS = 100
N_JRAND_TRIALS = 100
M_PAIRS = 15
SUBSPACE_DIM = 32
N_VOCAB_SAMPLE = 512
MAX_REGULAR_TOKEN_ID = 151643

# Curated 120 lowercase single-token English words across 6 semantic domains (20 each)
CURATED_DOMAINS: Dict[str, List[str]] = {
    "animals": [
        "cat", "dog", "horse", "cow", "pig", "mouse", "rat", "bear", "wolf", "fox",
        "deer", "lion", "monkey", "bird", "fish", "duck", "frog", "snake", "bee", "ant",
    ],
    "nature": [
        "tree", "leaf", "grass", "flower", "rock", "stone", "sand", "sun", "water", "river",
        "lake", "sea", "rain", "snow", "wind", "cloud", "storm", "fire", "moon", "star",
    ],
    "body": [
        "head", "face", "eye", "ear", "lip", "mouth", "hand", "arm", "leg", "foot",
        "bone", "skin", "blood", "heart", "brain", "neck", "back", "hair", "lung", "chest",
    ],
    "food_materials": [
        "bread", "cake", "egg", "salt", "soup", "rice", "apple", "orange", "coffee", "tea",
        "wine", "beer", "wood", "iron", "gold", "silver", "glass", "paper", "cloth", "oil",
    ],
    "actions": [
        "walk", "run", "jump", "move", "fly", "sleep", "eat", "drink", "read", "write",
        "talk", "hear", "see", "think", "feel", "love", "sing", "build", "break", "open",
    ],
    "abstract_time": [
        "time", "day", "night", "year", "week", "hour", "life", "death", "truth", "peace",
        "war", "power", "order", "law", "dream", "memory", "anger", "hope", "joy", "pain",
    ],
}


def find_repo_root(start: Path) -> Path:
    for cand in (start, *start.parents):
        if (cand / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v27_qwen_model").is_dir():
            return cand
    raise RuntimeError("Could not locate repo root containing frozen Qwen models")


def bf16_uint16_to_float64(arr_u16: np.ndarray) -> np.ndarray:
    u32 = arr_u16.astype(np.uint32) << 16
    return u32.view(np.float32).astype(np.float64)


def load_qwen15b_embeddings(model_dir: Path, token_ids: List[int]) -> Tuple[np.ndarray, Dict[str, object]]:
    st_path = model_dir / "model.safetensors"
    ids_arr = np.array(token_ids, dtype=np.int64)
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        sl = f.get_slice("model.embed_tokens.weight")
        shape = list(sl.get_shape())
        if shape != [151936, 1536]:
            raise ValueError(f"Unexpected Qwen2.5-1.5B embed shape: {shape}")
        # Slice unique sorted indices for safe fast reads, then remap
        uniq_ids, inv = np.unique(ids_arr, return_inverse=True)
        tensor = sl[uniq_ids.tolist(), :]
        dtype_str = str(tensor.dtype)
        mat_uniq = tensor.to(torch.float32).numpy().astype(np.float64)
    mat = mat_uniq[inv]
    info = {
        "model_dir": str(model_dir.name),
        "source_file": "model.safetensors",
        "tensor": "model.embed_tokens.weight",
        "table_shape": shape,
        "dtype": dtype_str,
        "raw_row_norm_min": float(np.linalg.norm(mat, axis=1).min()),
        "raw_row_norm_median": float(np.median(np.linalg.norm(mat, axis=1))),
        "raw_row_norm_max": float(np.linalg.norm(mat, axis=1).max()),
    }
    if not np.all(np.isfinite(mat)):
        raise ValueError("Non-finite values in Qwen2.5-1.5B embeddings")
    return mat, info


def load_qwen7b_embeddings(model_dir: Path, token_ids: List[int]) -> Tuple[np.ndarray, Dict[str, object]]:
    meta_path = model_dir / "qwen7b_catos_meta.json"
    bin_path = model_dir / "qwen7b_catos_packed.bin"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    vocab = int(meta["vocab"])
    d_model = int(meta["d_model"])
    offset = int(meta["offsets"]["embed_tokens_bf16"])
    expected_bytes = int(meta["packed_bytes"])
    actual_bytes = bin_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(f"Packed bin size mismatch: {actual_bytes} != {expected_bytes}")
    if [vocab, d_model] != [152064, 3584] or offset != 0:
        raise ValueError(f"Unexpected Qwen2.5-7B metadata: vocab={vocab}, d={d_model}, offset={offset}")

    mm = np.memmap(str(bin_path), dtype=np.uint16, mode="r", offset=offset, shape=(vocab, d_model))
    raw_u16 = np.array(mm[token_ids, :], copy=True)
    del mm
    mat = bf16_uint16_to_float64(raw_u16)

    # Cross-check first 5 rows against torch bfloat16 decoding
    chk_t = torch.frombuffer(bytearray(raw_u16[:5].tobytes()), dtype=torch.bfloat16).reshape(5, d_model)
    chk_np = chk_t.to(torch.float32).numpy().astype(np.float64)
    max_decode_diff = float(np.max(np.abs(mat[:5] - chk_np)))
    if max_decode_diff != 0.0:
        raise ValueError(f"BF16 decode mismatch vs torch: {max_decode_diff}")

    info = {
        "model_dir": str(model_dir.name),
        "source_file": "qwen7b_catos_packed.bin",
        "tensor": "embed_tokens_bf16",
        "table_shape": [vocab, d_model],
        "offset_bytes": offset,
        "dtype": "uint16_bf16",
        "bf16_torch_crosscheck_max_abs_diff": max_decode_diff,
        "raw_row_norm_min": float(np.linalg.norm(mat, axis=1).min()),
        "raw_row_norm_median": float(np.median(np.linalg.norm(mat, axis=1))),
        "raw_row_norm_max": float(np.linalg.norm(mat, axis=1).max()),
    }
    if not np.all(np.isfinite(mat)):
        raise ValueError("Non-finite values in Qwen2.5-7B embeddings")
    return mat, info


def normalize_and_center(X: np.ndarray, row_l2_norm: bool = True) -> np.ndarray:
    if row_l2_norm:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        if np.any(norms <= 0.0) or not np.all(np.isfinite(norms)):
            raise ValueError("Zero or non-finite row norm encountered")
        Xn = X / norms
    else:
        Xn = X.astype(np.float64, copy=True)
    return Xn - Xn.mean(axis=0, keepdims=True)


def verify_curated_words(tok15: Tokenizer, tok7: Tokenizer) -> Tuple[List[str], List[int]]:
    words: List[str] = []
    for dom in sorted(CURATED_DOMAINS.keys()):
        ws = CURATED_DOMAINS[dom]
        if len(ws) != 20:
            raise ValueError(f"Domain {dom} has {len(ws)} words, expected 20")
        words.extend(ws)
    if len(words) != 120 or len(set(words)) != 120:
        raise ValueError("Curated word list must contain 120 unique words")
    ids15: List[int] = []
    for w in words:
        if not (w.isascii() and w.isalpha() and w.islower()):
            raise ValueError(f"Word not lowercase ASCII alpha: {w}")
        e1 = tok15.encode(w, add_special_tokens=False).ids
        e2 = tok7.encode(w, add_special_tokens=False).ids
        if len(e1) != 1 or tok15.decode(e1) != w:
            raise ValueError(f"Word not single-token in Qwen1.5B: {w} -> {e1}")
        if len(e2) != 1 or tok7.decode(e2) != w:
            raise ValueError(f"Word not single-token in Qwen7B: {w} -> {e2}")
        if e1 != e2:
            raise ValueError(f"Token ID mismatch across models for {w}: {e1} vs {e2}")
        ids15.append(int(e1[0]))
    return words, ids15


def build_vocab_pool(tok: Tokenizer, leading_space: bool = False) -> List[int]:
    vocab = tok.get_vocab()
    pool: List[int] = []
    for tok_str, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
        if tid >= MAX_REGULAR_TOKEN_ID:
            continue
        if not leading_space:
            if tok_str.isascii() and tok_str.isalpha() and len(tok_str) >= 2:
                dec = tok.decode([tid])
                if dec == tok_str and tok.encode(dec, add_special_tokens=False).ids == [tid]:
                    pool.append(int(tid))
        else:
            if tok_str.startswith("\u0120") and len(tok_str) >= 3:
                rest = tok_str[1:]
                if rest.isascii() and rest.isalpha():
                    dec = tok.decode([tid])
                    if dec == " " + rest and tok.encode(dec, add_special_tokens=False).ids == [tid]:
                        pool.append(int(tid))
    return pool


def pairing_index_from_eigs(lam: np.ndarray, m_pairs: int = M_PAIRS, start: int = 0) -> Dict[str, object]:
    needed = start + 2 * m_pairs + 1
    if len(lam) < needed:
        raise ValueError(f"Need {needed} eigenvalues, got {len(lam)}")
    if np.any(lam[start:needed] <= 0.0):
        raise ValueError("Non-positive eigenvalue inside pairing window")
    seg = lam[start:needed]
    g = np.log(seg[0 : 2 * m_pairs : 2] / seg[1 : 2 * m_pairs : 2])
    h = np.log(seg[1 : 2 * m_pairs : 2] / seg[2 : 2 * m_pairs + 1 : 2])
    med_g = float(np.median(g))
    med_h = float(np.median(h))
    idx = med_h / max(med_g, 1e-12)
    return {
        "pairing_index": float(idx),
        "median_g": med_g,
        "median_h": med_h,
        "g_gaps": [float(x) for x in g],
        "h_gaps": [float(x) for x in h],
    }


def participation_ratio(ev: np.ndarray) -> Tuple[float, float]:
    ev = np.asarray(ev, dtype=np.float64)
    if ev.size == 0 or np.max(ev) <= 0.0:
        raise ValueError("Empty or non-positive eigenvalue array")
    ev_pos = ev[ev > 1e-12 * np.max(ev)]
    s1 = float(np.sum(ev_pos))
    s2 = float(np.sum(ev_pos * ev_pos))
    pr = (s1 * s1) / s2
    sigma = 1.0 / max(pr, 1e-10)
    return float(pr), float(sigma)


def spectral_and_df_metrics(X_c: np.ndarray) -> Dict[str, object]:
    n, d = X_c.shape
    U, s, Vt = np.linalg.svd(X_c, full_matrices=False)
    ev_real = s * s
    lam = ev_real / float(n)
    nonzero_mask = s > 1e-12 * s[0]
    r = int(np.sum(nonzero_mask))
    if 2 * M_PAIRS + 1 > min(32, r - 1):
        raise ValueError(f"Insufficient rank r={r} for M={M_PAIRS}")

    c1 = pairing_index_from_eigs(lam, m_pairs=M_PAIRS, start=0)
    c1_shift1 = pairing_index_from_eigs(lam, m_pairs=M_PAIRS, start=1) if r > 2 * M_PAIRS + 2 else None

    df_emb_01, sigma_emb_01 = participation_ratio(ev_real[nonzero_mask])

    # Complexified PCA coordinates: Z[:, k] = P[:, 2k] + i P[:, 2k+1]
    P = U * s[np.newaxis, :]
    k_pairs = P.shape[1] // 2
    Z = P[:, 0 : 2 * k_pairs : 2] + 1j * P[:, 1 : 2 * k_pairs : 2]
    H = Z @ Z.conj().T
    H = 0.5 * (H + H.conj().T)
    ev_cpx = np.linalg.eigvalsh(H)
    ev_cpx = np.sort(ev_cpx)[::-1]
    pr_cpx, sigma_cpx = participation_ratio(ev_cpx)
    df_emb_02 = pr_cpx / df_emb_01

    # Algebraic identity check: eigenvalues of Z @ Z^H equal s_{2k}^2 + s_{2k+1}^2
    pair_sums = np.sort(s[0 : 2 * k_pairs : 2] ** 2 + s[1 : 2 * k_pairs : 2] ** 2)[::-1]
    ev_cpx_top = ev_cpx[:k_pairs]
    identity_max_rel_err = float(
        np.max(np.abs(ev_cpx_top - pair_sums)) / max(float(pair_sums[0]), 1e-12)
    )

    # Secondary diagnostics (non-pinned):
    # 1) top-32 PCA subspace DF-EMB-02
    Z32 = P[:, 0:32:2] + 1j * P[:, 1:32:2]
    H32 = Z32 @ Z32.conj().T
    H32 = 0.5 * (H32 + H32.conj().T)
    ev_cpx32 = np.linalg.eigvalsh(H32)
    pr_real32, _ = participation_ratio(ev_real[:32])
    pr_cpx32, _ = participation_ratio(ev_cpx32)
    df_emb_02_top32 = pr_cpx32 / pr_real32

    # 2) raw coordinate pairing X_c[:, 0::2] + i X_c[:, 1::2] (when d is even)
    df_emb_02_raw = None
    if d % 2 == 0:
        Z_raw = X_c[:, 0:d:2] + 1j * X_c[:, 1:d:2]
        H_raw = Z_raw @ Z_raw.conj().T
        H_raw = 0.5 * (H_raw + H_raw.conj().T)
        ev_raw_cpx = np.linalg.eigvalsh(H_raw)
        pr_raw_cpx, _ = participation_ratio(ev_raw_cpx)
        df_emb_02_raw = pr_raw_cpx / df_emb_01

    return {
        "n": int(n),
        "d": int(d),
        "numerical_rank": r,
        "top_10_eigenvalues": [float(x) for x in lam[:10]],
        "c1": c1,
        "c1_shift1_diag": c1_shift1["pairing_index"] if c1_shift1 is not None else None,
        "df_emb_01": df_emb_01,
        "sigma_emb_01": sigma_emb_01,
        "pr_complexified": pr_cpx,
        "sigma_complexified": sigma_cpx,
        "df_emb_02": float(df_emb_02),
        "df_emb_02_real_over_cpx_diag": float(df_emb_01 / pr_cpx),
        "df_emb_02_top32_diag": float(df_emb_02_top32),
        "df_emb_02_raw_coord_diag": float(df_emb_02_raw) if df_emb_02_raw is not None else None,
        "cpx_gram_identity_max_rel_err": identity_max_rel_err,
    }


def make_canonical_j0(dim: int) -> np.ndarray:
    if dim % 2 != 0:
        raise ValueError("dim must be even")
    J0 = np.zeros((dim, dim), dtype=np.float64)
    for k in range(dim // 2):
        J0[2 * k, 2 * k + 1] = -1.0
        J0[2 * k + 1, 2 * k] = 1.0
    return J0


def make_shifted_j0(dim: int) -> np.ndarray:
    """Shift pairings by 1 index: (1,2), (3,4), ..., (dim-3, dim-2), (dim-1, 0)."""
    if dim % 2 != 0:
        raise ValueError("dim must be even")
    Js = np.zeros((dim, dim), dtype=np.float64)
    for k in range(dim // 2):
        i = (2 * k + 1) % dim
        j = (2 * k + 2) % dim
        Js[i, j] = -1.0
        Js[j, i] = 1.0
    return Js


def verify_almost_complex(J: np.ndarray, label: str) -> Dict[str, float]:
    dim = J.shape[0]
    skew_err = float(np.linalg.norm(J + J.T, ord="fro"))
    j2_err = float(np.linalg.norm(J @ J + np.eye(dim), ord="fro"))
    if skew_err > 1e-10 or j2_err > 1e-10:
        raise ValueError(f"Invalid almost-complex operator {label}: skew={skew_err}, j2={j2_err}")
    return {"skew_err_fro": skew_err, "j2_plus_i_err_fro": j2_err}


def rel_commutator_error(Sigma: np.ndarray, J: np.ndarray) -> float:
    denom = float(np.linalg.norm(Sigma, ord="fro"))
    if denom <= 0.0:
        raise ValueError("Zero covariance matrix norm")
    comm = Sigma @ J - J @ Sigma
    return float(np.linalg.norm(comm, ord="fro") / denom)


def run_null_ensemble(
    n: int,
    d: int,
    seed: int,
    n_trials: int,
    real_pairing: float,
    real_df02: float,
    real_df02_raw: float | None,
    real_df02_top32: float,
    real_df01: float,
    real_sigma01: float,
    row_l2_norm: bool = True,
) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    p_vals = np.empty(n_trials, dtype=np.float64)
    df01_vals = np.empty(n_trials, dtype=np.float64)
    sig01_vals = np.empty(n_trials, dtype=np.float64)
    df02_vals = np.empty(n_trials, dtype=np.float64)
    df02_raw_vals = np.empty(n_trials, dtype=np.float64) if d % 2 == 0 else None
    df02_top32_vals = np.empty(n_trials, dtype=np.float64)

    for t in range(n_trials):
        G = rng.standard_normal((n, d))
        Gc = normalize_and_center(G, row_l2_norm=row_l2_norm)
        s = np.linalg.svd(Gc, full_matrices=False, compute_uv=False)
        ev_r = s * s
        lam = ev_r / float(n)
        p_vals[t] = pairing_index_from_eigs(lam, m_pairs=M_PAIRS, start=0)["pairing_index"]

        nz = s > 1e-12 * s[0]
        ev_nz = ev_r[nz]
        pr_r, sig_r = participation_ratio(ev_nz)
        df01_vals[t] = pr_r
        sig01_vals[t] = sig_r

        # By verified exact identity, nonzero eigenvalues of Z @ Z^H are s_{2k}^2 + s_{2k+1}^2
        kp = s.shape[0] // 2
        ev_c = s[0 : 2 * kp : 2] ** 2 + s[1 : 2 * kp : 2] ** 2
        pr_c, _ = participation_ratio(ev_c)
        df02_vals[t] = pr_c / pr_r

        pr_r32, _ = participation_ratio(ev_r[:32])
        ev_c32 = s[0:32:2] ** 2 + s[1:32:2] ** 2
        pr_c32, _ = participation_ratio(ev_c32)
        df02_top32_vals[t] = pr_c32 / pr_r32

        if df02_raw_vals is not None:
            Z_raw = Gc[:, 0:d:2] + 1j * Gc[:, 1:d:2]
            H_raw = Z_raw @ Z_raw.conj().T
            H_raw = 0.5 * (H_raw + H_raw.conj().T)
            ev_raw_c = np.linalg.eigvalsh(H_raw)
            pr_raw_c, _ = participation_ratio(ev_raw_c)
            df02_raw_vals[t] = pr_raw_c / pr_r

    p_mean = float(np.mean(p_vals))
    p_std = float(np.std(p_vals, ddof=1))
    p_excess = float(real_pairing - p_mean)
    p_emp = float((1 + int(np.sum(p_vals >= real_pairing))) / (n_trials + 1))

    df02_mean = float(np.mean(df02_vals))
    df02_std = float(np.std(df02_vals, ddof=1))
    df02_rel_excess = float((real_df02 - df02_mean) / df02_mean)
    df02_emp = float((1 + int(np.sum(df02_vals >= real_df02))) / (n_trials + 1))

    out: Dict[str, object] = {
        "n_trials": n_trials,
        "seed": seed,
        "pairing_null_mean": p_mean,
        "pairing_null_std": p_std,
        "pairing_null_min": float(np.min(p_vals)),
        "pairing_null_max": float(np.max(p_vals)),
        "pairing_excess": p_excess,
        "pairing_z_score": float(p_excess / max(p_std, 1e-12)),
        "pairing_empirical_p": p_emp,
        "df_emb_01_null_mean": float(np.mean(df01_vals)),
        "df_emb_01_null_std": float(np.std(df01_vals, ddof=1)),
        "df_emb_01_rel_diff": float((real_df01 - np.mean(df01_vals)) / np.mean(df01_vals)),
        "sigma_emb_01_null_mean": float(np.mean(sig01_vals)),
        "sigma_emb_01_ratio_real_over_null": float(real_sigma01 / np.mean(sig01_vals)),
        "df_emb_02_null_mean": df02_mean,
        "df_emb_02_null_std": df02_std,
        "df_emb_02_null_min": float(np.min(df02_vals)),
        "df_emb_02_null_max": float(np.max(df02_vals)),
        "df_emb_02_rel_excess": df02_rel_excess,
        "df_emb_02_z_score": float((real_df02 - df02_mean) / max(df02_std, 1e-12)),
        "df_emb_02_empirical_p": df02_emp,
        "df_emb_02_top32_null_mean": float(np.mean(df02_top32_vals)),
        "df_emb_02_top32_rel_excess": float(
            (real_df02_top32 - np.mean(df02_top32_vals)) / np.mean(df02_top32_vals)
        ),
    }
    if df02_raw_vals is not None and real_df02_raw is not None:
        raw_mean = float(np.mean(df02_raw_vals))
        out["df_emb_02_raw_null_mean"] = raw_mean
        out["df_emb_02_raw_null_std"] = float(np.std(df02_raw_vals, ddof=1))
        out["df_emb_02_raw_rel_excess"] = float((real_df02_raw - raw_mean) / raw_mean)
        out["df_emb_02_raw_empirical_p"] = float(
            (1 + int(np.sum(df02_raw_vals >= real_df02_raw))) / (n_trials + 1)
        )
    return out


def run_split_half_j_test(
    X_norm: np.ndarray,
    perm: np.ndarray,
    subspace: str,
    seed_jrand: int,
    row_l2_norm: bool = True,
    center_b_with_a_mean: bool = False,
) -> Dict[str, object]:
    n = X_norm.shape[0]
    half = n // 2
    idx_a = perm[:half]
    idx_b = perm[half : 2 * half]
    X_a = X_norm[idx_a]
    X_b = X_norm[idx_b]

    if row_l2_norm:
        X_a_c = X_a - X_a.mean(axis=0, keepdims=True)
        if center_b_with_a_mean:
            X_b_c = X_b - X_a.mean(axis=0, keepdims=True)
        else:
            X_b_c = X_b - X_b.mean(axis=0, keepdims=True)
        X_pool_c = X_norm - X_norm.mean(axis=0, keepdims=True)
    else:
        X_a_c = X_a - X_a.mean(axis=0, keepdims=True)
        X_b_c = X_b - X_b.mean(axis=0, keepdims=True)
        X_pool_c = X_norm - X_norm.mean(axis=0, keepdims=True)

    if subspace == "half_A":
        _, _, Vt = np.linalg.svd(X_a_c, full_matrices=False)
        V = Vt[:SUBSPACE_DIM, :].T
    elif subspace == "pooled":
        _, _, Vt = np.linalg.svd(X_pool_c, full_matrices=False)
        V = Vt[:SUBSPACE_DIM, :].T
    else:
        raise ValueError(f"Unknown subspace: {subspace}")

    Y_a = X_a_c @ V
    Y_b = X_b_c @ V
    Sigma_a = (Y_a.T @ Y_a) / float(half)
    Sigma_b = (Y_b.T @ Y_b) / float(half)
    Sigma_a = 0.5 * (Sigma_a + Sigma_a.T)
    Sigma_b = 0.5 * (Sigma_b + Sigma_b.T)

    evals_a, evecs_a = np.linalg.eigh(Sigma_a)
    order = np.argsort(evals_a)[::-1]
    evals_a = evals_a[order]
    U_a = evecs_a[:, order]

    J0 = make_canonical_j0(SUBSPACE_DIM)
    Js0 = make_shifted_j0(SUBSPACE_DIM)
    J_a = U_a @ J0 @ U_a.T
    J_shift = U_a @ Js0 @ U_a.T
    chk_ja = verify_almost_complex(J_a, f"J_A_{subspace}")
    verify_almost_complex(J_shift, f"J_shift_{subspace}")

    err_in_sample = rel_commutator_error(Sigma_a, J_a)
    err_holdout = rel_commutator_error(Sigma_b, J_a)
    err_shift_holdout = rel_commutator_error(Sigma_b, J_shift)

    # Also compute pairing index on Sigma_a and Sigma_b top-31 eigenvalues
    c1_a = pairing_index_from_eigs(evals_a, m_pairs=M_PAIRS, start=0)["pairing_index"]
    evals_b = np.sort(np.linalg.eigvalsh(Sigma_b))[::-1]
    c1_b = pairing_index_from_eigs(evals_b, m_pairs=M_PAIRS, start=0)["pairing_index"]

    rng = np.random.default_rng(seed_jrand)
    err_rand = np.empty(N_JRAND_TRIALS, dtype=np.float64)
    for t in range(N_JRAND_TRIALS):
        Q = ortho_group.rvs(SUBSPACE_DIM, random_state=rng)
        J_r = Q @ J0 @ Q.T
        if t == 0:
            verify_almost_complex(J_r, f"J_rand0_{subspace}")
        err_rand[t] = rel_commutator_error(Sigma_b, J_r)

    mean_rand = float(np.mean(err_rand))
    std_rand = float(np.std(err_rand, ddof=1))
    rel_reduction = float((mean_rand - err_holdout) / mean_rand)
    emp_p = float((1 + int(np.sum(err_rand <= err_holdout))) / (N_JRAND_TRIALS + 1))

    shift_rel_reduction = float((mean_rand - err_shift_holdout) / mean_rand)

    # Cosine similarity of diagonal eigenvalues of Sigma_b in U_a basis vs evals_a
    # Check off-diagonal leakage of U_a^T Sigma_b U_a
    S_b_in_a = U_a.T @ Sigma_b @ U_a
    off_diag_ratio = float(
        np.linalg.norm(S_b_in_a - np.diag(np.diag(S_b_in_a)), ord="fro")
        / np.linalg.norm(S_b_in_a, ord="fro")
    )

    return {
        "subspace": subspace,
        "seed_jrand": seed_jrand,
        "n_half": half,
        "subspace_dim": SUBSPACE_DIM,
        "j_a_checks": chk_ja,
        "err_in_sample_A": err_in_sample,
        "err_holdout_B": err_holdout,
        "err_rand_mean": mean_rand,
        "err_rand_std": std_rand,
        "err_rand_min": float(np.min(err_rand)),
        "err_rand_max": float(np.max(err_rand)),
        "rel_reduction_vs_rand": rel_reduction,
        "empirical_p": emp_p,
        "j_shift_err_holdout_B_diag": err_shift_holdout,
        "j_shift_rel_reduction_diag": shift_rel_reduction,
        "ja_vs_jshift_holdout_advantage_diag": float((err_shift_holdout - err_holdout) / err_shift_holdout),
        "sigma_a_pairing_index_diag": float(c1_a),
        "sigma_b_pairing_index_diag": float(c1_b),
        "sigma_b_in_ua_offdiag_ratio_diag": off_diag_ratio,
        "sigma_a_top6_eigs": [float(x) for x in evals_a[:6]],
        "sigma_b_top6_eigs": [float(x) for x in evals_b[:6]],
    }


def run_synthetic_positive_control(row_l2_norm: bool = True) -> Dict[str, object]:
    """Synthetic complex-covariant realification D=128, N=512 rotated by Haar Q in O(128)."""
    d_cpx = 64
    d_real = 128
    n = 512
    rng = np.random.default_rng(SEED_POS_CTRL)

    # Distinct anisotropic Hermitian eigenvalues (well-conditioned: cond ~ 1e6,
    # inter-pair log-gap ~ 0.60 >> N=512 Wishart intra-pair splitting ~ 0.10)
    ev_true = np.exp(-0.6 * np.arange(d_cpx, dtype=np.float64)) + 1e-6
    W = unitary_group.rvs(d_cpx, random_state=rng)
    G_re = rng.standard_normal((n, d_cpx))
    G_im = rng.standard_normal((n, d_cpx))
    G = (G_re + 1j * G_im) / math.sqrt(2.0)
    Z_c = (G * np.sqrt(ev_true)[np.newaxis, :]) @ W.conj().T

    X_realify = np.concatenate([Z_c.real, Z_c.imag], axis=1)
    Q_rot = ortho_group.rvs(d_real, random_state=rng)
    X_rot = X_realify @ Q_rot.T

    # Check exact population commutation with oracle J_true = Q_rot @ [[0, -I], [I, 0]] @ Q_rot^T
    J_realify = np.block([
        [np.zeros((d_cpx, d_cpx)), -np.eye(d_cpx)],
        [np.eye(d_cpx), np.zeros((d_cpx, d_cpx))],
    ])
    J_true = Q_rot @ J_realify @ Q_rot.T
    verify_almost_complex(J_true, "J_true_pos_ctrl")
    H_true = W @ np.diag(ev_true) @ W.conj().T
    Sigma_pop = 0.5 * np.block([
        [H_true.real, -H_true.imag],
        [H_true.imag, H_true.real],
    ])
    Sigma_pop_rot = Q_rot @ Sigma_pop @ Q_rot.T
    oracle_pop_comm_err = rel_commutator_error(Sigma_pop_rot, J_true)

    if row_l2_norm:
        X_in = X_rot / np.linalg.norm(X_rot, axis=1, keepdims=True)
    else:
        X_in = X_rot
    X_c = X_in - X_in.mean(axis=0, keepdims=True)

    spec = spectral_and_df_metrics(X_c)
    seed_null = SEED_NULL_POS if row_l2_norm else SEED_NULL_POS_UNNORM
    null_res = run_null_ensemble(
        n=n,
        d=d_real,
        seed=seed_null,
        n_trials=N_NULL_TRIALS,
        real_pairing=spec["c1"]["pairing_index"],
        real_df02=spec["df_emb_02"],
        real_df02_raw=spec["df_emb_02_raw_coord_diag"],
        real_df02_top32=spec["df_emb_02_top32_diag"],
        real_df01=spec["df_emb_01"],
        real_sigma01=spec["sigma_emb_01"],
        row_l2_norm=row_l2_norm,
    )

    perm = np.random.default_rng(SEED_SPLIT).permutation(n)
    j_halfa = run_split_half_j_test(
        X_in, perm, "half_A",
        SEED_JRAND_POS_HALFA if row_l2_norm else SEED_JRAND_POS_UNNORM_HALFA,
        row_l2_norm=row_l2_norm,
    )
    j_pool = run_split_half_j_test(
        X_in, perm, "pooled",
        SEED_JRAND_POS_POOL if row_l2_norm else SEED_JRAND_POS_UNNORM_POOL,
        row_l2_norm=row_l2_norm,
    )

    return {
        "row_l2_norm": row_l2_norm,
        "seed": SEED_POS_CTRL,
        "d_complex": d_cpx,
        "d_real": d_real,
        "n": n,
        "ev_true_formula": "exp(-0.6 * k) + 1e-6 for k=0..63",
        "oracle_population_commutator_err": oracle_pop_comm_err,
        "spectral": spec,
        "null": null_res,
        "split_half_j_half_A": j_halfa,
        "split_half_j_pooled": j_pool,
    }


def run_real_aniso_diagnostic_control(X_real_c: np.ndarray, seed: int, label: str) -> Dict[str, object]:
    """Secondary diagnostic: real non-paired Gaussian matched to the real embedding's spectrum.

    Tests whether pure real monotonic eigenvalue decay (without any 2x2 complex
    pairing) already produces a large commutator reduction against Haar J_rand
    and inflated DF-EMB-02 relative to isotropic unit-sphere null.
    """
    n, d = X_real_c.shape
    s = np.linalg.svd(X_real_c, full_matrices=False, compute_uv=False)
    # Use top-r empirical singular values as population standard deviations (real, non-paired)
    r = min(n - 1, d)
    eig_stds = s[:r] / math.sqrt(float(n))
    rng = np.random.default_rng(seed)
    # Draw N i.i.d. real Gaussian samples in R^r with those exact non-paired variances
    G = rng.standard_normal((n, r)) * eig_stds[np.newaxis, :]
    Q = ortho_group.rvs(min(r, 128), random_state=rng)
    # Rotate only top-128 coords to keep runtime tiny while preserving exact spectrum
    if r >= 128:
        G[:, :128] = G[:, :128] @ Q.T
    Gc = G - G.mean(axis=0, keepdims=True)
    spec = spectral_and_df_metrics(Gc)
    perm = rng.permutation(n)
    j_halfa = run_split_half_j_test(G, perm, "half_A", seed + 1000, row_l2_norm=False)
    j_pool = run_split_half_j_test(G, perm, "pooled", seed + 2000, row_l2_norm=False)
    return {
        "label": label,
        "seed": seed,
        "pairing_index": spec["c1"]["pairing_index"],
        "df_emb_02": spec["df_emb_02"],
        "half_A_rel_reduction_vs_rand": j_halfa["rel_reduction_vs_rand"],
        "half_A_err_holdout_B": j_halfa["err_holdout_B"],
        "half_A_err_rand_mean": j_halfa["err_rand_mean"],
        "half_A_j_shift_rel_reduction": j_halfa["j_shift_rel_reduction_diag"],
        "pooled_rel_reduction_vs_rand": j_pool["rel_reduction_vs_rand"],
        "pooled_err_holdout_B": j_pool["err_holdout_B"],
        "pooled_err_rand_mean": j_pool["err_rand_mean"],
        "pooled_j_shift_rel_reduction": j_pool["j_shift_rel_reduction_diag"],
    }


def main() -> int:
    t0 = time.perf_counter()
    repo_root = find_repo_root(Path(__file__).resolve())
    qdir = Path(__file__).resolve().parent.parent
    results_dir = qdir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / "q51_metrics.json"

    m15_dir = repo_root / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v27_qwen_model"
    m7_dir = repo_root / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"

    tok15 = Tokenizer.from_file(str(m15_dir / "tokenizer.json"))
    tok7 = Tokenizer.from_file(str(m7_dir / "tokenizer.json"))

    curated_words, curated_ids = verify_curated_words(tok15, tok7)
    pool15 = build_vocab_pool(tok15, leading_space=False)
    pool7 = build_vocab_pool(tok7, leading_space=False)
    common_pool = sorted(set(pool15) & set(pool7))
    rng_vocab = np.random.default_rng(SEED_VOCAB)
    vocab_ids = [int(x) for x in rng_vocab.choice(common_pool, size=N_VOCAB_SAMPLE, replace=False)]
    vocab_words = [tok15.decode([tid]) for tid in vocab_ids]

    # Secondary diagnostic: leading-space ASCII alpha single-token words
    space_pool = sorted(
        set(build_vocab_pool(tok15, leading_space=True))
        & set(build_vocab_pool(tok7, leading_space=True))
    )
    rng_vspace = np.random.default_rng(SEED_VOCAB_SPACE)
    vspace_ids = [int(x) for x in rng_vspace.choice(space_pool, size=N_VOCAB_SAMPLE, replace=False)]

    # Load frozen embeddings (one slice load per model covering curated + vocab + space diagnostic)
    all_ids = curated_ids + vocab_ids + vspace_ids
    X15_all, info15 = load_qwen15b_embeddings(m15_dir, all_ids)
    X7_all, info7 = load_qwen7b_embeddings(m7_dir, all_ids)

    n_c = len(curated_ids)
    n_v = len(vocab_ids)

    X15_cur = X15_all[:n_c]
    X15_voc = X15_all[n_c : n_c + n_v]
    X15_spc = X15_all[n_c + n_v :]

    X7_cur = X7_all[:n_c]
    X7_voc = X7_all[n_c : n_c + n_v]
    X7_spc = X7_all[n_c + n_v :]

    perm_512 = np.random.default_rng(SEED_SPLIT).permutation(N_VOCAB_SAMPLE)

    # Evaluate primary models x samples
    models_out: Dict[str, object] = {}
    for model_key, X_cur, X_voc, info, seeds in [
        (
            "qwen25_1p5b",
            X15_cur,
            X15_voc,
            info15,
            (SEED_NULL_15B_120, SEED_NULL_15B_512, SEED_JRAND_15B_HALFA, SEED_JRAND_15B_POOL),
        ),
        (
            "qwen25_7b",
            X7_cur,
            X7_voc,
            info7,
            (SEED_NULL_7B_120, SEED_NULL_7B_512, SEED_JRAND_7B_HALFA, SEED_JRAND_7B_POOL),
        ),
    ]:
        s_n120, s_n512, s_jha, s_jpo = seeds

        X_cur_norm = X_cur / np.linalg.norm(X_cur, axis=1, keepdims=True)
        X_cur_c = X_cur_norm - X_cur_norm.mean(axis=0, keepdims=True)
        spec_120 = spectral_and_df_metrics(X_cur_c)
        null_120 = run_null_ensemble(
            n=X_cur_c.shape[0],
            d=X_cur_c.shape[1],
            seed=s_n120,
            n_trials=N_NULL_TRIALS,
            real_pairing=spec_120["c1"]["pairing_index"],
            real_df02=spec_120["df_emb_02"],
            real_df02_raw=spec_120["df_emb_02_raw_coord_diag"],
            real_df02_top32=spec_120["df_emb_02_top32_diag"],
            real_df01=spec_120["df_emb_01"],
            real_sigma01=spec_120["sigma_emb_01"],
            row_l2_norm=True,
        )

        X_voc_norm = X_voc / np.linalg.norm(X_voc, axis=1, keepdims=True)
        X_voc_c = X_voc_norm - X_voc_norm.mean(axis=0, keepdims=True)
        spec_512 = spectral_and_df_metrics(X_voc_c)
        null_512 = run_null_ensemble(
            n=X_voc_c.shape[0],
            d=X_voc_c.shape[1],
            seed=s_n512,
            n_trials=N_NULL_TRIALS,
            real_pairing=spec_512["c1"]["pairing_index"],
            real_df02=spec_512["df_emb_02"],
            real_df02_raw=spec_512["df_emb_02_raw_coord_diag"],
            real_df02_top32=spec_512["df_emb_02_top32_diag"],
            real_df01=spec_512["df_emb_01"],
            real_sigma01=spec_512["sigma_emb_01"],
            row_l2_norm=True,
        )

        j_halfa = run_split_half_j_test(X_voc_norm, perm_512, "half_A", s_jha, row_l2_norm=True)
        j_pool = run_split_half_j_test(X_voc_norm, perm_512, "pooled", s_jpo, row_l2_norm=True)
        j_halfa_amean = run_split_half_j_test(
            X_voc_norm, perm_512, "half_A", s_jha, row_l2_norm=True, center_b_with_a_mean=True
        )

        models_out[model_key] = {
            "substrate": info,
            "curated_n120": {
                "spectral": spec_120,
                "null": null_120,
            },
            "vocab_n512": {
                "spectral": spec_512,
                "null": null_512,
                "split_half_j_half_A": j_halfa,
                "split_half_j_pooled": j_pool,
                "split_half_j_half_A_b_centered_by_a_mean_diag": {
                    "err_holdout_B": j_halfa_amean["err_holdout_B"],
                    "rel_reduction_vs_rand": j_halfa_amean["rel_reduction_vs_rand"],
                    "empirical_p": j_halfa_amean["empirical_p"],
                },
            },
        }

    # Positive sanity controls (primary normalized + diagnostic un-normalized)
    pos_ctrl_norm = run_synthetic_positive_control(row_l2_norm=True)
    pos_ctrl_unnorm = run_synthetic_positive_control(row_l2_norm=False)

    # Secondary diagnostic controls: real non-paired anisotropic spectrum matched to each model
    X15_voc_c = normalize_and_center(X15_voc, row_l2_norm=True)
    X7_voc_c = normalize_and_center(X7_voc, row_l2_norm=True)
    aniso_15 = run_real_aniso_diagnostic_control(X15_voc_c, SEED_ANISO_15B, "qwen15b_real_spectrum_nonpaired")
    aniso_7 = run_real_aniso_diagnostic_control(X7_voc_c, SEED_ANISO_7B, "qwen7b_real_spectrum_nonpaired")

    # Secondary diagnostic: leading-space ASCII alpha tokens (N=512)
    space_diag: Dict[str, object] = {}
    for mkey, X_spc, sn, sjha, sjpo in [
        ("qwen25_1p5b", X15_spc, SEED_NULL_15B_SPACE, SEED_JRAND_15B_SPACE_HALFA, SEED_JRAND_15B_SPACE_POOL),
        ("qwen25_7b", X7_spc, SEED_NULL_7B_SPACE, SEED_JRAND_7B_SPACE_HALFA, SEED_JRAND_7B_SPACE_POOL),
    ]:
        Xn = X_spc / np.linalg.norm(X_spc, axis=1, keepdims=True)
        Xc = Xn - Xn.mean(axis=0, keepdims=True)
        sp = spectral_and_df_metrics(Xc)
        nl = run_null_ensemble(
            n=Xc.shape[0], d=Xc.shape[1], seed=sn, n_trials=N_NULL_TRIALS,
            real_pairing=sp["c1"]["pairing_index"],
            real_df02=sp["df_emb_02"],
            real_df02_raw=sp["df_emb_02_raw_coord_diag"],
            real_df02_top32=sp["df_emb_02_top32_diag"],
            real_df01=sp["df_emb_01"],
            real_sigma01=sp["sigma_emb_01"],
            row_l2_norm=True,
        )
        jh = run_split_half_j_test(Xn, perm_512, "half_A", sjha, row_l2_norm=True)
        jp = run_split_half_j_test(Xn, perm_512, "pooled", sjpo, row_l2_norm=True)
        space_diag[mkey] = {
            "pairing_index": sp["c1"]["pairing_index"],
            "pairing_excess": nl["pairing_excess"],
            "pairing_empirical_p": nl["pairing_empirical_p"],
            "df_emb_02": sp["df_emb_02"],
            "df_emb_02_rel_excess": nl["df_emb_02_rel_excess"],
            "half_A_err_holdout_B": jh["err_holdout_B"],
            "half_A_rel_reduction_vs_rand": jh["rel_reduction_vs_rand"],
            "half_A_empirical_p": jh["empirical_p"],
            "pooled_err_holdout_B": jp["err_holdout_B"],
            "pooled_rel_reduction_vs_rand": jp["rel_reduction_vs_rand"],
            "pooled_empirical_p": jp["empirical_p"],
        }

    # Evaluate preregistered P-007 falsifiers strictly
    c1_checks: Dict[str, bool] = {}
    for mk in ("qwen25_1p5b", "qwen25_7b"):
        for sk in ("curated_n120", "vocab_n512"):
            srec = models_out[mk][sk]["spectral"]["c1"]
            nrec = models_out[mk][sk]["null"]
            ok = (
                srec["pairing_index"] >= 1.50
                and nrec["pairing_excess"] >= 0.25
                and nrec["pairing_empirical_p"] < 0.01
            )
            c1_checks[f"{mk}_{sk}"] = bool(ok)
    c1_pos_ok = bool(pos_ctrl_norm["spectral"]["c1"]["pairing_index"] >= 2.50)
    c1_checks["positive_control_pairing_ge_2p50"] = c1_pos_ok
    c1_pass = all(c1_checks.values())

    c2_checks: Dict[str, bool] = {}
    for mk in ("qwen25_1p5b", "qwen25_7b"):
        vrec = models_out[mk]["vocab_n512"]
        for subk in ("half_A", "pooled"):
            jrec = vrec[f"split_half_j_{subk}"]
            c2_checks[f"{mk}_{subk}_j_red_ge_0p20_and_p_lt_0p01"] = bool(
                jrec["rel_reduction_vs_rand"] >= 0.20 and jrec["empirical_p"] < 0.01
            )
        c2_checks[f"{mk}_df_emb_02_excess_ge_0p10"] = bool(
            vrec["null"]["df_emb_02_rel_excess"] >= 0.10
        )
    c2_pos_ha_ok = bool(pos_ctrl_norm["split_half_j_half_A"]["rel_reduction_vs_rand"] >= 0.50)
    c2_pos_po_ok = bool(pos_ctrl_norm["split_half_j_pooled"]["rel_reduction_vs_rand"] >= 0.50)
    c2_checks["positive_control_half_A_red_ge_0p50"] = c2_pos_ha_ok
    c2_checks["positive_control_pooled_red_ge_0p50"] = c2_pos_po_ok

    c2_pass_half_A = (
        c2_checks["qwen25_1p5b_half_A_j_red_ge_0p20_and_p_lt_0p01"]
        and c2_checks["qwen25_7b_half_A_j_red_ge_0p20_and_p_lt_0p01"]
        and c2_checks["qwen25_1p5b_df_emb_02_excess_ge_0p10"]
        and c2_checks["qwen25_7b_df_emb_02_excess_ge_0p10"]
        and c2_pos_ha_ok
    )
    c2_pass_pooled = (
        c2_checks["qwen25_1p5b_pooled_j_red_ge_0p20_and_p_lt_0p01"]
        and c2_checks["qwen25_7b_pooled_j_red_ge_0p20_and_p_lt_0p01"]
        and c2_checks["qwen25_1p5b_df_emb_02_excess_ge_0p10"]
        and c2_checks["qwen25_7b_df_emb_02_excess_ge_0p10"]
        and c2_pos_po_ok
    )
    c2_pass = bool(c2_pass_half_A and c2_pass_pooled)

    status_c1 = "VERIFIED" if c1_pass else "FALSIFIED"
    status_c2 = "VERIFIED" if c2_pass else "FALSIFIED"
    order = {"FALSIFIED": 0, "UNSUPPORTED": 1, "PARTIALLY_VERIFIED": 2, "VERIFIED": 3}
    overall_status = min([status_c1, status_c2], key=lambda s: order[s])

    elapsed_s = float(time.perf_counter() - t0)

    payload = {
        "schema": "q51_complex_plane.metrics.v1",
        "prediction_id": "P-007",
        "parameters": {
            "n_curated": 120,
            "n_vocab": N_VOCAB_SAMPLE,
            "n_null_trials": N_NULL_TRIALS,
            "n_jrand_trials": N_JRAND_TRIALS,
            "m_pairs": M_PAIRS,
            "subspace_dim": SUBSPACE_DIM,
            "max_regular_token_id": MAX_REGULAR_TOKEN_ID,
            "bare_vocab_pool_size_15b": len(pool15),
            "bare_vocab_pool_size_7b": len(pool7),
            "bare_vocab_pool_common": len(common_pool),
            "space_vocab_pool_common": len(space_pool),
            "seeds": {
                "vocab": SEED_VOCAB,
                "split": SEED_SPLIT,
                "null_15b_120": SEED_NULL_15B_120,
                "null_15b_512": SEED_NULL_15B_512,
                "null_7b_120": SEED_NULL_7B_120,
                "null_7b_512": SEED_NULL_7B_512,
                "null_pos": SEED_NULL_POS,
                "null_pos_unnorm": SEED_NULL_POS_UNNORM,
                "jrand_15b_half_A": SEED_JRAND_15B_HALFA,
                "jrand_15b_pooled": SEED_JRAND_15B_POOL,
                "jrand_7b_half_A": SEED_JRAND_7B_HALFA,
                "jrand_7b_pooled": SEED_JRAND_7B_POOL,
                "jrand_pos_half_A": SEED_JRAND_POS_HALFA,
                "jrand_pos_pooled": SEED_JRAND_POS_POOL,
                "pos_ctrl": SEED_POS_CTRL,
                "aniso_15b": SEED_ANISO_15B,
                "aniso_7b": SEED_ANISO_7B,
                "vocab_space": SEED_VOCAB_SPACE,
            },
        },
        "curated_domains": CURATED_DOMAINS,
        "sample_vocab_first_20": vocab_words[:20],
        "models": models_out,
        "positive_control_normalized": pos_ctrl_norm,
        "positive_control_unnormalized_diag": pos_ctrl_unnorm,
        "diagnostics": {
            "real_anisotropic_nonpaired_controls": {
                "qwen25_1p5b": aniso_15,
                "qwen25_7b": aniso_7,
            },
            "leading_space_vocab_n512": space_diag,
        },
        "falsifier_evaluation": {
            "c1_checks": c1_checks,
            "c1_status": status_c1,
            "c2_checks": c2_checks,
            "c2_pass_half_A": bool(c2_pass_half_A),
            "c2_pass_pooled": bool(c2_pass_pooled),
            "c2_status": status_c2,
            "overall_status_min": overall_status,
        },
        "elapsed_seconds": elapsed_s,
    }

    out_text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    out_text.encode("ascii")  # enforce strict 7-bit ASCII
    out_path.write_text(out_text, encoding="ascii")

    # Concise verbatim summary table to stdout
    print("=== Q51 COMPLEX PLANE VERIFICATION SUMMARY ===")
    print(f"elapsed_seconds={elapsed_s:.3f}")
    print(f"common_bare_vocab_pool={len(common_pool)} space_vocab_pool={len(space_pool)}")
    print("--- C1: 2x2 Spectral Pairing Index (M=15, 100 isotropic unit-sphere nulls) ---")
    for mk in ("qwen25_1p5b", "qwen25_7b"):
        for sk in ("curated_n120", "vocab_n512"):
            c = models_out[mk][sk]["spectral"]["c1"]
            nl = models_out[mk][sk]["null"]
            sh1 = models_out[mk][sk]["spectral"]["c1_shift1_diag"]
            print(
                f"{mk} {sk}: pairing={c['pairing_index']:.6f} "
                f"null_mean={nl['pairing_null_mean']:.6f} null_std={nl['pairing_null_std']:.6f} "
                f"excess={nl['pairing_excess']:.6f} p={nl['pairing_empirical_p']:.6f} "
                f"shift1_diag={sh1:.6f}"
            )
    pc = pos_ctrl_norm["spectral"]["c1"]
    pn = pos_ctrl_norm["null"]
    print(
        f"pos_ctrl_norm (D=128,N=512): pairing={pc['pairing_index']:.6f} "
        f"null_mean={pn['pairing_null_mean']:.6f} excess={pn['pairing_excess']:.6f} "
        f"p={pn['pairing_empirical_p']:.6f} oracle_pop_comm={pos_ctrl_norm['oracle_population_commutator_err']:.3e}"
    )
    pu = pos_ctrl_unnorm["spectral"]["c1"]
    print(f"pos_ctrl_unnorm_diag: pairing={pu['pairing_index']:.6f} df02={pos_ctrl_unnorm['spectral']['df_emb_02']:.6f}")
    print(f"C1_POS_CTRL_PASS={c1_pos_ok} C1_STATUS={status_c1}")

    print("--- C2: Split-Half J Commutator (2m=32, 100 Haar J_rand) ---")
    for mk in ("qwen25_1p5b", "qwen25_7b"):
        for subk in ("half_A", "pooled"):
            jr = models_out[mk]["vocab_n512"][f"split_half_j_{subk}"]
            print(
                f"{mk} {subk}: err_in={jr['err_in_sample_A']:.6f} "
                f"err_holdout={jr['err_holdout_B']:.6f} err_rand_mean={jr['err_rand_mean']:.6f} "
                f"rel_red={jr['rel_reduction_vs_rand']:.6f} p={jr['empirical_p']:.6f} "
                f"jshift_red_diag={jr['j_shift_rel_reduction_diag']:.6f} "
                f"ja_vs_jshift={jr['ja_vs_jshift_holdout_advantage_diag']:.6f}"
            )
    for subk in ("half_A", "pooled"):
        jr = pos_ctrl_norm[f"split_half_j_{subk}"]
        print(
            f"pos_ctrl_norm {subk}: err_in={jr['err_in_sample_A']:.6f} "
            f"err_holdout={jr['err_holdout_B']:.6f} err_rand_mean={jr['err_rand_mean']:.6f} "
            f"rel_red={jr['rel_reduction_vs_rand']:.6f} p={jr['empirical_p']:.6f} "
            f"jshift_red_diag={jr['j_shift_rel_reduction_diag']:.6f}"
        )
    for subk in ("half_A", "pooled"):
        jr = pos_ctrl_unnorm[f"split_half_j_{subk}"]
        print(
            f"pos_ctrl_unnorm_diag {subk}: err_holdout={jr['err_holdout_B']:.6f} "
            f"rel_red={jr['rel_reduction_vs_rand']:.6f} p={jr['empirical_p']:.6f}"
        )

    print("--- C2: DF-EMB-01, SIGMA-EMB-01, DF-EMB-02 (vs 100 isotropic nulls) ---")
    for mk in ("qwen25_1p5b", "qwen25_7b"):
        for sk in ("curated_n120", "vocab_n512"):
            sp = models_out[mk][sk]["spectral"]
            nl = models_out[mk][sk]["null"]
            print(
                f"{mk} {sk}: DF01={sp['df_emb_01']:.6f} SIG01={sp['sigma_emb_01']:.6f} "
                f"DF02={sp['df_emb_02']:.6f} null_DF02={nl['df_emb_02_null_mean']:.6f} "
                f"rel_excess={nl['df_emb_02_rel_excess']:.6f} p={nl['df_emb_02_empirical_p']:.6f} "
                f"raw_DF02={sp['df_emb_02_raw_coord_diag']:.6f} raw_excess={nl['df_emb_02_raw_rel_excess']:.6f} "
                f"id_err={sp['cpx_gram_identity_max_rel_err']:.3e}"
            )
    psp = pos_ctrl_norm["spectral"]
    pnl = pos_ctrl_norm["null"]
    print(
        f"pos_ctrl_norm: DF01={psp['df_emb_01']:.6f} DF02={psp['df_emb_02']:.6f} "
        f"null_DF02={pnl['df_emb_02_null_mean']:.6f} rel_excess={pnl['df_emb_02_rel_excess']:.6f}"
    )

    print("--- Secondary Diagnostics: Real Non-Paired Anisotropic Controls ---")
    for mk, ac in [("qwen25_1p5b", aniso_15), ("qwen25_7b", aniso_7)]:
        print(
            f"{mk}_aniso_nonpaired: pairing={ac['pairing_index']:.6f} DF02={ac['df_emb_02']:.6f} "
            f"half_A_red={ac['half_A_rel_reduction_vs_rand']:.6f} (jshift={ac['half_A_j_shift_rel_reduction']:.6f}) "
            f"pooled_red={ac['pooled_rel_reduction_vs_rand']:.6f} (jshift={ac['pooled_j_shift_rel_reduction']:.6f})"
        )

    print("--- Secondary Diagnostics: Leading-Space Vocab N=512 ---")
    for mk in ("qwen25_1p5b", "qwen25_7b"):
        sd = space_diag[mk]
        print(
            f"{mk}_space: pairing={sd['pairing_index']:.6f} excess={sd['pairing_excess']:.6f} "
            f"p={sd['pairing_empirical_p']:.6f} DF02={sd['df_emb_02']:.6f} "
            f"DF02_excess={sd['df_emb_02_rel_excess']:.6f} "
            f"half_A_red={sd['half_A_rel_reduction_vs_rand']:.6f} p_ha={sd['half_A_empirical_p']:.6f} "
            f"pooled_red={sd['pooled_rel_reduction_vs_rand']:.6f} p_po={sd['pooled_empirical_p']:.6f}"
        )

    print(f"C2_PASS_HALF_A={c2_pass_half_A} C2_PASS_POOLED={c2_pass_pooled} C2_STATUS={status_c2}")
    print(f"OVERALL_STATUS={overall_status}")
    print(f"WROTE={out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
