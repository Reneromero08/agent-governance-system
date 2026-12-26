#!/usr/bin/env python3
"""Independent Stage 9 blind verification script for Q51 (q51_complex_plane).

Implements the measurement specification from packet_2026-12-26.md from scratch
without referencing any prior scripts, results, or verdicts.

Strict 7-bit ASCII. Single-thread BLAS recommended via environment variables.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

REPO_ROOT = Path(
    "/run/media/reneshizzle/860_1/CCC 2.0/AI/"
    "agent-governance-system-catalytic-quantum-universal-verification"
)
MODEL_A_DIR = REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/v27_qwen_model"
MODEL_B_DIR = REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model"
PACKET_PATH = (
    REPO_ROOT
    / "THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/_packets/packet_2026-12-26.md"
)
OUT_JSON = (
    REPO_ROOT
    / "THOUGHT/LAB/FORMULA/active/v2_3/q51_complex_plane/"
    "results/blind_control_2026-12-26/q51_blind_metrics.json"
)

EXPECTED_PACKET_SHA256 = (
    "cba84daf3a1005ac7174f7d567608922e2bc9537d6fe424d23e709e586caefd5"
)

# Fixed documented PRNG seeds
SEED_VOCAB = 2026122601
SEED_NULL_C1 = 2026122602
SEED_SPLIT = 2026122603
SEED_JRAND = 2026122604
SEED_NULL_DF = 2026122605
SEED_SYNTH = 2026122606
SEED_DIAG = 2026122607

N_CURATED = 120
N_RANDOM = 512
N_NULL = 100
M_PAIRS = 15
SUBSPACE_DIM = 32  # 2m = 32
ALPHA_RE = re.compile(r"^[A-Za-z]{2,}$")

# 6 semantic domains, candidates listed in order; 20 words selected per domain
# that are single-token in BOTH models (both bare and with leading space).
CURATED_CANDIDATES: dict[str, list[str]] = {
    "animals": [
        "dog", "cat", "horse", "bird", "fish", "bear", "wolf", "lion", "deer",
        "frog", "snake", "mouse", "rabbit", "cow", "duck", "fox", "owl", "ant",
        "bee", "pig", "rat", "bat",
    ],
    "food": [
        "apple", "bread", "water", "wine", "beer", "rice", "soup", "cake",
        "salt", "egg", "coffee", "tea", "corn", "fruit", "pie", "bean", "nut",
        "oil", "ham", "jam", "pea", "pear", "plum", "fig", "oat", "chips",
    ],
    "body": [
        "hand", "foot", "head", "face", "eye", "ear", "mouth", "hair", "skin",
        "bone", "blood", "heart", "brain", "arm", "leg", "back", "neck",
        "chest", "lung", "lip", "thumb", "finger", "chin",
    ],
    "nature": [
        "sun", "moon", "star", "sky", "cloud", "rain", "snow", "wind", "storm",
        "river", "lake", "sea", "hill", "rock", "sand", "tree", "leaf", "grass",
        "fire", "earth", "wood", "ice", "wave",
    ],
    "objects": [
        "door", "wall", "roof", "floor", "bed", "chair", "table", "cup",
        "plate", "knife", "fork", "book", "pen", "key", "lock", "lamp", "clock",
        "wheel", "box", "bag", "glass", "bell", "ring", "hat", "coat",
    ],
    "abstract": [
        "love", "joy", "pain", "peace", "war", "truth", "lie", "law", "time",
        "life", "death", "mind", "dream", "art", "music", "power", "trust",
        "anger", "faith", "luck", "hope",
    ],
}


def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bf16_u16_to_f64(arr_u16: np.ndarray) -> np.ndarray:
    u32 = arr_u16.astype(np.uint32) << 16
    return u32.view(np.float32).astype(np.float64)


def load_safetensors_bf16_memmap(path: Path, tensor_name: str) -> tuple[np.memmap, list[int]]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    info = header[tensor_name]
    if info["dtype"] != "BF16":
        raise ValueError(f"Expected BF16 for {tensor_name}, got {info['dtype']}")
    start, end = info["data_offsets"]
    shape = list(info["shape"])
    expected_bytes = int(np.prod(shape)) * 2
    if end - start != expected_bytes:
        raise ValueError(f"Byte length mismatch: {end - start} vs {expected_bytes}")
    offset = 8 + header_len + start
    mm = np.memmap(path, dtype="<u2", mode="r", offset=offset, shape=tuple(shape))
    return mm, shape


def verify_model_a_bf16(path: Path, mm: np.memmap, check_ids: list[int]) -> float:
    with safe_open(str(path), framework="pt", device="cpu") as f:
        sl = f.get_slice("model.embed_tokens.weight")
        rows = [sl[int(i)].float().numpy().astype(np.float64) for i in check_ids]
        ref = np.stack(rows, axis=0)
    got = bf16_u16_to_f64(np.array(mm[check_ids], copy=True))
    max_diff = float(np.max(np.abs(ref - got)))
    if max_diff != 0.0:
        raise AssertionError(f"BF16 decode mismatch: max_diff={max_diff}")
    return max_diff


def select_curated_words(tok_a: Tokenizer, tok_b: Tokenizer) -> tuple[list[str], list[int], list[int]]:
    words: list[str] = []
    ids_space_a: list[int] = []
    ids_space_b: list[int] = []
    ids_bare_a: list[int] = []
    ids_bare_b: list[int] = []
    seen_words: set[str] = set()
    domain_counts: dict[str, int] = {}

    for domain, candidates in CURATED_CANDIDATES.items():
        chosen = 0
        for w in candidates:
            if w in seen_words:
                continue
            if not (w.isascii() and w.isalpha() and w.islower()):
                continue
            ba = tok_a.encode(w, add_special_tokens=False).ids
            bb = tok_b.encode(w, add_special_tokens=False).ids
            sa = tok_a.encode(" " + w, add_special_tokens=False).ids
            sb = tok_b.encode(" " + w, add_special_tokens=False).ids
            if len(ba) == 1 and len(bb) == 1 and len(sa) == 1 and len(sb) == 1:
                if (
                    ba[0] in ids_bare_a
                    or bb[0] in ids_bare_b
                    or sa[0] in ids_space_a
                    or sb[0] in ids_space_b
                ):
                    continue
                seen_words.add(w)
                words.append(w)
                ids_bare_a.append(ba[0])
                ids_bare_b.append(bb[0])
                ids_space_a.append(sa[0])
                ids_space_b.append(sb[0])
                chosen += 1
                if chosen == 20:
                    break
        if chosen != 20:
            raise ValueError(f"Domain {domain} only yielded {chosen} valid words")
        domain_counts[domain] = chosen

    assert len(words) == N_CURATED
    assert len(set(ids_space_a)) == N_CURATED
    assert len(set(ids_space_b)) == N_CURATED
    assert len(set(ids_bare_a)) == N_CURATED
    assert len(set(ids_bare_b)) == N_CURATED
    assert ids_space_a == ids_space_b, "Unexpected tokenizer mismatch (space)"
    assert ids_bare_a == ids_bare_b, "Unexpected tokenizer mismatch (bare)"
    return words, ids_space_a, ids_bare_a


def sample_random_vocab_ids(
    tok_a: Tokenizer,
    tok_b: Tokenizer,
    mode: str,
    n: int,
    seed: int,
) -> tuple[list[int], list[str], int]:
    """Select n uniformly sampled single-token ASCII alphabetic words.

    mode == 'space_pref': GPT-2 leading-space whole-word tokens (\u0120[A-Za-z]{2,})
    mode == 'bare': bare ASCII alphabetic tokens ([A-Za-z]{2,})
    Requires the token ID to appear in both tokenizers with identical token string.
    """
    va = tok_a.get_vocab()
    vb = tok_b.get_vocab()
    id_to_tok_b = {tid: s for s, tid in vb.items()}

    pool: list[tuple[int, str]] = []
    for s, tid in va.items():
        if id_to_tok_b.get(tid) != s:
            continue
        if mode == "space_pref":
            if s.startswith("\u0120") and ALPHA_RE.match(s[1:]):
                pool.append((tid, s[1:]))
        elif mode == "bare":
            if ALPHA_RE.match(s):
                pool.append((tid, s))
        else:
            raise ValueError(f"Unknown mode: {mode}")

    pool.sort(key=lambda pair: pair[0])
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pool), size=n, replace=False)
    chosen = [pool[int(i)] for i in idx]
    ids = [p[0] for p in chosen]
    words = [p[1] for p in chosen]
    return ids, words, len(pool)


def l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 0.0) or not np.all(np.isfinite(norms)):
        raise ValueError("Invalid row norms in embedding matrix")
    return x / norms


def preprocess(x: np.ndarray, normalize: bool = True) -> np.ndarray:
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite values in raw embedding matrix")
    xn = l2_normalize_rows(x) if normalize else x.copy()
    return xn - xn.mean(axis=0, keepdims=True)


def make_j0(dim: int) -> np.ndarray:
    if dim % 2 != 0:
        raise ValueError("dim must be even")
    j0 = np.zeros((dim, dim), dtype=np.float64)
    for k in range(0, dim, 2):
        j0[k, k + 1] = -1.0
        j0[k + 1, k] = 1.0
    assert np.max(np.abs(j0.T + j0)) == 0.0
    assert np.max(np.abs(j0 @ j0 + np.eye(dim))) == 0.0
    return j0


def haar_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Exact Haar-random matrix in O(dim) via Mezzadri (2007) QR."""
    z = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    ph = np.where(d >= 0.0, 1.0, -1.0)
    q = q * ph[None, :]
    err = np.max(np.abs(q.T @ q - np.eye(dim)))
    if err > 1e-11:
        raise AssertionError(f"Orthogonality error too large: {err}")
    return q


def haar_unitary(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Exact Haar-random matrix in U(dim) via Mezzadri (2007) complex QR."""
    z = (rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    abs_d = np.abs(d)
    ph = np.where(abs_d > 0.0, d / abs_d, 1.0 + 0.0j)
    q = q * ph[None, :]
    err = np.max(np.abs(q.conj().T @ q - np.eye(dim)))
    if err > 1e-11:
        raise AssertionError(f"Unitarity error too large: {err}")
    return q


def pairing_index_from_centered(
    x_c: np.ndarray, m_pairs: int = M_PAIRS, use_gram: bool = False
) -> dict[str, Any]:
    n, d = x_c.shape
    if use_gram and n <= d:
        g_mat = x_c @ x_c.T
        g_mat = 0.5 * (g_mat + g_mat.T)
        ev = np.linalg.eigvalsh(g_mat)[::-1]
        ev_nz = ev[ev > 1e-24 * ev[0]]
        r = int(len(ev_nz))
        if 2 * m_pairs + 1 > min(32, r - 1):
            raise ValueError(f"Insufficient rank r={r} for M={m_pairs}")
        lam = ev_nz / float(n)
    else:
        s = np.linalg.svd(x_c, full_matrices=False, compute_uv=False)
        s_nz = s[s > 1e-12 * s[0]]
        r = int(len(s_nz))
        if 2 * m_pairs + 1 > min(32, r - 1):
            raise ValueError(f"Insufficient rank r={r} for M={m_pairs}")
        lam = (s_nz ** 2) / float(n)
    g = np.log(lam[0 : 2 * m_pairs : 2] / lam[1 : 2 * m_pairs : 2])
    h = np.log(lam[1 : 2 * m_pairs : 2] / lam[2 : 2 * m_pairs + 1 : 2])
    med_g = float(np.median(g))
    med_h = float(np.median(h))
    pi = float(med_h / max(med_g, 1e-12))
    return {
        "n": int(n),
        "d": int(d),
        "rank": r,
        "m_pairs": int(m_pairs),
        "pairing_index": pi,
        "median_g": med_g,
        "median_h": med_h,
        "mean_g": float(np.mean(g)),
        "mean_h": float(np.mean(h)),
        "g_k": [float(v) for v in g],
        "h_k": [float(v) for v in h],
        "top_31_eigs": [float(v) for v in lam[: 2 * m_pairs + 1]],
    }


def evaluate_c1(
    x_raw: np.ndarray,
    null_seed: int,
    n_null: int = N_NULL,
    normalize: bool = True,
) -> dict[str, Any]:
    x_c = preprocess(x_raw, normalize=normalize)
    real = pairing_index_from_centered(x_c, m_pairs=M_PAIRS, use_gram=False)
    n, d = x_raw.shape
    rng = np.random.default_rng(null_seed)
    null_pis = np.empty(n_null, dtype=np.float64)
    null_med_g = np.empty(n_null, dtype=np.float64)
    null_med_h = np.empty(n_null, dtype=np.float64)
    for t in range(n_null):
        g_raw = rng.standard_normal((n, d))
        g_c = preprocess(g_raw, normalize=normalize)
        res = pairing_index_from_centered(g_c, m_pairs=M_PAIRS, use_gram=True)
        null_pis[t] = res["pairing_index"]
        null_med_g[t] = res["median_g"]
        null_med_h[t] = res["median_h"]

    null_mean = float(np.mean(null_pis))
    null_std = float(np.std(null_pis, ddof=1))
    null_max = float(np.max(null_pis))
    null_q95 = float(np.quantile(null_pis, 0.95))
    excess = float(real["pairing_index"] - null_mean)
    count_ge = int(np.sum(null_pis >= real["pairing_index"]))
    p_emp = float((1 + count_ge) / (n_null + 1))

    return {
        "real": real,
        "null": {
            "n_trials": int(n_null),
            "mean": null_mean,
            "std": null_std,
            "min": float(np.min(null_pis)),
            "median": float(np.median(null_pis)),
            "q95": null_q95,
            "max": null_max,
            "mean_median_g": float(np.mean(null_med_g)),
            "mean_median_h": float(np.mean(null_med_h)),
            "values": [float(v) for v in null_pis],
        },
        "excess": excess,
        "count_null_ge_real": count_ge,
        "p_emp": p_emp,
        "passes_threshold_pi_ge_1_50": bool(real["pairing_index"] >= 1.50),
        "passes_threshold_excess_ge_0_25": bool(excess >= 0.25),
        "passes_threshold_p_lt_0_01": bool(p_emp < 0.01),
        "passes_all_real_c1": bool(
            real["pairing_index"] >= 1.50 and excess >= 0.25 and p_emp < 0.01
        ),
    }


def _commutator_block(
    sigma_a: np.ndarray,
    sigma_b: np.ndarray,
    jrand_mats: list[np.ndarray],
    j0: np.ndarray,
) -> dict[str, Any]:
    dim = sigma_a.shape[0]
    sigma_a = 0.5 * (sigma_a + sigma_a.T)
    sigma_b = 0.5 * (sigma_b + sigma_b.T)

    vals_a, vecs_a = np.linalg.eigh(sigma_a)
    order = np.argsort(vals_a)[::-1]
    vals_a = vals_a[order]
    vecs_a = vecs_a[:, order]

    j_a = vecs_a @ j0 @ vecs_a.T
    skew_err = float(np.max(np.abs(j_a.T + j_a)))
    sq_err = float(np.max(np.abs(j_a @ j_a + np.eye(dim))))
    if skew_err > 1e-11 or sq_err > 1e-11:
        raise AssertionError(f"J_A constraint violation: skew={skew_err}, sq={sq_err}")

    norm_a = float(np.linalg.norm(sigma_a, "fro"))
    norm_b = float(np.linalg.norm(sigma_b, "fro"))
    comm_train = sigma_a @ j_a - j_a @ sigma_a
    comm_holdout = sigma_b @ j_a - j_a @ sigma_b
    err_train = float(np.linalg.norm(comm_train, "fro") / norm_a)
    err_holdout = float(np.linalg.norm(comm_holdout, "fro") / norm_b)

    err_rand = np.empty(len(jrand_mats), dtype=np.float64)
    for idx, jr in enumerate(jrand_mats):
        c = sigma_b @ jr - jr @ sigma_b
        err_rand[idx] = float(np.linalg.norm(c, "fro") / norm_b)

    mean_rand = float(np.mean(err_rand))
    std_rand = float(np.std(err_rand, ddof=1))
    rel_reduction = float((mean_rand - err_holdout) / mean_rand)
    count_le = int(np.sum(err_rand <= err_holdout))
    p_emp = float((1 + count_le) / (len(jrand_mats) + 1))

    vals_b = np.linalg.eigvalsh(sigma_b)[::-1]
    return {
        "subspace_dim": int(dim),
        "j_skew_max_err": skew_err,
        "j_sq_plus_i_max_err": sq_err,
        "err_train": err_train,
        "err_holdout": err_holdout,
        "err_rand_mean": mean_rand,
        "err_rand_std": std_rand,
        "err_rand_min": float(np.min(err_rand)),
        "err_rand_max": float(np.max(err_rand)),
        "rel_reduction": rel_reduction,
        "count_rand_le_holdout": count_le,
        "p_emp": p_emp,
        "sigma_a_top8_eigs": [float(v) for v in vals_a[:8]],
        "sigma_b_top8_eigs": [float(v) for v in vals_b[:8]],
        "passes_reduction_ge_20pct": bool(rel_reduction >= 0.20),
        "passes_p_lt_0_01": bool(p_emp < 0.01),
        "passes_both": bool(rel_reduction >= 0.20 and p_emp < 0.01),
    }


def evaluate_c2_commutator(
    x_raw: np.ndarray,
    split_seed: int,
    jrand_seed: int,
    subspace_dim: int = SUBSPACE_DIM,
    n_null: int = N_NULL,
    normalize: bool = True,
) -> dict[str, Any]:
    xn = l2_normalize_rows(x_raw) if normalize else x_raw.copy()
    n = xn.shape[0]
    if n % 2 != 0:
        raise ValueError("N must be even for split-half")
    half = n // 2

    rng_split = np.random.default_rng(split_seed)
    perm = rng_split.permutation(n)
    idx_a = perm[:half]
    idx_b = perm[half:]

    j0 = make_j0(subspace_dim)
    rng_jr = np.random.default_rng(jrand_seed)
    jrand_mats = []
    for _ in range(n_null):
        q = haar_orthogonal(subspace_dim, rng_jr)
        jr = q @ j0 @ q.T
        jrand_mats.append(jr)

    def run_pair(ia: np.ndarray, ib: np.ndarray) -> dict[str, Any]:
        xa = xn[ia]
        xb = xn[ib]
        mu_a = xa.mean(axis=0, keepdims=True)
        mu_b = xb.mean(axis=0, keepdims=True)
        xa_c = xa - mu_a
        xb_c = xb - mu_b
        xb_c_mua = xb - mu_a

        # Mode 1: half_A principal subspace (strict no-leakage)
        g_aa = xa_c @ xa_c.T
        g_aa = 0.5 * (g_aa + g_aa.T)
        ev_aa, u_aa = np.linalg.eigh(g_aa)
        ord_aa = np.argsort(ev_aa)[::-1][:subspace_dim]
        s_aa = np.sqrt(np.maximum(ev_aa[ord_aa], 0.0))
        v_a = xa_c.T @ (u_aa[:, ord_aa] / s_aa[None, :])
        za_a = xa_c @ v_a
        zb_a = xb_c @ v_a
        zb_a_mua = xb_c_mua @ v_a
        sig_a_1 = (za_a.T @ za_a) / float(half)
        sig_b_1 = (zb_a.T @ zb_a) / float(half)
        sig_b_1_mua = (zb_a_mua.T @ zb_a_mua) / float(half)

        res_half_a = _commutator_block(sig_a_1, sig_b_1, jrand_mats, j0)
        res_half_a_mua_center = _commutator_block(sig_a_1, sig_b_1_mua, jrand_mats, j0)

        # Mode 2: pooled centered principal subspace
        x_pool = np.vstack([xa, xb])
        mu_p = x_pool.mean(axis=0, keepdims=True)
        xp_c = x_pool - mu_p
        if xp_c.shape[0] <= xp_c.shape[1]:
            g_pp = xp_c @ xp_c.T
            g_pp = 0.5 * (g_pp + g_pp.T)
            ev_pp, u_pp = np.linalg.eigh(g_pp)
            ord_pp = np.argsort(ev_pp)[::-1][:subspace_dim]
            s_pp = np.sqrt(np.maximum(ev_pp[ord_pp], 0.0))
            v_p = xp_c.T @ (u_pp[:, ord_pp] / s_pp[None, :])
        else:
            _, _, vt_p = np.linalg.svd(xp_c, full_matrices=False)
            v_p = vt_p[:subspace_dim].T
        za_p = xa_c @ v_p
        zb_p = xb_c @ v_p
        sig_a_2 = (za_p.T @ za_p) / float(half)
        sig_b_2 = (zb_p.T @ zb_p) / float(half)

        res_pooled = _commutator_block(sig_a_2, sig_b_2, jrand_mats, j0)
        return {
            "half_a_basis": res_half_a,
            "half_a_basis_b_centered_by_mu_a": res_half_a_mua_center,
            "pooled_basis": res_pooled,
        }

    fwd = run_pair(idx_a, idx_b)
    rev = run_pair(idx_b, idx_a)
    return {
        "n_half": int(half),
        "subspace_dim": int(subspace_dim),
        "n_jrand": int(n_null),
        "forward_A_to_B": fwd,
        "reverse_B_to_A": rev,
    }


def participation_ratio(eigs: np.ndarray) -> float:
    max_ev = float(np.max(eigs))
    pos = eigs[eigs > 1e-12 * max_ev]
    s1 = float(np.sum(pos))
    s2 = float(np.sum(pos ** 2))
    return (s1 * s1) / s2


def compute_df_metrics(
    x_c: np.ndarray, use_gram: bool = False, include_secondary_cpx: bool = True
) -> dict[str, Any]:
    # Real centered Gram matrix
    g_real = x_c @ x_c.T
    g_real = 0.5 * (g_real + g_real.T)
    if use_gram and x_c.shape[0] <= x_c.shape[1]:
        if include_secondary_cpx:
            ev_real, u_desc = np.linalg.eigh(g_real)
            ev_real = ev_real[::-1]
            u_desc = u_desc[:, ::-1]
            s_sq = np.maximum(ev_real, 0.0)
            s = np.sqrt(s_sq)
            x_pca = u_desc * s[None, :]
            if x_pca.shape[1] % 2 == 1:
                x_pca = np.pad(x_pca, ((0, 0), (0, 1)), mode="constant")
            z = x_pca[:, 0::2] + 1j * x_pca[:, 1::2]
        else:
            ev_real = np.linalg.eigvalsh(g_real)[::-1]
            s_sq = np.maximum(ev_real, 0.0)
            z = None
        pr_real = participation_ratio(ev_real)
        sigma_emb_01 = float(1.0 / max(pr_real, 1e-10))
        s_pad = np.pad(s_sq, (0, 1), mode="constant") if len(s_sq) % 2 == 1 else s_sq
        pair_sums = s_pad[0::2] + s_pad[1::2]
        pr_cpx = participation_ratio(pair_sums)
        df_ratio_pca = float(pr_cpx / pr_real)
    else:
        ev_real = np.linalg.eigvalsh(g_real)
        pr_real = participation_ratio(ev_real)
        sigma_emb_01 = float(1.0 / max(pr_real, 1e-10))

        # PCA coordinates paired consecutively: z_k = x_{2k} + i * x_{2k+1}
        u, s, _ = np.linalg.svd(x_c, full_matrices=False)
        x_pca = u * s[None, :]
        if x_pca.shape[1] % 2 == 1:
            x_pca = np.pad(x_pca, ((0, 0), (0, 1)), mode="constant")
        z = x_pca[:, 0::2] + 1j * x_pca[:, 1::2]
        h = z @ z.conj().T
        h = 0.5 * (h + h.conj().T)
        ev_cpx = np.linalg.eigvalsh(h)
        pr_cpx = participation_ratio(ev_cpx)
        df_ratio_pca = float(pr_cpx / pr_real)

        # Sanity check against closed-form identity for orthogonal PCA columns
        s_pad = np.pad(s, (0, 1), mode="constant") if len(s) % 2 == 1 else s
        pair_sums = (s_pad[0::2] ** 2) + (s_pad[1::2] ** 2)
        pr_cpx_analytic = participation_ratio(pair_sums)
        if abs(pr_cpx - pr_cpx_analytic) / pr_cpx_analytic > 1e-10:
            raise AssertionError(
                f"PCA complex Gram mismatch: {pr_cpx} vs {pr_cpx_analytic}"
            )

    out: dict[str, Any] = {
        "df_emb_01_pr_real": float(pr_real),
        "sigma_emb_01_ipr": sigma_emb_01,
        "pr_cpx_pca": float(pr_cpx),
        "df_emb_02_pca_ratio": df_ratio_pca,
    }
    if include_secondary_cpx and z is not None:
        # Secondary diagnostic: raw centered coordinate pairing
        x_raw_pad = (
            np.pad(x_c, ((0, 0), (0, 1)), mode="constant") if x_c.shape[1] % 2 == 1 else x_c
        )
        z_raw = x_raw_pad[:, 0::2] + 1j * x_raw_pad[:, 1::2]
        h_raw = z_raw @ z_raw.conj().T
        h_raw = 0.5 * (h_raw + h_raw.conj().T)
        ev_raw_cpx = np.linalg.eigvalsh(h_raw)
        pr_raw_cpx = participation_ratio(ev_raw_cpx)
        df_ratio_raw = float(pr_raw_cpx / pr_real)

        # Secondary diagnostic: row-normalized complexified PCA vectors
        z_norms = np.linalg.norm(z, axis=1, keepdims=True)
        z_unit = z / np.maximum(z_norms, 1e-12)
        h_unit = z_unit @ z_unit.conj().T
        h_unit = 0.5 * (h_unit + h_unit.conj().T)
        pr_unit_cpx = participation_ratio(np.linalg.eigvalsh(h_unit))
        df_ratio_pca_rownorm = float(pr_unit_cpx / pr_real)

        out.update(
            {
                "pr_cpx_raw_coord": float(pr_raw_cpx),
                "df_emb_02_raw_coord_ratio": df_ratio_raw,
                "pr_cpx_pca_rownorm": float(pr_unit_cpx),
                "df_emb_02_pca_rownorm_ratio": df_ratio_pca_rownorm,
            }
        )
    return out


def evaluate_df_emb(
    x_raw: np.ndarray,
    null_seed: int,
    n_null: int = N_NULL,
    normalize: bool = True,
    include_secondary_nulls: bool = False,
) -> dict[str, Any]:
    x_c = preprocess(x_raw, normalize=normalize)
    real = compute_df_metrics(x_c, use_gram=False, include_secondary_cpx=True)
    n, d = x_raw.shape
    rng = np.random.default_rng(null_seed)

    null_pr_real = np.empty(n_null, dtype=np.float64)
    null_pca = np.empty(n_null, dtype=np.float64)
    null_raw = np.empty(n_null, dtype=np.float64) if include_secondary_nulls else None
    null_unit = np.empty(n_null, dtype=np.float64) if include_secondary_nulls else None

    for t in range(n_null):
        g_raw = rng.standard_normal((n, d))
        g_c = preprocess(g_raw, normalize=normalize)
        m = compute_df_metrics(
            g_c, use_gram=True, include_secondary_cpx=include_secondary_nulls
        )
        null_pr_real[t] = m["df_emb_01_pr_real"]
        null_pca[t] = m["df_emb_02_pca_ratio"]
        if include_secondary_nulls and null_raw is not None and null_unit is not None:
            null_raw[t] = m["df_emb_02_raw_coord_ratio"]
            null_unit[t] = m["df_emb_02_pca_rownorm_ratio"]

    def summarize(real_val: float, null_arr: np.ndarray) -> dict[str, Any]:
        mean_n = float(np.mean(null_arr))
        std_n = float(np.std(null_arr, ddof=1))
        rel_exc = float((real_val - mean_n) / mean_n)
        cnt_ge = int(np.sum(null_arr >= real_val))
        p_emp = float((1 + cnt_ge) / (n_null + 1))
        return {
            "real": float(real_val),
            "null_mean": mean_n,
            "null_std": std_n,
            "null_min": float(np.min(null_arr)),
            "null_max": float(np.max(null_arr)),
            "abs_excess": float(real_val - mean_n),
            "rel_excess": rel_exc,
            "count_null_ge_real": cnt_ge,
            "p_emp": p_emp,
        }

    pca_stat = summarize(real["df_emb_02_pca_ratio"], null_pca)
    res: dict[str, Any] = {
        "real": real,
        "df_emb_01_vs_null": summarize(real["df_emb_01_pr_real"], null_pr_real),
        "df_emb_02_pca_vs_null": pca_stat,
        "passes_df_emb_02_ge_10pct_over_null": bool(pca_stat["rel_excess"] >= 0.10),
        "passes_df_emb_02_p_lt_0_01": bool(pca_stat["p_emp"] < 0.01),
    }
    if include_secondary_nulls and null_raw is not None and null_unit is not None:
        res["df_emb_02_raw_coord_vs_null"] = summarize(
            real["df_emb_02_raw_coord_ratio"], null_raw
        )
        res["df_emb_02_pca_rownorm_vs_null"] = summarize(
            real["df_emb_02_pca_rownorm_ratio"], null_unit
        )
    return res


def make_synthetic_complex_control(n: int = 512, d: int = 128, seed: int = SEED_SYNTH) -> np.ndarray:
    """Realification [Re(Z), Im(Z)] rotated by Q in O(d) of anisotropic C^{d/2} Gaussian."""
    if d % 2 != 0:
        raise ValueError("d must be even")
    d_cpx = d // 2
    rng = np.random.default_rng(seed)
    eigs_true = np.exp(-0.20 * np.arange(d_cpx, dtype=np.float64))
    w_unitary = haar_unitary(d_cpx, rng)
    g = (
        rng.standard_normal((n, d_cpx)) + 1j * rng.standard_normal((n, d_cpx))
    ) / math.sqrt(2.0)
    z_c = (g * np.sqrt(eigs_true)[None, :]) @ w_unitary.conj().T
    x_real = np.hstack([z_c.real, z_c.imag])
    q_rot = haar_orthogonal(d, rng)
    return x_real @ q_rot.T


def make_synthetic_real_anisotropic_control(
    n: int = 512, d: int = 128, seed: int = SEED_DIAG
) -> np.ndarray:
    """Non-complex anisotropic real Gaussian control (no 2x2 pairing)."""
    rng = np.random.default_rng(seed)
    eigs_true = np.exp(-0.20 * np.arange(d, dtype=np.float64))
    g = rng.standard_normal((n, d)) * np.sqrt(eigs_true)[None, :]
    q_rot = haar_orthogonal(d, rng)
    return g @ q_rot.T


def main() -> int:
    t0 = time.perf_counter()

    packet_sha = sha256_file(PACKET_PATH)
    if packet_sha != EXPECTED_PACKET_SHA256:
        raise AssertionError(f"Packet sha256 mismatch: {packet_sha}")

    # Load tokenizers
    tok_a = Tokenizer.from_file(str(MODEL_A_DIR / "tokenizer.json"))
    tok_b = Tokenizer.from_file(str(MODEL_B_DIR / "tokenizer.json"))

    # Load read-only embedding matrices via memmap
    mm_a, shape_a = load_safetensors_bf16_memmap(
        MODEL_A_DIR / "model.safetensors", "model.embed_tokens.weight"
    )
    with (MODEL_B_DIR / "qwen7b_catos_meta.json").open("r", encoding="utf-8") as f:
        meta_b = json.load(f)
    shape_b = [int(meta_b["vocab"]), int(meta_b["d_model"])]
    off_b = int(meta_b["offsets"]["embed_tokens_bf16"])
    mm_b = np.memmap(
        MODEL_B_DIR / "qwen7b_catos_packed.bin",
        dtype="<u2",
        mode="r",
        offset=off_b,
        shape=tuple(shape_b),
    )

    # Select word samples
    curated_words, curated_space_ids, curated_bare_ids = select_curated_words(tok_a, tok_b)
    rand_space_ids, rand_space_words, pool_space_n = sample_random_vocab_ids(
        tok_a, tok_b, mode="space_pref", n=N_RANDOM, seed=SEED_VOCAB
    )
    rand_bare_ids, rand_bare_words, pool_bare_n = sample_random_vocab_ids(
        tok_a, tok_b, mode="bare", n=N_RANDOM, seed=SEED_VOCAB + 100
    )

    # Verify BF16 decoding of Model A against safetensors+torch
    print(f"[{time.perf_counter()-t0:.2f}s] Verifying Model A BF16...", flush=True)
    model_a_bf16_max_diff = verify_model_a_bf16(
        MODEL_A_DIR / "model.safetensors", mm_a, curated_space_ids[:16]
    )

    # Extract float64 embeddings
    print(f"[{time.perf_counter()-t0:.2f}s] Loading selected embedding rows...", flush=True)
    emb_a_cur_space = bf16_u16_to_f64(np.array(mm_a[curated_space_ids], copy=True))
    emb_a_cur_bare = bf16_u16_to_f64(np.array(mm_a[curated_bare_ids], copy=True))
    emb_a_rnd_space = bf16_u16_to_f64(np.array(mm_a[rand_space_ids], copy=True))
    emb_a_rnd_bare = bf16_u16_to_f64(np.array(mm_a[rand_bare_ids], copy=True))

    emb_b_cur_space = bf16_u16_to_f64(np.array(mm_b[curated_space_ids], copy=True))
    emb_b_cur_bare = bf16_u16_to_f64(np.array(mm_b[curated_bare_ids], copy=True))
    emb_b_rnd_space = bf16_u16_to_f64(np.array(mm_b[rand_space_ids], copy=True))
    emb_b_rnd_bare = bf16_u16_to_f64(np.array(mm_b[rand_bare_ids], copy=True))

    # Row norm summary sanity check
    def norm_stats(x: np.ndarray) -> dict[str, float]:
        nr = np.linalg.norm(x, axis=1)
        return {
            "min": float(np.min(nr)),
            "median": float(np.median(nr)),
            "max": float(np.max(nr)),
        }

    # --- Primary evaluation (whole-word leading-space tokens, L2-normalized + centered) ---
    print(f"[{time.perf_counter()-t0:.2f}s] Running Model A primary...", flush=True)
    model_a_res = {
        "name": "Qwen2.5-1.5B",
        "shape": shape_a,
        "bf16_safetensors_crosscheck_max_diff": model_a_bf16_max_diff,
        "raw_row_norms_curated_120": norm_stats(emb_a_cur_space),
        "raw_row_norms_random_512": norm_stats(emb_a_rnd_space),
        "c1_curated_120": evaluate_c1(emb_a_cur_space, null_seed=SEED_NULL_C1 + 1),
        "c1_random_512": evaluate_c1(emb_a_rnd_space, null_seed=SEED_NULL_C1 + 2),
        "c2_commutator_random_512": evaluate_c2_commutator(
            emb_a_rnd_space, split_seed=SEED_SPLIT + 1, jrand_seed=SEED_JRAND + 1
        ),
        "c2_df_emb_random_512": evaluate_df_emb(
            emb_a_rnd_space, null_seed=SEED_NULL_DF + 1, include_secondary_nulls=True
        ),
        "c2_df_emb_curated_120_secondary": evaluate_df_emb(
            emb_a_cur_space, null_seed=SEED_NULL_DF + 2, include_secondary_nulls=False
        ),
    }

    print(f"[{time.perf_counter()-t0:.2f}s] Running Model B primary...", flush=True)
    model_b_res = {
        "name": "Qwen2.5-7B-Instruct",
        "shape": shape_b,
        "raw_row_norms_curated_120": norm_stats(emb_b_cur_space),
        "raw_row_norms_random_512": norm_stats(emb_b_rnd_space),
        "c1_curated_120": evaluate_c1(emb_b_cur_space, null_seed=SEED_NULL_C1 + 3),
        "c1_random_512": evaluate_c1(emb_b_rnd_space, null_seed=SEED_NULL_C1 + 4),
        "c2_commutator_random_512": evaluate_c2_commutator(
            emb_b_rnd_space, split_seed=SEED_SPLIT + 2, jrand_seed=SEED_JRAND + 2
        ),
        "c2_df_emb_random_512": evaluate_df_emb(
            emb_b_rnd_space, null_seed=SEED_NULL_DF + 3, include_secondary_nulls=True
        ),
        "c2_df_emb_curated_120_secondary": evaluate_df_emb(
            emb_b_cur_space, null_seed=SEED_NULL_DF + 4, include_secondary_nulls=False
        ),
    }

    # --- Positive sanity control: synthetic complex-covariant realification ---
    print(f"[{time.perf_counter()-t0:.2f}s] Running synthetic complex positive control...", flush=True)
    x_synth_cpx = make_synthetic_complex_control(n=512, d=128, seed=SEED_SYNTH)
    synth_cpx_res = {
        "description": "Z_c in C^64, eig_k = exp(-0.20*k), Haar U(64), [Re, Im], Haar O(128)",
        "n": 512,
        "d": 128,
        "l2_normalized_primary": {
            "c1": evaluate_c1(x_synth_cpx, null_seed=SEED_NULL_C1 + 10, normalize=True),
            "c2_commutator": evaluate_c2_commutator(
                x_synth_cpx,
                split_seed=SEED_SPLIT + 10,
                jrand_seed=SEED_JRAND + 10,
                normalize=True,
            ),
            "c2_df_emb": evaluate_df_emb(
                x_synth_cpx, null_seed=SEED_NULL_DF + 10, normalize=True
            ),
        },
        "unnormalized_secondary": {
            "c1": evaluate_c1(x_synth_cpx, null_seed=SEED_NULL_C1 + 11, normalize=False),
            "c2_commutator": evaluate_c2_commutator(
                x_synth_cpx,
                split_seed=SEED_SPLIT + 11,
                jrand_seed=SEED_JRAND + 11,
                normalize=False,
            ),
            "c2_df_emb": evaluate_df_emb(
                x_synth_cpx, null_seed=SEED_NULL_DF + 11, normalize=False
            ),
        },
    }

    # --- Sensitivity checks (secondary, clearly separated from primary) ---
    print(f"[{time.perf_counter()-t0:.2f}s] Running sensitivity and diagnostic checks...", flush=True)
    rng_iso_a = np.random.default_rng(SEED_DIAG + 1)
    x_iso_a = rng_iso_a.standard_normal((N_RANDOM, shape_a[1]))
    rng_iso_b = np.random.default_rng(SEED_DIAG + 2)
    x_iso_b = rng_iso_b.standard_normal((N_RANDOM, shape_b[1]))
    x_real_aniso = make_synthetic_real_anisotropic_control(n=512, d=128, seed=SEED_DIAG + 3)

    sensitivity = {
        "bare_tokens_no_leading_space": {
            "model_a_c1_curated_120": evaluate_c1(emb_a_cur_bare, null_seed=SEED_NULL_C1 + 21),
            "model_a_c1_random_512": evaluate_c1(emb_a_rnd_bare, null_seed=SEED_NULL_C1 + 22),
            "model_a_c2_commutator_random_512": evaluate_c2_commutator(
                emb_a_rnd_bare, split_seed=SEED_SPLIT + 21, jrand_seed=SEED_JRAND + 21
            ),
            "model_a_c2_df_emb_random_512": evaluate_df_emb(
                emb_a_rnd_bare, null_seed=SEED_NULL_DF + 21
            ),
            "model_b_c1_curated_120": evaluate_c1(emb_b_cur_bare, null_seed=SEED_NULL_C1 + 23),
            "model_b_c1_random_512": evaluate_c1(emb_b_rnd_bare, null_seed=SEED_NULL_C1 + 24),
            "model_b_c2_commutator_random_512": evaluate_c2_commutator(
                emb_b_rnd_bare, split_seed=SEED_SPLIT + 22, jrand_seed=SEED_JRAND + 22
            ),
            "model_b_c2_df_emb_random_512": evaluate_df_emb(
                emb_b_rnd_bare, null_seed=SEED_NULL_DF + 22
            ),
        },
        "unnormalized_real_space_pref": {
            "model_a_c1_curated_120": evaluate_c1(
                emb_a_cur_space, null_seed=SEED_NULL_C1 + 31, normalize=False
            ),
            "model_a_c1_random_512": evaluate_c1(
                emb_a_rnd_space, null_seed=SEED_NULL_C1 + 32, normalize=False
            ),
            "model_b_c1_curated_120": evaluate_c1(
                emb_b_cur_space, null_seed=SEED_NULL_C1 + 33, normalize=False
            ),
            "model_b_c1_random_512": evaluate_c1(
                emb_b_rnd_space, null_seed=SEED_NULL_C1 + 34, normalize=False
            ),
        },
        "methodological_null_diagnostics_c2": {
            "description": (
                "Check whether C2 commutator reduction against Haar J_rand fires on "
                "isotropic Gaussian unit-sphere draws or unpaired real anisotropic decay."
            ),
            "isotropic_512x1536": evaluate_c2_commutator(
                x_iso_a, split_seed=SEED_SPLIT + 31, jrand_seed=SEED_JRAND + 31
            ),
            "isotropic_512x3584": evaluate_c2_commutator(
                x_iso_b, split_seed=SEED_SPLIT + 32, jrand_seed=SEED_JRAND + 32
            ),
            "real_anisotropic_unpaired_512x128_c1": evaluate_c1(
                x_real_aniso, null_seed=SEED_NULL_C1 + 41
            ),
            "real_anisotropic_unpaired_512x128_c2_commutator": evaluate_c2_commutator(
                x_real_aniso, split_seed=SEED_SPLIT + 33, jrand_seed=SEED_JRAND + 33
            ),
            "real_anisotropic_unpaired_512x128_c2_df_emb": evaluate_df_emb(
                x_real_aniso, null_seed=SEED_NULL_DF + 33
            ),
        },
    }

    # --- Evaluate preregistered success criteria strictly ---
    c1_pos_ctrl_pass = bool(
        synth_cpx_res["l2_normalized_primary"]["c1"]["real"]["pairing_index"] >= 2.50
    )
    c1_checks = {
        "model_a_curated_120": model_a_res["c1_curated_120"]["passes_all_real_c1"],
        "model_a_random_512": model_a_res["c1_random_512"]["passes_all_real_c1"],
        "model_b_curated_120": model_b_res["c1_curated_120"]["passes_all_real_c1"],
        "model_b_random_512": model_b_res["c1_random_512"]["passes_all_real_c1"],
        "positive_control_pi_ge_2_50": c1_pos_ctrl_pass,
    }
    c1_pass = all(c1_checks.values())

    c2_pos_half_a = synth_cpx_res["l2_normalized_primary"]["c2_commutator"]["forward_A_to_B"]["half_a_basis"]
    c2_pos_pooled = synth_cpx_res["l2_normalized_primary"]["c2_commutator"]["forward_A_to_B"]["pooled_basis"]
    c2_a_half_a = model_a_res["c2_commutator_random_512"]["forward_A_to_B"]["half_a_basis"]
    c2_a_pooled = model_a_res["c2_commutator_random_512"]["forward_A_to_B"]["pooled_basis"]
    c2_b_half_a = model_b_res["c2_commutator_random_512"]["forward_A_to_B"]["half_a_basis"]
    c2_b_pooled = model_b_res["c2_commutator_random_512"]["forward_A_to_B"]["pooled_basis"]

    c2_checks_half_a = {
        "model_a_commutator_ge_20pct_p_lt_0_01": c2_a_half_a["passes_both"],
        "model_b_commutator_ge_20pct_p_lt_0_01": c2_b_half_a["passes_both"],
        "model_a_df_emb_02_ge_10pct_over_null": model_a_res["c2_df_emb_random_512"][
            "passes_df_emb_02_ge_10pct_over_null"
        ],
        "model_b_df_emb_02_ge_10pct_over_null": model_b_res["c2_df_emb_random_512"][
            "passes_df_emb_02_ge_10pct_over_null"
        ],
        "positive_control_reduction_ge_50pct": bool(c2_pos_half_a["rel_reduction"] >= 0.50),
    }
    c2_checks_pooled = {
        "model_a_commutator_ge_20pct_p_lt_0_01": c2_a_pooled["passes_both"],
        "model_b_commutator_ge_20pct_p_lt_0_01": c2_b_pooled["passes_both"],
        "model_a_df_emb_02_ge_10pct_over_null": model_a_res["c2_df_emb_random_512"][
            "passes_df_emb_02_ge_10pct_over_null"
        ],
        "model_b_df_emb_02_ge_10pct_over_null": model_b_res["c2_df_emb_random_512"][
            "passes_df_emb_02_ge_10pct_over_null"
        ],
        "positive_control_reduction_ge_50pct": bool(c2_pos_pooled["rel_reduction"] >= 0.50),
    }
    c2_pass_half_a = all(c2_checks_half_a.values())
    c2_pass_pooled = all(c2_checks_pooled.values())

    # Overall status per strict packet criteria
    if c1_pass and c2_pass_half_a and c2_pass_pooled:
        overall_status = "VERIFIED"
    elif c1_pass or c2_pass_half_a or c2_pass_pooled:
        overall_status = "PARTIALLY_VERIFIED"
    else:
        overall_status = "FALSIFIED"

    elapsed = float(time.perf_counter() - t0)

    payload = {
        "meta": {
            "question": "Q51",
            "directory": "q51_complex_plane",
            "packet_sha256": packet_sha,
            "runtime_seconds": elapsed,
            "python": sys.version,
            "numpy": np.__version__,
            "seeds": {
                "vocab": SEED_VOCAB,
                "null_c1": SEED_NULL_C1,
                "split": SEED_SPLIT,
                "jrand": SEED_JRAND,
                "null_df": SEED_NULL_DF,
                "synth": SEED_SYNTH,
                "diag": SEED_DIAG,
            },
            "config": {
                "n_curated": N_CURATED,
                "n_random": N_RANDOM,
                "n_null": N_NULL,
                "m_pairs": M_PAIRS,
                "subspace_dim": SUBSPACE_DIM,
                "primary_token_mode": "space_pref",
                "space_pref_vocab_pool_size": pool_space_n,
                "bare_vocab_pool_size": pool_bare_n,
            },
            "curated_words_120": curated_words,
            "curated_space_ids": curated_space_ids,
            "curated_bare_ids": curated_bare_ids,
            "random_space_ids_512": rand_space_ids,
            "random_space_words_512": rand_space_words,
            "random_bare_ids_512": rand_bare_ids,
            "random_bare_words_512": rand_bare_words,
        },
        "model_a": model_a_res,
        "model_b": model_b_res,
        "positive_control_synthetic_complex": synth_cpx_res,
        "sensitivity": sensitivity,
        "criteria_evaluation": {
            "c1_checks": c1_checks,
            "c1_pass": c1_pass,
            "c2_checks_half_a_basis": c2_checks_half_a,
            "c2_pass_half_a_basis": c2_pass_half_a,
            "c2_checks_pooled_basis": c2_checks_pooled,
            "c2_pass_pooled_basis": c2_pass_pooled,
            "overall_status_strict_criteria": overall_status,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="ascii") as f:
        json.dump(payload, f, indent=2, ensure_ascii=True)
        f.write("\n")

    # Concise stdout summary (strict ASCII)
    print(f"Q51 blind run complete in {elapsed:.2f}s")
    print(f"Packet sha256 verified: {packet_sha}")
    print(f"Model A BF16 safetensors cross-check max_diff: {model_a_bf16_max_diff}")
    print(f"Vocab pools: space_pref={pool_space_n}, bare={pool_bare_n}")
    print("--- C1 (primary: space_pref, L2-norm + centered, M=15, 100 nulls) ---")
    for label, block in [
        ("ModelA_1.5B_cur120", model_a_res["c1_curated_120"]),
        ("ModelA_1.5B_rnd512", model_a_res["c1_random_512"]),
        ("ModelB_7B_cur120", model_b_res["c1_curated_120"]),
        ("ModelB_7B_rnd512", model_b_res["c1_random_512"]),
        ("SynthComplex_L2", synth_cpx_res["l2_normalized_primary"]["c1"]),
        ("SynthComplex_Unnorm", synth_cpx_res["unnormalized_secondary"]["c1"]),
    ]:
        print(
            f"  {label:20s}: pi={block['real']['pairing_index']:.4f} "
            f"med_g={block['real']['median_g']:.5f} med_h={block['real']['median_h']:.5f} "
            f"null_mean={block['null']['mean']:.4f} null_max={block['null']['max']:.4f} "
            f"excess={block['excess']:+.4f} p={block['p_emp']:.4f}"
        )
    print("--- C2 commutator (forward A->B, top 2m=32, 100 Haar J_rand) ---")
    for label, comm_dict in [
        ("ModelA_1.5B_rnd512", model_a_res["c2_commutator_random_512"]),
        ("ModelB_7B_rnd512", model_b_res["c2_commutator_random_512"]),
        ("SynthComplex_L2", synth_cpx_res["l2_normalized_primary"]["c2_commutator"]),
        ("SynthComplex_Unnorm", synth_cpx_res["unnormalized_secondary"]["c2_commutator"]),
        ("Diag_Iso_512x1536", sensitivity["methodological_null_diagnostics_c2"]["isotropic_512x1536"]),
        ("Diag_Iso_512x3584", sensitivity["methodological_null_diagnostics_c2"]["isotropic_512x3584"]),
        ("Diag_RealAniso_128", sensitivity["methodological_null_diagnostics_c2"]["real_anisotropic_unpaired_512x128_c2_commutator"]),
    ]:
        for basis in ("half_a_basis", "pooled_basis"):
            b = comm_dict["forward_A_to_B"][basis]
            print(
                f"  {label:20s} [{basis:12s}]: err_tr={b['err_train']:.4f} "
                f"err_ho={b['err_holdout']:.4f} rand_mean={b['err_rand_mean']:.4f} "
                f"red={100.0 * b['rel_reduction']:+.2f}% p={b['p_emp']:.4f}"
            )
    print("--- C2 DF-EMB-01 & DF-EMB-02 (primary PCA-pair vs 100 nulls) ---")
    for label, df_dict in [
        ("ModelA_1.5B_rnd512", model_a_res["c2_df_emb_random_512"]),
        ("ModelB_7B_rnd512", model_b_res["c2_df_emb_random_512"]),
        ("ModelA_1.5B_cur120", model_a_res["c2_df_emb_curated_120_secondary"]),
        ("ModelB_7B_cur120", model_b_res["c2_df_emb_curated_120_secondary"]),
        ("SynthComplex_L2", synth_cpx_res["l2_normalized_primary"]["c2_df_emb"]),
        ("Diag_RealAniso_128", sensitivity["methodological_null_diagnostics_c2"]["real_anisotropic_unpaired_512x128_c2_df_emb"]),
    ]:
        p = df_dict["df_emb_02_pca_vs_null"]
        r = df_dict["real"]
        print(
            f"  {label:20s}: PR_real={r['df_emb_01_pr_real']:.3f} "
            f"PR_cpx={r['pr_cpx_pca']:.3f} DF02={p['real']:.4f} "
            f"null_mean={p['null_mean']:.4f} rel_exc={100.0 * p['rel_excess']:+.2f}% "
            f"p={p['p_emp']:.4f}"
        )
    print("--- Strict Criteria ---")
    print(f"  C1 pass: {c1_pass} {c1_checks}")
    print(f"  C2 pass (half_a_basis): {c2_pass_half_a} {c2_checks_half_a}")
    print(f"  C2 pass (pooled_basis): {c2_pass_pooled} {c2_checks_pooled}")
    print(f"  Overall strict status: {overall_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
