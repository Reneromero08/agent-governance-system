#!/usr/bin/env python3
"""Independent Stage 4 experiment for Q34 (q34_platonic, P-011).

Implements the measurement specification in
THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/_packets/brief_2026-12-26_v2.md
from scratch using frozen Qwen2.5-1.5B (1536D) and Qwen2.5-7B-Instruct (3584D)
token embeddings on a fresh disjoint 6-domain 120-word single-token noun
vocabulary.

Strict 7-bit ASCII. Single-threaded deterministic execution.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from tokenizers import Tokenizer

# ----------------------------------------------------------------- constants
SCRIPT_PATH = Path(__file__).resolve()
QDIR = SCRIPT_PATH.parents[1]
REPO_ROOT = SCRIPT_PATH.parents[7]

MODEL_A_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v27_qwen_model"
MODEL_B_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"
OUT_JSON = QDIR / "results" / "q34_metrics.json"

PRIMARY_SPLIT_SEED = 20261226
SENSITIVITY_SPLIT_SEED = 314159
RNG_SEED_MANTEL = 100001
RNG_SEED_CKA = 200002
RNG_SEED_SPHERES_C1 = 300003
RNG_SEED_SPHERES_C2_A = 400004
RNG_SEED_SPHERES_C2_B = 500005
RNG_SEED_SHUFFLE_TRAIN = 600006
RNG_SEED_CV = 700007

N_PERMS_MANTEL = 10000
N_TRIALS_SHUF_CKA = 100
N_TRIALS_SPHERE_C1 = 100
N_TRIALS_SPHERE_C2 = 100
N_SHUFFLE_TRAIN_TRIALS = 20
N_INNER_FOLDS = 5
RIDGE_LAMBDA_GRID = np.logspace(-3.0, 4.0, 29)
EIG_FLOOR = 1e-12

FORBIDDEN_DOMAIN_NAMES = (
    "physics",
    "biology",
    "geography",
    "music",
    "technology",
    "food",
)

# Fresh 6-domain lowercase English nouns (20 per domain, 120 total),
# strictly disjoint from earlier P-006 domains.
DOMAIN_WORDS: Dict[str, List[str]] = {
    "architecture": [
        "arch", "balcony", "basement", "beam", "bridge",
        "cathedral", "ceiling", "chimney", "column", "corridor",
        "courtyard", "dome", "doorway", "facade", "foundation",
        "gallery", "pillar", "roof", "staircase", "tower",
    ],
    "sports": [
        "arena", "athlete", "baseball", "basketball", "boxing",
        "coach", "cricket", "cycling", "football", "goal",
        "golf", "hockey", "marathon", "medal", "referee",
        "soccer", "stadium", "swimming", "tennis", "trophy",
    ],
    "weather_maritime": [
        "anchor", "breeze", "buoy", "captain", "cloud",
        "compass", "deck", "fog", "frost", "hail",
        "harbor", "hull", "hurricane", "lightning", "mast",
        "rain", "sail", "sailor", "ship", "snow",
    ],
    "law_governance": [
        "amendment", "attorney", "ballot", "charter", "citizen",
        "constitution", "contract", "council", "court", "decree",
        "election", "judge", "jury", "justice", "lawsuit",
        "legislation", "parliament", "senate", "statute", "verdict",
    ],
    "emotions_virtues": [
        "anger", "anxiety", "charity", "compassion", "courage",
        "envy", "fear", "grief", "guilt", "honesty",
        "hope", "humility", "joy", "kindness", "loyalty",
        "mercy", "patience", "pride", "sadness", "wisdom",
    ],
    "tools_vehicles": [
        "axe", "bicycle", "bus", "cart", "drill",
        "hammer", "helicopter", "ladder", "motorcycle", "saw",
        "scissors", "scooter", "shovel", "taxi", "tractor",
        "train", "truck", "van", "wagon", "wrench",
    ],
}

# P-011 preregistered thresholds
THRESH_MANTEL_R = 0.30
THRESH_MANTEL_P = 1e-4
THRESH_MANTEL_Z = 10.0
THRESH_CKA_U = 0.25
THRESH_CKA_U_DIFF = 0.20
THRESH_CKA_U_Z = 10.0
THRESH_TOP1 = 0.35
THRESH_TOP5 = 0.75
THRESH_SHUF_TOP1_MAX = 0.10
THRESH_C2_DF_RED_PCT = 10.0
THRESH_C2_SIGMA_RATIO = 1.10
THRESH_C2_S_DROP_NATS = 0.05
THRESH_C2_Z = 10.0


# ------------------------------------------------------------ data loading
def bf16_uint16_to_float64(raw_u16: np.ndarray) -> np.ndarray:
    """Exact conversion of IEEE bfloat16 uint16 values to float64."""
    u32 = raw_u16.astype(np.uint32) << np.uint32(16)
    f32 = u32.view(np.float32)
    return f32.astype(np.float64)


def load_safetensors_bf16_rows(
    path: Path, tensor_name: str, row_ids: Sequence[int]
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Read selected rows of a BF16 2D tensor directly from safetensors."""
    with open(path, "rb") as fh:
        header_len_bytes = fh.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Short safetensors header in {path}")
        header_len = struct.unpack("<Q", header_len_bytes)[0]
        header = json.loads(fh.read(header_len).decode("utf-8"))
        data_base = 8 + header_len

        if tensor_name not in header:
            raise KeyError(f"Tensor {tensor_name!r} not in {path}")
        info = header[tensor_name]
        dtype = info["dtype"]
        shape = list(info["shape"])
        start_off, end_off = info["data_offsets"]
        if dtype != "BF16" or len(shape) != 2:
            raise ValueError(f"Unexpected dtype/shape for {tensor_name}: {dtype}, {shape}")
        n_vocab, d_model = shape
        expected_bytes = n_vocab * d_model * 2
        if (end_off - start_off) != expected_bytes:
            raise ValueError(
                f"Byte size mismatch for {tensor_name}: {end_off - start_off} != {expected_bytes}"
            )
        row_bytes = d_model * 2
        rows = np.empty((len(row_ids), d_model), dtype=np.uint16)
        for i, rid in enumerate(row_ids):
            if not (0 <= rid < n_vocab):
                raise IndexError(f"Token id {rid} out of range [0, {n_vocab})")
            fh.seek(data_base + start_off + rid * row_bytes)
            buf = fh.read(row_bytes)
            if len(buf) != row_bytes:
                raise IOError(f"Short read at row {rid} in {path}")
            rows[i] = np.frombuffer(buf, dtype="<u2", count=d_model)
    meta = {"file": str(path.relative_to(REPO_ROOT)), "tensor": tensor_name, "dtype": dtype, "shape": shape}
    return bf16_uint16_to_float64(rows), meta


def load_catos_bf16_rows(
    bin_path: Path, meta_path: Path, row_ids: Sequence[int]
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Read selected rows of embed_tokens_bf16 from packed uint16 BF16 binary."""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    n_vocab = int(meta["vocab"])
    d_model = int(meta["d_model"])
    base_off = int(meta["offsets"]["embed_tokens_bf16"])
    lm_head_off = int(meta["offsets"]["lm_head_bf16"])
    expected_bytes = n_vocab * d_model * 2
    if base_off != 0 or (lm_head_off - base_off) != expected_bytes:
        raise ValueError(
            f"Unexpected catos offsets: embed={base_off}, lm_head={lm_head_off}, expected={expected_bytes}"
        )
    row_bytes = d_model * 2
    rows = np.empty((len(row_ids), d_model), dtype=np.uint16)
    with open(bin_path, "rb") as fh:
        for i, rid in enumerate(row_ids):
            if not (0 <= rid < n_vocab):
                raise IndexError(f"Token id {rid} out of range [0, {n_vocab})")
            fh.seek(base_off + rid * row_bytes)
            buf = fh.read(row_bytes)
            if len(buf) != row_bytes:
                raise IOError(f"Short read at row {rid} in {bin_path}")
            rows[i] = np.frombuffer(buf, dtype="<u2", count=d_model)
    out_meta = {
        "file": str(bin_path.relative_to(REPO_ROOT)),
        "meta_file": str(meta_path.relative_to(REPO_ROOT)),
        "format_version": meta.get("format_version"),
        "offset_bytes": base_off,
        "dtype": "BF16",
        "shape": [n_vocab, d_model],
    }
    return bf16_uint16_to_float64(rows), out_meta


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------- math helpers
def l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 0.0) or not np.all(np.isfinite(norms)):
        raise ValueError("Encountered zero or non-finite row norm")
    return x / norms


def center_and_normalize_rows(x_unit: np.ndarray) -> np.ndarray:
    xc = x_unit - np.mean(x_unit, axis=0, keepdims=True)
    return l2_normalize_rows(xc)


def gram_spectral_metrics(x_unit: np.ndarray, center: bool = True) -> Dict[str, Any]:
    """Compute DF-EMB-01, SIGMA-EMB-01, and NABLA_S-EMB-01 from Gram matrix."""
    if center:
        x_proc = center_and_normalize_rows(x_unit)
    else:
        x_proc = l2_normalize_rows(x_unit)
    gram = x_proc @ x_proc.T
    gram = 0.5 * (gram + gram.T)
    ev = np.linalg.eigvalsh(gram)
    ev_pos = ev[ev > EIG_FLOOR]
    if ev_pos.size == 0:
        raise ValueError("No eigenvalues above EIG_FLOOR")
    p = ev_pos / np.sum(ev_pos)
    sum_p2 = float(np.sum(p * p))
    df_val = float(1.0 / sum_p2)
    sigma_val = sum_p2
    nabla_s = float(-np.sum(p * np.log(p)))
    p_desc = np.sort(p)[::-1]
    return {
        "df_emb_01": df_val,
        "sigma_emb_01": sigma_val,
        "nabla_s_emb_01": nabla_s,
        "sum_p2_minus_inv_df_abs": float(abs(sigma_val - 1.0 / df_val)),
        "n_pos_eigs": int(ev_pos.size),
        "n_zero_or_floor_eigs": int(ev.size - ev_pos.size),
        "trace_gram": float(np.trace(gram)),
        "max_eig": float(np.max(ev_pos)),
        "min_pos_eig": float(np.min(ev_pos)),
        "top5_p": [float(v) for v in p_desc[:5]],
        "top10_ev_raw": [float(v) for v in np.sort(ev_pos)[::-1][:10]],
    }


def sample_unit_sphere(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    z = rng.standard_normal((n, d))
    return l2_normalize_rows(z)


def pearson_r_1d(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - np.mean(a)
    bc = b - np.mean(b)
    denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    if denom <= 0.0:
        raise ValueError("Zero variance vector in Pearson correlation")
    return float(np.dot(ac, bc) / denom)


def spearman_rho_1d(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return pearson_r_1d(ra, rb)


def mantel_test(
    xa_unit: np.ndarray,
    xb_unit: np.ndarray,
    n_perms: int,
    n_spheres: int,
    rng_perm: np.random.Generator,
    rng_sphere: np.random.Generator,
) -> Dict[str, Any]:
    n, da = xa_unit.shape
    nb, db = xb_unit.shape
    if n != nb:
        raise ValueError("Row count mismatch in mantel_test")
    iu = np.triu_indices(n, k=1)
    ca = xa_unit @ xa_unit.T
    cb = xb_unit @ xb_unit.T
    va = ca[iu]
    vb = cb[iu]
    va_c = va - np.mean(va)
    va_u = va_c / np.linalg.norm(va_c)
    vb_c = vb - np.mean(vb)
    vb_u = vb_c / np.linalg.norm(vb_c)
    r_obs = float(np.dot(va_u, vb_u))
    rho_obs = spearman_rho_1d(va, vb)

    hits_ge = 0
    hits_abs = 0
    perm_rs = np.empty(n_perms, dtype=np.float64)
    for t in range(n_perms):
        perm = rng_perm.permutation(n)
        vp = cb[np.ix_(perm, perm)][iu]
        vp_c = vp - np.mean(vp)
        rp = float(np.dot(va_u, vp_c / np.linalg.norm(vp_c)))
        perm_rs[t] = rp
        if rp >= r_obs:
            hits_ge += 1
        if abs(rp) >= abs(r_obs):
            hits_abs += 1
    p_one = float((1 + hits_ge) / (n_perms + 1))
    p_two = float((1 + hits_abs) / (n_perms + 1))

    sphere_rs = np.empty(n_spheres, dtype=np.float64)
    for t in range(n_spheres):
        ua = sample_unit_sphere(rng_sphere, n, da)
        ub = sample_unit_sphere(rng_sphere, n, db)
        sa = (ua @ ua.T)[iu]
        sb = (ub @ ub.T)[iu]
        sphere_rs[t] = pearson_r_1d(sa, sb)
    sp_mean = float(np.mean(sphere_rs))
    sp_std = float(np.std(sphere_rs, ddof=1))
    z_sp = float((r_obs - sp_mean) / sp_std)

    return {
        "n_words": n,
        "n_pairs": int(va.size),
        "r_obs": r_obs,
        "spearman_rho_obs": rho_obs,
        "n_perms": n_perms,
        "hits_ge": int(hits_ge),
        "p_perm_one_sided": p_one,
        "p_perm_two_sided": p_two,
        "perm_mean": float(np.mean(perm_rs)),
        "perm_std_ddof1": float(np.std(perm_rs, ddof=1)),
        "perm_min": float(np.min(perm_rs)),
        "perm_max": float(np.max(perm_rs)),
        "n_sphere_pairs": n_spheres,
        "sphere_mean": sp_mean,
        "sphere_std_ddof1": sp_std,
        "sphere_std_ddof0": float(np.std(sphere_rs, ddof=0)),
        "sphere_min": float(np.min(sphere_rs)),
        "sphere_max": float(np.max(sphere_rs)),
        "z_vs_spheres": z_sp,
        "z_vs_spheres_ddof0": float((r_obs - sp_mean) / np.std(sphere_rs, ddof=0)),
        "mean_offdiag_cos_a": float(np.mean(va)),
        "std_offdiag_cos_a": float(np.std(va, ddof=1)),
        "mean_offdiag_cos_b": float(np.mean(vb)),
        "std_offdiag_cos_b": float(np.std(vb, ddof=1)),
    }


def hsic_unbiased(k_tilde: np.ndarray, l_tilde: np.ndarray) -> float:
    """Song et al. / Nguyen et al. unbiased diagonal-free HSIC estimator."""
    n = k_tilde.shape[0]
    if n < 4:
        raise ValueError("Need n >= 4 for unbiased HSIC")
    term_tr = float(np.sum(k_tilde * l_tilde))
    row_k = np.sum(k_tilde, axis=1)
    row_l = np.sum(l_tilde, axis=1)
    sum_k = float(np.sum(row_k))
    sum_l = float(np.sum(row_l))
    term_sum = (sum_k * sum_l) / ((n - 1) * (n - 2))
    term_cross = (2.0 / (n - 2)) * float(np.dot(row_k, row_l))
    return (term_tr + term_sum - term_cross) / (n * (n - 3))


def zero_diag_gram(x: np.ndarray) -> np.ndarray:
    g = x @ x.T
    g = 0.5 * (g + g.T)
    np.fill_diagonal(g, 0.0)
    return g


def cka_unbiased_from_tildes(k_tilde: np.ndarray, l_tilde: np.ndarray) -> Tuple[float, float, float, float]:
    h_kl = hsic_unbiased(k_tilde, l_tilde)
    h_kk = hsic_unbiased(k_tilde, k_tilde)
    h_ll = hsic_unbiased(l_tilde, l_tilde)
    if h_kk <= 0.0 or h_ll <= 0.0:
        raise ValueError(f"Non-positive self-HSIC_u: h_kk={h_kk}, h_ll={h_ll}")
    return float(h_kl / math.sqrt(h_kk * h_ll)), h_kl, h_kk, h_ll


def cka_biased_linear(xa: np.ndarray, xb: np.ndarray) -> float:
    """Standard biased centered linear CKA (diagnostic comparison only).

    Uses the exact dual Gram identity ||X_c^T Y_c||_F^2 = tr(K_c L_c) for
    N << D efficiency without forming D x D covariance matrices.
    """
    xac = xa - np.mean(xa, axis=0, keepdims=True)
    xbc = xb - np.mean(xb, axis=0, keepdims=True)
    kc = xac @ xac.T
    lc = xbc @ xbc.T
    cross = float(np.sum(kc * lc))
    norm_a = float(np.sum(kc * kc))
    norm_b = float(np.sum(lc * lc))
    return float(cross / math.sqrt(norm_a * norm_b))


def cka_analysis(
    xa_unit: np.ndarray,
    xb_unit: np.ndarray,
    n_shuf: int,
    n_spheres: int,
    rng_shuf: np.random.Generator,
    rng_sphere: np.random.Generator,
) -> Dict[str, Any]:
    n, da = xa_unit.shape
    _, db = xb_unit.shape
    kt = zero_diag_gram(xa_unit)
    lt = zero_diag_gram(xb_unit)
    cka_obs, h_kl, h_kk, h_ll = cka_unbiased_from_tildes(kt, lt)

    # Verify exact translation invariance of unbiased linear HSIC_u
    kt_shift = zero_diag_gram(xa_unit - np.mean(xa_unit, axis=0, keepdims=True))
    lt_shift = zero_diag_gram(xb_unit - np.mean(xb_unit, axis=0, keepdims=True))
    cka_shift, _, _, _ = cka_unbiased_from_tildes(kt_shift, lt_shift)

    # Diagnostic: centered and row-renormalized
    xa_cr = center_and_normalize_rows(xa_unit)
    xb_cr = center_and_normalize_rows(xb_unit)
    cka_u_cr, _, _, _ = cka_unbiased_from_tildes(zero_diag_gram(xa_cr), zero_diag_gram(xb_cr))

    # Row-shuffled null
    shuf_vals = np.empty(n_shuf, dtype=np.float64)
    shuf_biased = np.empty(n_shuf, dtype=np.float64)
    for t in range(n_shuf):
        perm = rng_shuf.permutation(n)
        lt_p = lt[np.ix_(perm, perm)]
        val, _, _, _ = cka_unbiased_from_tildes(kt, lt_p)
        shuf_vals[t] = val
        shuf_biased[t] = cka_biased_linear(xa_unit, xb_unit[perm])
    sh_mean = float(np.mean(shuf_vals))
    sh_std = float(np.std(shuf_vals, ddof=1))
    diff_shuf = float(cka_obs - sh_mean)
    z_shuf = float(diff_shuf / sh_std)

    # Matched random sphere pairs
    sp_vals = np.empty(n_spheres, dtype=np.float64)
    sp_biased = np.empty(n_spheres, dtype=np.float64)
    for t in range(n_spheres):
        ua = sample_unit_sphere(rng_sphere, n, da)
        ub = sample_unit_sphere(rng_sphere, n, db)
        val, _, _, _ = cka_unbiased_from_tildes(zero_diag_gram(ua), zero_diag_gram(ub))
        sp_vals[t] = val
        sp_biased[t] = cka_biased_linear(ua, ub)
    sp_mean = float(np.mean(sp_vals))
    sp_std = float(np.std(sp_vals, ddof=1))

    return {
        "cka_u_obs": cka_obs,
        "hsic_u_ab": float(h_kl),
        "hsic_u_aa": float(h_kk),
        "hsic_u_bb": float(h_ll),
        "cka_u_mean_centered_unrenorm": cka_shift,
        "shift_invariance_abs_diff": float(abs(cka_obs - cka_shift)),
        "cka_u_centered_renorm_diagnostic": cka_u_cr,
        "n_shuf": n_shuf,
        "shuf_mean": sh_mean,
        "shuf_std_ddof1": sh_std,
        "shuf_min": float(np.min(shuf_vals)),
        "shuf_max": float(np.max(shuf_vals)),
        "diff_vs_shuf_mean": diff_shuf,
        "diff_vs_shuf_max": float(cka_obs - np.max(shuf_vals)),
        "z_vs_shuf": z_shuf,
        "n_sphere_pairs": n_spheres,
        "sphere_mean": sp_mean,
        "sphere_std_ddof1": sp_std,
        "sphere_min": float(np.min(sp_vals)),
        "sphere_max": float(np.max(sp_vals)),
        "z_vs_spheres": float((cka_obs - sp_mean) / sp_std),
        "biased_cka_diagnostic": {
            "obs": cka_biased_linear(xa_unit, xb_unit),
            "shuf_mean": float(np.mean(shuf_biased)),
            "shuf_std_ddof1": float(np.std(shuf_biased, ddof=1)),
            "sphere_mean": float(np.mean(sp_biased)),
            "sphere_std_ddof1": float(np.std(sp_biased, ddof=1)),
        },
    }


def retrieval_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    domains: Sequence[str],
) -> Dict[str, Any]:
    yp = l2_normalize_rows(y_pred)
    yt = l2_normalize_rows(y_true)
    sim = yp @ yt.T
    n = sim.shape[0]
    top1_hits = 0
    top5_hits = 0
    dom_top1_hits = 0
    within_dom_top1_hits = 0
    mrr_sum = 0.0
    diag_cos = np.diag(sim)

    dom_arr = list(domains)
    for i in range(n):
        order = np.argsort(-sim[i], kind="mergesort")
        rank = int(np.where(order == i)[0][0]) + 1
        if rank == 1:
            top1_hits += 1
        if rank <= 5:
            top5_hits += 1
        if dom_arr[int(order[0])] == dom_arr[i]:
            dom_top1_hits += 1
        mrr_sum += 1.0 / rank

        same_idx = [j for j in range(n) if dom_arr[j] == dom_arr[i]]
        best_same = max(same_idx, key=lambda j: sim[i, j])
        if best_same == i:
            within_dom_top1_hits += 1

    return {
        "n_test": n,
        "top1": float(top1_hits / n),
        "top1_hits": int(top1_hits),
        "top5": float(top5_hits / n),
        "top5_hits": int(top5_hits),
        "mrr": float(mrr_sum / n),
        "mean_true_cosine": float(np.mean(diag_cos)),
        "domain_top1": float(dom_top1_hits / n),
        "within_domain_top1": float(within_dom_top1_hits / n),
    }


def ridge_predict_dual(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, lam: float
) -> np.ndarray:
    """Exact dual ridge regression prediction when N_tr << D."""
    n = x_tr.shape[0]
    k_tr = x_tr @ x_tr.T
    k_tr = 0.5 * (k_tr + k_tr.T)
    k_tr_reg = k_tr + lam * np.eye(n, dtype=np.float64)
    alpha = np.linalg.solve(k_tr_reg, y_tr)
    k_te = x_te @ x_tr.T
    return k_te @ alpha


def make_stratified_kfold_indices(
    domains: Sequence[str], n_folds: int, rng: np.random.Generator
) -> List[Tuple[np.ndarray, np.ndarray]]:
    by_dom: Dict[str, List[int]] = {}
    for idx, d in enumerate(domains):
        by_dom.setdefault(d, []).append(idx)
    fold_buckets: List[List[int]] = [[] for _ in range(n_folds)]
    for d in sorted(by_dom.keys()):
        idxs = np.array(by_dom[d], dtype=np.int64)
        rng.shuffle(idxs)
        for k, idx in enumerate(idxs):
            fold_buckets[k % n_folds].append(int(idx))
    all_idx = set(range(len(domains)))
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_folds):
        val = np.array(sorted(fold_buckets[k]), dtype=np.int64)
        tr = np.array(sorted(all_idx - set(fold_buckets[k])), dtype=np.int64)
        folds.append((tr, val))
    return folds


def inner_cv_select_ridge_lambda(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    train_domains: Sequence[str],
    folds: List[Tuple[np.ndarray, np.ndarray]],
    lambda_grid: np.ndarray,
) -> Tuple[float, Dict[str, Any]]:
    best_lam = float(lambda_grid[0])
    best_score = -float("inf")
    best_mse = float("inf")
    scores_by_lam: List[Dict[str, float]] = []

    for lam_val in lambda_grid:
        lam = float(lam_val)
        cos_list: List[float] = []
        mse_sum = 0.0
        n_total = 0
        top1_hits = 0
        for itr, ival in folds:
            # Center strictly on inner-train fold (zero inner-val leakage)
            mu_x = np.mean(x_tr[itr], axis=0, keepdims=True)
            mu_y = np.mean(y_tr[itr], axis=0, keepdims=True)
            xi = x_tr[itr] - mu_x
            yi = y_tr[itr] - mu_y
            xv = x_tr[ival] - mu_x
            yv = y_tr[ival] - mu_y
            yp = ridge_predict_dual(xi, yi, xv, lam)
            mse_sum += float(np.sum((yp - yv) ** 2))
            n_total += yv.shape[0]
            yp_u = l2_normalize_rows(yp)
            yv_u = l2_normalize_rows(yv)
            sim = yp_u @ yv_u.T
            cos_list.extend(np.diag(sim).tolist())
            for r in range(sim.shape[0]):
                if int(np.argmax(sim[r])) == r:
                    top1_hits += 1
        mean_cos = float(np.mean(cos_list))
        mse = float(mse_sum / n_total)
        top1 = float(top1_hits / n_total)
        scores_by_lam.append({"lambda": lam, "mean_cos": mean_cos, "mse": mse, "top1": top1})
        if mean_cos > best_score:
            best_score = mean_cos
            best_lam = lam
            best_mse = mse

    return best_lam, {
        "selection_criterion": "max_inner_cv_mean_true_cosine",
        "n_folds": len(folds),
        "best_lambda": best_lam,
        "best_inner_cv_mean_cos": best_score,
        "best_inner_cv_mse": best_mse,
        "grid_min": float(lambda_grid[0]),
        "grid_max": float(lambda_grid[-1]),
        "grid_size": int(len(lambda_grid)),
    }


def procrustes_predict(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray
) -> Tuple[np.ndarray, float]:
    """Exact reduced-rank minimum-norm orthogonal Procrustes map.

    Fits partial isometry W = U_r @ Vt_r from economy SVD of X_tr^T Y_tr
    without materializing the full D_A x D_B matrix.
    """
    ua, sa, vta = np.linalg.svd(x_tr, full_matrices=False)
    ub, sb, vtb = np.linalg.svd(y_tr, full_matrices=False)
    core = (sa[:, None] * (ua.T @ ub)) * sb[None, :]
    p, svals, qt = np.linalg.svd(core, full_matrices=False)
    # Apply W = vta.T @ p @ qt @ vtb to x_te
    z = (((x_te @ vta.T) @ p) @ qt) @ vtb
    # Verify orthogonality on active subspace
    iso_mat = p @ qt
    ortho_err = float(np.max(np.abs(iso_mat @ iso_mat.T - np.eye(iso_mat.shape[0]))))
    # Cross-check residual ratio against exact Frobenius norm
    if svals.size == 0 or ortho_err > 1e-10:
        raise ValueError(f"Procrustes orthogonality check failed: err={ortho_err}")
    return z, ortho_err


def run_retrieval_suite(
    xa_tr_unit: np.ndarray,
    xb_tr_unit: np.ndarray,
    xa_te_unit: np.ndarray,
    xb_te_unit: np.ndarray,
    train_domains: Sequence[str],
    test_domains: Sequence[str],
    rng_cv: np.random.Generator,
    rng_shuf: np.random.Generator,
) -> Dict[str, Any]:
    # Fit centering means STRICTLY on the 60 training words
    mu_a_tr = np.mean(xa_tr_unit, axis=0, keepdims=True)
    mu_b_tr = np.mean(xb_tr_unit, axis=0, keepdims=True)
    xa_tr_c = xa_tr_unit - mu_a_tr
    xb_tr_c = xb_tr_unit - mu_b_tr
    xa_te_c = xa_te_unit - mu_a_tr
    xb_te_c = xb_te_unit - mu_b_tr

    folds = make_stratified_kfold_indices(train_domains, N_INNER_FOLDS, rng_cv)

    # Ridge A -> B (primary)
    lam_ab, cv_ab = inner_cv_select_ridge_lambda(
        xa_tr_unit, xb_tr_unit, train_domains, folds, RIDGE_LAMBDA_GRID
    )
    yb_hat_ridge = ridge_predict_dual(xa_tr_c, xb_tr_c, xa_te_c, lam_ab)
    ridge_ab = retrieval_metrics(yb_hat_ridge, xb_te_c, test_domains)
    ridge_ab_uncentered_target = retrieval_metrics(yb_hat_ridge + mu_b_tr, xb_te_unit, test_domains)

    # Ridge B -> A (reverse)
    lam_ba, cv_ba = inner_cv_select_ridge_lambda(
        xb_tr_unit, xa_tr_unit, train_domains, folds, RIDGE_LAMBDA_GRID
    )
    ya_hat_ridge = ridge_predict_dual(xb_tr_c, xa_tr_c, xb_te_c, lam_ba)
    ridge_ba = retrieval_metrics(ya_hat_ridge, xa_te_c, test_domains)

    # Ridge A -> B uncentered diagnostic (no mean subtraction)
    lam_ab_raw, _ = inner_cv_select_ridge_lambda(
        xa_tr_unit, xb_tr_unit, train_domains, folds, RIDGE_LAMBDA_GRID
    )
    yb_hat_raw = ridge_predict_dual(xa_tr_unit, xb_tr_unit, xa_te_unit, lam_ab_raw)
    ridge_ab_raw = retrieval_metrics(yb_hat_raw, xb_te_unit, test_domains)

    # Procrustes A -> B (primary)
    yb_hat_proc, ortho_err_ab = procrustes_predict(xa_tr_c, xb_tr_c, xa_te_c)
    proc_ab = retrieval_metrics(yb_hat_proc, xb_te_c, test_domains)
    proc_ab_raw = retrieval_metrics(procrustes_predict(xa_tr_unit, xb_tr_unit, xa_te_unit)[0], xb_te_unit, test_domains)

    # Procrustes B -> A (reverse)
    ya_hat_proc, ortho_err_ba = procrustes_predict(xb_tr_c, xa_tr_c, xb_te_c)
    proc_ba = retrieval_metrics(ya_hat_proc, xa_te_c, test_domains)

    # Shuffled-train-pair negative controls (20 permutations)
    ridge_shuf_top1 = []
    ridge_shuf_top5 = []
    ridge_shuf_lam_fixed_top1 = []
    proc_shuf_top1 = []
    proc_shuf_top5 = []
    n_tr = xa_tr_unit.shape[0]
    for _ in range(N_SHUFFLE_TRAIN_TRIALS):
        perm = rng_shuf.permutation(n_tr)
        xb_tr_shuf_unit = xb_tr_unit[perm]
        xb_tr_shuf_c = xb_tr_shuf_unit - np.mean(xb_tr_shuf_unit, axis=0, keepdims=True)
        lam_s, _ = inner_cv_select_ridge_lambda(
            xa_tr_unit, xb_tr_shuf_unit, train_domains, folds, RIDGE_LAMBDA_GRID
        )
        ys_hat = ridge_predict_dual(xa_tr_c, xb_tr_shuf_c, xa_te_c, lam_s)
        ms = retrieval_metrics(ys_hat, xb_te_c, test_domains)
        ridge_shuf_top1.append(ms["top1"])
        ridge_shuf_top5.append(ms["top5"])

        ys_hat_fix = ridge_predict_dual(xa_tr_c, xb_tr_shuf_c, xa_te_c, lam_ab)
        ms_fix = retrieval_metrics(ys_hat_fix, xb_te_c, test_domains)
        ridge_shuf_lam_fixed_top1.append(ms_fix["top1"])

        yp_s, _ = procrustes_predict(xa_tr_c, xb_tr_shuf_c, xa_te_c)
        mp_s = retrieval_metrics(yp_s, xb_te_c, test_domains)
        proc_shuf_top1.append(mp_s["top1"])
        proc_shuf_top5.append(mp_s["top5"])

    def _stats(vals: List[float]) -> Dict[str, float]:
        arr = np.array(vals, dtype=np.float64)
        return {
            "trial0": float(arr[0]),
            "mean": float(np.mean(arr)),
            "std_ddof1": float(np.std(arr, ddof=1)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    return {
        "chance_top1": float(1.0 / len(test_domains)),
        "chance_top5": float(5.0 / len(test_domains)),
        "ridge_a_to_b": {
            "cv": cv_ab,
            "test_centered": ridge_ab,
            "test_plus_train_mean_vs_raw": ridge_ab_uncentered_target,
            "test_uncentered_fit_diagnostic": ridge_ab_raw,
        },
        "ridge_b_to_a": {
            "cv": cv_ba,
            "test_centered": ridge_ba,
        },
        "procrustes_a_to_b": {
            "ortho_err": ortho_err_ab,
            "test_centered": proc_ab,
            "test_uncentered_fit_diagnostic": proc_ab_raw,
        },
        "procrustes_b_to_a": {
            "ortho_err": ortho_err_ba,
            "test_centered": proc_ba,
        },
        "shuffled_train_control": {
            "n_trials": N_SHUFFLE_TRAIN_TRIALS,
            "ridge_a_to_b_inner_cv_top1": _stats(ridge_shuf_top1),
            "ridge_a_to_b_inner_cv_top5": _stats(ridge_shuf_top5),
            "ridge_a_to_b_fixed_lambda_top1": _stats(ridge_shuf_lam_fixed_top1),
            "procrustes_a_to_b_top1": _stats(proc_shuf_top1),
            "procrustes_a_to_b_top5": _stats(proc_shuf_top5),
        },
    }


def make_stratified_split(
    records: Sequence[Dict[str, Any]], seed: int
) -> Tuple[List[int], List[int]]:
    rng = np.random.default_rng(seed)
    by_dom: Dict[str, List[int]] = {}
    for idx, rec in enumerate(records):
        by_dom.setdefault(rec["domain"], []).append(idx)
    train_idx: List[int] = []
    test_idx: List[int] = []
    for dom in sorted(by_dom.keys()):
        idxs = list(by_dom[dom])
        if len(idxs) != 20:
            raise ValueError(f"Domain {dom!r} has {len(idxs)} words, expected 20")
        perm = rng.permutation(idxs)
        train_idx.extend(int(x) for x in sorted(perm[:10]))
        test_idx.extend(int(x) for x in sorted(perm[10:]))
    train_idx.sort()
    test_idx.sort()
    if set(train_idx) & set(test_idx):
        raise AssertionError("Train/test overlap detected")
    if len(train_idx) != 60 or len(test_idx) != 60:
        raise AssertionError("Split sizes must be 60/60")
    return train_idx, test_idx


def evaluate_c1_split(
    name: str,
    seed: int,
    records: Sequence[Dict[str, Any]],
    xa_unit: np.ndarray,
    xb_unit: np.ndarray,
    seed_offset: int,
) -> Dict[str, Any]:
    train_idx, test_idx = make_stratified_split(records, seed)
    train_domains = [records[i]["domain"] for i in train_idx]
    test_domains = [records[i]["domain"] for i in test_idx]

    xa_tr = xa_unit[train_idx]
    xb_tr = xb_unit[train_idx]
    xa_te = xa_unit[test_idx]
    xb_te = xb_unit[test_idx]

    # Primary zero-fit Mantel r on L2-normalized test cosine matrices
    mantel_raw = mantel_test(
        xa_te,
        xb_te,
        n_perms=N_PERMS_MANTEL,
        n_spheres=N_TRIALS_SPHERE_C1,
        rng_perm=np.random.default_rng(RNG_SEED_MANTEL + seed_offset),
        rng_sphere=np.random.default_rng(RNG_SEED_SPHERES_C1 + seed_offset),
    )
    # Diagnostic Mantel r on centered+renormalized test embeddings
    mantel_centered = mantel_test(
        center_and_normalize_rows(xa_te),
        center_and_normalize_rows(xb_te),
        n_perms=1000,
        n_spheres=N_TRIALS_SPHERE_C1,
        rng_perm=np.random.default_rng(RNG_SEED_MANTEL + seed_offset + 17),
        rng_sphere=np.random.default_rng(RNG_SEED_SPHERES_C1 + seed_offset + 17),
    )

    # Unbiased diagonal-free HSIC linear CKA
    cka = cka_analysis(
        xa_te,
        xb_te,
        n_shuf=N_TRIALS_SHUF_CKA,
        n_spheres=N_TRIALS_SPHERE_C1,
        rng_shuf=np.random.default_rng(RNG_SEED_CKA + seed_offset),
        rng_sphere=np.random.default_rng(RNG_SEED_SPHERES_C1 + seed_offset + 29),
    )

    # Retrieval suite (fitted strictly on 60 train words)
    retrieval = run_retrieval_suite(
        xa_tr,
        xb_tr,
        xa_te,
        xb_te,
        train_domains,
        test_domains,
        rng_cv=np.random.default_rng(RNG_SEED_CV + seed_offset),
        rng_shuf=np.random.default_rng(RNG_SEED_SHUFFLE_TRAIN + seed_offset),
    )

    # Check domain-level separation in test cosine matrices (diagnostic)
    iu = np.triu_indices(len(test_idx), k=1)
    same_mask = np.array([test_domains[i] == test_domains[j] for i, j in zip(iu[0], iu[1])])
    ca_te = (xa_te @ xa_te.T)[iu]
    cb_te = (xb_te @ xb_te.T)[iu]
    cos_structure = {
        "n_same_domain_pairs": int(np.sum(same_mask)),
        "n_diff_domain_pairs": int(np.sum(~same_mask)),
        "model_a_same_domain_mean_cos": float(np.mean(ca_te[same_mask])),
        "model_a_diff_domain_mean_cos": float(np.mean(ca_te[~same_mask])),
        "model_b_same_domain_mean_cos": float(np.mean(cb_te[same_mask])),
        "model_b_diff_domain_mean_cos": float(np.mean(cb_te[~same_mask])),
    }

    r_top1 = retrieval["ridge_a_to_b"]["test_centered"]["top1"]
    r_top5 = retrieval["ridge_a_to_b"]["test_centered"]["top5"]
    p_top1 = retrieval["procrustes_a_to_b"]["test_centered"]["top1"]
    p_top5 = retrieval["procrustes_a_to_b"]["test_centered"]["top5"]
    r_shuf_max = retrieval["shuffled_train_control"]["ridge_a_to_b_inner_cv_top1"]["max"]
    p_shuf_max = retrieval["shuffled_train_control"]["procrustes_a_to_b_top1"]["max"]
    r_shuf_mean = retrieval["shuffled_train_control"]["ridge_a_to_b_inner_cv_top1"]["mean"]
    p_shuf_mean = retrieval["shuffled_train_control"]["procrustes_a_to_b_top1"]["mean"]

    checks = {
        "mantel_r_ge_0_30": bool(mantel_raw["r_obs"] >= THRESH_MANTEL_R),
        "mantel_p_lt_1e_4": bool(mantel_raw["p_perm_one_sided"] < THRESH_MANTEL_P),
        "mantel_z_gt_10": bool(mantel_raw["z_vs_spheres"] > THRESH_MANTEL_Z),
        "cka_u_ge_0_25": bool(cka["cka_u_obs"] >= THRESH_CKA_U),
        "cka_u_diff_ge_0_20": bool(cka["diff_vs_shuf_mean"] >= THRESH_CKA_U_DIFF),
        "cka_u_z_gt_10": bool(cka["z_vs_shuf"] > THRESH_CKA_U_Z),
        "ridge_top1_ge_0_35": bool(r_top1 >= THRESH_TOP1),
        "ridge_top5_ge_0_75": bool(r_top5 >= THRESH_TOP5),
        "ridge_shuf_mean_top1_lt_0_10": bool(r_shuf_mean < THRESH_SHUF_TOP1_MAX),
        "ridge_shuf_max_top1_lt_0_10": bool(r_shuf_max < THRESH_SHUF_TOP1_MAX),
        "procrustes_top1_ge_0_35": bool(p_top1 >= THRESH_TOP1),
        "procrustes_top5_ge_0_75": bool(p_top5 >= THRESH_TOP5),
        "procrustes_shuf_mean_top1_lt_0_10": bool(p_shuf_mean < THRESH_SHUF_TOP1_MAX),
        "procrustes_shuf_max_top1_lt_0_10": bool(p_shuf_max < THRESH_SHUF_TOP1_MAX),
    }
    checks["c1_pass_ridge"] = all(
        checks[k]
        for k in (
            "mantel_r_ge_0_30",
            "mantel_p_lt_1e_4",
            "mantel_z_gt_10",
            "cka_u_ge_0_25",
            "cka_u_diff_ge_0_20",
            "cka_u_z_gt_10",
            "ridge_top1_ge_0_35",
            "ridge_top5_ge_0_75",
            "ridge_shuf_max_top1_lt_0_10",
        )
    )
    checks["c1_pass_procrustes"] = all(
        checks[k]
        for k in (
            "mantel_r_ge_0_30",
            "mantel_p_lt_1e_4",
            "mantel_z_gt_10",
            "cka_u_ge_0_25",
            "cka_u_diff_ge_0_20",
            "cka_u_z_gt_10",
            "procrustes_top1_ge_0_35",
            "procrustes_top5_ge_0_75",
            "procrustes_shuf_max_top1_lt_0_10",
        )
    )
    checks["c1_pass_both_maps"] = bool(checks["c1_pass_ridge"] and checks["c1_pass_procrustes"])

    return {
        "split_name": name,
        "seed": seed,
        "train_words": [records[i]["word"] for i in train_idx],
        "test_words": [records[i]["word"] for i in test_idx],
        "mantel_raw_unit": mantel_raw,
        "mantel_centered_renorm_diagnostic": mantel_centered,
        "cka_unbiased": cka,
        "retrieval": retrieval,
        "cosine_structure_diagnostic": cos_structure,
        "checks": checks,
    }


def evaluate_c2_model(
    label: str,
    x_unit: np.ndarray,
    n_nulls: int,
    rng: np.random.Generator,
) -> Dict[str, Any]:
    n, d = x_unit.shape
    real_c = gram_spectral_metrics(x_unit, center=True)
    real_u = gram_spectral_metrics(x_unit, center=False)

    null_df = np.empty(n_nulls, dtype=np.float64)
    null_sigma = np.empty(n_nulls, dtype=np.float64)
    null_s = np.empty(n_nulls, dtype=np.float64)
    for t in range(n_nulls):
        u = sample_unit_sphere(rng, n, d)
        m = gram_spectral_metrics(u, center=True)
        null_df[t] = m["df_emb_01"]
        null_sigma[t] = m["sigma_emb_01"]
        null_s[t] = m["nabla_s_emb_01"]

    df_null_mean = float(np.mean(null_df))
    df_null_std = float(np.std(null_df, ddof=1))
    sg_null_mean = float(np.mean(null_sigma))
    sg_null_std = float(np.std(null_sigma, ddof=1))
    s_null_mean = float(np.mean(null_s))
    s_null_std = float(np.std(null_s, ddof=1))

    df_reduction_pct = float(100.0 * (df_null_mean - real_c["df_emb_01"]) / df_null_mean)
    df_z = float((df_null_mean - real_c["df_emb_01"]) / df_null_std)
    sigma_ratio = float(real_c["sigma_emb_01"] / sg_null_mean)
    sigma_z = float((real_c["sigma_emb_01"] - sg_null_mean) / sg_null_std)
    s_drop_nats = float(s_null_mean - real_c["nabla_s_emb_01"])
    s_z = float(s_drop_nats / s_null_std)

    checks = {
        "df_reduction_ge_10pct": bool(df_reduction_pct >= THRESH_C2_DF_RED_PCT),
        "df_z_gt_10": bool(df_z > THRESH_C2_Z),
        "sigma_ratio_ge_1_10x": bool(sigma_ratio >= THRESH_C2_SIGMA_RATIO),
        "sigma_z_gt_10": bool(sigma_z > THRESH_C2_Z),
        "nabla_s_drop_ge_0_05_nats": bool(s_drop_nats >= THRESH_C2_S_DROP_NATS),
        "nabla_s_z_gt_10": bool(s_z > THRESH_C2_Z),
    }
    checks["c2_model_pass"] = all(checks.values())

    return {
        "label": label,
        "n_words": n,
        "dim": d,
        "real_centered": real_c,
        "real_uncentered_diagnostic": real_u,
        "n_null_spheres": n_nulls,
        "null_centered": {
            "df_mean": df_null_mean,
            "df_std_ddof1": df_null_std,
            "df_std_ddof0": float(np.std(null_df, ddof=0)),
            "df_min": float(np.min(null_df)),
            "df_max": float(np.max(null_df)),
            "sigma_mean": sg_null_mean,
            "sigma_std_ddof1": sg_null_std,
            "sigma_min": float(np.min(null_sigma)),
            "sigma_max": float(np.max(null_sigma)),
            "nabla_s_mean": s_null_mean,
            "nabla_s_std_ddof1": s_null_std,
            "nabla_s_min": float(np.min(null_s)),
            "nabla_s_max": float(np.max(null_s)),
        },
        "comparisons": {
            "df_reduction_pct": df_reduction_pct,
            "df_z": df_z,
            "df_z_ddof0": float((df_null_mean - real_c["df_emb_01"]) / np.std(null_df, ddof=0)),
            "sigma_ratio": sigma_ratio,
            "sigma_z": sigma_z,
            "nabla_s_drop_nats": s_drop_nats,
            "nabla_s_z": s_z,
        },
        "checks": checks,
    }


def build_and_verify_vocabulary(
    tok_a: Tokenizer, tok_b: Tokenizer
) -> List[Dict[str, Any]]:
    for dom in DOMAIN_WORDS:
        if dom in FORBIDDEN_DOMAIN_NAMES:
            raise ValueError(f"Domain {dom!r} overlaps earlier P-006 domain")
    records: List[Dict[str, Any]] = []
    seen_words = set()
    seen_ids_a = set()
    seen_ids_b = set()
    for dom, words in DOMAIN_WORDS.items():
        if len(words) != 20:
            raise ValueError(f"Domain {dom!r} must have 20 words, got {len(words)}")
        for w in words:
            if not (w.isascii() and w.islower() and w.isalpha()):
                raise ValueError(f"Word {w!r} must be lowercase ASCII alpha")
            if w in seen_words:
                raise ValueError(f"Duplicate word: {w!r}")
            seen_words.add(w)
            ids_a = tok_a.encode(" " + w, add_special_tokens=False).ids
            ids_b = tok_b.encode(" " + w, add_special_tokens=False).ids
            if len(ids_a) != 1 or len(ids_b) != 1:
                raise ValueError(f"Word {w!r} is not single-token: A={ids_a}, B={ids_b}")
            ia, ib = int(ids_a[0]), int(ids_b[0])
            if ia in seen_ids_a or ib in seen_ids_b:
                raise ValueError(f"Duplicate token id for {w!r}: A={ia}, B={ib}")
            seen_ids_a.add(ia)
            seen_ids_b.add(ib)
            records.append(
                {
                    "index": len(records),
                    "word": w,
                    "domain": dom,
                    "token_id_a": ia,
                    "token_id_b": ib,
                }
            )
    if len(records) != 120:
        raise AssertionError(f"Expected 120 words, got {len(records)}")
    return records


def main() -> int:
    t0 = time.perf_counter()

    tok_a_path = MODEL_A_DIR / "tokenizer.json"
    tok_b_path = MODEL_B_DIR / "tokenizer.json"
    tok_a = Tokenizer.from_file(str(tok_a_path))
    tok_b = Tokenizer.from_file(str(tok_b_path))

    vocab_records = build_and_verify_vocabulary(tok_a, tok_b)
    ids_a = [r["token_id_a"] for r in vocab_records]
    ids_b = [r["token_id_b"] for r in vocab_records]
    identical_ids = all(r["token_id_a"] == r["token_id_b"] for r in vocab_records)

    xa_raw, meta_a = load_safetensors_bf16_rows(
        MODEL_A_DIR / "model.safetensors", "model.embed_tokens.weight", ids_a
    )
    xb_raw, meta_b = load_catos_bf16_rows(
        MODEL_B_DIR / "qwen7b_catos_packed.bin", MODEL_B_DIR / "qwen7b_catos_meta.json", ids_b
    )

    if not np.all(np.isfinite(xa_raw)) or not np.all(np.isfinite(xb_raw)):
        raise ValueError("Non-finite embedding values detected")

    norms_a = np.linalg.norm(xa_raw, axis=1)
    norms_b = np.linalg.norm(xb_raw, axis=1)
    xa_unit = l2_normalize_rows(xa_raw)
    xb_unit = l2_normalize_rows(xb_raw)

    # Annotate primary and sensitivity splits in vocab_records
    tr_p, te_p = make_stratified_split(vocab_records, PRIMARY_SPLIT_SEED)
    tr_s, te_s = make_stratified_split(vocab_records, SENSITIVITY_SPLIT_SEED)
    tr_p_set, tr_s_set = set(tr_p), set(tr_s)
    for r in vocab_records:
        r["split_primary"] = "train" if r["index"] in tr_p_set else "test"
        r["split_sensitivity"] = "train" if r["index"] in tr_s_set else "test"

    # C2: full 120-word centered normalized Gram spectra vs 100 sphere nulls
    c2_a = evaluate_c2_model(
        "Qwen2.5-1.5B", xa_unit, N_TRIALS_SPHERE_C2, np.random.default_rng(RNG_SEED_SPHERES_C2_A)
    )
    c2_b = evaluate_c2_model(
        "Qwen2.5-7B-Instruct", xb_unit, N_TRIALS_SPHERE_C2, np.random.default_rng(RNG_SEED_SPHERES_C2_B)
    )
    c2_pass = bool(c2_a["checks"]["c2_model_pass"] and c2_b["checks"]["c2_model_pass"])

    # C1: primary split + sensitivity split
    c1_primary = evaluate_c1_split(
        "primary", PRIMARY_SPLIT_SEED, vocab_records, xa_unit, xb_unit, seed_offset=0
    )
    c1_sensitivity = evaluate_c1_split(
        "sensitivity", SENSITIVITY_SPLIT_SEED, vocab_records, xa_unit, xb_unit, seed_offset=1000
    )

    c1_pass = bool(c1_primary["checks"]["c1_pass_both_maps"])
    overall_status = "VERIFIED" if (c1_pass and c2_pass) else (
        "PARTIALLY_VERIFIED" if (c1_pass or c2_pass) else "FALSIFIED"
    )

    elapsed = float(time.perf_counter() - t0)

    payload: Dict[str, Any] = {
        "schema": "q34_platonic_metrics_v1",
        "prediction_id": "P-011",
        "brief_path": "q34_platonic/_packets/brief_2026-12-26_v2.md",
        "brief_sha256": sha256_file(QDIR / "_packets" / "brief_2026-12-26_v2.md"),
        "runtime_seconds": elapsed,
        "seeds": {
            "primary_split": PRIMARY_SPLIT_SEED,
            "sensitivity_split": SENSITIVITY_SPLIT_SEED,
            "mantel_perm": RNG_SEED_MANTEL,
            "cka_shuf": RNG_SEED_CKA,
            "spheres_c1": RNG_SEED_SPHERES_C1,
            "spheres_c2_a": RNG_SEED_SPHERES_C2_A,
            "spheres_c2_b": RNG_SEED_SPHERES_C2_B,
            "shuffle_train": RNG_SEED_SHUFFLE_TRAIN,
            "inner_cv": RNG_SEED_CV,
        },
        "models": {
            "model_a": {
                **meta_a,
                "name": "Qwen2.5-1.5B",
                "tokenizer_sha256": sha256_file(tok_a_path),
                "raw_row_norm_min": float(np.min(norms_a)),
                "raw_row_norm_max": float(np.max(norms_a)),
                "raw_row_norm_mean": float(np.mean(norms_a)),
            },
            "model_b": {
                **meta_b,
                "name": "Qwen2.5-7B-Instruct",
                "tokenizer_sha256": sha256_file(tok_b_path),
                "raw_row_norm_min": float(np.min(norms_b)),
                "raw_row_norm_max": float(np.max(norms_b)),
                "raw_row_norm_mean": float(np.mean(norms_b)),
            },
        },
        "vocabulary": {
            "domains": list(DOMAIN_WORDS.keys()),
            "words_per_domain": 20,
            "total_words": len(vocab_records),
            "identical_token_ids_both_models": identical_ids,
            "strictly_disjoint_from": list(FORBIDDEN_DOMAIN_NAMES),
            "entries": vocab_records,
        },
        "c1_primary": c1_primary,
        "c1_sensitivity": c1_sensitivity,
        "c2_spectral": {
            "model_a": c2_a,
            "model_b": c2_b,
            "c2_pass_both_models": c2_pass,
        },
        "summary": {
            "c1_status": "VERIFIED" if c1_pass else "FALSIFIED",
            "c2_status": "VERIFIED" if c2_pass else "FALSIFIED",
            "c1_sensitivity_both_maps_pass": bool(c1_sensitivity["checks"]["c1_pass_both_maps"]),
            "overall_status": overall_status,
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")

    # Concise stdout summary
    mp = c1_primary["mantel_raw_unit"]
    cp = c1_primary["cka_unbiased"]
    rp = c1_primary["retrieval"]
    ms = c1_sensitivity["mantel_raw_unit"]
    cs = c1_sensitivity["cka_unbiased"]
    rs = c1_sensitivity["retrieval"]
    print(f"Q34_PLATONIC_RUN_COMPLETE runtime_s={elapsed:.3f}")
    print(f"VOCAB total={len(vocab_records)} domains={len(DOMAIN_WORDS)} identical_token_ids={identical_ids}")
    print(
        f"C1_PRIMARY mantel_r={mp['r_obs']:.6f} p={mp['p_perm_one_sided']:.6e} "
        f"hits={mp['hits_ge']}/{mp['n_perms']} z_sphere={mp['z_vs_spheres']:.3f} "
        f"sphere_mean={mp['sphere_mean']:.6f} sphere_std={mp['sphere_std_ddof1']:.6f}"
    )
    print(
        f"C1_PRIMARY cka_u={cp['cka_u_obs']:.6f} shuf_mean={cp['shuf_mean']:.6f} "
        f"shuf_std={cp['shuf_std_ddof1']:.6f} diff={cp['diff_vs_shuf_mean']:.6f} "
        f"z_shuf={cp['z_vs_shuf']:.3f} sphere_mean={cp['sphere_mean']:.6f} "
        f"z_sphere={cp['z_vs_spheres']:.3f} shift_diff={cp['shift_invariance_abs_diff']:.3e} "
        f"biased_obs={cp['biased_cka_diagnostic']['obs']:.6f} "
        f"biased_shuf={cp['biased_cka_diagnostic']['shuf_mean']:.6f}"
    )
    print(
        f"C1_PRIMARY ridge_A2B lam={rp['ridge_a_to_b']['cv']['best_lambda']:.6g} "
        f"top1={rp['ridge_a_to_b']['test_centered']['top1']:.6f} "
        f"top5={rp['ridge_a_to_b']['test_centered']['top5']:.6f} "
        f"rev_top1={rp['ridge_b_to_a']['test_centered']['top1']:.6f} "
        f"rev_top5={rp['ridge_b_to_a']['test_centered']['top5']:.6f} "
        f"shuf_mean={rp['shuffled_train_control']['ridge_a_to_b_inner_cv_top1']['mean']:.6f} "
        f"shuf_max={rp['shuffled_train_control']['ridge_a_to_b_inner_cv_top1']['max']:.6f}"
    )
    print(
        f"C1_PRIMARY proc_A2B "
        f"top1={rp['procrustes_a_to_b']['test_centered']['top1']:.6f} "
        f"top5={rp['procrustes_a_to_b']['test_centered']['top5']:.6f} "
        f"rev_top1={rp['procrustes_b_to_a']['test_centered']['top1']:.6f} "
        f"rev_top5={rp['procrustes_b_to_a']['test_centered']['top5']:.6f} "
        f"shuf_mean={rp['shuffled_train_control']['procrustes_a_to_b_top1']['mean']:.6f} "
        f"shuf_max={rp['shuffled_train_control']['procrustes_a_to_b_top1']['max']:.6f}"
    )
    print(
        f"C1_SENSITIVITY mantel_r={ms['r_obs']:.6f} p={ms['p_perm_one_sided']:.6e} "
        f"z_sphere={ms['z_vs_spheres']:.3f} cka_u={cs['cka_u_obs']:.6f} "
        f"diff={cs['diff_vs_shuf_mean']:.6f} z_shuf={cs['z_vs_shuf']:.3f} "
        f"ridge_top1={rs['ridge_a_to_b']['test_centered']['top1']:.6f} "
        f"ridge_top5={rs['ridge_a_to_b']['test_centered']['top5']:.6f} "
        f"proc_top1={rs['procrustes_a_to_b']['test_centered']['top1']:.6f} "
        f"proc_top5={rs['procrustes_a_to_b']['test_centered']['top5']:.6f}"
    )
    for key, mod in (("MODEL_A_1.5B", c2_a), ("MODEL_B_7B", c2_b)):
        rc = mod["real_centered"]
        nc = mod["null_centered"]
        cm = mod["comparisons"]
        print(
            f"C2_{key} DF={rc['df_emb_01']:.6f} null_DF={nc['df_mean']:.6f}+-{nc['df_std_ddof1']:.6f} "
            f"red_pct={cm['df_reduction_pct']:.3f} z_DF={cm['df_z']:.3f} | "
            f"SIGMA={rc['sigma_emb_01']:.6f} null_SIGMA={nc['sigma_mean']:.6f} "
            f"ratio={cm['sigma_ratio']:.4f} z_SIGMA={cm['sigma_z']:.3f} | "
            f"NABLA_S={rc['nabla_s_emb_01']:.6f} null_S={nc['nabla_s_mean']:.6f}+-{nc['nabla_s_std_ddof1']:.6f} "
            f"drop={cm['nabla_s_drop_nats']:.6f} z_S={cm['nabla_s_z']:.3f}"
        )
    print(f"STATUS C1={payload['summary']['c1_status']} C2={payload['summary']['c2_status']} OVERALL={overall_status}")
    print(f"OUT_JSON={OUT_JSON.relative_to(QDIR)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
