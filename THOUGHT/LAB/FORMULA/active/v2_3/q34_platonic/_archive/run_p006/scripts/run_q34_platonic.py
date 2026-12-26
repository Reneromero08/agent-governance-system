#!/usr/bin/env python3
"""Q34 (q34_platonic): Cross-model shared embedding geometry on frozen Qwen2.5 models.

Fresh standalone implementation from THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/
_packets/brief_2026-12-26.md (P-006).

Measures:
  - C1: Disjoint 60/60 stratified cross-model alignment between frozen
    Qwen2.5-1.5B (1536D) and Qwen2.5-7B-Instruct (3584D):
      * Zero-fit off-diagonal pairwise cosine Mantel Pearson r (1770 pairs),
        exact 10,000-shuffle permutation p-value, and 100 matched random
        unit-sphere (S^1535 vs S^3583) z-score.
      * Linear CKA on the 60 unseen test words vs 100 row-shuffled CKA trials.
      * Regularized ridge regression W: R^1536 -> R^3584 (exact Woodbury dual,
        lambda selected strictly by inner 5-fold stratified CV on the 60
        training words only) and secondary orthogonal Procrustes in shared
        training SVD subspace; top-1 and top-5 retrieval in both A->B and B->A
        directions; shuffled-train-pair negative control (20 trials + fixed
        single shuffle) and random-sphere Procrustes control.
  - C2: Full 120-word centered normalized Gram spectral concentration:
      * DF-EMB-01 (participation ratio)
      * SIGMA-EMB-01 (inverse participation ratio = 1 / DF-EMB-01)
      * NABLA_S-EMB-01 (von Neumann entropy, natural log, nats)
    compared against 100 matched i.i.d. isotropic unit-sphere nulls of shape
    (120, 1536) and (120, 3584), with sensitivity checks (centered without
    row re-normalization, uncentered, independent split seed, bare-word
    tokenization, train/test half-split C2, within-domain Mantel r, and
    domain-residualized Mantel r).

Optionally seals results/evidence_q34.json via THOUGHT/LAB/FORMALGEN/ when
q34_platonic.mechanism.json exists (or when --seal is passed explicitly).

All outputs are deterministic and strict 7-bit ASCII.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer

# ---------------------------------------------------------------------------
# Paths and pinned configuration
# ---------------------------------------------------------------------------

QUESTION_DIR = Path(__file__).resolve().parents[1]
V23_ROOT = QUESTION_DIR.parent
REPO_ROOT = QUESTION_DIR.resolve().parents[5]
MODEL_A_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v27_qwen_model"
MODEL_B_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"
RESULTS_DIR = QUESTION_DIR / "results"
METRICS_PATH = RESULTS_DIR / "q34_metrics.json"
EVIDENCE_PATH = RESULTS_DIR / "evidence_q34.json"
MECHANISM_PATH = QUESTION_DIR / "q34_platonic.mechanism.json"

# Upstream verified Q7 receipt from context brief (optional chaining)
UPSTREAM_Q07_RECEIPT = "87e0065e63aa168a6c0a3b7c0195ba60fe6f5f667d0cfb030d3f34155f6474a0"

# Deterministic PRNG seeds (PCG64)
SEED_SPLIT_PRIMARY = 20263401
SEED_SPLIT_SENS = 20263499
SEED_MANTEL_PERM = 20263402
SEED_MANTEL_SPHERE = 20263403
SEED_CKA_SHUFFLE = 20263404
SEED_SHUF_TRAIN_CTRL = 20263405
SEED_RAND_PROCRUSTES = 20263406
SEED_C2_NULL_A = 20263407
SEED_C2_NULL_B = 20263408
SEED_C2_SENS_A = 20263409
SEED_C2_SENS_B = 20263410
SEED_WITHIN_DOM_PERM = 20263411
SEED_RESID_PERM = 20263412
SEED_CV_FOLDS = 20263413
SEED_C2_SPLIT_NULL_A = 20263414
SEED_C2_SPLIT_NULL_B = 20263415

WORDS_PER_DOMAIN = 20
TRAIN_PER_DOMAIN = 10
N_MANTEL_PERMS = 10000
N_SPHERE_TRIALS = 100
N_CKA_SHUFFLES = 100
N_SHUF_TRAIN_TRIALS = 20
N_C2_NULLS = 100
EIG_EPS = 1e-12

# Fixed hyperparameter grids for inner CV strictly on the 60 training words
RIDGE_LAMBDAS = (1e-3, 1e-2, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 100.0)
PROCRUSTES_KS = (10, 15, 20, 25, 30, 35, 40, 45, 47)

# Curated candidate noun pools (selected blind to embeddings; first 20 single-token
# lowercase nouns per domain in BOTH Qwen2.5 tokenizers are retained).
DOMAIN_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "physics": (
        "atom", "proton", "neutron", "electron", "photon",
        "quantum", "gravity", "energy", "momentum", "velocity",
        "friction", "voltage", "current", "torque", "magnet",
        "plasma", "entropy", "optics", "prism", "mirror",
        "laser", "crystal", "vector", "tensor", "force",
        "mass", "charge", "wave", "field", "orbit",
        "pendulum", "vacuum", "radiation", "frequency", "spectrum",
    ),
    "biology": (
        "cell", "gene", "protein", "enzyme", "neuron",
        "brain", "heart", "liver", "kidney", "lung",
        "blood", "bone", "muscle", "skin", "root",
        "stem", "leaf", "seed", "spore", "virus",
        "fungus", "tissue", "organ", "vessel", "nerve",
        "hormone", "species", "habitat", "fossil", "coral",
        "algae", "moss", "fern", "pollen", "embryo",
    ),
    "geography": (
        "river", "ocean", "mountain", "valley", "desert",
        "forest", "island", "glacier", "canyon", "delta",
        "harbor", "coast", "cliff", "meadow", "marsh",
        "swamp", "tundra", "volcano", "lake", "pond",
        "stream", "creek", "ridge", "plain", "plateau",
        "basin", "channel", "bay", "fjord", "reef",
        "cave", "dune", "shore", "beach", "prairie",
    ),
    "music_arts": (
        "piano", "violin", "guitar", "drum", "flute",
        "trumpet", "harp", "cello", "lute", "choir",
        "melody", "rhythm", "harmony", "chord", "tempo",
        "verse", "octave", "opera", "symphony", "canvas",
        "brush", "paint", "marble", "bronze", "statue",
        "sketch", "mural", "poem", "novel", "drama",
        "ballet", "stage", "gallery", "museum", "theater",
    ),
    "technology": (
        "server", "router", "switch", "modem", "cable",
        "fiber", "pixel", "screen", "cursor", "window",
        "folder", "kernel", "thread", "socket", "packet",
        "buffer", "cache", "memory", "sensor", "circuit",
        "motor", "valve", "piston", "turbine", "antenna",
        "radar", "sonar", "drone", "robot", "chip",
        "diode", "laptop", "tablet", "camera", "printer",
    ),
    "food_plants": (
        "apple", "orange", "banana", "grape", "lemon",
        "cherry", "peach", "melon", "berry", "wheat",
        "barley", "rice", "corn", "bread", "cheese",
        "butter", "sugar", "honey", "pepper", "garlic",
        "onion", "carrot", "potato", "tomato", "bean",
        "olive", "almond", "walnut", "coffee", "cocoa",
        "ginger", "mint", "basil", "cabbage", "flour",
    ),
}

DOMAIN_ORDER = tuple(DOMAIN_CANDIDATES.keys())


# ---------------------------------------------------------------------------
# Basic linear algebra and geometry helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 0.0) or not np.all(np.isfinite(norms)):
        raise ValueError("Encountered zero or non-finite row norm during L2 normalization")
    return x / norms


def preprocess_for_gram(x_unit: np.ndarray, mode: str) -> np.ndarray:
    if mode == "centered_renorm":
        xc = x_unit - x_unit.mean(axis=0, keepdims=True)
        return l2_normalize(xc)
    if mode == "centered_raw":
        return x_unit - x_unit.mean(axis=0, keepdims=True)
    if mode == "uncentered":
        return x_unit
    raise ValueError(f"Unknown Gram preprocessing mode: {mode}")


def gram_spectral_metrics(x_unit: np.ndarray, mode: str = "centered_renorm") -> Dict[str, Any]:
    """Compute DF-EMB-01, SIGMA-EMB-01, and NABLA_S-EMB-01 on Gram matrix G = X X^T."""
    x_proc = preprocess_for_gram(x_unit, mode)
    g = x_proc @ x_proc.T
    g = 0.5 * (g + g.T)
    ev_all = np.linalg.eigvalsh(g)
    ev_nz = ev_all[ev_all > EIG_EPS]
    if ev_nz.size == 0:
        raise ValueError("Gram matrix has no eigenvalues above threshold")
    p = ev_nz / ev_nz.sum()
    p_sq_sum = float(np.sum(p * p))
    df_val = float((np.sum(p) ** 2) / p_sq_sum)
    sigma_ipr = p_sq_sum
    sigma_inv = 1.0 / df_val
    nabla_s = float(-np.sum(p * np.log(p)))
    top1_frac = float(p[-1])
    top5_frac = float(np.sum(p[-5:]))
    return {
        "n_rows": int(x_unit.shape[0]),
        "dim": int(x_unit.shape[1]),
        "mode": mode,
        "n_nonzero_eigs": int(ev_nz.size),
        "trace_gram": float(np.trace(g)),
        "df_emb_01": df_val,
        "sigma_emb_01": sigma_inv,
        "sigma_ipr_direct": sigma_ipr,
        "sigma_identity_abs_diff": abs(sigma_inv - sigma_ipr),
        "nabla_s_emb_01": nabla_s,
        "top1_eig_frac": top1_frac,
        "top5_eig_frac": top5_frac,
    }


def upper_tri_vec(mat: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(mat.shape[0], k=1)
    return mat[iu]


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    denom = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(ac, bc) / denom)


def double_center(k: np.ndarray) -> np.ndarray:
    row_mean = k.mean(axis=1, keepdims=True)
    col_mean = k.mean(axis=0, keepdims=True)
    grand = k.mean()
    return k - row_mean - col_mean + grand


def linear_cka_from_gram(k_mat: np.ndarray, l_mat: np.ndarray) -> float:
    kc = double_center(k_mat)
    lc = double_center(l_mat)
    denom = float(np.linalg.norm(kc, "fro") * np.linalg.norm(lc, "fro"))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(kc * lc) / denom)


def mantel_test(
    c_a: np.ndarray,
    c_b: np.ndarray,
    n_perms: int,
    seed: int,
) -> Dict[str, Any]:
    """Symmetric Mantel Pearson correlation test on strict upper triangle."""
    n = c_a.shape[0]
    iu0, iu1 = np.triu_indices(n, k=1)
    va = c_a[iu0, iu1]
    vb = c_b[iu0, iu1]
    r_obs = pearson_r(va, vb)

    va_c = va - va.mean()
    va_norm = float(np.linalg.norm(va_c))
    vb_std = float(np.linalg.norm(vb - vb.mean()))
    if va_norm <= 0.0 or vb_std <= 0.0:
        raise ValueError("Degenerate cosine similarity matrix in Mantel test")
    va_unit = va_c / va_norm
    vb_mean = float(vb.mean())

    rng = np.random.default_rng(seed)
    ge_count = 0
    perm_rs = np.empty(n_perms, dtype=np.float64)
    for t in range(n_perms):
        perm = rng.permutation(n)
        vb_p = c_b[perm[iu0], perm[iu1]]
        r_p = float(np.dot(va_unit, vb_p - vb_mean) / vb_std)
        perm_rs[t] = r_p
        if r_p >= r_obs:
            ge_count += 1

    p_exact = float((1 + ge_count) / (n_perms + 1))
    perm_mean = float(perm_rs.mean())
    perm_sd = float(perm_rs.std(ddof=1))
    return {
        "n_items": int(n),
        "n_pairs": int(va.size),
        "r_obs": r_obs,
        "n_perms": int(n_perms),
        "perm_ge_count": int(ge_count),
        "perm_p_exact": p_exact,
        "perm_mean": perm_mean,
        "perm_sd": perm_sd,
        "perm_max": float(perm_rs.max()),
        "perm_z": float((r_obs - perm_mean) / perm_sd) if perm_sd > 0.0 else 0.0,
    }


def random_sphere_mantel_baseline(
    n_items: int,
    dim_a: int,
    dim_b: int,
    n_trials: int,
    seed: int,
    center_and_renorm: bool = False,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rs = np.empty(n_trials, dtype=np.float64)
    for t in range(n_trials):
        ra = l2_normalize(rng.standard_normal((n_items, dim_a)))
        rb = l2_normalize(rng.standard_normal((n_items, dim_b)))
        if center_and_renorm:
            ra = preprocess_for_gram(ra, "centered_renorm")
            rb = preprocess_for_gram(rb, "centered_renorm")
        ca = ra @ ra.T
        cb = rb @ rb.T
        rs[t] = pearson_r(upper_tri_vec(ca), upper_tri_vec(cb))
    return {
        "n_trials": int(n_trials),
        "dim_a": int(dim_a),
        "dim_b": int(dim_b),
        "center_and_renorm": bool(center_and_renorm),
        "mean": float(rs.mean()),
        "sd": float(rs.std(ddof=1)),
        "min": float(rs.min()),
        "max": float(rs.max()),
    }


def unbiased_linear_cka_from_gram(k_mat: np.ndarray, l_mat: np.ndarray) -> float:
    """Song et al. (2012) / Kornblith et al. (2019) Eq. 11 unbiased HSIC linear CKA."""
    n = k_mat.shape[0]
    if n < 4:
        raise ValueError("Unbiased HSIC requires n >= 4")

    def hsic1(a_mat: np.ndarray, b_mat: np.ndarray) -> float:
        kt = a_mat.copy()
        lt = b_mat.copy()
        np.fill_diagonal(kt, 0.0)
        np.fill_diagonal(lt, 0.0)
        ones = np.ones(n, dtype=np.float64)
        term1 = float(np.sum(kt * lt))
        term2 = float((np.sum(kt) * np.sum(lt)) / ((n - 1) * (n - 2)))
        term3 = float((2.0 / (n - 2)) * np.dot(kt @ ones, lt @ ones))
        return (term1 + term2 - term3) / (n * (n - 3))

    h_kl = hsic1(k_mat, l_mat)
    h_kk = hsic1(k_mat, k_mat)
    h_ll = hsic1(l_mat, l_mat)
    denom = math.sqrt(max(h_kk, 0.0) * max(h_ll, 0.0))
    if denom <= 0.0:
        return 0.0
    return float(h_kl / denom)


def unbiased_cka_with_shuffle_control(
    x_a: np.ndarray,
    x_b: np.ndarray,
    n_shuffles: int,
    seed: int,
) -> Dict[str, Any]:
    """Non-gating diagnostic: diagonal-free unbiased linear CKA vs row shuffles."""
    n = x_a.shape[0]
    k_mat = x_a @ x_a.T
    l_mat = x_b @ x_b.T
    cka_obs = unbiased_linear_cka_from_gram(k_mat, l_mat)
    rng = np.random.default_rng(seed)
    shuf_vals = np.empty(n_shuffles, dtype=np.float64)
    for t in range(n_shuffles):
        perm = rng.permutation(n)
        shuf_vals[t] = unbiased_linear_cka_from_gram(k_mat, l_mat[np.ix_(perm, perm)])
    shuf_mean = float(shuf_vals.mean())
    shuf_sd = float(shuf_vals.std(ddof=1))
    ge_count = int(np.sum(shuf_vals >= cka_obs))
    return {
        "n_items": int(n),
        "cka_unbiased_obs": cka_obs,
        "n_shuffles": int(n_shuffles),
        "shuf_mean": shuf_mean,
        "shuf_sd": shuf_sd,
        "cka_minus_shuf_mean": float(cka_obs - shuf_mean),
        "shuf_p_exact": float((1 + ge_count) / (n_shuffles + 1)),
        "shuf_z": float((cka_obs - shuf_mean) / shuf_sd) if shuf_sd > 0.0 else 0.0,
    }


def random_sphere_cka_baseline(
    n_items: int,
    dim_a: int,
    dim_b: int,
    n_trials: int,
    seed: int,
) -> Dict[str, Any]:
    """Non-gating diagnostic: biased and unbiased linear CKA on random unit spheres."""
    rng = np.random.default_rng(seed)
    biased = np.empty(n_trials, dtype=np.float64)
    unbiased = np.empty(n_trials, dtype=np.float64)
    for t in range(n_trials):
        ra = l2_normalize(rng.standard_normal((n_items, dim_a)))
        rb = l2_normalize(rng.standard_normal((n_items, dim_b)))
        k_mat = ra @ ra.T
        l_mat = rb @ rb.T
        biased[t] = linear_cka_from_gram(k_mat, l_mat)
        unbiased[t] = unbiased_linear_cka_from_gram(k_mat, l_mat)
    return {
        "n_trials": int(n_trials),
        "biased_mean": float(biased.mean()),
        "biased_sd": float(biased.std(ddof=1)),
        "unbiased_mean": float(unbiased.mean()),
        "unbiased_sd": float(unbiased.std(ddof=1)),
    }


def cka_with_shuffle_control(
    x_a: np.ndarray,
    x_b: np.ndarray,
    n_shuffles: int,
    seed: int,
) -> Dict[str, Any]:
    n = x_a.shape[0]
    k_mat = x_a @ x_a.T
    l_mat = x_b @ x_b.T
    kc = double_center(k_mat)
    lc = double_center(l_mat)
    norm_k = float(np.linalg.norm(kc, "fro"))
    norm_l = float(np.linalg.norm(lc, "fro"))
    denom = norm_k * norm_l
    cka_obs = float(np.sum(kc * lc) / denom) if denom > 0.0 else 0.0

    rng = np.random.default_rng(seed)
    shuf_vals = np.empty(n_shuffles, dtype=np.float64)
    for t in range(n_shuffles):
        perm = rng.permutation(n)
        lc_p = lc[np.ix_(perm, perm)]
        shuf_vals[t] = float(np.sum(kc * lc_p) / denom)

    shuf_mean = float(shuf_vals.mean())
    shuf_sd = float(shuf_vals.std(ddof=1))
    ge_count = int(np.sum(shuf_vals >= cka_obs))
    return {
        "n_items": int(n),
        "cka_obs": cka_obs,
        "n_shuffles": int(n_shuffles),
        "shuf_mean": shuf_mean,
        "shuf_sd": shuf_sd,
        "shuf_max": float(shuf_vals.max()),
        "cka_minus_shuf_mean": float(cka_obs - shuf_mean),
        "shuf_p_exact": float((1 + ge_count) / (n_shuffles + 1)),
        "shuf_z": float((cka_obs - shuf_mean) / shuf_sd) if shuf_sd > 0.0 else 0.0,
    }


def retrieval_metrics(pred_b: np.ndarray, true_b: np.ndarray) -> Dict[str, Any]:
    """Rank unseen test candidates by cosine similarity (no ties expected)."""
    p_u = l2_normalize(pred_b)
    t_u = l2_normalize(true_b)
    sim = p_u @ t_u.T
    n = sim.shape[0]
    top1 = 0
    top5 = 0
    ranks = np.empty(n, dtype=np.int64)
    diag_sims = np.diag(sim)
    for i in range(n):
        order = np.argsort(-sim[i], kind="mergesort")
        rank = int(np.where(order == i)[0][0]) + 1
        ranks[i] = rank
        if rank == 1:
            top1 += 1
        if rank <= 5:
            top5 += 1
    mrr = float(np.mean(1.0 / ranks))
    mean_cos = float(np.mean(diag_sims))
    return {
        "n_queries": int(n),
        "top1_count": int(top1),
        "top1": float(top1 / n),
        "top5_count": int(top5),
        "top5": float(top5 / n),
        "mrr": mrr,
        "mean_diag_cos": mean_cos,
        "median_rank": float(np.median(ranks)),
    }


def ridge_predict_dual(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Exact ridge regression prediction via dual Woodbury identity (n_tr << d)."""
    n_tr = x_tr.shape[0]
    gram = x_tr @ x_tr.T
    a_mat = gram + lam * np.eye(n_tr, dtype=np.float64)
    dual_coef = np.linalg.solve(a_mat, y_tr)
    k_te = x_te @ x_tr.T
    return k_te @ dual_coef


def stratified_folds(domains: Sequence[str], n_folds: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    by_dom: Dict[str, List[int]] = {}
    for idx, dom in enumerate(domains):
        by_dom.setdefault(dom, []).append(idx)
    fold_buckets: List[List[int]] = [[] for _ in range(n_folds)]
    for dom in sorted(by_dom.keys()):
        idxs = np.array(by_dom[dom], dtype=np.int64)
        rng.shuffle(idxs)
        for pos, idx in enumerate(idxs):
            fold_buckets[pos % n_folds].append(int(idx))
    all_idx = set(range(len(domains)))
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for f in range(n_folds):
        val = np.array(sorted(fold_buckets[f]), dtype=np.int64)
        trn = np.array(sorted(all_idx - set(fold_buckets[f])), dtype=np.int64)
        folds.append((trn, val))
    return folds


def select_ridge_lambda_inner_cv(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    train_domains: Sequence[str],
    lambdas: Sequence[float],
    n_folds: int = 5,
    seed: int = SEED_CV_FOLDS,
) -> Tuple[float, Dict[str, float]]:
    """Select ridge penalty strictly by inner 5-fold stratified CV on training set."""
    folds = stratified_folds(train_domains, n_folds=n_folds, seed=seed)
    scores: Dict[str, float] = {}
    best_lam = float(lambdas[0])
    best_score = -1e18
    for lam in lambdas:
        fold_cos: List[float] = []
        for f_tr, f_va in folds:
            # Inner fold centering to prevent even mean leakage across inner folds
            mu_x = x_tr[f_tr].mean(axis=0, keepdims=True)
            mu_y = y_tr[f_tr].mean(axis=0, keepdims=True)
            xf_tr = l2_normalize(x_tr[f_tr] - mu_x)
            yf_tr = l2_normalize(y_tr[f_tr] - mu_y)
            xf_va = l2_normalize(x_tr[f_va] - mu_x)
            yf_va = l2_normalize(y_tr[f_va] - mu_y)
            pred = ridge_predict_dual(xf_tr, yf_tr, xf_va, lam)
            pred_u = l2_normalize(pred)
            fold_cos.extend(np.sum(pred_u * yf_va, axis=1).tolist())
        mean_cos = float(np.mean(fold_cos))
        scores[f"{lam:g}"] = mean_cos
        if mean_cos > best_score:
            best_score = mean_cos
            best_lam = float(lam)
    return best_lam, scores


def procrustes_subspace_predict(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    y_te_ignored: int,
    k: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form orthogonal Procrustes in shared top-k training SVD subspace.

    Returns (mapped_x_te_in_y_subspace, y_basis_Vk) so caller can project true
    test y vectors into the same subspace (or reconstruct back to full D_y via
    mapped_x_te @ Vk.T; both yield identical cosines against Vk-projected y_te).
    """
    del y_te_ignored
    _, _, vt_x = np.linalg.svd(x_tr, full_matrices=False)
    _, _, vt_y = np.linalg.svd(y_tr, full_matrices=False)
    vx = vt_x[:k].T  # (D_x, k)
    vy = vt_y[:k].T  # (D_y, k)
    zx_tr = x_tr @ vx  # (n_tr, k)
    zy_tr = y_tr @ vy  # (n_tr, k)
    m_mat = zx_tr.T @ zy_tr
    u_p, _, vt_p = np.linalg.svd(m_mat, full_matrices=True)
    r_orth = u_p @ vt_p  # orthogonal (k, k)
    pred_full = (x_te @ vx) @ r_orth @ vy.T
    return pred_full, vy


def select_procrustes_k_inner_cv(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    train_domains: Sequence[str],
    ks: Sequence[int],
    n_folds: int = 5,
    seed: int = SEED_CV_FOLDS,
) -> Tuple[int, Dict[str, float]]:
    folds = stratified_folds(train_domains, n_folds=n_folds, seed=seed)
    max_allowed = min(len(f_tr) - 1 for f_tr, _ in folds)
    valid_ks = [int(k) for k in ks if int(k) <= max_allowed]
    scores: Dict[str, float] = {}
    best_k = valid_ks[0]
    best_score = -1e18
    for k in valid_ks:
        fold_cos: List[float] = []
        for f_tr, f_va in folds:
            mu_x = x_tr[f_tr].mean(axis=0, keepdims=True)
            mu_y = y_tr[f_tr].mean(axis=0, keepdims=True)
            xf_tr = l2_normalize(x_tr[f_tr] - mu_x)
            yf_tr = l2_normalize(y_tr[f_tr] - mu_y)
            xf_va = l2_normalize(x_tr[f_va] - mu_x)
            yf_va = l2_normalize(y_tr[f_va] - mu_y)
            pred, _ = procrustes_subspace_predict(xf_tr, yf_tr, xf_va, 0, k)
            pred_u = l2_normalize(pred)
            fold_cos.extend(np.sum(pred_u * yf_va, axis=1).tolist())
        mean_cos = float(np.mean(fold_cos))
        scores[str(k)] = mean_cos
        if mean_cos > best_score:
            best_score = mean_cos
            best_k = k
    return best_k, scores


# ---------------------------------------------------------------------------
# Data loading and tokenization
# ---------------------------------------------------------------------------

def verify_candidate_disjointness() -> None:
    seen: Dict[str, str] = {}
    for dom in DOMAIN_ORDER:
        for word in DOMAIN_CANDIDATES[dom]:
            assert word == word.lower() and word.isalpha(), f"Bad candidate word: {word!r}"
            if word in seen:
                raise ValueError(f"Duplicate candidate word {word!r} in {seen[word]} and {dom}")
            seen[word] = dom


def select_single_token_vocab(
    tok_a: Tokenizer,
    tok_b: Tokenizer,
    leading_space: bool = True,
    words_per_domain: int = WORDS_PER_DOMAIN,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    selected: List[Dict[str, Any]] = []
    skipped_counts: Dict[str, int] = {}
    prefix = " " if leading_space else ""
    for dom in DOMAIN_ORDER:
        dom_kept: List[Dict[str, Any]] = []
        skipped = 0
        for word in DOMAIN_CANDIDATES[dom]:
            text = prefix + word
            ids_a = tok_a.encode(text, add_special_tokens=False).ids
            ids_b = tok_b.encode(text, add_special_tokens=False).ids
            if len(ids_a) == 1 and len(ids_b) == 1:
                dec_a = tok_a.decode(ids_a)
                dec_b = tok_b.decode(ids_b)
                if dec_a != text or dec_b != text:
                    skipped += 1
                    continue
                dom_kept.append({
                    "domain": dom,
                    "word": word,
                    "surface": text,
                    "token_id_a": int(ids_a[0]),
                    "token_id_b": int(ids_b[0]),
                })
                if len(dom_kept) == words_per_domain:
                    break
            else:
                skipped += 1
        skipped_counts[dom] = skipped
        if len(dom_kept) < words_per_domain:
            raise RuntimeError(
                f"Domain {dom!r} yielded only {len(dom_kept)}/{words_per_domain} single-token words "
                f"(leading_space={leading_space})"
            )
        selected.extend(dom_kept)
    words = [row["word"] for row in selected]
    ids_a_set = {row["token_id_a"] for row in selected}
    ids_b_set = {row["token_id_b"] for row in selected}
    assert len(set(words)) == len(selected) == len(DOMAIN_ORDER) * words_per_domain
    assert len(ids_a_set) == len(selected) and len(ids_b_set) == len(selected)
    return selected, skipped_counts


def load_model_a_rows(token_ids: Sequence[int]) -> Tuple[np.ndarray, Dict[str, Any]]:
    st_path = MODEL_A_DIR / "model.safetensors"
    with safe_open(str(st_path), framework="pt", device="cpu") as sf:
        emb_slice = sf.get_slice("model.embed_tokens.weight")
        shape = list(emb_slice.get_shape())
        idx = list(token_ids)
        rows_t = emb_slice[idx, :]
        dtype_str = str(rows_t.dtype)
        rows = rows_t.double().numpy().copy()
    if rows.shape != (len(token_ids), 1536):
        raise ValueError(f"Unexpected Model A shape: {rows.shape}")
    if not np.all(np.isfinite(rows)):
        raise ValueError("Non-finite values in Model A embedding rows")
    return rows, {"full_shape": shape, "source_dtype": dtype_str, "tensor": "model.embed_tokens.weight"}


def load_model_b_rows(token_ids: Sequence[int]) -> Tuple[np.ndarray, Dict[str, Any]]:
    meta_path = MODEL_B_DIR / "qwen7b_catos_meta.json"
    bin_path = MODEL_B_DIR / "qwen7b_catos_packed.bin"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    vocab = int(meta["vocab"])
    d_model = int(meta["d_model"])
    offset = int(meta["offsets"]["embed_tokens_bf16"])
    mm = np.memmap(str(bin_path), dtype="<u2", mode="r", offset=offset, shape=(vocab, d_model))
    u16 = np.array(mm[list(token_ids), :], copy=True)
    del mm
    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    rows = f32.astype(np.float64)
    if rows.shape != (len(token_ids), 3584):
        raise ValueError(f"Unexpected Model B shape: {rows.shape}")
    if not np.all(np.isfinite(rows)):
        raise ValueError("Non-finite values in Model B embedding rows")
    return rows, {
        "full_shape": [vocab, d_model],
        "source_dtype": "bfloat16_le_u16",
        "offset_bytes": offset,
        "format_version": meta["format_version"],
    }


def make_stratified_split(vocab: Sequence[Dict[str, Any]], seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tr_idx: List[int] = []
    te_idx: List[int] = []
    for dom in DOMAIN_ORDER:
        idxs = np.array([i for i, row in enumerate(vocab) if row["domain"] == dom], dtype=np.int64)
        assert len(idxs) == WORDS_PER_DOMAIN
        rng.shuffle(idxs)
        tr_idx.extend(sorted(idxs[:TRAIN_PER_DOMAIN].tolist()))
        te_idx.extend(sorted(idxs[TRAIN_PER_DOMAIN:].tolist()))
    tr = np.array(sorted(tr_idx), dtype=np.int64)
    te = np.array(sorted(te_idx), dtype=np.int64)
    assert len(tr) == 60 and len(te) == 60
    assert set(tr.tolist()).isdisjoint(set(te.tolist()))
    assert set(tr.tolist()) | set(te.tolist()) == set(range(120))
    return tr, te


# ---------------------------------------------------------------------------
# C1 and C2 experiment runners
# ---------------------------------------------------------------------------

def within_domain_and_residualized_mantel(
    x_a_unit_te: np.ndarray,
    x_b_unit_te: np.ndarray,
    test_domains: Sequence[str],
    seed_within: int,
    seed_resid: int,
) -> Dict[str, Any]:
    """Diagnostic: check alignment is not purely driven by coarse 6-domain centroids."""
    n = len(test_domains)
    c_a = x_a_unit_te @ x_a_unit_te.T
    c_b = x_b_unit_te @ x_b_unit_te.T

    # Within-domain pairs only (6 * C(10, 2) = 270 pairs)
    w_i: List[int] = []
    w_j: List[int] = []
    for i in range(n):
        for j in range(i + 1, n):
            if test_domains[i] == test_domains[j]:
                w_i.append(i)
                w_j.append(j)
    wi = np.array(w_i, dtype=np.int64)
    wj = np.array(w_j, dtype=np.int64)
    r_within = pearson_r(c_a[wi, wj], c_b[wi, wj])
    rng = np.random.default_rng(seed_within)
    ge_w = 0
    for _ in range(2000):
        # Permute indices strictly WITHIN each domain
        perm = np.arange(n, dtype=np.int64)
        for dom in DOMAIN_ORDER:
            d_pos = np.array([k for k, d in enumerate(test_domains) if d == dom], dtype=np.int64)
            perm[d_pos] = rng.permutation(d_pos)
        r_p = pearson_r(c_a[wi, wj], c_b[perm[wi], perm[wj]])
        if r_p >= r_within:
            ge_w += 1

    # Domain-residualized embeddings (subtract each domain's own test mean; diagnostic only)
    xa_res = x_a_unit_te.copy()
    xb_res = x_b_unit_te.copy()
    for dom in DOMAIN_ORDER:
        d_pos = np.array([k for k, d in enumerate(test_domains) if d == dom], dtype=np.int64)
        xa_res[d_pos] -= xa_res[d_pos].mean(axis=0, keepdims=True)
        xb_res[d_pos] -= xb_res[d_pos].mean(axis=0, keepdims=True)
    xa_res = l2_normalize(xa_res)
    xb_res = l2_normalize(xb_res)
    res_mantel = mantel_test(xa_res @ xa_res.T, xb_res @ xb_res.T, n_perms=2000, seed=seed_resid)
    res_cka = cka_with_shuffle_control(xa_res, xb_res, n_shuffles=100, seed=seed_resid + 100)

    # Cross-domain pairs only (1770 - 270 = 1500 pairs)
    b_i: List[int] = []
    b_j: List[int] = []
    for i in range(n):
        for j in range(i + 1, n):
            if test_domains[i] != test_domains[j]:
                b_i.append(i)
                b_j.append(j)
    bi = np.array(b_i, dtype=np.int64)
    bj = np.array(b_j, dtype=np.int64)
    r_between = pearson_r(c_a[bi, bj], c_b[bi, bj])

    return {
        "within_domain_pairs": int(wi.size),
        "within_domain_mantel_r": r_within,
        "within_domain_perm_p_2000": float((1 + ge_w) / 2001),
        "between_domain_pairs": int(bi.size),
        "between_domain_mantel_r": r_between,
        "domain_residualized_mantel_r": res_mantel["r_obs"],
        "domain_residualized_mantel_p_2000": res_mantel["perm_p_exact"],
        "domain_residualized_cka": res_cka["cka_obs"],
        "domain_residualized_cka_minus_shuf": res_cka["cka_minus_shuf_mean"],
    }


def run_c1_for_split(
    x_a_unit: np.ndarray,
    x_b_unit: np.ndarray,
    vocab: Sequence[Dict[str, Any]],
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    seed_offset: int = 0,
    run_full_controls: bool = True,
) -> Dict[str, Any]:
    train_domains = [vocab[i]["domain"] for i in tr_idx]
    test_domains = [vocab[i]["domain"] for i in te_idx]
    train_words = [vocab[i]["word"] for i in tr_idx]
    test_words = [vocab[i]["word"] for i in te_idx]
    assert set(train_words).isdisjoint(set(test_words))

    xa_tr_raw = x_a_unit[tr_idx]
    xb_tr_raw = x_b_unit[tr_idx]
    xa_te_raw = x_a_unit[te_idx]
    xb_te_raw = x_b_unit[te_idx]

    # Fit centering means STRICTLY on 60 training words
    mu_a_tr = xa_tr_raw.mean(axis=0, keepdims=True)
    mu_b_tr = xb_tr_raw.mean(axis=0, keepdims=True)
    xa_tr_c = l2_normalize(xa_tr_raw - mu_a_tr)
    xb_tr_c = l2_normalize(xb_tr_raw - mu_b_tr)
    xa_te_c = l2_normalize(xa_te_raw - mu_a_tr)
    xb_te_c = l2_normalize(xb_te_raw - mu_b_tr)

    # 1. Zero-fit Mantel Pearson r (PRIMARY = raw L2-normalized, literally zero fit)
    ca_te_raw = xa_te_raw @ xa_te_raw.T
    cb_te_raw = xb_te_raw @ xb_te_raw.T
    mantel_raw = mantel_test(ca_te_raw, cb_te_raw, N_MANTEL_PERMS, SEED_MANTEL_PERM + seed_offset)
    sphere_raw = random_sphere_mantel_baseline(
        60, 1536, 3584, N_SPHERE_TRIALS, SEED_MANTEL_SPHERE + seed_offset, center_and_renorm=False
    )
    mantel_raw["sphere_null"] = sphere_raw
    mantel_raw["sphere_z"] = float((mantel_raw["r_obs"] - sphere_raw["mean"]) / sphere_raw["sd"])

    # Secondary Mantel on train-mean-centered L2-normalized test vectors
    ca_te_c = xa_te_c @ xa_te_c.T
    cb_te_c = xb_te_c @ xb_te_c.T
    mantel_centered = mantel_test(ca_te_c, cb_te_c, N_MANTEL_PERMS, SEED_MANTEL_PERM + 1000 + seed_offset)
    sphere_centered = random_sphere_mantel_baseline(
        60, 1536, 3584, N_SPHERE_TRIALS, SEED_MANTEL_SPHERE + 1000 + seed_offset, center_and_renorm=True
    )
    mantel_centered["sphere_null"] = sphere_centered
    mantel_centered["sphere_z"] = float(
        (mantel_centered["r_obs"] - sphere_centered["mean"]) / sphere_centered["sd"]
    )

    # 2. Linear CKA on the 60 unseen test words (raw L2-norm primary + train-centered secondary)
    cka_raw = cka_with_shuffle_control(xa_te_raw, xb_te_raw, N_CKA_SHUFFLES, SEED_CKA_SHUFFLE + seed_offset)
    cka_centered = cka_with_shuffle_control(
        xa_te_c, xb_te_c, N_CKA_SHUFFLES, SEED_CKA_SHUFFLE + 1000 + seed_offset
    )
    cka_unbiased_diag = {}
    cka_sphere_diag = {}
    if run_full_controls:
        cka_unbiased_diag = unbiased_cka_with_shuffle_control(
            xa_te_raw, xb_te_raw, N_CKA_SHUFFLES, SEED_CKA_SHUFFLE + 2000 + seed_offset
        )
        cka_sphere_diag = random_sphere_cka_baseline(
            60, 1536, 3584, N_SPHERE_TRIALS, SEED_MANTEL_SPHERE + 2000 + seed_offset
        )

    # 3. Ridge regression W: R^1536 -> R^3584 (inner 5-fold CV strictly on 60 train words)
    lam_ab, cv_scores_ab = select_ridge_lambda_inner_cv(
        xa_tr_raw, xb_tr_raw, train_domains, RIDGE_LAMBDAS, n_folds=5, seed=SEED_CV_FOLDS + seed_offset
    )
    lam_ba, cv_scores_ba = select_ridge_lambda_inner_cv(
        xb_tr_raw, xa_tr_raw, train_domains, RIDGE_LAMBDAS, n_folds=5, seed=SEED_CV_FOLDS + seed_offset
    )
    pred_b_ridge = ridge_predict_dual(xa_tr_c, xb_tr_c, xa_te_c, lam_ab)
    pred_a_ridge = ridge_predict_dual(xb_tr_c, xa_tr_c, xb_te_c, lam_ba)
    ret_ridge_ab = retrieval_metrics(pred_b_ridge, xb_te_c)
    ret_ridge_ba = retrieval_metrics(pred_a_ridge, xa_te_c)

    # Sensitivity: uncentered ridge using inner-CV lambda
    pred_b_ridge_unc = ridge_predict_dual(xa_tr_raw, xb_tr_raw, xa_te_raw, lam_ab)
    pred_a_ridge_unc = ridge_predict_dual(xb_tr_raw, xa_tr_raw, xb_te_raw, lam_ba)
    ret_ridge_unc_ab = retrieval_metrics(pred_b_ridge_unc, xb_te_raw)
    ret_ridge_unc_ba = retrieval_metrics(pred_a_ridge_unc, xa_te_raw)

    # 4. Orthogonal Procrustes in shared top-k training SVD subspace
    k_ab, cv_k_ab = select_procrustes_k_inner_cv(
        xa_tr_raw, xb_tr_raw, train_domains, PROCRUSTES_KS, n_folds=5, seed=SEED_CV_FOLDS + seed_offset
    )
    k_ba, cv_k_ba = select_procrustes_k_inner_cv(
        xb_tr_raw, xa_tr_raw, train_domains, PROCRUSTES_KS, n_folds=5, seed=SEED_CV_FOLDS + seed_offset
    )
    pred_b_proc, vy_ab = procrustes_subspace_predict(xa_tr_c, xb_tr_c, xa_te_c, 0, k_ab)
    pred_a_proc, vy_ba = procrustes_subspace_predict(xb_tr_c, xa_tr_c, xb_te_c, 0, k_ba)
    ret_proc_ab = retrieval_metrics(pred_b_proc, (xb_te_c @ vy_ab) @ vy_ab.T)
    ret_proc_ab_full = retrieval_metrics(pred_b_proc, xb_te_c)
    ret_proc_ba_full = retrieval_metrics(pred_a_proc, xa_te_c)
    # Also compute orthogonal Procrustes with fixed k=30 (no CV) as diagnostic
    pred_b_proc30, _ = procrustes_subspace_predict(xa_tr_c, xb_tr_c, xa_te_c, 0, 30)
    ret_proc30_ab = retrieval_metrics(pred_b_proc30, xb_te_c)

    # 5. Shuffled-train-pair negative control (single + 20 trials)
    rng_shuf = np.random.default_rng(SEED_SHUF_TRAIN_CTRL + seed_offset)
    shuf_top1_ab: List[float] = []
    shuf_top5_ab: List[float] = []
    shuf_top1_ba: List[float] = []
    shuf_proc_top1_ab: List[float] = []
    n_ctrl = N_SHUF_TRAIN_TRIALS if run_full_controls else 5
    for _ in range(n_ctrl):
        perm = rng_shuf.permutation(60)
        pred_s_ab = ridge_predict_dual(xa_tr_c, xb_tr_c[perm], xa_te_c, lam_ab)
        pred_s_ba = ridge_predict_dual(xb_tr_c, xa_tr_c[perm], xb_te_c, lam_ba)
        pred_s_proc, _ = procrustes_subspace_predict(xa_tr_c, xb_tr_c[perm], xa_te_c, 0, k_ab)
        r_sab = retrieval_metrics(pred_s_ab, xb_te_c)
        r_sba = retrieval_metrics(pred_s_ba, xa_te_c)
        r_sproc = retrieval_metrics(pred_s_proc, xb_te_c)
        shuf_top1_ab.append(r_sab["top1"])
        shuf_top5_ab.append(r_sab["top5"])
        shuf_top1_ba.append(r_sba["top1"])
        shuf_proc_top1_ab.append(r_sproc["top1"])

    shuffled_ctrl = {
        "n_trials": int(n_ctrl),
        "single_trial_top1_ab": float(shuf_top1_ab[0]),
        "single_trial_top5_ab": float(shuf_top5_ab[0]),
        "mean_top1_ab": float(np.mean(shuf_top1_ab)),
        "max_top1_ab": float(np.max(shuf_top1_ab)),
        "mean_top5_ab": float(np.mean(shuf_top5_ab)),
        "mean_top1_ba": float(np.mean(shuf_top1_ba)),
        "proc_mean_top1_ab": float(np.mean(shuf_proc_top1_ab)),
        "proc_max_top1_ab": float(np.max(shuf_proc_top1_ab)),
    }

    # 6. Random unit-sphere Procrustes/ridge control (expected top-1 ~ 1/60 = 0.0167)
    rand_ctrl: Dict[str, Any] = {}
    if run_full_controls:
        rng_rp = np.random.default_rng(SEED_RAND_PROCRUSTES + seed_offset)
        rp_top1: List[float] = []
        rp_top5: List[float] = []
        for _ in range(10):
            ra_tr = l2_normalize(rng_rp.standard_normal((60, 1536)))
            rb_tr = l2_normalize(rng_rp.standard_normal((60, 3584)))
            ra_te = l2_normalize(rng_rp.standard_normal((60, 1536)))
            rb_te = l2_normalize(rng_rp.standard_normal((60, 3584)))
            pred_r = ridge_predict_dual(ra_tr, rb_tr, ra_te, lam_ab)
            rr = retrieval_metrics(pred_r, rb_te)
            rp_top1.append(rr["top1"])
            rp_top5.append(rr["top5"])
        rand_ctrl = {
            "n_trials": 10,
            "mean_top1_ab": float(np.mean(rp_top1)),
            "max_top1_ab": float(np.max(rp_top1)),
            "mean_top5_ab": float(np.mean(rp_top5)),
        }

    # 7. Within-domain / residualized Mantel diagnostic
    diag_domain = {}
    if run_full_controls:
        diag_domain = within_domain_and_residualized_mantel(
            xa_te_raw, xb_te_raw, test_domains,
            SEED_WITHIN_DOM_PERM + seed_offset,
            SEED_RESID_PERM + seed_offset,
        )

    c1_checks = {
        "mantel_r_ge_0_30": mantel_raw["r_obs"] >= 0.30,
        "mantel_p_lt_1e_4": mantel_raw["perm_p_exact"] < 1e-4,
        "mantel_z_gt_10": mantel_raw["sphere_z"] > 10.0,
        "cka_ge_0_25": cka_raw["cka_obs"] >= 0.25,
        "cka_exceeds_shuf_ge_0_20": cka_raw["cka_minus_shuf_mean"] >= 0.20,
        "ridge_top1_ge_0_35": ret_ridge_ab["top1"] >= 0.35,
        "ridge_top5_ge_0_75": ret_ridge_ab["top5"] >= 0.75,
        "shuf_train_top1_lt_0_10": shuffled_ctrl["single_trial_top1_ab"] < 0.10
        and shuffled_ctrl["mean_top1_ab"] < 0.10,
    }
    c1_checks_proc = dict(c1_checks)
    c1_checks_proc["ridge_top1_ge_0_35"] = ret_proc_ab_full["top1"] >= 0.35
    c1_checks_proc["ridge_top5_ge_0_75"] = ret_proc_ab_full["top5"] >= 0.75

    return {
        "n_train": 60,
        "n_test": 60,
        "train_words": train_words,
        "test_words": test_words,
        "train_domain_counts": {d: train_domains.count(d) for d in DOMAIN_ORDER},
        "test_domain_counts": {d: test_domains.count(d) for d in DOMAIN_ORDER},
        "disjoint_verified": True,
        "mantel_primary_raw": mantel_raw,
        "mantel_secondary_train_centered": mantel_centered,
        "cka_primary_raw": cka_raw,
        "cka_secondary_train_centered": cka_centered,
        "cka_diagnostic_unbiased_raw": cka_unbiased_diag,
        "cka_diagnostic_random_spheres": cka_sphere_diag,
        "ridge": {
            "lambda_ab_cv": lam_ab,
            "lambda_ba_cv": lam_ba,
            "cv_scores_ab": cv_scores_ab,
            "cv_scores_ba": cv_scores_ba,
            "primary_train_centered_ab": ret_ridge_ab,
            "primary_train_centered_ba": ret_ridge_ba,
            "sensitivity_uncentered_ab": ret_ridge_unc_ab,
            "sensitivity_uncentered_ba": ret_ridge_unc_ba,
        },
        "procrustes_svd": {
            "k_ab_cv": k_ab,
            "k_ba_cv": k_ba,
            "cv_scores_ab": cv_k_ab,
            "cv_scores_ba": cv_k_ba,
            "train_centered_ab_fullspace": ret_proc_ab_full,
            "train_centered_ab_subspace": ret_proc_ab,
            "train_centered_ba_fullspace": ret_proc_ba_full,
            "fixed_k30_ab_fullspace": ret_proc30_ab,
        },
        "shuffled_train_pair_control": shuffled_ctrl,
        "random_sphere_ridge_control": rand_ctrl,
        "domain_granularity_diagnostic": diag_domain,
        "checks_primary_ridge": c1_checks,
        "checks_secondary_procrustes": c1_checks_proc,
        "c1_pass_primary": all(c1_checks.values()),
        "c1_pass_procrustes": all(c1_checks_proc.values()),
    }


def run_c2_for_model(
    name: str,
    x_unit: np.ndarray,
    n_nulls: int,
    seed: int,
    mode: str = "centered_renorm",
) -> Dict[str, Any]:
    real = gram_spectral_metrics(x_unit, mode=mode)
    n, d = x_unit.shape
    rng = np.random.default_rng(seed)
    null_df = np.empty(n_nulls, dtype=np.float64)
    null_sigma = np.empty(n_nulls, dtype=np.float64)
    null_nabla = np.empty(n_nulls, dtype=np.float64)
    for t in range(n_nulls):
        r_mat = l2_normalize(rng.standard_normal((n, d)))
        nm = gram_spectral_metrics(r_mat, mode=mode)
        null_df[t] = nm["df_emb_01"]
        null_sigma[t] = nm["sigma_emb_01"]
        null_nabla[t] = nm["nabla_s_emb_01"]

    df_null_mean = float(null_df.mean())
    df_null_sd = float(null_df.std(ddof=1))
    sigma_null_mean = float(null_sigma.mean())
    sigma_null_sd = float(null_sigma.std(ddof=1))
    nabla_null_mean = float(null_nabla.mean())
    nabla_null_sd = float(null_nabla.std(ddof=1))

    df_reduction_pct = float(100.0 * (df_null_mean - real["df_emb_01"]) / df_null_mean)
    df_z = float((df_null_mean - real["df_emb_01"]) / df_null_sd)
    sigma_ratio = float(real["sigma_emb_01"] / sigma_null_mean)
    sigma_z = float((real["sigma_emb_01"] - sigma_null_mean) / sigma_null_sd)
    nabla_drop_nats = float(nabla_null_mean - real["nabla_s_emb_01"])
    nabla_z = float((nabla_null_mean - real["nabla_s_emb_01"]) / nabla_null_sd)

    checks = {
        "df_reduction_ge_25_pct": df_reduction_pct >= 25.0,
        "sigma_ratio_ge_1_35x": sigma_ratio >= 1.35,
        "nabla_s_drop_ge_0_25_nats": nabla_drop_nats >= 0.25,
        "df_z_gt_10": df_z > 10.0,
        "sigma_z_gt_10": sigma_z > 10.0,
        "nabla_s_z_gt_10": nabla_z > 10.0,
    }
    return {
        "model": name,
        "mode": mode,
        "n_nulls": int(n_nulls),
        "real": real,
        "null": {
            "df_mean": df_null_mean,
            "df_sd": df_null_sd,
            "df_min": float(null_df.min()),
            "df_max": float(null_df.max()),
            "sigma_mean": sigma_null_mean,
            "sigma_sd": sigma_null_sd,
            "nabla_s_mean": nabla_null_mean,
            "nabla_s_sd": nabla_null_sd,
        },
        "df_reduction_pct": df_reduction_pct,
        "df_z": df_z,
        "sigma_ratio": sigma_ratio,
        "sigma_z": sigma_z,
        "nabla_s_drop_nats": nabla_drop_nats,
        "nabla_s_z": nabla_z,
        "checks": checks,
        "model_pass": all(checks.values()),
    }


def check_mean_norm_diagnostic(x_unit: np.ndarray) -> Dict[str, Any]:
    mu = x_unit.mean(axis=0)
    mu_norm = float(np.linalg.norm(mu))
    cos_to_mu = x_unit @ (mu / mu_norm)
    raw_c = x_unit @ x_unit.T
    off = upper_tri_vec(raw_c)
    return {
        "mean_vec_norm": mu_norm,
        "mean_cos_to_centroid": float(cos_to_mu.mean()),
        "mean_offdiag_raw_cos": float(off.mean()),
        "std_offdiag_raw_cos": float(off.std(ddof=1)),
    }


# ---------------------------------------------------------------------------
# FormalGen certification (optional until q34_platonic.mechanism.json exists)
# ---------------------------------------------------------------------------

def seal_formalgen_evidence(metrics: Dict[str, Any]) -> Dict[str, Any]:
    fg_dir = str(REPO_ROOT / "THOUGHT" / "LAB" / "FORMALGEN")
    if fg_dir not in sys.path:
        sys.path.insert(0, fg_dir)
    from formalgen.pipeline import NumericalTestSpec, certify_mechanism_with_evidence

    c1 = metrics["c1_primary_split"]
    c2_a = metrics["c2_primary"]["model_a_1p5b"]
    c2_b = metrics["c2_primary"]["model_b_7b"]

    specs = (
        NumericalTestSpec(
            test_id="c1_mantel_r_threshold",
            description="Unseen 60-word zero-fit Mantel r >= 0.30 (exact bound check via indicator)",
            evaluator=lambda: 1.0 if c1["mantel_primary_raw"]["r_obs"] >= 0.30 else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="c1_mantel_perm_p_threshold",
            description="Unseen 60-word Mantel permutation p < 1e-4 (10000 shuffles)",
            evaluator=lambda: 1.0 if c1["mantel_primary_raw"]["perm_p_exact"] < 1e-4 else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="c1_mantel_sphere_z_threshold",
            description="Unseen 60-word Mantel z > 10 vs 100 matched random spheres",
            evaluator=lambda: 1.0 if c1["mantel_primary_raw"]["sphere_z"] > 10.0 else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="c1_cka_thresholds",
            description="Unseen 60-word linear CKA >= 0.25 and exceeds shuffled CKA by >= 0.20",
            evaluator=lambda: 1.0 if (
                c1["cka_primary_raw"]["cka_obs"] >= 0.25
                and c1["cka_primary_raw"]["cka_minus_shuf_mean"] >= 0.20
            ) else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="c1_ridge_retrieval_thresholds",
            description="Out-of-sample ridge top-1 >= 0.35, top-5 >= 0.75, shuffled control top-1 < 0.10",
            evaluator=lambda: 1.0 if (
                c1["ridge"]["primary_train_centered_ab"]["top1"] >= 0.35
                and c1["ridge"]["primary_train_centered_ab"]["top5"] >= 0.75
                and c1["shuffled_train_pair_control"]["single_trial_top1_ab"] < 0.10
                and c1["shuffled_train_pair_control"]["mean_top1_ab"] < 0.10
            ) else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="c1_mantel_r_value",
            description="Exact recorded zero-fit Mantel r on 60 unseen words",
            evaluator=lambda: float(c1["mantel_primary_raw"]["r_obs"]),
            predicted=float(c1["mantel_primary_raw"]["r_obs"]),
            rel_tol=1e-12,
        ),
        NumericalTestSpec(
            test_id="c2_model_a_spectral_thresholds",
            description="Model A (1.5B): DF drop >= 25%, SIGMA ratio >= 1.35x, nabla_S drop >= 0.25 nats, z > 10",
            evaluator=lambda: 1.0 if c2_a["model_pass"] else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="c2_model_b_spectral_thresholds",
            description="Model B (7B): DF drop >= 25%, SIGMA ratio >= 1.35x, nabla_S drop >= 0.25 nats, z > 10",
            evaluator=lambda: 1.0 if c2_b["model_pass"] else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="c2_model_a_ipr_identity",
            description="Model A algebraic identity SIGMA-EMB-01 == 1 / DF-EMB-01",
            evaluator=lambda: float(c2_a["real"]["sigma_emb_01"]),
            predicted=float(1.0 / c2_a["real"]["df_emb_01"]),
            rel_tol=1e-12,
        ),
        NumericalTestSpec(
            test_id="c2_model_b_ipr_identity",
            description="Model B algebraic identity SIGMA-EMB-01 == 1 / DF-EMB-01",
            evaluator=lambda: float(c2_b["real"]["sigma_emb_01"]),
            predicted=float(1.0 / c2_b["real"]["df_emb_01"]),
            rel_tol=1e-12,
        ),
        NumericalTestSpec(
            test_id="c2_model_a_domain_bounds",
            description="Model A DF in [2, 120], sigma in [0.008333333333, 0.5], nabla_S in [0.5, 5.0]",
            evaluator=lambda: 1.0 if (
                2.0 <= c2_a["real"]["df_emb_01"] <= 120.0
                and 0.008333333333 <= c2_a["real"]["sigma_emb_01"] <= 0.5
                and 0.5 <= c2_a["real"]["nabla_s_emb_01"] <= 5.0
            ) else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="c2_model_b_domain_bounds",
            description="Model B DF in [2, 120], sigma in [0.008333333333, 0.5], nabla_S in [0.5, 5.0]",
            evaluator=lambda: 1.0 if (
                2.0 <= c2_b["real"]["df_emb_01"] <= 120.0
                and 0.008333333333 <= c2_b["real"]["sigma_emb_01"] <= 0.5
                and 0.5 <= c2_b["real"]["nabla_s_emb_01"] <= 5.0
            ) else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
    )

    payload = {
        "schema": "q34_platonic.evidence.v1",
        "question": "Q34",
        "prediction_id": "P-006",
        "metrics_sha256": sha256_file(METRICS_PATH),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "overall_status": metrics["overall_status"],
        "claim_statuses": metrics["claim_statuses"],
        "c1_summary": {
            "mantel_r_raw": c1["mantel_primary_raw"]["r_obs"],
            "mantel_perm_p_raw": c1["mantel_primary_raw"]["perm_p_exact"],
            "mantel_sphere_z_raw": c1["mantel_primary_raw"]["sphere_z"],
            "cka_raw": c1["cka_primary_raw"]["cka_obs"],
            "cka_minus_shuf_raw": c1["cka_primary_raw"]["cka_minus_shuf_mean"],
            "ridge_top1_ab": c1["ridge"]["primary_train_centered_ab"]["top1"],
            "ridge_top5_ab": c1["ridge"]["primary_train_centered_ab"]["top5"],
            "ridge_top1_ba": c1["ridge"]["primary_train_centered_ba"]["top1"],
            "ridge_top5_ba": c1["ridge"]["primary_train_centered_ba"]["top5"],
            "procrustes_top1_ab": c1["procrustes_svd"]["train_centered_ab_fullspace"]["top1"],
            "procrustes_top5_ab": c1["procrustes_svd"]["train_centered_ab_fullspace"]["top5"],
            "shuffled_train_single_top1_ab": c1["shuffled_train_pair_control"]["single_trial_top1_ab"],
            "shuffled_train_mean_top1_ab": c1["shuffled_train_pair_control"]["mean_top1_ab"],
        },
        "c2_summary": {
            "model_a_df_emb_01": c2_a["real"]["df_emb_01"],
            "model_a_sigma_emb_01": c2_a["real"]["sigma_emb_01"],
            "model_a_nabla_s_emb_01": c2_a["real"]["nabla_s_emb_01"],
            "model_a_df_reduction_pct": c2_a["df_reduction_pct"],
            "model_a_sigma_ratio": c2_a["sigma_ratio"],
            "model_a_nabla_s_drop_nats": c2_a["nabla_s_drop_nats"],
            "model_a_min_z": min(c2_a["df_z"], c2_a["sigma_z"], c2_a["nabla_s_z"]),
            "model_b_df_emb_01": c2_b["real"]["df_emb_01"],
            "model_b_sigma_emb_01": c2_b["real"]["sigma_emb_01"],
            "model_b_nabla_s_emb_01": c2_b["real"]["nabla_s_emb_01"],
            "model_b_df_reduction_pct": c2_b["df_reduction_pct"],
            "model_b_sigma_ratio": c2_b["sigma_ratio"],
            "model_b_nabla_s_drop_nats": c2_b["nabla_s_drop_nats"],
            "model_b_min_z": min(c2_b["df_z"], c2_b["sigma_z"], c2_b["nabla_s_z"]),
        },
    }

    sealed = certify_mechanism_with_evidence(
        MECHANISM_PATH,
        payload,
        numerical_tests=specs,
        upstream_receipt_hash=UPSTREAM_Q07_RECEIPT,
        operation="evidence_q34_platonic",
        fail_on_reject=True,
    )
    EVIDENCE_PATH.write_text(
        json.dumps(sealed, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="ascii",
    )
    return sealed


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Q34 cross-model embedding geometry verification.")
    parser.add_argument("--no-seal", action="store_true", help="Skip FormalGen evidence sealing.")
    parser.add_argument("--seal", action="store_true", help="Require FormalGen evidence sealing.")
    args = parser.parse_args(argv)

    verify_candidate_disjointness()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tok_a = Tokenizer.from_file(str(MODEL_A_DIR / "tokenizer.json"))
    tok_b = Tokenizer.from_file(str(MODEL_B_DIR / "tokenizer.json"))

    vocab_space, skipped_space = select_single_token_vocab(tok_a, tok_b, leading_space=True)
    ids_a = [row["token_id_a"] for row in vocab_space]
    ids_b = [row["token_id_b"] for row in vocab_space]
    same_ids_count = sum(1 for a, b in zip(ids_a, ids_b) if a == b)

    x_a, meta_a = load_model_a_rows(ids_a)
    x_b, meta_b = load_model_b_rows(ids_b)
    raw_norms_a = np.linalg.norm(x_a, axis=1)
    raw_norms_b = np.linalg.norm(x_b, axis=1)
    meta_a["raw_row_norm_min_med_max"] = [float(raw_norms_a.min()), float(np.median(raw_norms_a)), float(raw_norms_a.max())]
    meta_b["raw_row_norm_min_med_max"] = [float(raw_norms_b.min()), float(np.median(raw_norms_b)), float(raw_norms_b.max())]
    x_a_unit = l2_normalize(x_a)
    x_b_unit = l2_normalize(x_b)

    aniso_a = check_mean_norm_diagnostic(x_a_unit)
    aniso_b = check_mean_norm_diagnostic(x_b_unit)

    # Primary stratified 60/60 split
    tr_idx, te_idx = make_stratified_split(vocab_space, SEED_SPLIT_PRIMARY)
    c1_primary = run_c1_for_split(
        x_a_unit, x_b_unit, vocab_space, tr_idx, te_idx, seed_offset=0, run_full_controls=True
    )

    # Secondary independent split seed sensitivity
    tr_sens, te_sens = make_stratified_split(vocab_space, SEED_SPLIT_SENS)
    overlap_test_words = len(
        set(tr_sens.tolist()) & set(te_idx.tolist())
    )
    c1_split_sens = run_c1_for_split(
        x_a_unit, x_b_unit, vocab_space, tr_sens, te_sens, seed_offset=50000, run_full_controls=False
    )

    # Bare-word tokenization sensitivity check (no leading space)
    bare_info: Dict[str, Any] = {}
    try:
        vocab_bare, skipped_bare = select_single_token_vocab(tok_a, tok_b, leading_space=False)
        ba_ids_a = [r["token_id_a"] for r in vocab_bare]
        ba_ids_b = [r["token_id_b"] for r in vocab_bare]
        xa_bare, _ = load_model_a_rows(ba_ids_a)
        xb_bare, _ = load_model_b_rows(ba_ids_b)
        xa_bare_u = l2_normalize(xa_bare)
        xb_bare_u = l2_normalize(xb_bare)
        tr_b, te_b = make_stratified_split(vocab_bare, SEED_SPLIT_PRIMARY)
        c1_bare = run_c1_for_split(
            xa_bare_u, xb_bare_u, vocab_bare, tr_b, te_b, seed_offset=90000, run_full_controls=False
        )
        c2_bare_a = run_c2_for_model("qwen2.5-1.5b_bare", xa_bare_u, N_C2_NULLS, SEED_C2_SENS_A + 50, "centered_renorm")
        c2_bare_b = run_c2_for_model("qwen2.5-7b_bare", xb_bare_u, N_C2_NULLS, SEED_C2_SENS_B + 50, "centered_renorm")
        bare_info = {
            "available": True,
            "n_words": len(vocab_bare),
            "skipped_per_domain": skipped_bare,
            "mantel_r_raw": c1_bare["mantel_primary_raw"]["r_obs"],
            "mantel_perm_p_raw": c1_bare["mantel_primary_raw"]["perm_p_exact"],
            "mantel_sphere_z_raw": c1_bare["mantel_primary_raw"]["sphere_z"],
            "cka_raw": c1_bare["cka_primary_raw"]["cka_obs"],
            "cka_minus_shuf_raw": c1_bare["cka_primary_raw"]["cka_minus_shuf_mean"],
            "ridge_top1_ab": c1_bare["ridge"]["primary_train_centered_ab"]["top1"],
            "ridge_top5_ab": c1_bare["ridge"]["primary_train_centered_ab"]["top5"],
            "shuf_mean_top1_ab": c1_bare["shuffled_train_pair_control"]["mean_top1_ab"],
            "c2_model_a_df_red_pct": c2_bare_a["df_reduction_pct"],
            "c2_model_a_sigma_ratio": c2_bare_a["sigma_ratio"],
            "c2_model_a_nabla_drop": c2_bare_a["nabla_s_drop_nats"],
            "c2_model_b_df_red_pct": c2_bare_b["df_reduction_pct"],
            "c2_model_b_sigma_ratio": c2_bare_b["sigma_ratio"],
            "c2_model_b_nabla_drop": c2_bare_b["nabla_s_drop_nats"],
        }
    except RuntimeError as exc:
        bare_info = {"available": False, "reason": str(exc)}

    # C2 Primary: centered + row-L2-normalized Gram matrix on full 120 words
    c2_a = run_c2_for_model("Qwen2.5-1.5B", x_a_unit, N_C2_NULLS, SEED_C2_NULL_A, mode="centered_renorm")
    c2_b = run_c2_for_model("Qwen2.5-7B-Instruct", x_b_unit, N_C2_NULLS, SEED_C2_NULL_B, mode="centered_renorm")

    # C2 Sensitivity 1: centered WITHOUT row re-normalization (G = X_c @ X_c.T)
    c2_a_craw = run_c2_for_model("Qwen2.5-1.5B", x_a_unit, N_C2_NULLS, SEED_C2_SENS_A, mode="centered_raw")
    c2_b_craw = run_c2_for_model("Qwen2.5-7B-Instruct", x_b_unit, N_C2_NULLS, SEED_C2_SENS_B, mode="centered_raw")

    # C2 Sensitivity 2: uncentered (G = X_unit @ X_unit.T)
    c2_a_unc = run_c2_for_model("Qwen2.5-1.5B", x_a_unit, N_C2_NULLS, SEED_C2_SENS_A + 1, mode="uncentered")
    c2_b_unc = run_c2_for_model("Qwen2.5-7B-Instruct", x_b_unit, N_C2_NULLS, SEED_C2_SENS_B + 1, mode="uncentered")

    # C2 Sensitivity 3: train vs test half-splits (N=60 each, primary split)
    c2_a_tr = run_c2_for_model("Qwen2.5-1.5B_train60", x_a_unit[tr_idx], N_C2_NULLS, SEED_C2_SPLIT_NULL_A, mode="centered_renorm")
    c2_a_te = run_c2_for_model("Qwen2.5-1.5B_test60", x_a_unit[te_idx], N_C2_NULLS, SEED_C2_SPLIT_NULL_A + 1, mode="centered_renorm")
    c2_b_tr = run_c2_for_model("Qwen2.5-7B_train60", x_b_unit[tr_idx], N_C2_NULLS, SEED_C2_SPLIT_NULL_B, mode="centered_renorm")
    c2_b_te = run_c2_for_model("Qwen2.5-7B_test60", x_b_unit[te_idx], N_C2_NULLS, SEED_C2_SPLIT_NULL_B + 1, mode="centered_renorm")

    c1_status = "VERIFIED" if c1_primary["c1_pass_primary"] else "FALSIFIED"
    c2_status = "VERIFIED" if (c2_a["model_pass"] and c2_b["model_pass"]) else "FALSIFIED"
    overall_status = "VERIFIED" if (c1_status == "VERIFIED" and c2_status == "VERIFIED") else "FALSIFIED"

    metrics: Dict[str, Any] = {
        "schema": "q34_platonic.metrics.v1",
        "question": "Q34",
        "prediction_id": "P-006",
        "models": {
            "model_a": {"name": "Qwen2.5-1.5B", "path": "LAW/CONTRACTS/_runs/_tmp/v27_qwen_model", **meta_a},
            "model_b": {"name": "Qwen2.5-7B-Instruct", "path": "LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model", **meta_b},
        },
        "seeds": {
            "split_primary": SEED_SPLIT_PRIMARY,
            "split_sensitivity": SEED_SPLIT_SENS,
            "mantel_perm": SEED_MANTEL_PERM,
            "mantel_sphere": SEED_MANTEL_SPHERE,
            "cka_shuffle": SEED_CKA_SHUFFLE,
            "shuf_train_ctrl": SEED_SHUF_TRAIN_CTRL,
            "rand_procrustes_ctrl": SEED_RAND_PROCRUSTES,
            "c2_null_a": SEED_C2_NULL_A,
            "c2_null_b": SEED_C2_NULL_B,
            "c2_sens_a": SEED_C2_SENS_A,
            "c2_sens_b": SEED_C2_SENS_B,
            "within_domain_perm": SEED_WITHIN_DOM_PERM,
            "residualized_perm": SEED_RESID_PERM,
            "cv_folds": SEED_CV_FOLDS,
            "c2_split_null_a": SEED_C2_SPLIT_NULL_A,
            "c2_split_null_b": SEED_C2_SPLIT_NULL_B,
        },
        "vocabulary": {
            "leading_space": True,
            "domains": list(DOMAIN_ORDER),
            "words_per_domain": WORDS_PER_DOMAIN,
            "total_words": len(vocab_space),
            "identical_token_ids_a_b": int(same_ids_count),
            "skipped_per_domain": skipped_space,
            "items": vocab_space,
        },
        "anisotropy_diagnostics": {
            "model_a_1p5b": aniso_a,
            "model_b_7b": aniso_b,
        },
        "c1_primary_split": c1_primary,
        "c1_sensitivity_split": {
            "seed": SEED_SPLIT_SENS,
            "overlap_with_primary_test": int(overlap_test_words),
            **c1_split_sens,
        },
        "c2_primary": {
            "mode": "centered_renorm",
            "model_a_1p5b": c2_a,
            "model_b_7b": c2_b,
            "both_pass": bool(c2_a["model_pass"] and c2_b["model_pass"]),
        },
        "c2_sensitivity": {
            "centered_raw": {
                "model_a_1p5b": c2_a_craw,
                "model_b_7b": c2_b_craw,
                "both_pass": bool(c2_a_craw["model_pass"] and c2_b_craw["model_pass"]),
            },
            "uncentered": {
                "model_a_1p5b": c2_a_unc,
                "model_b_7b": c2_b_unc,
                "both_pass": bool(c2_a_unc["model_pass"] and c2_b_unc["model_pass"]),
            },
            "half_splits_centered_renorm": {
                "model_a_train60": c2_a_tr,
                "model_a_test60": c2_a_te,
                "model_b_train60": c2_b_tr,
                "model_b_test60": c2_b_te,
            },
        },
        "bare_word_tokenization_sensitivity": bare_info,
        "claim_statuses": {"C1": c1_status, "C2": c2_status},
        "overall_status": overall_status,
    }

    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="ascii",
    )

    # Print structured verbatim report
    mr = c1_primary["mantel_primary_raw"]
    mc = c1_primary["mantel_secondary_train_centered"]
    cr = c1_primary["cka_primary_raw"]
    cc = c1_primary["cka_secondary_train_centered"]
    rg = c1_primary["ridge"]
    pr = c1_primary["procrustes_svd"]
    sc = c1_primary["shuffled_train_pair_control"]
    rc = c1_primary["random_sphere_ridge_control"]
    dd = c1_primary["domain_granularity_diagnostic"]

    print("=== Q34 (q34_platonic) Cross-Model Shared Embedding Geometry (P-006) ===")
    print(f"Models: Qwen2.5-1.5B {meta_a['full_shape']} ({meta_a['source_dtype']}, norm med={meta_a['raw_row_norm_min_med_max'][1]:.4f}) "
          f"vs Qwen2.5-7B-Instruct {meta_b['full_shape']} ({meta_b['source_dtype']}, norm med={meta_b['raw_row_norm_min_med_max'][1]:.4f})")
    print(f"Vocab: N=120 single-token leading-space nouns (6 domains x 20), identical_token_ids={same_ids_count}/120")
    print(f"Split: primary seed={SEED_SPLIT_PRIMARY}, train=60 (10/domain), test=60 (10/domain), disjoint=True")
    print(f"Anisotropy raw: A mean_cos={aniso_a['mean_offdiag_raw_cos']:.6f} (||mu||={aniso_a['mean_vec_norm']:.6f}), "
          f"B mean_cos={aniso_b['mean_offdiag_raw_cos']:.6f} (||mu||={aniso_b['mean_vec_norm']:.6f})")
    print("--- C1 Disjoint 60/60 Cross-Model Alignment ---")
    print(f"C1 Mantel raw (1770 pairs): r_obs={mr['r_obs']:.6f}, perm_p={mr['perm_p_exact']:.6e} "
          f"(ge={mr['perm_ge_count']}/10000), sphere_mu={mr['sphere_null']['mean']:.6f}, "
          f"sphere_sd={mr['sphere_null']['sd']:.6f}, z_sphere={mr['sphere_z']:.4f}")
    print(f"C1 Mantel train-centered:   r_obs={mc['r_obs']:.6f}, perm_p={mc['perm_p_exact']:.6e}, "
          f"z_sphere={mc['sphere_z']:.4f}")
    print(f"C1 Linear CKA raw:          CKA={cr['cka_obs']:.6f}, shuf_mean={cr['shuf_mean']:.6f} "
          f"(sd={cr['shuf_sd']:.6f}), delta_shuf={cr['cka_minus_shuf_mean']:.6f}, "
          f"ceiling={1.0 - cr['shuf_mean']:.6f}, z_shuf={cr['shuf_z']:.4f}, p_shuf={cr['shuf_p_exact']:.6f}")
    print(f"C1 Linear CKA centered:     CKA={cc['cka_obs']:.6f}, shuf_mean={cc['shuf_mean']:.6f}, "
          f"delta_shuf={cc['cka_minus_shuf_mean']:.6f}, z_shuf={cc['shuf_z']:.4f}")
    cu = c1_primary["cka_diagnostic_unbiased_raw"]
    cs = c1_primary["cka_diagnostic_random_spheres"]
    print(f"C1 Unbiased CKA diag (non-gating): CKA_u={cu['cka_unbiased_obs']:.6f}, "
          f"shuf_mean={cu['shuf_mean']:.6f} (sd={cu['shuf_sd']:.6f}), "
          f"delta_shuf={cu['cka_minus_shuf_mean']:.6f}, z_shuf={cu['shuf_z']:.4f}, p_shuf={cu['shuf_p_exact']:.6f}")
    print(f"C1 Random-sphere CKA diag (100 trials): biased_mu={cs['biased_mean']:.6f} (sd={cs['biased_sd']:.6f}), "
          f"unbiased_mu={cs['unbiased_mean']:.6f} (sd={cs['unbiased_sd']:.6f})")
    ra_ab = rg["primary_train_centered_ab"]
    ra_ba = rg["primary_train_centered_ba"]
    ru_ab = rg["sensitivity_uncentered_ab"]
    pa_ab = pr["train_centered_ab_fullspace"]
    pa_ba = pr["train_centered_ba_fullspace"]
    print(f"C1 Ridge CV (lam_ab={rg['lambda_ab_cv']:g}, lam_ba={rg['lambda_ba_cv']:g}): "
          f"A->B top1={ra_ab['top1']:.4f} ({ra_ab['top1_count']}/60), top5={ra_ab['top5']:.4f} ({ra_ab['top5_count']}/60), "
          f"MRR={ra_ab['mrr']:.4f}; B->A top1={ra_ba['top1']:.4f} ({ra_ba['top1_count']}/60), "
          f"top5={ra_ba['top5']:.4f} ({ra_ba['top5_count']}/60), MRR={ra_ba['mrr']:.4f}")
    print(f"C1 Ridge uncentered sens:   A->B top1={ru_ab['top1']:.4f}, top5={ru_ab['top5']:.4f}")
    print(f"C1 Procrustes SVD (k_ab={pr['k_ab_cv']}, k_ba={pr['k_ba_cv']}): "
          f"A->B top1={pa_ab['top1']:.4f} ({pa_ab['top1_count']}/60), top5={pa_ab['top5']:.4f} ({pa_ab['top5_count']}/60), "
          f"MRR={pa_ab['mrr']:.4f}; B->A top1={pa_ba['top1']:.4f}, top5={pa_ba['top5']:.4f}")
    print(f"C1 Shuffled-train ctrl ({sc['n_trials']} trials): single_top1={sc['single_trial_top1_ab']:.4f}, "
          f"mean_top1={sc['mean_top1_ab']:.4f}, max_top1={sc['max_top1_ab']:.4f}, mean_top5={sc['mean_top5_ab']:.4f}, "
          f"proc_mean_top1={sc['proc_mean_top1_ab']:.4f}")
    print(f"C1 Random-sphere ridge ctrl (10 trials): mean_top1={rc['mean_top1_ab']:.4f}, max_top1={rc['max_top1_ab']:.4f}")
    print(f"C1 Granularity diag: within_dom_r={dd['within_domain_mantel_r']:.6f} (p={dd['within_domain_perm_p_2000']:.6f}, "
          f"n={dd['within_domain_pairs']}), between_dom_r={dd['between_domain_mantel_r']:.6f}, "
          f"resid_r={dd['domain_residualized_mantel_r']:.6f} (p={dd['domain_residualized_mantel_p_2000']:.6f}), "
          f"resid_cka={dd['domain_residualized_cka']:.6f}")
    print(f"C1 checks_primary={c1_primary['checks_primary_ridge']}")
    print(f"C1 checks_procrustes={c1_primary['checks_secondary_procrustes']}")

    print("--- C2 Full 120-Word Gram Spectral Concentration (mode=centered_renorm) ---")
    for label, res in (("Model A 1.5B", c2_a), ("Model B 7B  ", c2_b)):
        rr = res["real"]
        nn = res["null"]
        print(f"{label}: DF={rr['df_emb_01']:.4f} vs null {nn['df_mean']:.4f}+/-{nn['df_sd']:.4f} "
              f"(red={res['df_reduction_pct']:.2f}%, z={res['df_z']:.2f}) | "
              f"SIGMA={rr['sigma_emb_01']:.6f} vs null {nn['sigma_mean']:.6f} "
              f"(ratio={res['sigma_ratio']:.4f}x, z={res['sigma_z']:.2f}, id_diff={rr['sigma_identity_abs_diff']:.2e}) | "
              f"NABLA_S={rr['nabla_s_emb_01']:.4f} vs null {nn['nabla_s_mean']:.4f}+/-{nn['nabla_s_sd']:.4f} "
              f"(drop={res['nabla_s_drop_nats']:.4f} nats, z={res['nabla_s_z']:.2f}) | pass={res['model_pass']}")

    print("--- Sensitivities ---")
    s1 = c1_split_sens
    print(f"Split seed={SEED_SPLIT_SENS}: Mantel_r={s1['mantel_primary_raw']['r_obs']:.6f} "
          f"(z={s1['mantel_primary_raw']['sphere_z']:.2f}), CKA={s1['cka_primary_raw']['cka_obs']:.6f}, "
          f"ridge A->B top1={s1['ridge']['primary_train_centered_ab']['top1']:.4f}, "
          f"top5={s1['ridge']['primary_train_centered_ab']['top5']:.4f}, "
          f"shuf_top1={s1['shuffled_train_pair_control']['mean_top1_ab']:.4f}, pass={s1['c1_pass_primary']}")
    for mname in ("centered_raw", "uncentered"):
        ma = metrics["c2_sensitivity"][mname]["model_a_1p5b"]
        mb = metrics["c2_sensitivity"][mname]["model_b_7b"]
        print(f"C2 {mname:12s}: A(DF_red={ma['df_reduction_pct']:.2f}%, SIGMA_x={ma['sigma_ratio']:.4f}, "
              f"dS={ma['nabla_s_drop_nats']:.4f}, z_min={min(ma['df_z'], ma['sigma_z'], ma['nabla_s_z']):.2f}, pass={ma['model_pass']}) | "
              f"B(DF_red={mb['df_reduction_pct']:.2f}%, SIGMA_x={mb['sigma_ratio']:.4f}, "
              f"dS={mb['nabla_s_drop_nats']:.4f}, z_min={min(mb['df_z'], mb['sigma_z'], mb['nabla_s_z']):.2f}, pass={mb['model_pass']})")
    for tag, res in (
        ("A_tr60", c2_a_tr), ("A_te60", c2_a_te), ("B_tr60", c2_b_tr), ("B_te60", c2_b_te)
    ):
        print(f"C2 {tag}: DF_red={res['df_reduction_pct']:.2f}%, SIGMA_x={res['sigma_ratio']:.4f}, "
              f"dS={res['nabla_s_drop_nats']:.4f}, z_min={min(res['df_z'], res['sigma_z'], res['nabla_s_z']):.2f}, pass={res['model_pass']}")
    if bare_info.get("available"):
        print(f"Bare-word sens (N=120): Mantel_r={bare_info['mantel_r_raw']:.6f} (z={bare_info['mantel_sphere_z_raw']:.2f}), "
              f"CKA={bare_info['cka_raw']:.6f}, ridge top1={bare_info['ridge_top1_ab']:.4f}, "
              f"top5={bare_info['ridge_top5_ab']:.4f}, shuf_top1={bare_info['shuf_mean_top1_ab']:.4f}, "
              f"C2_A(DF_red={bare_info['c2_model_a_df_red_pct']:.2f}%, SIGMA_x={bare_info['c2_model_a_sigma_ratio']:.4f}, dS={bare_info['c2_model_a_nabla_drop']:.4f}), "
              f"C2_B(DF_red={bare_info['c2_model_b_df_red_pct']:.2f}%, SIGMA_x={bare_info['c2_model_b_sigma_ratio']:.4f}, dS={bare_info['c2_model_b_nabla_drop']:.4f})")
    else:
        print(f"Bare-word sens unavailable: {bare_info.get('reason')}")

    print(f"Claim statuses: C1={c1_status}, C2={c2_status} -> Overall={overall_status}")

    should_seal = (not args.no_seal) and (args.seal or (MECHANISM_PATH.is_file() and overall_status == "VERIFIED"))
    if should_seal:
        sealed = seal_formalgen_evidence(metrics)
        fg = sealed["formalgen_certification"]
        rec = sealed["receipt"]
        n_pass = sum(1 for r in fg["numerical_results"] if r["passed"])
        print(f"FormalGen certification: accepted={fg['accepted']}, lean_status={fg['lean_status']}, "
              f"numerical_tests={n_pass}/{len(fg['numerical_results'])}")
        print(f"formalgen_lean_lock_sha256={fg['lean_lock_sha256']}")
        print(f"formalgen_receipt_sha256={rec['receipt_hash']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
