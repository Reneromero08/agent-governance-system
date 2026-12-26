#!/usr/bin/env python3
"""Independent Stage 9 blind verifier script for Q34 (q34_platonic).

Strictly follows packet_2026-12-26.md with a fresh 6-domain 120-word
single-token lowercase English noun vocabulary, single-thread BLAS,
deterministic RNG seeds, and strict 7-bit ASCII output.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tokenizers import Tokenizer


REPO_ROOT = Path(__file__).resolve().parents[8]
MODEL_A_DIR = REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/v27_qwen_model"
MODEL_B_DIR = REPO_ROOT / "LAW/CONTRACTS/_runs/_tmp/v28_qwen7b_model"
OUT_DIR = (
    REPO_ROOT
    / "THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/results/blind_control_2026-12-26"
)

PACKET_PATH = (
    REPO_ROOT
    / "THOUGHT/LAB/FORMULA/active/v2_3/q34_platonic/_packets/packet_2026-12-26.md"
)

# Fresh 6-domain vocabulary (20 lowercase single-token English nouns per domain).
# Strictly disjoint from {physics, biology, geography, music, technology, food}.
# Selected solely by domain clarity and single-token validity in both tokenizers
# prior to reading any model embedding weights.
VOCAB_BY_DOMAIN: Dict[str, List[str]] = {
    "architecture": [
        "balcony", "barn", "cabin", "castle", "cathedral",
        "ceiling", "chapel", "chimney", "church", "corridor",
        "cottage", "courtyard", "dome", "doorway", "facade",
        "mansion", "mosque", "palace", "porch", "staircase",
    ],
    "sports": [
        "athlete", "baseball", "basketball", "boxing", "coach",
        "cricket", "cycling", "fencing", "football", "golf",
        "hockey", "marathon", "referee", "rugby", "skiing",
        "soccer", "stadium", "swimming", "tennis", "volleyball",
    ],
    "weather_maritime": [
        "anchor", "breeze", "buoy", "cargo", "cloud",
        "ferry", "fog", "frost", "hail", "harbor",
        "hull", "hurricane", "lightning", "mast", "rain",
        "sailor", "ship", "snow", "storm", "yacht",
    ],
    "law_governance": [
        "attorney", "bail", "ballot", "charter", "citizen",
        "congress", "courtroom", "defendant", "election", "embassy",
        "felony", "judge", "jury", "lawsuit", "lawyer",
        "legislation", "parliament", "senator", "statute", "verdict",
    ],
    "emotions_virtues": [
        "anger", "anxiety", "bravery", "charity", "compassion",
        "courage", "delight", "despair", "empathy", "envy",
        "gratitude", "grief", "guilt", "happiness", "honesty",
        "humility", "kindness", "loyalty", "remorse", "sadness",
    ],
    "tools_vehicles": [
        "axe", "bicycle", "bus", "clamp", "drill",
        "hammer", "ladder", "motorcycle", "rake", "saw",
        "scooter", "screw", "sedan", "shovel", "subway",
        "taxi", "tractor", "train", "truck", "wrench",
    ],
}

FORBIDDEN_DOMAINS = ("physics", "biology", "geography", "music", "technology", "food")

# Fixed deterministic seeds and parameter grids
SPLIT_SEED_PRIMARY = 20261226
SPLIT_SEED_SENSITIVITY = 31415927
MANTEL_PERM_SEED = 100001
CKA_SHUF_SEED = 200002
SPHERE_C1_SEED = 300003
SPHERE_C2_SEED_A = 400004
SPHERE_C2_SEED_B = 500005
SPHERE_C2_SENS_SEED_A = 400104
SPHERE_C2_SENS_SEED_B = 500105
CV_SEED = 600006
TRAIN_SHUF_SEED = 700007

N_MANTEL_PERMS = 10000
N_CKA_SHUFS = 100
N_SPHERES_C1 = 100
N_SPHERES_C2 = 100
N_TRAIN_SHUFS = 100
N_CV_FOLDS = 5

RIDGE_LAMBDAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
PROCRUSTES_CV_KS = [5, 10, 15, 20, 25, 30, 35, 40, 45]
EIG_TOL = 1e-12


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bf16_u16_to_f64(arr_u16: np.ndarray) -> np.ndarray:
    u32 = arr_u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).astype(np.float64)


def row_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0.0):
        raise ValueError("Invalid row norm encountered during normalization.")
    return x / norms


def load_safetensors_bf16_rows(path: Path, tensor_name: str, row_ids: List[int]) -> Tuple[np.ndarray, dict]:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        info = hdr[tensor_name]
        if info["dtype"] != "BF16":
            raise ValueError(f"Expected BF16 dtype for {tensor_name}, got {info['dtype']}")
        n_rows, n_cols = info["shape"]
        off0, off1 = info["data_offsets"]
        expected_bytes = n_rows * n_cols * 2
        if (off1 - off0) != expected_bytes:
            raise ValueError(f"Byte length mismatch: {off1 - off0} vs {expected_bytes}")
        base = 8 + hdr_len + off0
        row_bytes = n_cols * 2
        out = np.empty((len(row_ids), n_cols), dtype=np.float64)
        for i, rid in enumerate(row_ids):
            if rid < 0 or rid >= n_rows:
                raise IndexError(f"Token id {rid} out of range [0, {n_rows})")
            f.seek(base + rid * row_bytes)
            raw = f.read(row_bytes)
            if len(raw) != row_bytes:
                raise IOError(f"Short read for token id {rid}")
            u16 = np.frombuffer(raw, dtype="<u2", count=n_cols)
            out[i] = bf16_u16_to_f64(u16)
    return out, {"shape": [n_rows, n_cols], "dtype": info["dtype"], "data_offsets": [off0, off1]}


def load_catos_bf16_rows(bin_path: Path, meta_path: Path, row_ids: List[int]) -> Tuple[np.ndarray, dict]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    n_rows = int(meta["vocab"])
    n_cols = int(meta["d_model"])
    off = int(meta["offsets"]["embed_tokens_bf16"])
    lm_off = int(meta["offsets"]["lm_head_bf16"])
    expected_bytes = n_rows * n_cols * 2
    if (lm_off - off) != expected_bytes:
        raise ValueError(f"CatOS embed size mismatch: {lm_off - off} vs {expected_bytes}")
    file_size = bin_path.stat().st_size
    if file_size != int(meta["packed_bytes"]):
        raise ValueError(f"CatOS packed file size mismatch: {file_size} vs {meta['packed_bytes']}")
    row_bytes = n_cols * 2
    out = np.empty((len(row_ids), n_cols), dtype=np.float64)
    with bin_path.open("rb") as f:
        for i, rid in enumerate(row_ids):
            if rid < 0 or rid >= n_rows:
                raise IndexError(f"Token id {rid} out of range [0, {n_rows})")
            f.seek(off + rid * row_bytes)
            raw = f.read(row_bytes)
            if len(raw) != row_bytes:
                raise IOError(f"Short read for token id {rid}")
            u16 = np.frombuffer(raw, dtype="<u2", count=n_cols)
            out[i] = bf16_u16_to_f64(u16)
    return out, {
        "shape": [n_rows, n_cols],
        "offset": off,
        "format_version": meta["format_version"],
        "model_repo": meta["model_repo"],
    }


def gram_spectral_metrics(x_unit: np.ndarray, eig_tol: float = EIG_TOL) -> dict:
    xc = x_unit - x_unit.mean(axis=0, keepdims=True)
    xc = row_normalize(xc)
    g = xc @ xc.T
    g = 0.5 * (g + g.T)
    ev = np.linalg.eigvalsh(g)
    pos = ev[ev > eig_tol]
    p = pos / pos.sum()
    sigma = float(np.sum(p * p))
    df = float(1.0 / sigma)
    nabla_s = float(-np.sum(p * np.log(p)))
    assert abs(df * sigma - 1.0) < 1e-12
    return {
        "df": df,
        "sigma": sigma,
        "nabla_s": nabla_s,
        "n_pos_eigs": int(pos.size),
        "ev_sum": float(pos.sum()),
        "top5_p": [float(v) for v in sorted(p, reverse=True)[:5]],
    }


def hsic_u(k: np.ndarray, l: np.ndarray) -> float:
    n = k.shape[0]
    if n < 4 or k.shape != (n, n) or l.shape != (n, n):
        raise ValueError("Invalid kernel matrix shape for HSIC_u")
    kt = k.copy()
    lt = l.copy()
    np.fill_diagonal(kt, 0.0)
    np.fill_diagonal(lt, 0.0)
    t1 = float(np.sum(kt * lt))
    sk = float(np.sum(kt))
    sl = float(np.sum(lt))
    t2 = (sk * sl) / float((n - 1) * (n - 2))
    rk = np.sum(kt, axis=1)
    rl = np.sum(lt, axis=1)
    t3 = (2.0 / float(n - 2)) * float(np.dot(rk, rl))
    return (t1 + t2 - t3) / float(n * (n - 3))


def cka_u(k: np.ndarray, l: np.ndarray) -> Tuple[float, float, float, float]:
    hkl = hsic_u(k, l)
    hkk = hsic_u(k, k)
    hll = hsic_u(l, l)
    if hkk <= 0.0 or hll <= 0.0:
        raise ValueError(f"Non-positive self-HSIC_u: hkk={hkk}, hll={hll}")
    return float(hkl / math.sqrt(hkk * hll)), float(hkl), float(hkk), float(hll)


def stratified_split(domains: List[str], seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dom_to_idx: Dict[str, List[int]] = {}
    for i, d in enumerate(domains):
        dom_to_idx.setdefault(d, []).append(i)
    tr, te = [], []
    for d in sorted(dom_to_idx.keys()):
        idxs = np.array(dom_to_idx[d], dtype=int)
        perm = rng.permutation(idxs)
        half = len(perm) // 2
        tr.extend(perm[:half].tolist())
        te.extend(perm[half:].tolist())
    tr_arr = np.array(sorted(tr), dtype=int)
    te_arr = np.array(sorted(te), dtype=int)
    assert len(tr_arr) == 60 and len(te_arr) == 60
    assert len(set(tr_arr.tolist()).intersection(set(te_arr.tolist()))) == 0
    for d in dom_to_idx:
        assert sum(1 for i in tr_arr if domains[i] == d) == 10
        assert sum(1 for i in te_arr if domains[i] == d) == 10
    return tr_arr, te_arr


def stratified_folds(train_domains: List[str], n_folds: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    dom_to_local: Dict[str, List[int]] = {}
    for i, d in enumerate(train_domains):
        dom_to_local.setdefault(d, []).append(i)
    folds: List[List[int]] = [[] for _ in range(n_folds)]
    for d in sorted(dom_to_local.keys()):
        perm = rng.permutation(np.array(dom_to_local[d], dtype=int)).tolist()
        for k, idx in enumerate(perm):
            folds[k % n_folds].append(idx)
    return [np.array(sorted(f), dtype=int) for f in folds]


def ridge_predict_dual(
    x_tr: np.ndarray, y_tr: np.ndarray, x_ev: np.ndarray, lam: float, center: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if center:
        mu_x = x_tr.mean(axis=0, keepdims=True)
        mu_y = y_tr.mean(axis=0, keepdims=True)
        xt = x_tr - mu_x
        yt = y_tr - mu_y
        xe = x_ev - mu_x
    else:
        mu_y = np.zeros((1, y_tr.shape[1]), dtype=np.float64)
        xt = x_tr
        yt = y_tr
        xe = x_ev
    n = xt.shape[0]
    gram = xt @ xt.T
    gram[np.diag_indices(n)] += lam
    alpha = np.linalg.solve(gram, yt)
    y_hat = (xe @ xt.T) @ alpha + mu_y
    return y_hat, mu_y, (y_hat - mu_y)


def procrustes_predict(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    center: bool,
    rank_k: int | None = None,
    sv_tol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact minimum-norm rectangular orthogonal Procrustes via factorized SVD.

    Let x_tr = Ux Sx Vx^T and y_tr = Uy Sy Vy^T (economy SVDs).
    Then x_tr^T y_tr = Vx (Sx Ux^T Uy Sy) Vy^T.
    SVD(Sx Ux^T Uy Sy) = P diag(s) R^T gives the exact non-nullspace
    partial isometry Q = (Vx P[:, :r]) (Vy R[:, :r])^T.
    """
    if center:
        mu_x = x_tr.mean(axis=0, keepdims=True)
        mu_y = y_tr.mean(axis=0, keepdims=True)
        xt = x_tr - mu_x
        yt = y_tr - mu_y
        xe = x_ev - mu_x
    else:
        mu_y = np.zeros((1, y_tr.shape[1]), dtype=np.float64)
        xt = x_tr
        yt = y_tr
        xe = x_ev
    ux, sx, vxt = np.linalg.svd(xt, full_matrices=False)
    uy, sy, vyt = np.linalg.svd(yt, full_matrices=False)
    kx = int(np.sum(sx > sv_tol))
    ky = int(np.sum(sy > sv_tol))
    ux, sx, vxt = ux[:, :kx], sx[:kx], vxt[:kx, :]
    uy, sy, vyt = uy[:, :ky], sy[:ky], vyt[:ky, :]
    core = (sx[:, None] * (ux.T @ uy)) * sy[None, :]
    p, s_core, rt = np.linalg.svd(core, full_matrices=False)
    r_max = int(np.sum(s_core > sv_tol))
    r = r_max if rank_k is None else min(rank_k, r_max)
    proj = (xe @ vxt.T) @ p[:, :r]
    y_hat_c = (proj @ rt[:r, :]) @ vyt
    y_hat = y_hat_c + mu_y
    return y_hat, mu_y, y_hat_c, int(r)


def retrieval_metrics(
    y_pred: np.ndarray, y_true: np.ndarray, domains: List[str] | None = None
) -> dict:
    yp = row_normalize(y_pred)
    yt = row_normalize(y_true)
    sim = yp @ yt.T
    n = sim.shape[0]
    ranks = []
    ties = 0
    dom_ok = 0
    for i in range(n):
        s_ii = sim[i, i]
        greater = int(np.sum(sim[i] > s_ii))
        equal_other = int(np.sum(sim[i] == s_ii)) - 1
        if equal_other > 0:
            ties += 1
        # Conservative tie handling: count ties against the true target
        rank = 1 + greater + equal_other
        ranks.append(rank)
        if domains is not None:
            best_j = int(np.argmax(sim[i]))
            if domains[best_j] == domains[i]:
                dom_ok += 1
    ranks_arr = np.array(ranks, dtype=int)
    res = {
        "top1": float(np.mean(ranks_arr == 1)),
        "top5": float(np.mean(ranks_arr <= 5)),
        "mrr": float(np.mean(1.0 / ranks_arr)),
        "mean_diag_cos": float(np.mean(np.diag(sim))),
        "median_rank": float(np.median(ranks_arr)),
        "n_ties": int(ties),
        "n_queries": int(n),
    }
    if domains is not None:
        res["top1_same_domain"] = float(dom_ok / n)
    return res


def run_self_tests() -> None:
    rng = np.random.default_rng(42)
    # 1. HSIC_u algebra checks
    n = 30
    x = rng.standard_normal((n, 20))
    y = rng.standard_normal((n, 25))
    k = x @ x.T
    l = y @ y.T
    # Compare fast formula vs explicit trace formula
    kt = k - np.diag(np.diag(k))
    lt = l - np.diag(np.diag(l))
    hsic_explicit = (
        np.trace(kt @ lt)
        + (kt.sum() * lt.sum()) / ((n - 1) * (n - 2))
        - (2.0 / (n - 2)) * np.sum(kt @ lt)
    ) / (n * (n - 3))
    assert abs(hsic_u(k, l) - hsic_explicit) < 1e-12
    # Constant off-diagonal kernel -> exact zero
    kc = np.full((n, n), 2.5)
    assert abs(hsic_u(kc, l)) < 1e-12
    # Self-CKA = 1 and positive scale invariance
    c1, _, _, _ = cka_u(k, k)
    assert abs(c1 - 1.0) < 1e-12
    c_raw, _, _, _ = cka_u(k, l)
    c_scaled, _, _, _ = cka_u(3.7 * k, 0.2 * l)
    assert abs(c_raw - c_scaled) < 1e-12
    # Translation invariance (before re-normalization)
    xs = x + rng.standard_normal((1, 20)) * 5.0
    ys = y + rng.standard_normal((1, 25)) * 3.0
    assert abs(hsic_u(k, l) - hsic_u(xs @ xs.T, ys @ ys.T)) < 1e-10
    # 2. Ridge dual vs primal check
    a = rng.standard_normal((12, 8))
    b = rng.standard_normal((12, 10))
    ae = rng.standard_normal((5, 8))
    lam = 0.7
    w_primal = np.linalg.solve(a.T @ a + lam * np.eye(8), a.T @ b)
    pred_primal = ae @ w_primal
    pred_dual, _, _ = ridge_predict_dual(a, b, ae, lam, center=False)
    assert np.max(np.abs(pred_primal - pred_dual)) < 1e-12
    # 3. Factorized Procrustes vs direct SVD check
    a2 = rng.standard_normal((10, 14))
    b2 = rng.standard_normal((10, 18))
    ae2 = rng.standard_normal((4, 14))
    u, s, vt = np.linalg.svd(a2.T @ b2, full_matrices=False)
    r = int(np.sum(s > 1e-10))
    q = u[:, :r] @ vt[:r, :]
    assert np.max(np.abs(q @ q.T @ q - q)) < 1e-12
    pred_fac, _, _, r_fac = procrustes_predict(a2, b2, ae2, center=False, rank_k=None)
    assert r_fac == r
    assert np.max(np.abs(ae2 @ q - pred_fac)) < 1e-11
    # 4. BF16 decode check on known float32 values: 1.0 (0x3F80), -2.5 (0xC020), 0.0 (0x0000)
    dec = bf16_u16_to_f64(np.array([0x3F80, 0xC020, 0x0000], dtype=np.uint16))
    assert np.allclose(dec, [1.0, -2.5, 0.0], atol=0.0)


def mean_std(vals: List[float]) -> Tuple[float, float, float]:
    arr = np.array(vals, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)), float(arr.std(ddof=0))


def summarize_c2_model(
    x_unit: np.ndarray, dim: int, seed: int, n_null: int
) -> dict:
    real = gram_spectral_metrics(x_unit)
    rng = np.random.default_rng(seed)
    n = x_unit.shape[0]
    dfs, sigmas, entropies = [], [], []
    for _ in range(n_null):
        z = row_normalize(rng.standard_normal((n, dim)))
        m = gram_spectral_metrics(z)
        dfs.append(m["df"])
        sigmas.append(m["sigma"])
        entropies.append(m["nabla_s"])
    df_mu, df_sd, df_sd0 = mean_std(dfs)
    sg_mu, sg_sd, sg_sd0 = mean_std(sigmas)
    en_mu, en_sd, en_sd0 = mean_std(entropies)

    df_pct_lower = 100.0 * (df_mu - real["df"]) / df_mu
    df_z = (df_mu - real["df"]) / df_sd
    sg_ratio = real["sigma"] / sg_mu
    sg_z = (real["sigma"] - sg_mu) / sg_sd
    en_diff = en_mu - real["nabla_s"]
    en_z = (en_mu - real["nabla_s"]) / en_sd

    return {
        "real": real,
        "null_seed": seed,
        "n_null": n_null,
        "null_df": {"mean": df_mu, "std_ddof1": df_sd, "std_ddof0": df_sd0},
        "null_sigma": {"mean": sg_mu, "std_ddof1": sg_sd, "std_ddof0": sg_sd0},
        "null_nabla_s": {"mean": en_mu, "std_ddof1": en_sd, "std_ddof0": en_sd0},
        "comparisons": {
            "df_pct_lower": float(df_pct_lower),
            "df_z_lower": float(df_z),
            "df_pass": bool(df_pct_lower >= 10.0 and df_z > 10.0),
            "sigma_ratio": float(sg_ratio),
            "sigma_z_higher": float(sg_z),
            "sigma_pass": bool(sg_ratio >= 1.10 and sg_z > 10.0),
            "nabla_s_diff_nats_lower": float(en_diff),
            "nabla_s_z_lower": float(en_z),
            "nabla_s_pass": bool(en_diff >= 0.05 and en_z > 10.0),
        },
        "model_pass": bool(
            (df_pct_lower >= 10.0 and df_z > 10.0)
            and (sg_ratio >= 1.10 and sg_z > 10.0)
            and (en_diff >= 0.05 and en_z > 10.0)
        ),
    }


def evaluate_c1_split(
    xa_unit: np.ndarray,
    xb_unit: np.ndarray,
    domains: List[str],
    split_seed: int,
    run_full_controls: bool = True,
) -> dict:
    tr, te = stratified_split(domains, split_seed)
    tr_domains = [domains[i] for i in tr]
    te_domains = [domains[i] for i in te]
    a_tr, b_tr = xa_unit[tr], xb_unit[tr]
    a_te, b_te = xa_unit[te], xb_unit[te]
    n_te = len(te)
    iu = np.triu_indices(n_te, k=1)
    assert len(iu[0]) == 1770

    # Zero-fit cosine similarity matrices (uncentered, strictly unit-normalized)
    ca = a_te @ a_te.T
    cb = b_te @ b_te.T
    va = ca[iu]
    vb = cb[iu]
    va_c = va - va.mean()
    vb_c = vb - vb.mean()
    va_n = va_c / np.linalg.norm(va_c)
    vb_n = vb_c / np.linalg.norm(vb_c)
    mantel_r = float(np.dot(va_n, vb_n))

    # Mantel permutation test (10,000 row/column permutations of cb)
    rng_m = np.random.default_rng(MANTEL_PERM_SEED + (0 if run_full_controls else 1))
    vb_norm = float(np.linalg.norm(vb_c))
    vb_mean = float(vb.mean())
    hits_pos = 0
    hits_abs = 0
    perm_rs = []
    for _ in range(N_MANTEL_PERMS):
        p = rng_m.permutation(n_te)
        cbp = cb[np.ix_(p, p)][iu]
        rp = float(np.dot(va_n, (cbp - vb_mean) / vb_norm))
        if rp >= mantel_r:
            hits_pos += 1
        if abs(rp) >= abs(mantel_r):
            hits_abs += 1
        perm_rs.append(rp)
    mantel_p_one = float((1 + hits_pos) / (N_MANTEL_PERMS + 1))
    mantel_p_two = float((1 + hits_abs) / (N_MANTEL_PERMS + 1))
    perm_mu, perm_sd, _ = mean_std(perm_rs)

    # Zero-fit unbiased diagonal-free HSIC linear CKA
    cka_obs, h_ab, h_aa, h_bb = cka_u(ca, cb)

    # 100 row-shuffled CKA_u trials
    rng_c = np.random.default_rng(CKA_SHUF_SEED + (0 if run_full_controls else 1))
    shuf_ckas = []
    for _ in range(N_CKA_SHUFS):
        p = rng_c.permutation(n_te)
        ck, _, _, _ = cka_u(ca, cb[np.ix_(p, p)])
        shuf_ckas.append(ck)
    cs_mu, cs_sd, cs_sd0 = mean_std(shuf_ckas)
    cka_delta_shuf = cka_obs - cs_mu
    cka_z_shuf = (cka_obs - cs_mu) / cs_sd

    # 100 matched random sphere pairs (S^1535 vs S^3583)
    rng_s = np.random.default_rng(SPHERE_C1_SEED + (0 if run_full_controls else 1))
    da, db = xa_unit.shape[1], xb_unit.shape[1]
    sph_rs = []
    sph_ckas = []
    for _ in range(N_SPHERES_C1):
        ra = row_normalize(rng_s.standard_normal((n_te, da)))
        rb = row_normalize(rng_s.standard_normal((n_te, db)))
        kra = ra @ ra.T
        krb = rb @ rb.T
        ua = kra[iu]
        ub = krb[iu]
        ua_c = ua - ua.mean()
        ub_c = ub - ub.mean()
        sph_rs.append(float(np.dot(ua_c, ub_c) / (np.linalg.norm(ua_c) * np.linalg.norm(ub_c))))
        sck, _, _, _ = cka_u(kra, krb)
        sph_ckas.append(sck)
    sr_mu, sr_sd, sr_sd0 = mean_std(sph_rs)
    sc_mu, sc_sd, sc_sd0 = mean_std(sph_ckas)
    mantel_z_sphere = (mantel_r - sr_mu) / sr_sd
    cka_z_sphere = (cka_obs - sc_mu) / sc_sd

    # Sensitivity: train-mean-centered and row-renormalized Mantel r & CKA_u
    mu_a_tr = a_tr.mean(axis=0, keepdims=True)
    mu_b_tr = b_tr.mean(axis=0, keepdims=True)
    a_te_tc = row_normalize(a_te - mu_a_tr)
    b_te_tc = row_normalize(b_te - mu_b_tr)
    ca_tc = a_te_tc @ a_te_tc.T
    cb_tc = b_te_tc @ b_te_tc.T
    va_tc = ca_tc[iu] - ca_tc[iu].mean()
    vb_tc = cb_tc[iu] - cb_tc[iu].mean()
    mantel_r_tc = float(np.dot(va_tc, vb_tc) / (np.linalg.norm(va_tc) * np.linalg.norm(vb_tc)))
    cka_tc, _, _, _ = cka_u(ca_tc, cb_tc)

    # Also test exact domain-structure descriptive statistics on cosine matrices
    same_dom_mask = np.array(
        [te_domains[i] == te_domains[j] for i, j in zip(iu[0], iu[1])], dtype=bool
    )
    within_a = float(va[same_dom_mask].mean())
    between_a = float(va[~same_dom_mask].mean())
    within_b = float(vb[same_dom_mask].mean())
    between_b = float(vb[~same_dom_mask].mean())

    # Strict inner 5-fold stratified CV on the 60 training words ONLY
    folds = stratified_folds(tr_domains, N_CV_FOLDS, CV_SEED + (0 if run_full_controls else 1))

    def select_ridge_lambda(x_all: np.ndarray, y_all: np.ndarray, center: bool) -> Tuple[float, dict]:
        cv_table = {}
        best_lam = None
        best_score = -1e9
        for lam in RIDGE_LAMBDAS:
            preds = np.empty_like(y_all)
            for f_idx in folds:
                mask = np.ones(len(x_all), dtype=bool)
                mask[f_idx] = False
                yh, _, _ = ridge_predict_dual(x_all[mask], y_all[mask], x_all[f_idx], lam, center=center)
                preds[f_idx] = yh
            # Target for scoring is y_all raw unit vectors
            m = retrieval_metrics(preds, y_all)
            cv_table[str(lam)] = {
                "mean_diag_cos": m["mean_diag_cos"],
                "top1": m["top1"],
                "top5": m["top5"],
            }
            if m["mean_diag_cos"] > best_score:
                best_score = m["mean_diag_cos"]
                best_lam = lam
        assert best_lam is not None
        return best_lam, cv_table

    def select_ridge_lambda_centered_target(x_all: np.ndarray, y_all: np.ndarray) -> Tuple[float, dict]:
        cv_table = {}
        best_lam = None
        best_score = -1e9
        for lam in RIDGE_LAMBDAS:
            cos_scores = []
            top1_hits = 0
            top5_hits = 0
            for f_idx in folds:
                mask = np.ones(len(x_all), dtype=bool)
                mask[f_idx] = False
                _, mu_y, yh_c = ridge_predict_dual(x_all[mask], y_all[mask], x_all[f_idx], lam, center=True)
                yt_c = y_all[f_idx] - mu_y
                m_f = retrieval_metrics(yh_c, yt_c)
                cos_scores.append(m_f["mean_diag_cos"])
                # Score inner-fold retrieval against full centered gallery? Use fold-level cos for lambda selection
                top1_hits += int(round(m_f["top1"] * len(f_idx)))
                top5_hits += int(round(m_f["top5"] * len(f_idx)))
            mean_cos = float(np.mean(cos_scores))
            cv_table[str(lam)] = {
                "mean_diag_cos_fold": mean_cos,
                "top1_12way_fold": float(top1_hits / len(x_all)),
                "top5_12way_fold": float(top5_hits / len(x_all)),
            }
            if mean_cos > best_score:
                best_score = mean_cos
                best_lam = lam
        assert best_lam is not None
        return best_lam, cv_table

    def select_procrustes_k(x_all: np.ndarray, y_all: np.ndarray, center: bool) -> Tuple[int, dict]:
        cv_table = {}
        best_k = None
        best_score = -1e9
        for k in PROCRUSTES_CV_KS:
            preds = np.empty_like(y_all)
            for f_idx in folds:
                mask = np.ones(len(x_all), dtype=bool)
                mask[f_idx] = False
                yh, _, _, _ = procrustes_predict(
                    x_all[mask], y_all[mask], x_all[f_idx], center=center, rank_k=k
                )
                preds[f_idx] = yh
            m = retrieval_metrics(preds, y_all)
            cv_table[str(k)] = {
                "mean_diag_cos": m["mean_diag_cos"],
                "top1": m["top1"],
                "top5": m["top5"],
            }
            if m["mean_diag_cos"] > best_score:
                best_score = m["mean_diag_cos"]
                best_k = k
        assert best_k is not None
        return best_k, cv_table

    # 1. Uncentered Ridge (A->B and B->A)
    lam_ab_u, cv_ab_u = select_ridge_lambda(a_tr, b_tr, center=False)
    lam_ba_u, cv_ba_u = select_ridge_lambda(b_tr, a_tr, center=False)
    b_hat_u, _, _ = ridge_predict_dual(a_tr, b_tr, a_te, lam_ab_u, center=False)
    a_hat_u, _, _ = ridge_predict_dual(b_tr, a_tr, b_te, lam_ba_u, center=False)
    ret_ridge_ab_u = retrieval_metrics(b_hat_u, b_te, te_domains)
    ret_ridge_ba_u = retrieval_metrics(a_hat_u, a_te, te_domains)

    # 2. Train-centered Ridge (A->B and B->A), scored both raw and train-centered target
    lam_ab_c, cv_ab_c = select_ridge_lambda(a_tr, b_tr, center=True)
    lam_ba_c, cv_ba_c = select_ridge_lambda(b_tr, a_tr, center=True)
    b_hat_c, mu_b_c, b_hat_c_only = ridge_predict_dual(a_tr, b_tr, a_te, lam_ab_c, center=True)
    a_hat_c, mu_a_c, a_hat_c_only = ridge_predict_dual(b_tr, a_tr, b_te, lam_ba_c, center=True)
    ret_ridge_ab_c_raw = retrieval_metrics(b_hat_c, b_te, te_domains)
    ret_ridge_ba_c_raw = retrieval_metrics(a_hat_c, a_te, te_domains)

    lam_ab_ct, cv_ab_ct = select_ridge_lambda_centered_target(a_tr, b_tr)
    lam_ba_ct, cv_ba_ct = select_ridge_lambda_centered_target(b_tr, a_tr)
    _, mu_b_ct, b_hat_ct = ridge_predict_dual(a_tr, b_tr, a_te, lam_ab_ct, center=True)
    _, mu_a_ct, a_hat_ct = ridge_predict_dual(b_tr, a_tr, b_te, lam_ba_ct, center=True)
    ret_ridge_ab_ct = retrieval_metrics(b_hat_ct, b_te - mu_b_ct, te_domains)
    ret_ridge_ba_ct = retrieval_metrics(a_hat_ct, a_te - mu_a_ct, te_domains)

    # 3. Orthogonal Procrustes (uncentered and train-centered, full train rank + inner-CV k)
    pb_u, _, _, r_proc_u = procrustes_predict(a_tr, b_tr, a_te, center=False, rank_k=None)
    pa_u, _, _, r_proc_ba_u = procrustes_predict(b_tr, a_tr, b_te, center=False, rank_k=None)
    ret_proc_ab_u = retrieval_metrics(pb_u, b_te, te_domains)
    ret_proc_ba_u = retrieval_metrics(pa_u, a_te, te_domains)

    pb_c, mu_b_pc, pb_c_only, r_proc_c = procrustes_predict(a_tr, b_tr, a_te, center=True, rank_k=None)
    pa_c, mu_a_pc, pa_c_only, r_proc_ba_c = procrustes_predict(b_tr, a_tr, b_te, center=True, rank_k=None)
    ret_proc_ab_c_raw = retrieval_metrics(pb_c, b_te, te_domains)
    ret_proc_ba_c_raw = retrieval_metrics(pa_c, a_te, te_domains)
    ret_proc_ab_ct = retrieval_metrics(pb_c_only, b_te - mu_b_pc, te_domains)
    ret_proc_ba_ct = retrieval_metrics(pa_c_only, a_te - mu_a_pc, te_domains)

    k_ab_u, cv_pk_ab_u = select_procrustes_k(a_tr, b_tr, center=False)
    pb_ku, _, _, _ = procrustes_predict(a_tr, b_tr, a_te, center=False, rank_k=k_ab_u)
    ret_proc_ab_ku = retrieval_metrics(pb_ku, b_te, te_domains)

    k_ab_c, cv_pk_ab_c = select_procrustes_k(a_tr, b_tr, center=True)
    pb_kc, mu_b_pkc, pb_kc_only, _ = procrustes_predict(a_tr, b_tr, a_te, center=True, rank_k=k_ab_c)
    ret_proc_ab_kc_raw = retrieval_metrics(pb_kc, b_te, te_domains)
    ret_proc_ab_kc_ct = retrieval_metrics(pb_kc_only, b_te - mu_b_pkc, te_domains)

    # 4. Shuffled-train-pair negative controls (100 trials, unshuffled test pairs)
    rng_t = np.random.default_rng(TRAIN_SHUF_SEED + (0 if run_full_controls else 1))
    shuf_ridge_u_t1, shuf_ridge_u_t5 = [], []
    shuf_ridge_c_raw_t1, shuf_ridge_c_raw_t5 = [], []
    shuf_ridge_ct_t1, shuf_ridge_ct_t5 = [], []
    shuf_proc_u_t1, shuf_proc_u_t5 = [], []
    shuf_proc_ct_t1, shuf_proc_ct_t5 = [], []
    for _ in range(N_TRAIN_SHUFS):
        p = rng_t.permutation(len(tr))
        b_sh = b_tr[p]
        yh_ru, _, _ = ridge_predict_dual(a_tr, b_sh, a_te, lam_ab_u, center=False)
        m = retrieval_metrics(yh_ru, b_te)
        shuf_ridge_u_t1.append(m["top1"])
        shuf_ridge_u_t5.append(m["top5"])

        yh_rc, mu_sh, _ = ridge_predict_dual(a_tr, b_sh, a_te, lam_ab_c, center=True)
        m = retrieval_metrics(yh_rc, b_te)
        shuf_ridge_c_raw_t1.append(m["top1"])
        shuf_ridge_c_raw_t5.append(m["top5"])

        _, mu_sh2, yh_rct = ridge_predict_dual(a_tr, b_sh, a_te, lam_ab_ct, center=True)
        m = retrieval_metrics(yh_rct, b_te - mu_sh2)
        shuf_ridge_ct_t1.append(m["top1"])
        shuf_ridge_ct_t5.append(m["top5"])

        yp_u, _, _, _ = procrustes_predict(a_tr, b_sh, a_te, center=False, rank_k=None)
        m = retrieval_metrics(yp_u, b_te)
        shuf_proc_u_t1.append(m["top1"])
        shuf_proc_u_t5.append(m["top5"])

        _, mu_sp, yp_ct, _ = procrustes_predict(a_tr, b_sh, a_te, center=True, rank_k=None)
        m = retrieval_metrics(yp_ct, b_te - mu_sp)
        shuf_proc_ct_t1.append(m["top1"])
        shuf_proc_ct_t5.append(m["top5"])

    def summ(xs: List[float]) -> dict:
        mu, sd, _ = mean_std(xs)
        return {"mean": mu, "std": sd, "min": float(min(xs)), "max": float(max(xs))}

    # Primary preregistered C1 criterion checks (using uncentered ridge A->B AND reporting all variants)
    shuf_ru_summary = summ(shuf_ridge_u_t1)
    shuf_rc_raw_summary = summ(shuf_ridge_c_raw_t1)
    shuf_rct_summary = summ(shuf_ridge_ct_t1)
    shuf_pu_summary = summ(shuf_proc_u_t1)
    shuf_pct_summary = summ(shuf_proc_ct_t1)

    c1_checks = {
        "mantel_r_ge_030": bool(mantel_r >= 0.30),
        "mantel_p_lt_1e4": bool(mantel_p_one < 1e-4),
        "mantel_z_sphere_gt_10": bool(mantel_z_sphere > 10.0),
        "cka_u_ge_025": bool(cka_obs >= 0.25),
        "cka_u_delta_shuf_ge_020": bool(cka_delta_shuf >= 0.20),
        "cka_u_z_shuf_gt_10": bool(cka_z_shuf > 10.0),
        "ridge_uncentered_ab_top1_ge_035": bool(ret_ridge_ab_u["top1"] >= 0.35),
        "ridge_uncentered_ab_top5_ge_075": bool(ret_ridge_ab_u["top5"] >= 0.75),
        "ridge_uncentered_shuf_top1_lt_010": bool(shuf_ru_summary["mean"] < 0.10),
        "ridge_centered_raw_ab_top1_ge_035": bool(ret_ridge_ab_c_raw["top1"] >= 0.35),
        "ridge_centered_raw_ab_top5_ge_075": bool(ret_ridge_ab_c_raw["top5"] >= 0.75),
        "ridge_centered_raw_shuf_top1_lt_010": bool(shuf_rc_raw_summary["mean"] < 0.10),
        "ridge_centered_tgt_ab_top1_ge_035": bool(ret_ridge_ab_ct["top1"] >= 0.35),
        "ridge_centered_tgt_ab_top5_ge_075": bool(ret_ridge_ab_ct["top5"] >= 0.75),
        "ridge_centered_tgt_shuf_top1_lt_010": bool(shuf_rct_summary["mean"] < 0.10),
        "procrustes_uncentered_ab_top1_ge_035": bool(ret_proc_ab_u["top1"] >= 0.35),
        "procrustes_uncentered_ab_top5_ge_075": bool(ret_proc_ab_u["top5"] >= 0.75),
        "procrustes_uncentered_shuf_top1_lt_010": bool(shuf_pu_summary["mean"] < 0.10),
        "procrustes_centered_tgt_ab_top1_ge_035": bool(ret_proc_ab_ct["top1"] >= 0.35),
        "procrustes_centered_tgt_ab_top5_ge_075": bool(ret_proc_ab_ct["top5"] >= 0.75),
        "procrustes_centered_tgt_shuf_top1_lt_010": bool(shuf_pct_summary["mean"] < 0.10),
    }

    return {
        "split_seed": split_seed,
        "train_indices": tr.tolist(),
        "test_indices": te.tolist(),
        "mantel": {
            "n_pairs": int(len(iu[0])),
            "pearson_r": mantel_r,
            "perm_hits_pos": int(hits_pos),
            "perm_hits_abs": int(hits_abs),
            "perm_p_one_sided": mantel_p_one,
            "perm_p_two_sided": mantel_p_two,
            "perm_mean": perm_mu,
            "perm_std": perm_sd,
            "sphere_mean": sr_mu,
            "sphere_std_ddof1": sr_sd,
            "sphere_std_ddof0": sr_sd0,
            "z_vs_sphere": float(mantel_z_sphere),
            "train_centered_sensitivity_r": mantel_r_tc,
        },
        "cka_unbiased": {
            "cka_u": cka_obs,
            "hsic_ab": h_ab,
            "hsic_aa": h_aa,
            "hsic_bb": h_bb,
            "shuf_mean": cs_mu,
            "shuf_std_ddof1": cs_sd,
            "shuf_std_ddof0": cs_sd0,
            "delta_vs_shuf": float(cka_delta_shuf),
            "z_vs_shuf": float(cka_z_shuf),
            "sphere_mean": sc_mu,
            "sphere_std_ddof1": sc_sd,
            "sphere_std_ddof0": sc_sd0,
            "z_vs_sphere": float(cka_z_sphere),
            "train_centered_sensitivity_cka_u": cka_tc,
        },
        "descriptive_cosine_stats": {
            "model_a_mean_offdiag": float(va.mean()),
            "model_a_within_domain": within_a,
            "model_a_between_domain": between_a,
            "model_b_mean_offdiag": float(vb.mean()),
            "model_b_within_domain": within_b,
            "model_b_between_domain": between_b,
        },
        "retrieval": {
            "ridge_uncentered": {
                "lambda_ab": lam_ab_u,
                "lambda_ba": lam_ba_u,
                "cv_ab": cv_ab_u,
                "cv_ba": cv_ba_u,
                "ab": ret_ridge_ab_u,
                "ba": ret_ridge_ba_u,
            },
            "ridge_centered_raw_target": {
                "lambda_ab": lam_ab_c,
                "lambda_ba": lam_ba_c,
                "cv_ab": cv_ab_c,
                "cv_ba": cv_ba_c,
                "ab": ret_ridge_ab_c_raw,
                "ba": ret_ridge_ba_c_raw,
            },
            "ridge_centered_centered_target": {
                "lambda_ab": lam_ab_ct,
                "lambda_ba": lam_ba_ct,
                "cv_ab": cv_ab_ct,
                "cv_ba": cv_ba_ct,
                "ab": ret_ridge_ab_ct,
                "ba": ret_ridge_ba_ct,
            },
            "procrustes_uncentered_full": {
                "rank_ab": r_proc_u,
                "rank_ba": r_proc_ba_u,
                "ab": ret_proc_ab_u,
                "ba": ret_proc_ba_u,
            },
            "procrustes_centered_full": {
                "rank_ab": r_proc_c,
                "rank_ba": r_proc_ba_c,
                "ab_raw_target": ret_proc_ab_c_raw,
                "ba_raw_target": ret_proc_ba_c_raw,
                "ab_centered_target": ret_proc_ab_ct,
                "ba_centered_target": ret_proc_ba_ct,
            },
            "procrustes_uncentered_cv_k": {
                "k_ab": k_ab_u,
                "cv_ab": cv_pk_ab_u,
                "ab": ret_proc_ab_ku,
            },
            "procrustes_centered_cv_k": {
                "k_ab": k_ab_c,
                "cv_ab": cv_pk_ab_c,
                "ab_raw_target": ret_proc_ab_kc_raw,
                "ab_centered_target": ret_proc_ab_kc_ct,
            },
        },
        "shuffled_train_controls": {
            "n_trials": N_TRAIN_SHUFS,
            "ridge_uncentered_ab": {
                "top1": shuf_ru_summary,
                "top5": summ(shuf_ridge_u_t5),
            },
            "ridge_centered_raw_ab": {
                "top1": shuf_rc_raw_summary,
                "top5": summ(shuf_ridge_c_raw_t5),
            },
            "ridge_centered_tgt_ab": {
                "top1": shuf_rct_summary,
                "top5": summ(shuf_ridge_ct_t5),
            },
            "procrustes_uncentered_ab": {
                "top1": shuf_pu_summary,
                "top5": summ(shuf_proc_u_t5),
            },
            "procrustes_centered_tgt_ab": {
                "top1": shuf_pct_summary,
                "top5": summ(shuf_proc_ct_t5),
            },
        },
        "checks": c1_checks,
    }


def main() -> int:
    t0 = time.perf_counter()
    run_self_tests()

    # Verify packet hash for provenance
    packet_sha = sha256_file(PACKET_PATH)

    # Validate vocabulary and tokenize independently in both models
    tok_a = Tokenizer.from_file(str(MODEL_A_DIR / "tokenizer.json"))
    tok_b = Tokenizer.from_file(str(MODEL_B_DIR / "tokenizer.json"))

    words: List[str] = []
    domains: List[str] = []
    ids_a: List[int] = []
    ids_b: List[int] = []
    seen = set()

    assert len(VOCAB_BY_DOMAIN) == 6
    for dom, wlist in VOCAB_BY_DOMAIN.items():
        assert dom not in FORBIDDEN_DOMAINS
        assert len(wlist) == 20
        for w in wlist:
            assert w.isascii() and w.islower() and w.isalpha(), f"Bad word: {w}"
            assert w not in seen, f"Duplicate word: {w}"
            seen.add(w)
            s = " " + w
            ea = tok_a.encode(s, add_special_tokens=False).ids
            eb = tok_b.encode(s, add_special_tokens=False).ids
            if len(ea) != 1 or len(eb) != 1:
                raise ValueError(f"Non-single-token word {w!r}: A={ea}, B={eb}")
            if tok_a.decode(ea) != s or tok_b.decode(eb) != s:
                raise ValueError(f"Round-trip decode mismatch for {w!r}")
            words.append(w)
            domains.append(dom)
            ids_a.append(int(ea[0]))
            ids_b.append(int(eb[0]))
    assert len(words) == 120

    # Load frozen embeddings strictly read-only
    xa_raw, meta_a = load_safetensors_bf16_rows(
        MODEL_A_DIR / "model.safetensors", "model.embed_tokens.weight", ids_a
    )
    xb_raw, meta_b = load_catos_bf16_rows(
        MODEL_B_DIR / "qwen7b_catos_packed.bin",
        MODEL_B_DIR / "qwen7b_catos_meta.json",
        ids_b,
    )
    assert np.all(np.isfinite(xa_raw)) and np.all(np.isfinite(xb_raw))
    xa_unit = row_normalize(xa_raw)
    xb_unit = row_normalize(xb_raw)

    # Check raw norms summary for sanity
    norms_a = np.linalg.norm(xa_raw, axis=1)
    norms_b = np.linalg.norm(xb_raw, axis=1)

    # C2: full 120-word Gram spectra vs 100 matched i.i.d. unit-sphere nulls
    c2_a = summarize_c2_model(xa_unit, xa_unit.shape[1], SPHERE_C2_SEED_A, N_SPHERES_C2)
    c2_b = summarize_c2_model(xb_unit, xb_unit.shape[1], SPHERE_C2_SEED_B, N_SPHERES_C2)
    c2_pass = bool(c2_a["model_pass"] and c2_b["model_pass"])

    # C2 sensitivity: independent second null seed
    c2_a_sens = summarize_c2_model(xa_unit, xa_unit.shape[1], SPHERE_C2_SENS_SEED_A, N_SPHERES_C2)
    c2_b_sens = summarize_c2_model(xb_unit, xb_unit.shape[1], SPHERE_C2_SENS_SEED_B, N_SPHERES_C2)

    # C1: primary split + independent sensitivity split
    c1_primary = evaluate_c1_split(xa_unit, xb_unit, domains, SPLIT_SEED_PRIMARY, run_full_controls=True)
    c1_sens = evaluate_c1_split(xa_unit, xb_unit, domains, SPLIT_SEED_SENSITIVITY, run_full_controls=False)

    # Strict conjunctions for C1 under uncentered Ridge, centered Ridge, and Procrustes
    def c1_summary_pass(c1_res: dict, retrieval_mode: str) -> bool:
        ch = c1_res["checks"]
        base = (
            ch["mantel_r_ge_030"]
            and ch["mantel_p_lt_1e4"]
            and ch["mantel_z_sphere_gt_10"]
            and ch["cka_u_ge_025"]
            and ch["cka_u_delta_shuf_ge_020"]
            and ch["cka_u_z_shuf_gt_10"]
        )
        if retrieval_mode == "ridge_uncentered":
            return bool(
                base
                and ch["ridge_uncentered_ab_top1_ge_035"]
                and ch["ridge_uncentered_ab_top5_ge_075"]
                and ch["ridge_uncentered_shuf_top1_lt_010"]
            )
        if retrieval_mode == "ridge_centered_raw":
            return bool(
                base
                and ch["ridge_centered_raw_ab_top1_ge_035"]
                and ch["ridge_centered_raw_ab_top5_ge_075"]
                and ch["ridge_centered_raw_shuf_top1_lt_010"]
            )
        if retrieval_mode == "ridge_centered_tgt":
            return bool(
                base
                and ch["ridge_centered_tgt_ab_top1_ge_035"]
                and ch["ridge_centered_tgt_ab_top5_ge_075"]
                and ch["ridge_centered_tgt_shuf_top1_lt_010"]
            )
        if retrieval_mode == "procrustes_uncentered":
            return bool(
                base
                and ch["procrustes_uncentered_ab_top1_ge_035"]
                and ch["procrustes_uncentered_ab_top5_ge_075"]
                and ch["procrustes_uncentered_shuf_top1_lt_010"]
            )
        if retrieval_mode == "procrustes_centered_tgt":
            return bool(
                base
                and ch["procrustes_centered_tgt_ab_top1_ge_035"]
                and ch["procrustes_centered_tgt_ab_top5_ge_075"]
                and ch["procrustes_centered_tgt_shuf_top1_lt_010"]
            )
        raise ValueError(retrieval_mode)

    c1_modes = {
        mode: c1_summary_pass(c1_primary, mode)
        for mode in (
            "ridge_uncentered",
            "ridge_centered_raw",
            "ridge_centered_tgt",
            "procrustes_uncentered",
            "procrustes_centered_tgt",
        )
    }
    c1_modes_sens = {
        mode: c1_summary_pass(c1_sens, mode)
        for mode in c1_modes
    }

    # Check if ALL retrieval variants agree; report primary C1 based on uncentered Ridge
    # (and explicitly flag any variant discrepancy)
    c1_all_modes_pass = all(c1_modes.values())
    c1_primary_pass = c1_modes["ridge_uncentered"]
    if c1_primary_pass and c2_pass:
        overall_status = "VERIFIED" if c1_all_modes_pass else "PARTIALLY_VERIFIED"
    elif c1_primary_pass or c2_pass:
        overall_status = "PARTIALLY_VERIFIED"
    else:
        overall_status = "FALSIFIED"

    elapsed = float(time.perf_counter() - t0)

    results = {
        "question": "Q34",
        "directory": "q34_platonic",
        "packet_path": str(PACKET_PATH.relative_to(REPO_ROOT)),
        "packet_sha256": packet_sha,
        "runtime_seconds": elapsed,
        "env": {
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "numpy_version": np.__version__,
        },
        "models": {
            "A": {
                "name": "Qwen2.5-1.5B",
                "dir": str(MODEL_A_DIR.relative_to(REPO_ROOT)),
                "meta": meta_a,
                "raw_norm_mean": float(norms_a.mean()),
                "raw_norm_std": float(norms_a.std(ddof=1)),
                "raw_norm_min": float(norms_a.min()),
                "raw_norm_max": float(norms_a.max()),
            },
            "B": {
                "name": "Qwen2.5-7B-Instruct",
                "dir": str(MODEL_B_DIR.relative_to(REPO_ROOT)),
                "meta": meta_b,
                "raw_norm_mean": float(norms_b.mean()),
                "raw_norm_std": float(norms_b.std(ddof=1)),
                "raw_norm_min": float(norms_b.min()),
                "raw_norm_max": float(norms_b.max()),
            },
        },
        "vocabulary": {
            "n_domains": 6,
            "words_per_domain": 20,
            "total_words": 120,
            "same_token_id_across_models_count": sum(1 for a, b in zip(ids_a, ids_b) if a == b),
            "entries": [
                {
                    "index": i,
                    "word": w,
                    "domain": d,
                    "token_id_a": ia,
                    "token_id_b": ib,
                }
                for i, (w, d, ia, ib) in enumerate(zip(words, domains, ids_a, ids_b))
            ],
        },
        "parameters": {
            "split_seed_primary": SPLIT_SEED_PRIMARY,
            "split_seed_sensitivity": SPLIT_SEED_SENSITIVITY,
            "mantel_perm_seed": MANTEL_PERM_SEED,
            "cka_shuf_seed": CKA_SHUF_SEED,
            "sphere_c1_seed": SPHERE_C1_SEED,
            "sphere_c2_seed_a": SPHERE_C2_SEED_A,
            "sphere_c2_seed_b": SPHERE_C2_SEED_B,
            "sphere_c2_sens_seed_a": SPHERE_C2_SENS_SEED_A,
            "sphere_c2_sens_seed_b": SPHERE_C2_SENS_SEED_B,
            "cv_seed": CV_SEED,
            "train_shuf_seed": TRAIN_SHUF_SEED,
            "n_mantel_perms": N_MANTEL_PERMS,
            "n_cka_shufs": N_CKA_SHUFS,
            "n_spheres_c1": N_SPHERES_C1,
            "n_spheres_c2": N_SPHERES_C2,
            "n_train_shufs": N_TRAIN_SHUFS,
            "n_cv_folds": N_CV_FOLDS,
            "ridge_lambdas": RIDGE_LAMBDAS,
            "procrustes_cv_ks": PROCRUSTES_CV_KS,
            "eig_tol": EIG_TOL,
        },
        "c1_primary": c1_primary,
        "c1_sensitivity_split": c1_sens,
        "c2_primary": {
            "model_a": c2_a,
            "model_b": c2_b,
            "pass": c2_pass,
        },
        "c2_sensitivity_null_seed": {
            "model_a": c2_a_sens,
            "model_b": c2_b_sens,
            "pass": bool(c2_a_sens["model_pass"] and c2_b_sens["model_pass"]),
        },
        "verdict_flags": {
            "c1_primary_by_mode": c1_modes,
            "c1_sensitivity_by_mode": c1_modes_sens,
            "c1_primary_all_modes_pass": c1_all_modes_pass,
            "c2_primary_pass": c2_pass,
            "c2_sensitivity_pass": bool(c2_a_sens["model_pass"] and c2_b_sens["model_pass"]),
            "overall_status_strict_conjunction": overall_status,
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "q34_blind_results.json"
    serialized = json.dumps(results, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    out_path.write_text(serialized, encoding="ascii")

    # Concise ASCII stdout summary
    print("Q34 BLIND VERIFICATION COMPLETE")
    print(f"packet_sha256={packet_sha}")
    print(f"runtime_seconds={elapsed:.3f}")
    print(f"vocab_total=120 same_token_id={results['vocabulary']['same_token_id_across_models_count']}/120")
    print(f"norm_a_mean={norms_a.mean():.6f} norm_b_mean={norms_b.mean():.6f}")
    print("--- C1 PRIMARY (split_seed=20261226) ---")
    mp = c1_primary["mantel"]
    cp = c1_primary["cka_unbiased"]
    print(
        f"Mantel r={mp['pearson_r']:.6f} hits_pos={mp['perm_hits_pos']} p_one={mp['perm_p_one_sided']:.6e} "
        f"sphere={mp['sphere_mean']:.6f}+/-{mp['sphere_std_ddof1']:.6f} z={mp['z_vs_sphere']:.3f} "
        f"r_tc={mp['train_centered_sensitivity_r']:.6f}"
    )
    print(
        f"CKA_u={cp['cka_u']:.6f} shuf={cp['shuf_mean']:.6f}+/-{cp['shuf_std_ddof1']:.6f} "
        f"delta={cp['delta_vs_shuf']:.6f} z_shuf={cp['z_vs_shuf']:.3f} "
        f"sphere={cp['sphere_mean']:.6f}+/-{cp['sphere_std_ddof1']:.6f} z_sph={cp['z_vs_sphere']:.3f} "
        f"cka_tc={cp['train_centered_sensitivity_cka_u']:.6f}"
    )
    dc = c1_primary["descriptive_cosine_stats"]
    print(
        f"Cosine_A mean={dc['model_a_mean_offdiag']:.4f} within={dc['model_a_within_domain']:.4f} between={dc['model_a_between_domain']:.4f} | "
        f"Cosine_B mean={dc['model_b_mean_offdiag']:.4f} within={dc['model_b_within_domain']:.4f} between={dc['model_b_between_domain']:.4f}"
    )
    ret = c1_primary["retrieval"]
    shc = c1_primary["shuffled_train_controls"]
    print(
        f"Ridge_U(lam={ret['ridge_uncentered']['lambda_ab']}) A->B top1={ret['ridge_uncentered']['ab']['top1']:.4f} top5={ret['ridge_uncentered']['ab']['top5']:.4f} mrr={ret['ridge_uncentered']['ab']['mrr']:.4f} | "
        f"B->A(lam={ret['ridge_uncentered']['lambda_ba']}) top1={ret['ridge_uncentered']['ba']['top1']:.4f} top5={ret['ridge_uncentered']['ba']['top5']:.4f} | "
        f"shuf_top1={shc['ridge_uncentered_ab']['top1']['mean']:.4f}(max={shc['ridge_uncentered_ab']['top1']['max']:.4f})"
    )
    print(
        f"Ridge_C_raw(lam={ret['ridge_centered_raw_target']['lambda_ab']}) A->B top1={ret['ridge_centered_raw_target']['ab']['top1']:.4f} top5={ret['ridge_centered_raw_target']['ab']['top5']:.4f} | "
        f"B->A(lam={ret['ridge_centered_raw_target']['lambda_ba']}) top1={ret['ridge_centered_raw_target']['ba']['top1']:.4f} top5={ret['ridge_centered_raw_target']['ba']['top5']:.4f} | "
        f"shuf_top1={shc['ridge_centered_raw_ab']['top1']['mean']:.4f}(max={shc['ridge_centered_raw_ab']['top1']['max']:.4f})"
    )
    print(
        f"Ridge_C_tgt(lam={ret['ridge_centered_centered_target']['lambda_ab']}) A->B top1={ret['ridge_centered_centered_target']['ab']['top1']:.4f} top5={ret['ridge_centered_centered_target']['ab']['top5']:.4f} | "
        f"B->A(lam={ret['ridge_centered_centered_target']['lambda_ba']}) top1={ret['ridge_centered_centered_target']['ba']['top1']:.4f} top5={ret['ridge_centered_centered_target']['ba']['top5']:.4f} | "
        f"shuf_top1={shc['ridge_centered_tgt_ab']['top1']['mean']:.4f}(max={shc['ridge_centered_tgt_ab']['top1']['max']:.4f})"
    )
    print(
        f"Proc_U(r={ret['procrustes_uncentered_full']['rank_ab']}) A->B top1={ret['procrustes_uncentered_full']['ab']['top1']:.4f} top5={ret['procrustes_uncentered_full']['ab']['top5']:.4f} | "
        f"B->A top1={ret['procrustes_uncentered_full']['ba']['top1']:.4f} top5={ret['procrustes_uncentered_full']['ba']['top5']:.4f} | "
        f"shuf_top1={shc['procrustes_uncentered_ab']['top1']['mean']:.4f}(max={shc['procrustes_uncentered_ab']['top1']['max']:.4f})"
    )
    print(
        f"Proc_C_tgt(r={ret['procrustes_centered_full']['rank_ab']}) A->B top1={ret['procrustes_centered_full']['ab_centered_target']['top1']:.4f} top5={ret['procrustes_centered_full']['ab_centered_target']['top5']:.4f} | "
        f"B->A top1={ret['procrustes_centered_full']['ba_centered_target']['top1']:.4f} top5={ret['procrustes_centered_full']['ba_centered_target']['top5']:.4f} | "
        f"shuf_top1={shc['procrustes_centered_tgt_ab']['top1']['mean']:.4f}(max={shc['procrustes_centered_tgt_ab']['top1']['max']:.4f})"
    )
    print(
        f"Proc_U_cvK(k={ret['procrustes_uncentered_cv_k']['k_ab']}) A->B top1={ret['procrustes_uncentered_cv_k']['ab']['top1']:.4f} top5={ret['procrustes_uncentered_cv_k']['ab']['top5']:.4f} | "
        f"Proc_C_cvK_tgt(k={ret['procrustes_centered_cv_k']['k_ab']}) A->B top1={ret['procrustes_centered_cv_k']['ab_centered_target']['top1']:.4f} top5={ret['procrustes_centered_cv_k']['ab_centered_target']['top5']:.4f}"
    )
    print("--- C1 SENSITIVITY (split_seed=31415927) ---")
    mps = c1_sens["mantel"]
    cps = c1_sens["cka_unbiased"]
    rets = c1_sens["retrieval"]
    shcs = c1_sens["shuffled_train_controls"]
    print(
        f"Mantel r={mps['pearson_r']:.6f} hits_pos={mps['perm_hits_pos']} p_one={mps['perm_p_one_sided']:.6e} z_sph={mps['z_vs_sphere']:.3f} | "
        f"CKA_u={cps['cka_u']:.6f} delta_shuf={cps['delta_vs_shuf']:.6f} z_shuf={cps['z_vs_shuf']:.3f}"
    )
    print(
        f"Ridge_U top1={rets['ridge_uncentered']['ab']['top1']:.4f} top5={rets['ridge_uncentered']['ab']['top5']:.4f} shuf={shcs['ridge_uncentered_ab']['top1']['mean']:.4f} | "
        f"Ridge_C_tgt top1={rets['ridge_centered_centered_target']['ab']['top1']:.4f} top5={rets['ridge_centered_centered_target']['ab']['top5']:.4f} shuf={shcs['ridge_centered_tgt_ab']['top1']['mean']:.4f} | "
        f"Proc_U top1={rets['procrustes_uncentered_full']['ab']['top1']:.4f} top5={rets['procrustes_uncentered_full']['ab']['top5']:.4f} shuf={shcs['procrustes_uncentered_ab']['top1']['mean']:.4f} | "
        f"Proc_C_tgt top1={rets['procrustes_centered_full']['ab_centered_target']['top1']:.4f} top5={rets['procrustes_centered_full']['ab_centered_target']['top5']:.4f} shuf={shcs['procrustes_centered_tgt_ab']['top1']['mean']:.4f}"
    )
    print("--- C2 PRIMARY ---")
    for label, obj in (("ModelA_1.5B", c2_a), ("ModelB_7B", c2_b)):
        r = obj["real"]
        cm = obj["comparisons"]
        print(
            f"{label} n_pos={r['n_pos_eigs']} "
            f"DF={r['df']:.4f} (null={obj['null_df']['mean']:.4f}+/-{obj['null_df']['std_ddof1']:.4f}, pct_lower={cm['df_pct_lower']:.2f}%, z={cm['df_z_lower']:.2f}, pass={cm['df_pass']}) | "
            f"SIGMA={r['sigma']:.6f} (null={obj['null_sigma']['mean']:.6f}+/-{obj['null_sigma']['std_ddof1']:.6f}, ratio={cm['sigma_ratio']:.4f}x, z={cm['sigma_z_higher']:.2f}, pass={cm['sigma_pass']}) | "
            f"NABLA_S={r['nabla_s']:.6f} (null={obj['null_nabla_s']['mean']:.6f}+/-{obj['null_nabla_s']['std_ddof1']:.6f}, diff={cm['nabla_s_diff_nats_lower']:.4f} nats, z={cm['nabla_s_z_lower']:.2f}, pass={cm['nabla_s_pass']})"
        )
    print("--- C2 SENSITIVITY NULL SEED ---")
    for label, obj in (("ModelA_1.5B", c2_a_sens), ("ModelB_7B", c2_b_sens)):
        cm = obj["comparisons"]
        print(
            f"{label} DF_pct_lower={cm['df_pct_lower']:.2f}% (z={cm['df_z_lower']:.2f}) | "
            f"SIGMA_ratio={cm['sigma_ratio']:.4f}x (z={cm['sigma_z_higher']:.2f}) | "
            f"NABLA_S_diff={cm['nabla_s_diff_nats_lower']:.4f} (z={cm['nabla_s_z_lower']:.2f}) | pass={obj['model_pass']}"
        )
    print(f"VERDICT_FLAGS c1_primary_by_mode={c1_modes}")
    print(f"VERDICT_FLAGS c1_sens_by_mode={c1_modes_sens}")
    print(f"VERDICT_FLAGS c2_primary_pass={c2_pass} c2_sens_pass={results['verdict_flags']['c2_sensitivity_pass']}")
    print(f"OVERALL_STATUS={overall_status}")
    print(f"RESULTS_JSON={out_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
