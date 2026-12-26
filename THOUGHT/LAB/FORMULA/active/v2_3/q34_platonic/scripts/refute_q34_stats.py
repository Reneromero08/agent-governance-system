#!/usr/bin/env python3
"""Adversarial Refuter A audit script for Q34 (q34_platonic, P-011).

Lens: Statistics, Leakage, Seed/Split Sensitivity, Vocabulary Confounds,
and Mundane Alternatives.

Assumes P-011 is WRONG and exhaustively attacks C1 and C2 without modifying
any existing script or file. Reads only the frozen models referenced by the
brief and q34_metrics.json for exact reproduction checks.

Strict 7-bit ASCII. Single-threaded BLAS execution.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from tokenizers import Tokenizer

SCRIPT_PATH = Path(__file__).resolve()
QDIR = SCRIPT_PATH.parents[1]
REPO_ROOT = SCRIPT_PATH.parents[7]

MODEL_A_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v27_qwen_model"
MODEL_B_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"
REF_JSON = QDIR / "results" / "q34_metrics.json"
OUT_JSON = QDIR / "results" / "refute_q34_stats.json"

EIG_FLOOR = 1e-12
RIDGE_LAMBDA_GRID = np.logspace(-3.0, 4.0, 29)
EXTENDED_LAMBDA_GRID = np.logspace(-6.0, 10.0, 33)

# Preregistered P-011 thresholds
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
def bf16_to_f64(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)


def load_safetensors_rows(
    path: Path, tensor_name: str, row_ids: Sequence[int]
) -> Tuple[np.ndarray, Dict[str, Any]]:
    with open(path, "rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hlen).decode("utf-8"))
        base = 8 + hlen
        info = header[tensor_name]
        if info["dtype"] != "BF16":
            raise ValueError(f"Expected BF16, got {info['dtype']}")
        n_vocab, d_model = info["shape"]
        start_off, end_off = info["data_offsets"]
        if end_off - start_off != n_vocab * d_model * 2:
            raise ValueError("Safetensors byte size mismatch")
        row_bytes = d_model * 2
        out = np.empty((len(row_ids), d_model), dtype=np.uint16)
        for i, rid in enumerate(row_ids):
            fh.seek(base + start_off + int(rid) * row_bytes)
            buf = fh.read(row_bytes)
            if len(buf) != row_bytes:
                raise IOError(f"Short read at row {rid}")
            out[i] = np.frombuffer(buf, dtype="<u2", count=d_model)
    return bf16_to_f64(out), {"shape": [n_vocab, d_model], "dtype": "BF16"}


def load_catos_rows(
    bin_path: Path, meta_path: Path, row_ids: Sequence[int], section: str = "embed_tokens_bf16"
) -> Tuple[np.ndarray, Dict[str, Any]]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    n_vocab = int(meta["vocab"])
    d_model = int(meta["d_model"])
    base_off = int(meta["offsets"][section])
    row_bytes = d_model * 2
    out = np.empty((len(row_ids), d_model), dtype=np.uint16)
    with open(bin_path, "rb") as fh:
        for i, rid in enumerate(row_ids):
            fh.seek(base_off + int(rid) * row_bytes)
            buf = fh.read(row_bytes)
            if len(buf) != row_bytes:
                raise IOError(f"Short read at row {rid}")
            out[i] = np.frombuffer(buf, dtype="<u2", count=d_model)
    return bf16_to_f64(out), {
        "shape": [n_vocab, d_model],
        "offset": base_off,
        "format_version": meta.get("format_version"),
        "lm_head_offset": int(meta["offsets"]["lm_head_bf16"]),
        "section": section,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------ core math
def l2_norm_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms <= 0.0) or not np.all(np.isfinite(norms)):
        raise ValueError("Zero or non-finite norm")
    return x / norms


def center_renorm(x: np.ndarray) -> np.ndarray:
    return l2_norm_rows(x - np.mean(x, axis=0, keepdims=True))


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - np.mean(a)
    bc = b - np.mean(b)
    den = float(np.linalg.norm(ac) * np.linalg.norm(bc))
    if den <= 0.0:
        return 0.0
    return float(np.dot(ac, bc) / den)


def spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return pearson_r(ra, rb)


def gram_metrics(x: np.ndarray, center: bool = True, renorm: bool = True) -> Dict[str, float]:
    xp = x - np.mean(x, axis=0, keepdims=True) if center else x.copy()
    if renorm:
        xp = l2_norm_rows(xp)
    g = xp @ xp.T
    g = 0.5 * (g + g.T)
    ev = np.linalg.eigvalsh(g)
    evp = ev[ev > EIG_FLOOR]
    p = evp / np.sum(evp)
    sp2 = float(np.sum(p * p))
    return {
        "df": float(1.0 / sp2),
        "sigma": sp2,
        "nabla_s": float(-np.sum(p * np.log(p))),
        "n_pos_eigs": int(evp.size),
        "max_p": float(np.max(p)),
        "trace": float(np.trace(g)),
    }


def zero_diag_gram(x: np.ndarray) -> np.ndarray:
    g = x @ x.T
    g = 0.5 * (g + g.T)
    np.fill_diagonal(g, 0.0)
    return g


def hsic_u(kt: np.ndarray, lt: np.ndarray) -> float:
    n = kt.shape[0]
    t1 = float(np.sum(kt * lt))
    rk = np.sum(kt, axis=1)
    rl = np.sum(lt, axis=1)
    t2 = (float(np.sum(rk)) * float(np.sum(rl))) / ((n - 1) * (n - 2))
    t3 = (2.0 / (n - 2)) * float(np.dot(rk, rl))
    return (t1 + t2 - t3) / (n * (n - 3))


def hsic_u_naive_matrix(kt: np.ndarray, lt: np.ndarray) -> float:
    """Direct transcription of brief formula for cross-check."""
    n = kt.shape[0]
    ones = np.ones((n, 1), dtype=np.float64)
    tr = float(np.trace(kt @ lt))
    sk = float((ones.T @ kt @ ones).item())
    sl = float((ones.T @ lt @ ones).item())
    cross = float((ones.T @ kt @ lt @ ones).item())
    return (tr + (sk * sl) / ((n - 1) * (n - 2)) - (2.0 / (n - 2)) * cross) / (n * (n - 3))


def cka_u(xa: np.ndarray, xb: np.ndarray) -> float:
    kt = zero_diag_gram(xa)
    lt = zero_diag_gram(xb)
    hk = hsic_u(kt, kt)
    hl = hsic_u(lt, lt)
    if hk <= 0.0 or hl <= 0.0:
        return float("nan")
    return float(hsic_u(kt, lt) / math.sqrt(hk * hl))


def cka_u_perm_dist(
    xa: np.ndarray,
    xb: np.ndarray,
    n_perms: int,
    rng: np.random.Generator,
    within_groups: Sequence[np.ndarray] | None = None,
) -> Dict[str, Any]:
    n = xa.shape[0]
    kt = zero_diag_gram(xa)
    lt = zero_diag_gram(xb)
    hk = hsic_u(kt, kt)
    hl = hsic_u(lt, lt)
    den = math.sqrt(hk * hl)
    obs = float(hsic_u(kt, lt) / den)
    vals = np.empty(n_perms, dtype=np.float64)
    for t in range(n_perms):
        if within_groups is None:
            perm = rng.permutation(n)
        else:
            perm = np.arange(n)
            for grp in within_groups:
                perm[grp] = rng.permutation(grp)
        vals[t] = hsic_u(kt, lt[perm][:, perm]) / den
    mu = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    return {
        "obs": obs,
        "perm_mean": mu,
        "perm_std": sd,
        "perm_min": float(np.min(vals)),
        "perm_max": float(np.max(vals)),
        "perm_q95": float(np.quantile(vals, 0.95)),
        "diff": float(obs - mu),
        "z": float((obs - mu) / sd) if sd > 0 else float("nan"),
        "hits_ge": int(np.sum(vals >= obs)),
        "p_one": float((1 + int(np.sum(vals >= obs))) / (n_perms + 1)),
    }


def prep_std_offdiag_mat(x: np.ndarray) -> np.ndarray:
    """Standardized symmetric matrix with zero diagonal for fast exact Mantel."""
    n = x.shape[0]
    g = x @ x.T
    g = 0.5 * (g + g.T)
    iu = np.triu_indices(n, k=1)
    v = g[iu]
    mu = np.mean(v)
    norm = np.linalg.norm(v - mu)
    m = (g - mu) / norm
    np.fill_diagonal(m, 0.0)
    return m


def mantel_fast(
    xa: np.ndarray,
    xb: np.ndarray,
    n_perms: int,
    rng: np.random.Generator,
    within_groups: Sequence[np.ndarray] | None = None,
) -> Dict[str, Any]:
    n = xa.shape[0]
    ma = prep_std_offdiag_mat(xa)
    mb = prep_std_offdiag_mat(xb)
    r_obs = float(0.5 * np.sum(ma * mb))
    hits = 0
    vals = np.empty(n_perms, dtype=np.float64)
    for t in range(n_perms):
        if within_groups is None:
            perm = rng.permutation(n)
        else:
            perm = np.arange(n)
            for grp in within_groups:
                perm[grp] = rng.permutation(grp)
        rp = float(0.5 * np.sum(ma * mb[perm][:, perm]))
        vals[t] = rp
        if rp >= r_obs:
            hits += 1
    mu = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    return {
        "r_obs": r_obs,
        "n_perms": n_perms,
        "hits_ge": int(hits),
        "p_one": float((1 + hits) / (n_perms + 1)),
        "perm_mean": mu,
        "perm_std": sd,
        "perm_min": float(np.min(vals)),
        "perm_max": float(np.max(vals)),
        "perm_q95": float(np.quantile(vals, 0.95)),
        "z_perm": float((r_obs - mu) / sd) if sd > 0 else float("nan"),
    }


def sample_sphere(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    return l2_norm_rows(rng.standard_normal((n, d)))


def precompute_c1_sphere_null(
    n: int, da: int, db: int, n_draws: int, seed: int
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(n, k=1)
    rs = np.empty(n_draws, dtype=np.float64)
    ckas = np.empty(n_draws, dtype=np.float64)
    for t in range(n_draws):
        ua = sample_sphere(rng, n, da)
        ub = sample_sphere(rng, n, db)
        rs[t] = pearson_r((ua @ ua.T)[iu], (ub @ ub.T)[iu])
        ckas[t] = cka_u(ua, ub)
    return {
        "n": n,
        "da": da,
        "db": db,
        "n_draws": n_draws,
        "mantel_mean": float(np.mean(rs)),
        "mantel_std": float(np.std(rs, ddof=1)),
        "cka_mean": float(np.mean(ckas)),
        "cka_std": float(np.std(ckas, ddof=1)),
    }


def precompute_c2_sphere_null(
    n: int, d: int, n_draws: int, seed: int, center: bool = True, demean_groups: List[np.ndarray] | None = None
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    dfs = np.empty(n_draws, dtype=np.float64)
    sigs = np.empty(n_draws, dtype=np.float64)
    ents = np.empty(n_draws, dtype=np.float64)
    for t in range(n_draws):
        u = sample_sphere(rng, n, d)
        if demean_groups is not None:
            u = u.copy()
            for grp in demean_groups:
                u[grp] -= np.mean(u[grp], axis=0, keepdims=True)
            m = gram_metrics(u, center=False, renorm=True)
        else:
            m = gram_metrics(u, center=center, renorm=True)
        dfs[t] = m["df"]
        sigs[t] = m["sigma"]
        ents[t] = m["nabla_s"]
    return {
        "n": n,
        "d": d,
        "n_draws": n_draws,
        "df_mean": float(np.mean(dfs)),
        "df_std": float(np.std(dfs, ddof=1)),
        "sigma_mean": float(np.mean(sigs)),
        "sigma_std": float(np.std(sigs, ddof=1)),
        "s_mean": float(np.mean(ents)),
        "s_std": float(np.std(ents, ddof=1)),
    }


def compare_c2(real: Dict[str, float], null: Dict[str, Any]) -> Dict[str, Any]:
    df_red_pct = 100.0 * (null["df_mean"] - real["df"]) / null["df_mean"]
    df_z = (null["df_mean"] - real["df"]) / null["df_std"]
    sig_ratio = real["sigma"] / null["sigma_mean"]
    sig_z = (real["sigma"] - null["sigma_mean"]) / null["sigma_std"]
    s_drop = null["s_mean"] - real["nabla_s"]
    s_z = s_drop / null["s_std"]
    passed = (
        df_red_pct >= THRESH_C2_DF_RED_PCT
        and df_z > THRESH_C2_Z
        and sig_ratio >= THRESH_C2_SIGMA_RATIO
        and sig_z > THRESH_C2_Z
        and s_drop >= THRESH_C2_S_DROP_NATS
        and s_z > THRESH_C2_Z
    )
    return {
        "df": real["df"],
        "null_df": null["df_mean"],
        "df_red_pct": float(df_red_pct),
        "df_z": float(df_z),
        "sigma": real["sigma"],
        "null_sigma": null["sigma_mean"],
        "sigma_ratio": float(sig_ratio),
        "sigma_z": float(sig_z),
        "nabla_s": real["nabla_s"],
        "null_s": null["s_mean"],
        "s_drop_nats": float(s_drop),
        "s_z": float(s_z),
        "pass": bool(passed),
    }


# ------------------------------------------------------------ retrieval
def retrieval_stats(
    y_pred: np.ndarray, y_true: np.ndarray, domains: Sequence[str] | None = None
) -> Dict[str, Any]:
    yp = l2_norm_rows(y_pred)
    yt = l2_norm_rows(y_true)
    sim = yp @ yt.T
    n = sim.shape[0]
    t1 = 0
    t5 = 0
    dom_t1 = 0
    within_t1 = 0
    mrr = 0.0
    for i in range(n):
        order = np.argsort(-sim[i], kind="mergesort")
        rank = int(np.where(order == i)[0][0]) + 1
        if rank == 1:
            t1 += 1
        if rank <= 5:
            t5 += 1
        mrr += 1.0 / rank
        if domains is not None:
            if domains[int(order[0])] == domains[i]:
                dom_t1 += 1
            same = [j for j in range(n) if domains[j] == domains[i]]
            if max(same, key=lambda j: sim[i, j]) == i:
                within_t1 += 1
    out = {
        "n": n,
        "top1": float(t1 / n),
        "top5": float(t5 / n),
        "mrr": float(mrr / n),
        "mean_cos": float(np.mean(np.diag(sim))),
    }
    if domains is not None:
        out["domain_top1"] = float(dom_t1 / n)
        out["within_domain_top1"] = float(within_t1 / n)
    return out


def ridge_dual(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, lam: float) -> np.ndarray:
    k_tr = x_tr @ x_tr.T
    k_tr = 0.5 * (k_tr + k_tr.T)
    alpha = np.linalg.solve(k_tr + lam * np.eye(x_tr.shape[0]), y_tr)
    return (x_te @ x_tr.T) @ alpha


def procrustes_fit_predict(
    x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, rank: int | None = None
) -> np.ndarray:
    ua, sa, vta = np.linalg.svd(x_tr, full_matrices=False)
    ub, sb, vtb = np.linalg.svd(y_tr, full_matrices=False)
    core = (sa[:, None] * (ua.T @ ub)) * sb[None, :]
    p, _, qt = np.linalg.svd(core, full_matrices=False)
    if rank is not None:
        p = p[:, :rank]
        qt = qt[:rank, :]
    return (((x_te @ vta.T) @ p) @ qt) @ vtb


def make_folds(
    n: int, domains: Sequence[str] | None, n_folds: int, rng: np.random.Generator
) -> List[Tuple[np.ndarray, np.ndarray]]:
    buckets: List[List[int]] = [[] for _ in range(n_folds)]
    if domains is not None:
        by_dom: Dict[str, List[int]] = {}
        for i, d in enumerate(domains):
            by_dom.setdefault(d, []).append(i)
        for d in sorted(by_dom):
            arr = np.array(by_dom[d], dtype=np.int64)
            rng.shuffle(arr)
            for k, idx in enumerate(arr):
                buckets[k % n_folds].append(int(idx))
    else:
        arr = rng.permutation(n)
        for k, idx in enumerate(arr):
            buckets[k % n_folds].append(int(idx))
    all_set = set(range(n))
    return [
        (np.array(sorted(all_set - set(buckets[k])), dtype=np.int64), np.array(sorted(buckets[k]), dtype=np.int64))
        for k in range(n_folds)
    ]


def fast_inner_cv_ridge(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    lam_grid: np.ndarray,
    criterion: str = "cos",
) -> Tuple[float, List[Dict[str, float]]]:
    fold_cache = []
    for itr, ival in folds:
        mx = np.mean(x_tr[itr], axis=0, keepdims=True)
        my = np.mean(y_tr[itr], axis=0, keepdims=True)
        xi = x_tr[itr] - mx
        yi = y_tr[itr] - my
        xv = x_tr[ival] - mx
        yv = y_tr[ival] - my
        k = xi @ xi.T
        k = 0.5 * (k + k.T)
        ev, u = np.linalg.eigh(k)
        ev = np.maximum(ev, 0.0)
        kt_u = (xv @ xi.T) @ u
        ut_y = u.T @ yi
        yv_u = l2_norm_rows(yv)
        fold_cache.append((ev, kt_u, ut_y, yv, yv_u))

    rows = []
    best_lam = float(lam_grid[0])
    best_score = -float("inf") if criterion in ("cos", "top1") else float("inf")
    for lam_v in lam_grid:
        lam = float(lam_v)
        cos_sum = 0.0
        mse_sum = 0.0
        t1_sum = 0
        n_tot = 0
        for ev, kt_u, ut_y, yv, yv_u in fold_cache:
            yp = (kt_u * (1.0 / (ev + lam))[None, :]) @ ut_y
            mse_sum += float(np.sum((yp - yv) ** 2))
            yp_u = l2_norm_rows(yp)
            sim = yp_u @ yv_u.T
            cos_sum += float(np.sum(np.diag(sim)))
            t1_sum += int(np.sum(np.argmax(sim, axis=1) == np.arange(sim.shape[0])))
            n_tot += yv.shape[0]
        mc = cos_sum / n_tot
        mse = mse_sum / n_tot
        t1 = t1_sum / n_tot
        rows.append({"lambda": lam, "cv_cos": mc, "cv_mse": mse, "cv_top1": t1})
        if criterion == "cos" and mc > best_score:
            best_score, best_lam = mc, lam
        elif criterion == "top1" and t1 > best_score:
            best_score, best_lam = t1, lam
        elif criterion == "mse" and mse < best_score:
            best_score, best_lam = mse, lam
    return best_lam, rows


def split_stratified(domains: Sequence[str], seed: int, n_tr_per_dom: int = 10) -> Tuple[List[int], List[int]]:
    rng = np.random.default_rng(seed)
    by_dom: Dict[str, List[int]] = {}
    for i, d in enumerate(domains):
        by_dom.setdefault(d, []).append(i)
    tr: List[int] = []
    te: List[int] = []
    for d in sorted(by_dom):
        perm = rng.permutation(by_dom[d])
        tr.extend(int(x) for x in perm[:n_tr_per_dom])
        te.extend(int(x) for x in perm[n_tr_per_dom:])
    return sorted(tr), sorted(te)


def eval_split_compact(
    xa: np.ndarray,
    xb: np.ndarray,
    tr_idx: List[int],
    te_idx: List[int],
    domains: Sequence[str] | None,
    c1_null: Dict[str, Any],
    seed: int,
    n_mantel_perms: int = 1000,
    n_cka_perms: int = 100,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    xa_tr, xb_tr = xa[tr_idx], xb[tr_idx]
    xa_te, xb_te = xa[te_idx], xb[te_idx]
    tr_d = [domains[i] for i in tr_idx] if domains is not None else None
    te_d = [domains[i] for i in te_idx] if domains is not None else None

    m = mantel_fast(xa_te, xb_te, n_mantel_perms, rng)
    m_z_sp = (m["r_obs"] - c1_null["mantel_mean"]) / c1_null["mantel_std"]
    ck = cka_u_perm_dist(xa_te, xb_te, n_cka_perms, rng)
    ck_z_sp = (ck["obs"] - c1_null["cka_mean"]) / c1_null["cka_std"]

    ma = np.mean(xa_tr, axis=0, keepdims=True)
    mb = np.mean(xb_tr, axis=0, keepdims=True)
    xa_tr_c, xb_tr_c = xa_tr - ma, xb_tr - mb
    xa_te_c, xb_te_c = xa_te - ma, xb_te - mb

    folds = make_folds(len(tr_idx), tr_d, 5, rng)
    lam_ab, _ = fast_inner_cv_ridge(xa_tr, xb_tr, folds, RIDGE_LAMBDA_GRID, "cos")
    yb_r = ridge_dual(xa_tr_c, xb_tr_c, xa_te_c, lam_ab)
    r_ab = retrieval_stats(yb_r, xb_te_c, te_d)

    lam_ba, _ = fast_inner_cv_ridge(xb_tr, xa_tr, folds, RIDGE_LAMBDA_GRID, "cos")
    ya_r = ridge_dual(xb_tr_c, xa_tr_c, xb_te_c, lam_ba)
    r_ba = retrieval_stats(ya_r, xa_te_c, te_d)

    yb_p = procrustes_fit_predict(xa_tr_c, xb_tr_c, xa_te_c)
    p_ab = retrieval_stats(yb_p, xb_te_c, te_d)
    ya_p = procrustes_fit_predict(xb_tr_c, xa_tr_c, xb_te_c)
    p_ba = retrieval_stats(ya_p, xa_te_c, te_d)

    # Shuffled-train-pair control (10 trials for compact sweep)
    sh_r_t1 = []
    sh_p_t1 = []
    for _ in range(10):
        perm = rng.permutation(len(tr_idx))
        xb_sh = xb_tr[perm]
        xb_sh_c = xb_sh - np.mean(xb_sh, axis=0, keepdims=True)
        sh_r_t1.append(retrieval_stats(ridge_dual(xa_tr_c, xb_sh_c, xa_te_c, lam_ab), xb_te_c, te_d)["top1"])
        sh_p_t1.append(retrieval_stats(procrustes_fit_predict(xa_tr_c, xb_sh_c, xa_te_c), xb_te_c, te_d)["top1"])

    pass_c1 = (
        m["r_obs"] >= THRESH_MANTEL_R
        and m_z_sp > THRESH_MANTEL_Z
        and ck["obs"] >= THRESH_CKA_U
        and ck["diff"] >= THRESH_CKA_U_DIFF
        and ck["z"] > THRESH_CKA_U_Z
        and r_ab["top1"] >= THRESH_TOP1
        and r_ab["top5"] >= THRESH_TOP5
        and p_ab["top1"] >= THRESH_TOP1
        and p_ab["top5"] >= THRESH_TOP5
        and max(sh_r_t1) < THRESH_SHUF_TOP1_MAX
        and max(sh_p_t1) < THRESH_SHUF_TOP1_MAX
    )
    return {
        "mantel_r": m["r_obs"],
        "mantel_p": m["p_one"],
        "mantel_z_sp": float(m_z_sp),
        "cka_u": ck["obs"],
        "cka_diff": ck["diff"],
        "cka_z_shuf": ck["z"],
        "cka_z_sp": float(ck_z_sp),
        "ridge_lam_ab": lam_ab,
        "ridge_lam_ba": lam_ba,
        "ridge_ab_top1": r_ab["top1"],
        "ridge_ab_top5": r_ab["top5"],
        "ridge_ba_top1": r_ba["top1"],
        "ridge_ba_top5": r_ba["top5"],
        "proc_ab_top1": p_ab["top1"],
        "proc_ab_top5": p_ab["top5"],
        "proc_ba_top1": p_ba["top1"],
        "proc_ba_top5": p_ba["top5"],
        "ridge_ab_domain_top1": r_ab.get("domain_top1"),
        "ridge_ab_within_top1": r_ab.get("within_domain_top1"),
        "proc_ab_domain_top1": p_ab.get("domain_top1"),
        "proc_ab_within_top1": p_ab.get("within_domain_top1"),
        "shuf_ridge_max": float(max(sh_r_t1)),
        "shuf_proc_max": float(max(sh_p_t1)),
        "pass_all_c1_excl_10k_p": bool(pass_c1),
    }


# ------------------------------------------------------------ linguistic utils
def levenshtein(a: str, b: str) -> int:
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cost = 0 if ca == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[lb]


def char_bigram_matrix(words: Sequence[str]) -> np.ndarray:
    grams = []
    vocab: Dict[str, int] = {}
    for w in words:
        s = f"^{w}$"
        c = Counter(s[i : i + 2] for i in range(len(s) - 1))
        grams.append(c)
        for g in c:
            if g not in vocab:
                vocab[g] = len(vocab)
    mat = np.zeros((len(words), len(vocab)), dtype=np.float64)
    for i, c in enumerate(grams):
        for g, cnt in c.items():
            mat[i, vocab[g]] = cnt
    return l2_norm_rows(mat)


def ols_residual(y: np.ndarray, cols: List[np.ndarray]) -> np.ndarray:
    x = np.column_stack([np.ones(y.size)] + cols)
    beta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    return y - x @ beta


# ------------------------------------------------------------ main audit
def main() -> int:
    t0 = time.perf_counter()
    report: Dict[str, Any] = {"schema": "refute_q34_stats_v1"}

    ref = json.loads(REF_JSON.read_text(encoding="utf-8"))
    entries = ref["vocabulary"]["entries"]
    words = [e["word"] for e in entries]
    domains = [e["domain"] for e in entries]
    ids_a = [int(e["token_id_a"]) for e in entries]
    ids_b = [int(e["token_id_b"]) for e in entries]
    unique_domains = sorted(set(domains))
    dom_groups_120 = [np.array([i for i, d in enumerate(domains) if d == dm], dtype=np.int64) for dm in unique_domains]

    tr_p = [i for i, e in enumerate(entries) if e["split_primary"] == "train"]
    te_p = [i for i, e in enumerate(entries) if e["split_primary"] == "test"]
    te_doms = [domains[i] for i in te_p]
    tr_doms = [domains[i] for i in tr_p]
    dom_groups_te = [np.array([k for k, d in enumerate(te_doms) if d == dm], dtype=np.int64) for dm in unique_domains]
    dom_groups_tr = [np.array([k for k, d in enumerate(tr_doms) if d == dm], dtype=np.int64) for dm in unique_domains]

    tok_a = Tokenizer.from_file(str(MODEL_A_DIR / "tokenizer.json"))
    tok_b = Tokenizer.from_file(str(MODEL_B_DIR / "tokenizer.json"))

    # ---- Section 0: Independent reproduction & integrity / provenance checks
    tok_roundtrip_ok = True
    tok_mismatches = []
    for e in entries:
        w = e["word"]
        enc_a = tok_a.encode(" " + w, add_special_tokens=False).ids
        enc_b = tok_b.encode(" " + w, add_special_tokens=False).ids
        dec_a = tok_a.decode(enc_a)
        dec_b = tok_b.decode(enc_b)
        if enc_a != [e["token_id_a"]] or enc_b != [e["token_id_b"]] or dec_a != " " + w or dec_b != " " + w:
            tok_roundtrip_ok = False
            tok_mismatches.append((w, enc_a, enc_b, dec_a, dec_b))

    xa_raw, meta_a = load_safetensors_rows(MODEL_A_DIR / "model.safetensors", "model.embed_tokens.weight", ids_a)
    xb_raw, meta_b = load_catos_rows(MODEL_B_DIR / "qwen7b_catos_packed.bin", MODEL_B_DIR / "qwen7b_catos_meta.json", ids_b, "embed_tokens_bf16")
    xb_lm, _ = load_catos_rows(MODEL_B_DIR / "qwen7b_catos_packed.bin", MODEL_B_DIR / "qwen7b_catos_meta.json", ids_b[:5], "lm_head_bf16")
    lm_head_diff = float(np.linalg.norm(xb_raw[:5] - xb_lm))

    xa_u = l2_norm_rows(xa_raw)
    xb_u = l2_norm_rows(xb_raw)
    norms_a = np.linalg.norm(xa_raw, axis=1)
    norms_b = np.linalg.norm(xb_raw, axis=1)

    # Check math identity cross-checks
    kt_te = zero_diag_gram(xa_u[te_p])
    lt_te = zero_diag_gram(xb_u[te_p])
    hsic_fast = hsic_u(kt_te, lt_te)
    hsic_naive = hsic_u_naive_matrix(kt_te, lt_te)
    rng0 = np.random.default_rng(42)
    huge_shift_a = rng0.standard_normal((1, xa_u.shape[1])) * 1000.0
    huge_shift_b = rng0.standard_normal((1, xb_u.shape[1])) * 1000.0
    cka_raw_te = cka_u(xa_u[te_p], xb_u[te_p])
    cka_huge_shift = cka_u(xa_u[te_p] + huge_shift_a, xb_u[te_p] + huge_shift_b)

    # Verify fast_mantel == naive upper-tri Mantel
    iu60 = np.triu_indices(60, k=1)
    ca_te = xa_u[te_p] @ xa_u[te_p].T
    cb_te = xb_u[te_p] @ xb_u[te_p].T
    r_naive = pearson_r(ca_te[iu60], cb_te[iu60])
    ma_chk = prep_std_offdiag_mat(xa_u[te_p])
    mb_chk = prep_std_offdiag_mat(xb_u[te_p])
    max_mantel_diff = 0.0
    for _ in range(50):
        pm = rng0.permutation(60)
        rn = pearson_r(ca_te[iu60], cb_te[np.ix_(pm, pm)][iu60])
        rf = float(0.5 * np.sum(ma_chk * mb_chk[pm][:, pm]))
        max_mantel_diff = max(max_mantel_diff, abs(rn - rf))

    # Verify fast_inner_cv_ridge matches ridge_dual
    ma_tr0 = np.mean(xa_u[tr_p], axis=0, keepdims=True)
    mb_tr0 = np.mean(xb_u[tr_p], axis=0, keepdims=True)
    folds_chk = make_folds(60, tr_doms, 5, np.random.default_rng(700007))
    lam_fast_chk, _ = fast_inner_cv_ridge(xa_u[tr_p], xb_u[tr_p], folds_chk, RIDGE_LAMBDA_GRID, "cos")
    yb_chk = ridge_dual(xa_u[tr_p] - ma_tr0, xb_u[tr_p] - mb_tr0, xa_u[te_p] - ma_tr0, lam_fast_chk)
    ev_k, u_k = np.linalg.eigh(0.5 * ((xa_u[tr_p] - ma_tr0) @ (xa_u[tr_p] - ma_tr0).T + ((xa_u[tr_p] - ma_tr0) @ (xa_u[tr_p] - ma_tr0).T).T))
    yb_eig = (((xa_u[te_p] - ma_tr0) @ (xa_u[tr_p] - ma_tr0).T) @ u_k * (1.0 / (np.maximum(ev_k, 0.0) + lam_fast_chk))[None, :]) @ (u_k.T @ (xb_u[tr_p] - mb_tr0))
    ridge_eig_diff = float(np.max(np.abs(yb_chk - yb_eig)))

    # Check exact reproduction against ref JSON
    c2_a_rep = gram_metrics(xa_u, center=True)
    c2_b_rep = gram_metrics(xb_u, center=True)
    proc_rep = retrieval_stats(
        procrustes_fit_predict(xa_u[tr_p] - ma_tr0, xb_u[tr_p] - mb_tr0, xa_u[te_p] - ma_tr0),
        xb_u[te_p] - mb_tr0,
        te_doms,
    )
    ridge_rep = retrieval_stats(yb_chk, xb_u[te_p] - mb_tr0, te_doms)

    report["section0_integrity_repro"] = {
        "tok_a_sha256": sha256_file(MODEL_A_DIR / "tokenizer.json"),
        "tok_b_sha256": sha256_file(MODEL_B_DIR / "tokenizer.json"),
        "identical_tokenizers": sha256_file(MODEL_A_DIR / "tokenizer.json") == sha256_file(MODEL_B_DIR / "tokenizer.json"),
        "identical_token_ids_all_120": ids_a == ids_b,
        "tok_roundtrip_ok": tok_roundtrip_ok,
        "tok_mismatches": tok_mismatches[:5],
        "model_a_meta": meta_a,
        "model_b_meta": meta_b,
        "model_b_lm_head_vs_embed_l2_first5": lm_head_diff,
        "hsic_fast_minus_naive_abs": abs(hsic_fast - hsic_naive),
        "cka_huge_shift_1000_abs_diff": abs(cka_raw_te - cka_huge_shift),
        "mantel_fast_minus_naive_max_abs": max_mantel_diff,
        "ridge_dual_minus_eig_max_abs": ridge_eig_diff,
        "repro_mantel_r_diff": abs(r_naive - ref["c1_primary"]["mantel_raw_unit"]["r_obs"]),
        "repro_cka_u_diff": abs(cka_raw_te - ref["c1_primary"]["cka_unbiased"]["cka_u_obs"]),
        "repro_ridge_lam": lam_fast_chk,
        "repro_ridge_top1_diff": abs(ridge_rep["top1"] - ref["c1_primary"]["retrieval"]["ridge_a_to_b"]["test_centered"]["top1"]),
        "repro_proc_top1_diff": abs(proc_rep["top1"] - ref["c1_primary"]["retrieval"]["procrustes_a_to_b"]["test_centered"]["top1"]),
        "repro_c2_a_df_diff": abs(c2_a_rep["df"] - ref["c2_spectral"]["model_a"]["real_centered"]["df_emb_01"]),
        "repro_c2_b_df_diff": abs(c2_b_rep["df"] - ref["c2_spectral"]["model_b"]["real_centered"]["df_emb_01"]),
        "unique_rows_a": int(np.unique(xa_raw, axis=0).shape[0]),
        "unique_rows_b": int(np.unique(xb_raw, axis=0).shape[0]),
        "finite_all": bool(np.all(np.isfinite(xa_raw)) and np.all(np.isfinite(xb_raw))),
        "norm_a_b_pearson_r_120": pearson_r(norms_a, norms_b),
    }
    print("[S0] repro done:", report["section0_integrity_repro"]["repro_mantel_r_diff"],
          "ident_tok:", report["section0_integrity_repro"]["identical_tokenizers"],
          "lm_diff:", f"{lm_head_diff:.3f}", flush=True)

    # Precompute sphere nulls (200 draws for precision)
    c1_null_60 = precompute_c1_sphere_null(60, 1536, 3584, 200, 910001)
    c1_null_20 = precompute_c1_sphere_null(20, 1536, 3584, 200, 910002)
    c1_null_120 = precompute_c1_sphere_null(120, 1536, 3584, 150, 910003)
    c2_null_a = precompute_c2_sphere_null(120, 1536, 200, 920001, center=True)
    c2_null_b = precompute_c2_sphere_null(120, 3584, 200, 920002, center=True)
    c2_null_a_domdem = precompute_c2_sphere_null(120, 1536, 150, 920003, center=False, demean_groups=dom_groups_120)
    c2_null_b_domdem = precompute_c2_sphere_null(120, 3584, 150, 920004, center=False, demean_groups=dom_groups_120)
    report["precomputed_nulls"] = {
        "c1_60": c1_null_60, "c1_20": c1_null_20, "c1_120": c1_null_120,
        "c2_a": c2_null_a, "c2_b": c2_null_b,
        "c2_a_domdem": c2_null_a_domdem, "c2_b_domdem": c2_null_b_domdem,
    }
    print("[NULLS] precomputed", flush=True)

    # ---- Section 1: Permutation & shuffle controls
    xa_tr_c = xa_u[tr_p] - ma_tr0
    xb_tr_c = xb_u[tr_p] - mb_tr0
    xa_te_c = xa_u[te_p] - ma_tr0
    xb_te_c = xb_u[te_p] - mb_tr0

    # 1A: High-count global shuffles
    m_100k = mantel_fast(xa_u[te_p], xb_u[te_p], 100000, np.random.default_rng(110001))
    ck_1k = cka_u_perm_dist(xa_u[te_p], xb_u[te_p], 1000, np.random.default_rng(110002))
    # 500 shuffled-train-pair trials for ridge (fixed lam=10000) and procrustes
    rng_st = np.random.default_rng(110003)
    sh_r_500 = np.empty(500)
    sh_p_500 = np.empty(500)
    for t in range(500):
        pm = rng_st.permutation(60)
        ybs = xb_u[tr_p][pm]
        ybs_c = ybs - np.mean(ybs, axis=0, keepdims=True)
        sh_r_500[t] = retrieval_stats(ridge_dual(xa_tr_c, ybs_c, xa_te_c, lam_fast_chk), xb_te_c)["top1"]
        sh_p_500[t] = retrieval_stats(procrustes_fit_predict(xa_tr_c, ybs_c, xa_te_c), xb_te_c)["top1"]

    # 1B: Domain-preserving within-domain shuffles!
    m_within_sh = mantel_fast(xa_u[te_p], xb_u[te_p], 2000, np.random.default_rng(110004), within_groups=dom_groups_te)
    ck_within_sh = cka_u_perm_dist(xa_u[te_p], xb_u[te_p], 500, np.random.default_rng(110005), within_groups=dom_groups_te)
    rng_wd = np.random.default_rng(110006)
    wd_r_t1, wd_r_dom, wd_r_in, wd_p_t1, wd_p_dom, wd_p_in = [], [], [], [], [], []
    for _ in range(100):
        pm = np.arange(60)
        for grp in dom_groups_tr:
            pm[grp] = rng_wd.permutation(grp)
        ybs = xb_u[tr_p][pm]
        ybs_c = ybs - np.mean(ybs, axis=0, keepdims=True)
        mr = retrieval_stats(ridge_dual(xa_tr_c, ybs_c, xa_te_c, lam_fast_chk), xb_te_c, te_doms)
        mp = retrieval_stats(procrustes_fit_predict(xa_tr_c, ybs_c, xa_te_c), xb_te_c, te_doms)
        wd_r_t1.append(mr["top1"]); wd_r_dom.append(mr["domain_top1"]); wd_r_in.append(mr["within_domain_top1"])
        wd_p_t1.append(mp["top1"]); wd_p_dom.append(mp["domain_top1"]); wd_p_in.append(mp["within_domain_top1"])

    # 1C: Exact block-permutation of the 6 domains (keep within-domain order, permute 6 domains: 720 perms)
    import itertools
    mb_std = prep_std_offdiag_mat(xb_u[te_p])
    ma_std = prep_std_offdiag_mat(xa_u[te_p])
    block_rs = []
    for dperm in itertools.permutations(range(6)):
        if dperm == (0, 1, 2, 3, 4, 5):
            continue
        idx_map = np.concatenate([dom_groups_te[d] for d in dperm])
        idx_orig = np.concatenate(dom_groups_te)
        inv = np.empty(60, dtype=np.int64)
        inv[idx_orig] = idx_map
        block_rs.append(float(0.5 * np.sum(ma_std * mb_std[inv][:, inv])))
    block_rs_arr = np.array(block_rs)

    report["section1_permutations"] = {
        "global_mantel_100k": m_100k,
        "global_cka_1k": ck_1k,
        "global_train_shuf_500": {
            "ridge_fixed_lam_mean": float(np.mean(sh_r_500)),
            "ridge_fixed_lam_max": float(np.max(sh_r_500)),
            "ridge_fixed_lam_q95": float(np.quantile(sh_r_500, 0.95)),
            "ridge_fixed_lam_frac_ge_0_10": float(np.mean(sh_r_500 >= 0.10)),
            "procrustes_mean": float(np.mean(sh_p_500)),
            "procrustes_max": float(np.max(sh_p_500)),
            "procrustes_q95": float(np.quantile(sh_p_500, 0.95)),
            "procrustes_frac_ge_0_10": float(np.mean(sh_p_500 >= 0.10)),
        },
        "within_domain_shuffle_mantel_2k": m_within_sh,
        "within_domain_shuffle_cka_500": ck_within_sh,
        "within_domain_shuffle_train_100": {
            "ridge_top1_mean": float(np.mean(wd_r_t1)),
            "ridge_top1_max": float(np.max(wd_r_t1)),
            "ridge_domain_top1_mean": float(np.mean(wd_r_dom)),
            "ridge_within_dom_top1_mean": float(np.mean(wd_r_in)),
            "proc_top1_mean": float(np.mean(wd_p_t1)),
            "proc_top1_max": float(np.max(wd_p_t1)),
            "proc_domain_top1_mean": float(np.mean(wd_p_dom)),
            "proc_within_dom_top1_mean": float(np.mean(wd_p_in)),
        },
        "domain_block_perm_719": {
            "r_obs": m_100k["r_obs"],
            "mean": float(np.mean(block_rs_arr)),
            "std": float(np.std(block_rs_arr, ddof=1)),
            "max": float(np.max(block_rs_arr)),
            "hits_ge": int(np.sum(block_rs_arr >= m_100k["r_obs"])),
        },
    }
    print(f"[S1] global_mantel_100k hits={m_100k['hits_ge']} p={m_100k['p_one']:.3e} | "
          f"within_dom_shuf_mantel mean={m_within_sh['perm_mean']:.4f} max={m_within_sh['perm_max']:.4f} z={m_within_sh['z_perm']:.2f} | "
          f"within_dom_shuf_cka mean={ck_within_sh['perm_mean']:.4f} z={ck_within_sh['z']:.2f} | "
          f"wd_train_shuf proc_t1={np.mean(wd_p_t1):.4f} dom_t1={np.mean(wd_p_dom):.4f} | "
          f"shuf500 max r={np.max(sh_r_500):.4f} p={np.max(sh_p_500):.4f}", flush=True)

    # ---- Section 2: Multi-seed splits, non-stratified, LODO, and ALL 20 Leave-3-Domains-Out!
    strat_results = []
    for s_i in range(20):
        sd = 10000 + s_i * 7919
        tr_i, te_i = split_stratified(domains, sd, 10)
        strat_results.append(eval_split_compact(xa_u, xb_u, tr_i, te_i, domains, c1_null_60, sd + 1, 1000, 100))

    nonstrat_results = []
    for s_i in range(20):
        sd = 50000 + s_i * 7919
        pm = np.random.default_rng(sd).permutation(120)
        tr_i = sorted(int(x) for x in pm[:60])
        te_i = sorted(int(x) for x in pm[60:])
        nonstrat_results.append(eval_split_compact(xa_u, xb_u, tr_i, te_i, domains, c1_null_60, sd + 1, 1000, 100))

    # Leave-One-Domain-Out (6 folds: 100 train, 20 completely unseen-domain test)
    lodo_results = []
    for dm in unique_domains:
        tr_i = [i for i, d in enumerate(domains) if d != dm]
        te_i = [i for i, d in enumerate(domains) if d == dm]
        rng_l = np.random.default_rng(220000 + len(lodo_results))
        m_d = mantel_fast(xa_u[te_i], xb_u[te_i], 2000, rng_l)
        ck_d = cka_u_perm_dist(xa_u[te_i], xb_u[te_i], 200, rng_l)
        ma_d = np.mean(xa_u[tr_i], axis=0, keepdims=True)
        mb_d = np.mean(xb_u[tr_i], axis=0, keepdims=True)
        folds_d = make_folds(len(tr_i), [domains[i] for i in tr_i], 5, rng_l)
        lam_d, _ = fast_inner_cv_ridge(xa_u[tr_i], xb_u[tr_i], folds_d, RIDGE_LAMBDA_GRID, "cos")
        yr_d = ridge_dual(xa_u[tr_i] - ma_d, xb_u[tr_i] - mb_d, xa_u[te_i] - ma_d, lam_d)
        yp_d = procrustes_fit_predict(xa_u[tr_i] - ma_d, xb_u[tr_i] - mb_d, xa_u[te_i] - ma_d)
        # Also evaluate retrieval against ALL 120 words? No, against the 20 unseen-domain words (chance t1=0.05, t5=0.25)
        # AND centered using train mean vs centered using test domain mean (oracle domain-demeaned check)
        rr_d = retrieval_stats(yr_d, xb_u[te_i] - mb_d)
        rp_d = retrieval_stats(yp_d, xb_u[te_i] - mb_d)
        # Test-domain-centered retrieval
        yr_dc = yr_d - np.mean(yr_d, axis=0, keepdims=True)
        yp_dc = yp_d - np.mean(yp_d, axis=0, keepdims=True)
        yt_dc = xb_u[te_i] - np.mean(xb_u[te_i], axis=0, keepdims=True)
        rr_dc = retrieval_stats(yr_dc, yt_dc)
        rp_dc = retrieval_stats(yp_dc, yt_dc)
        lodo_results.append({
            "heldout_domain": dm,
            "mantel_r": m_d["r_obs"],
            "mantel_p": m_d["p_one"],
            "mantel_z_sp": float((m_d["r_obs"] - c1_null_20["mantel_mean"]) / c1_null_20["mantel_std"]),
            "cka_u": ck_d["obs"],
            "cka_diff": ck_d["diff"],
            "cka_z_shuf": ck_d["z"],
            "ridge_lam": lam_d,
            "ridge_t1_vs_20": rr_d["top1"],
            "ridge_t5_vs_20": rr_d["top5"],
            "proc_t1_vs_20": rp_d["top1"],
            "proc_t5_vs_20": rp_d["top5"],
            "ridge_t1_dom_centered": rr_dc["top1"],
            "proc_t1_dom_centered": rp_dc["top1"],
        })

    # ALL 20 Leave-Three-Domains-Out (60 train words from 3 domains -> 60 unseen test words from 3 disjoint domains!)
    l3do_results = []
    for k, tr_dom_tuple in enumerate(itertools.combinations(unique_domains, 3)):
        tr_set = set(tr_dom_tuple)
        tr_i = [i for i, d in enumerate(domains) if d in tr_set]
        te_i = [i for i, d in enumerate(domains) if d not in tr_set]
        res = eval_split_compact(xa_u, xb_u, tr_i, te_i, domains, c1_null_60, 330000 + k * 13, 1000, 100)
        res["train_domains"] = list(tr_dom_tuple)
        l3do_results.append(res)

    def _agg(lst: List[Dict[str, Any]], keys: Sequence[str]) -> Dict[str, Any]:
        out: Dict[str, Any] = {"n": len(lst)}
        for k in keys:
            arr = np.array([r[k] for r in lst], dtype=np.float64)
            out[k] = {
                "min": float(np.min(arr)),
                "mean": float(np.mean(arr)),
                "median": float(np.median(arr)),
                "max": float(np.max(arr)),
                "std": float(np.std(arr, ddof=1)),
            }
        return out

    agg_keys = ("mantel_r", "mantel_z_sp", "cka_u", "cka_diff", "cka_z_shuf",
                "ridge_ab_top1", "ridge_ab_top5", "ridge_ba_top1", "ridge_ba_top5",
                "proc_ab_top1", "proc_ab_top5", "proc_ba_top1", "proc_ba_top5",
                "ridge_ab_domain_top1", "ridge_ab_within_top1", "proc_ab_domain_top1", "proc_ab_within_top1",
                "shuf_ridge_max", "shuf_proc_max")

    report["section2_split_sensitivity"] = {
        "stratified_20_pass_count": int(sum(r["pass_all_c1_excl_10k_p"] for r in strat_results)),
        "stratified_20_lam_at_10k_count": int(sum(r["ridge_lam_ab"] >= 9999.0 for r in strat_results)),
        "stratified_20_agg": _agg(strat_results, agg_keys),
        "nonstrat_20_pass_count": int(sum(r["pass_all_c1_excl_10k_p"] for r in nonstrat_results)),
        "nonstrat_20_lam_at_10k_count": int(sum(r["ridge_lam_ab"] >= 9999.0 for r in nonstrat_results)),
        "nonstrat_20_agg": _agg(nonstrat_results, agg_keys),
        "lodo_6": lodo_results,
        "l3do_20_pass_count": int(sum(r["pass_all_c1_excl_10k_p"] for r in l3do_results)),
        "l3do_20_agg": _agg(l3do_results, agg_keys),
        "l3do_20_ridge_t1_ge_0_35": int(sum(r["ridge_ab_top1"] >= 0.35 for r in l3do_results)),
        "l3do_20_proc_t1_ge_0_35": int(sum(r["proc_ab_top1"] >= 0.35 for r in l3do_results)),
        "l3do_20_ridge_t5_ge_0_75": int(sum(r["ridge_ab_top5"] >= 0.75 for r in l3do_results)),
        "l3do_20_proc_t5_ge_0_75": int(sum(r["proc_ab_top5"] >= 0.75 for r in l3do_results)),
        "l3do_20_mantel_r_ge_0_30": int(sum(r["mantel_r"] >= 0.30 for r in l3do_results)),
        "l3do_20_cka_ge_0_25": int(sum(r["cka_u"] >= 0.25 for r in l3do_results)),
    }
    print(f"[S2] strat20 pass={report['section2_split_sensitivity']['stratified_20_pass_count']}/20 "
          f"lam10k={report['section2_split_sensitivity']['stratified_20_lam_at_10k_count']}/20 | "
          f"nonstrat20 pass={report['section2_split_sensitivity']['nonstrat_20_pass_count']}/20 | "
          f"l3do20 pass={report['section2_split_sensitivity']['l3do_20_pass_count']}/20 "
          f"ridge_t1_mean={report['section2_split_sensitivity']['l3do_20_agg']['ridge_ab_top1']['mean']:.3f} "
          f"ridge_t5_mean={report['section2_split_sensitivity']['l3do_20_agg']['ridge_ab_top5']['mean']:.3f} "
          f"proc_t1_mean={report['section2_split_sensitivity']['l3do_20_agg']['proc_ab_top1']['mean']:.3f} "
          f"proc_t5_mean={report['section2_split_sensitivity']['l3do_20_agg']['proc_ab_top5']['mean']:.3f} "
          f"l3do_dom_t1_proc={report['section2_split_sensitivity']['l3do_20_agg']['proc_ab_domain_top1']['mean']:.3f}", flush=True)
    for lr in lodo_results:
        print(f"  LODO {lr['heldout_domain']}: mantel_r={lr['mantel_r']:.3f}(p={lr['mantel_p']:.4f}) "
              f"cka_u={lr['cka_u']:.3f}(z={lr['cka_z_shuf']:.1f}) "
              f"ridge_t1={lr['ridge_t1_vs_20']:.2f}/t5={lr['ridge_t5_vs_20']:.2f} "
              f"proc_t1={lr['proc_t1_vs_20']:.2f}/t5={lr['proc_t5_vs_20']:.2f}", flush=True)

    # ---- Section 3: Ridge lambda edge, criterion sensitivity, centering ablation, Procrustes rank curve
    folds_p = make_folds(60, tr_doms, 5, np.random.default_rng(700007))
    lam_ab_cos, cv_rows_ab = fast_inner_cv_ridge(xa_u[tr_p], xb_u[tr_p], folds_p, EXTENDED_LAMBDA_GRID, "cos")
    lam_ab_mse, _ = fast_inner_cv_ridge(xa_u[tr_p], xb_u[tr_p], folds_p, EXTENDED_LAMBDA_GRID, "mse")
    lam_ab_t1, _ = fast_inner_cv_ridge(xa_u[tr_p], xb_u[tr_p], folds_p, EXTENDED_LAMBDA_GRID, "top1")
    lam_ba_cos, cv_rows_ba = fast_inner_cv_ridge(xb_u[tr_p], xa_u[tr_p], folds_p, EXTENDED_LAMBDA_GRID, "cos")
    lam_ba_mse, _ = fast_inner_cv_ridge(xb_u[tr_p], xa_u[tr_p], folds_p, EXTENDED_LAMBDA_GRID, "mse")

    # Test evaluation across extended grid for A->B
    sweep_ab = []
    for row in cv_rows_ab:
        lm = row["lambda"]
        yp = ridge_dual(xa_tr_c, xb_tr_c, xa_te_c, lm)
        st = retrieval_stats(yp, xb_te_c, te_doms)
        st_raw_plus = retrieval_stats(yp + mb_tr0, xb_u[te_p], te_doms)
        norm_ratio = float(np.mean(np.linalg.norm(yp, axis=1)) / np.linalg.norm(mb_tr0))
        norm_pred = float(np.mean(np.linalg.norm(yp, axis=1)))
        norm_true = float(np.mean(np.linalg.norm(xb_te_c, axis=1)))
        sweep_ab.append({
            **row,
            "test_top1": st["top1"],
            "test_top5": st["top5"],
            "test_cos": st["mean_cos"],
            "test_plus_mu_top1": st_raw_plus["top1"],
            "test_plus_mu_top5": st_raw_plus["top5"],
            "pred_norm_over_mu_b_norm": norm_ratio,
            "pred_norm_over_true_c_norm": float(norm_pred / norm_true),
        })
    # Pure Hebbian / cross-covariance limit lam -> infinity: y_hat = x_te @ x_tr^T @ y_tr
    yb_hebb = (xa_te_c @ xa_tr_c.T) @ xb_tr_c
    hebb_ab = retrieval_stats(yb_hebb, xb_te_c, te_doms)
    ya_hebb = (xb_te_c @ xb_tr_c.T) @ xa_tr_c
    hebb_ba = retrieval_stats(ya_hebb, xa_te_c, te_doms)

    # What if lam is chosen by MSE on A->B and B->A?
    yp_ab_mse = ridge_dual(xa_tr_c, xb_tr_c, xa_te_c, lam_ab_mse)
    st_ab_mse = retrieval_stats(yp_ab_mse, xb_te_c, te_doms)
    st_ab_mse_plus = retrieval_stats(yp_ab_mse + mb_tr0, xb_u[te_p], te_doms)
    # Ridge uncentered with MSE-chosen lam
    yp_ab_unc_mse = ridge_dual(xa_u[tr_p], xb_u[tr_p], xa_u[te_p], lam_ab_mse)
    st_ab_unc_mse = retrieval_stats(yp_ab_unc_mse, xb_u[te_p], te_doms)
    # Procrustes rank truncation curve
    proc_rank_curve = []
    for rk in [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 45, 59]:
        yp_rk = procrustes_fit_predict(xa_tr_c, xb_tr_c, xa_te_c, rank=rk)
        st_rk = retrieval_stats(yp_rk, xb_te_c, te_doms)
        proc_rank_curve.append({"rank": rk, **st_rk})

    # Also check uncentered ridge on sensitivity & norm of mean vectors
    mu_a_norm = float(np.linalg.norm(ma_tr0))
    mu_b_norm = float(np.linalg.norm(mb_tr0))
    report["section3_ridge_and_rank"] = {
        "mu_a_tr_norm": mu_a_norm,
        "mu_b_tr_norm": mu_b_norm,
        "mean_centered_test_norm_a": float(np.mean(np.linalg.norm(xa_te_c, axis=1))),
        "mean_centered_test_norm_b": float(np.mean(np.linalg.norm(xb_te_c, axis=1))),
        "ext_lam_ab_best_cos": lam_ab_cos,
        "ext_lam_ab_best_mse": lam_ab_mse,
        "ext_lam_ab_best_top1": lam_ab_t1,
        "ext_lam_ba_best_cos": lam_ba_cos,
        "ext_lam_ba_best_mse": lam_ba_mse,
        "ab_mse_selected_centered": st_ab_mse,
        "ab_mse_selected_plus_mu_raw": st_ab_mse_plus,
        "ab_mse_selected_uncentered_fit": st_ab_unc_mse,
        "hebbian_inf_lambda_ab": hebb_ab,
        "hebbian_inf_lambda_ba": hebb_ba,
        "sweep_ab_selected_points": [r for r in sweep_ab if r["lambda"] in (1e-6, 1e-3, 0.1, 1.0, 10.0, 31.622776601683793, 100.0, 1000.0, 10000.0, 1e6, 1e10) or abs(math.log10(r["lambda"]) - round(math.log10(r["lambda"]))) < 1e-9],
        "procrustes_rank_curve": proc_rank_curve,
        "cv_rows_ba_key": [r for r in cv_rows_ba if abs(math.log10(r["lambda"]) - round(math.log10(r["lambda"]))) < 1e-9],
    }
    print(f"[S3] mu_b_norm={mu_b_norm:.3f} | ext_lam_ab: cos={lam_ab_cos:.2e} mse={lam_ab_mse:.2e} top1={lam_ab_t1:.2e} | "
          f"ab_mse_t1={st_ab_mse['top1']:.3f}/t5={st_ab_mse['top5']:.3f} | "
          f"ab_mse_unc_t1={st_ab_unc_mse['top1']:.3f}/t5={st_ab_unc_mse['top5']:.3f} | "
          f"hebb_ab t1={hebb_ab['top1']:.3f}/t5={hebb_ab['top5']:.3f} | "
          f"hebb_ba t1={hebb_ba['top1']:.3f}/t5={hebb_ba['top5']:.3f}", flush=True)
    for pr in proc_rank_curve:
        if pr["rank"] in (2, 5, 6, 10, 20, 30, 59):
            print(f"  Proc rank={pr['rank']:2d}: t1={pr['top1']:.3f} t5={pr['top5']:.3f} dom={pr['domain_top1']:.3f} in={pr['within_domain_top1']:.3f}", flush=True)

    # ---- Section 4: Domain-centroid-only ablation & within-domain residual geometry
    # Compute 6 domain means on full 120 words and on 60 train words
    xa_domdem_120 = xa_u.copy()
    xb_domdem_120 = xb_u.copy()
    xa_centroids_120 = np.zeros_like(xa_u)
    xb_centroids_120 = np.zeros_like(xb_u)
    for grp in dom_groups_120:
        ca = np.mean(xa_u[grp], axis=0, keepdims=True)
        cb = np.mean(xb_u[grp], axis=0, keepdims=True)
        xa_domdem_120[grp] -= ca
        xb_domdem_120[grp] -= cb
        xa_centroids_120[grp] = ca
        xb_centroids_120[grp] = cb

    # Fraction of centered variance explained by 6 domain means (between-domain R^2!)
    xa_c120 = xa_u - np.mean(xa_u, axis=0, keepdims=True)
    xb_c120 = xb_u - np.mean(xb_u, axis=0, keepdims=True)
    var_between_a = float(np.sum((xa_centroids_120 - np.mean(xa_u, axis=0, keepdims=True)) ** 2) / np.sum(xa_c120 ** 2))
    var_between_b = float(np.sum((xb_centroids_120 - np.mean(xb_u, axis=0, keepdims=True)) ** 2) / np.sum(xb_c120 ** 2))

    # 4A: C1 on domain-demeaned test words (remove each domain's mean separately!)
    xa_te_dd = xa_u[te_p].copy()
    xb_te_dd = xb_u[te_p].copy()
    for grp in dom_groups_te:
        xa_te_dd[grp] -= np.mean(xa_te_dd[grp], axis=0, keepdims=True)
        xb_te_dd[grp] -= np.mean(xb_te_dd[grp], axis=0, keepdims=True)
    xa_te_dd_u = l2_norm_rows(xa_te_dd)
    xb_te_dd_u = l2_norm_rows(xb_te_dd)

    # Also demean train by train-domain means and test by test-domain means (and by train-domain means!)
    xa_tr_dd = xa_u[tr_p].copy()
    xb_tr_dd = xb_u[tr_p].copy()
    xa_te_dd_by_tr = xa_u[te_p].copy()
    xb_te_dd_by_tr = xb_u[te_p].copy()
    tr_cent_a = []
    tr_cent_b = []
    for k_d, dm in enumerate(unique_domains):
        gt = dom_groups_tr[k_d]
        ge = dom_groups_te[k_d]
        ma_dm = np.mean(xa_u[tr_p][gt], axis=0, keepdims=True)
        mb_dm = np.mean(xb_u[tr_p][gt], axis=0, keepdims=True)
        tr_cent_a.append(ma_dm[0])
        tr_cent_b.append(mb_dm[0])
        xa_tr_dd[gt] -= ma_dm
        xb_tr_dd[gt] -= mb_dm
        xa_te_dd_by_tr[ge] -= ma_dm
        xb_te_dd_by_tr[ge] -= mb_dm
    tr_cent_a_arr = np.array(tr_cent_a)
    tr_cent_b_arr = np.array(tr_cent_b)

    m_dd_unren = mantel_fast(xa_te_dd, xb_te_dd, 10000, np.random.default_rng(440001))
    m_dd_ren = mantel_fast(xa_te_dd_u, xb_te_dd_u, 10000, np.random.default_rng(440002))
    ck_dd_unren = cka_u_perm_dist(xa_te_dd, xb_te_dd, 200, np.random.default_rng(440003))
    ck_dd_ren = cka_u_perm_dist(xa_te_dd_u, xb_te_dd_u, 200, np.random.default_rng(440004))

    # Retrieval on train-domain-demeaned residuals (zero test leakage!)
    folds_dd = make_folds(60, tr_doms, 5, np.random.default_rng(440005))
    lam_dd, _ = fast_inner_cv_ridge(xa_tr_dd, xb_tr_dd, folds_dd, RIDGE_LAMBDA_GRID, "cos")
    r_dd_by_tr = retrieval_stats(ridge_dual(xa_tr_dd, xb_tr_dd, xa_te_dd_by_tr, lam_dd), xb_te_dd_by_tr, te_doms)
    p_dd_by_tr = retrieval_stats(procrustes_fit_predict(xa_tr_dd, xb_tr_dd, xa_te_dd_by_tr), xb_te_dd_by_tr, te_doms)

    # Also test retrieval when full vectors are mapped after fitting ONLY on the 6 train domain centroids!
    ca_tr_c = tr_cent_a_arr - np.mean(tr_cent_a_arr, axis=0, keepdims=True)
    cb_tr_c = tr_cent_b_arr - np.mean(tr_cent_b_arr, axis=0, keepdims=True)
    p_cent_only = retrieval_stats(procrustes_fit_predict(ca_tr_c, cb_tr_c, xa_te_c), xb_te_c, te_doms)
    r_cent_only_hebb = retrieval_stats((xa_te_c @ ca_tr_c.T) @ cb_tr_c, xb_te_c, te_doms)

    # Also Mantel/CKA on 6 domain centroids alone (15 pairs!)
    ca_120_uniq = np.array([np.mean(xa_u[g], axis=0) for g in dom_groups_120])
    cb_120_uniq = np.array([np.mean(xb_u[g], axis=0) for g in dom_groups_120])
    iu6 = np.triu_indices(6, k=1)
    cent_mantel_r = pearson_r((ca_120_uniq @ ca_120_uniq.T)[iu6], (cb_120_uniq @ cb_120_uniq.T)[iu6])
    cent_cka_u = cka_u(ca_120_uniq, cb_120_uniq)

    # Same-domain vs Diff-domain Mantel r separately (raw test embeddings)
    same_mask = np.array([te_doms[i] == te_doms[j] for i, j in zip(iu60[0], iu60[1])])
    va_te = ca_te[iu60]
    vb_te = cb_te[iu60]
    r_same_only = pearson_r(va_te[same_mask], vb_te[same_mask])
    r_diff_only = pearson_r(va_te[~same_mask], vb_te[~same_mask])
    # Same-domain vs Diff-domain on centered-renorm test embeddings
    ca_te_cr = center_renorm(xa_u[te_p]) @ center_renorm(xa_u[te_p]).T
    cb_te_cr = center_renorm(xb_u[te_p]) @ center_renorm(xb_u[te_p]).T
    r_same_cr = pearson_r(ca_te_cr[iu60][same_mask], cb_te_cr[iu60][same_mask])
    r_diff_cr = pearson_r(ca_te_cr[iu60][~same_mask], cb_te_cr[iu60][~same_mask])
    # Per-domain Mantel r on test (10 words each = 45 pairs) and full (20 words each = 190 pairs)
    per_dom_mantel_20 = {}
    for k_d, dm in enumerate(unique_domains):
        g = dom_groups_120[k_d]
        iu20 = np.triu_indices(20, k=1)
        per_dom_mantel_20[dm] = pearson_r((xa_u[g] @ xa_u[g].T)[iu20], (xb_u[g] @ xb_u[g].T)[iu20])

    # 4B: C2 on domain-demeaned 120 words (vs standard sphere null AND vs DOF-matched domain-demeaned sphere null!)
    c2_a_dd = gram_metrics(xa_domdem_120, center=False, renorm=True)
    c2_b_dd = gram_metrics(xb_domdem_120, center=False, renorm=True)
    c2_a_dd_cmp_std = compare_c2(c2_a_dd, c2_null_a)
    c2_b_dd_cmp_std = compare_c2(c2_b_dd, c2_null_b)
    c2_a_dd_cmp_dof = compare_c2(c2_a_dd, c2_null_a_domdem)
    c2_b_dd_cmp_dof = compare_c2(c2_b_dd, c2_null_b_domdem)

    # Also C2 on full 120 words (real centered) vs a 6-cluster isotropic sphere null matching between-domain variance!
    rng_cl = np.random.default_rng(440099)
    dfs_ca, sigs_ca, ents_ca = [], [], []
    dfs_cb, sigs_cb, ents_cb = [], [], []
    for _ in range(100):
        for (d, vb, d_l, s_l, e_l) in (
            (1536, var_between_a, dfs_ca, sigs_ca, ents_ca),
            (3584, var_between_b, dfs_cb, sigs_cb, ents_cb),
        ):
            # Generate 6 random unit centroids and 20 unit noise vectors per domain mixed to hit exact var_between
            cents = sample_sphere(rng_cl, 6, d)
            w_sig = math.sqrt(vb)
            w_noi = math.sqrt(1.0 - vb)
            pts = np.empty((120, d), dtype=np.float64)
            for k_d, g in enumerate(dom_groups_120):
                pts[g] = l2_norm_rows(w_sig * cents[k_d : k_d + 1] + w_noi * sample_sphere(rng_cl, len(g), d))
            gm = gram_metrics(pts, center=True, renorm=True)
            d_l.append(gm["df"]); s_l.append(gm["sigma"]); e_l.append(gm["nabla_s"])
    cluster_null_a = {"df_mean": float(np.mean(dfs_ca)), "df_std": float(np.std(dfs_ca, ddof=1)),
                      "sigma_mean": float(np.mean(sigs_ca)), "sigma_std": float(np.std(sigs_ca, ddof=1)),
                      "s_mean": float(np.mean(ents_ca)), "s_std": float(np.std(ents_ca, ddof=1))}
    cluster_null_b = {"df_mean": float(np.mean(dfs_cb)), "df_std": float(np.std(dfs_cb, ddof=1)),
                      "sigma_mean": float(np.mean(sigs_cb)), "sigma_std": float(np.std(sigs_cb, ddof=1)),
                      "s_mean": float(np.mean(ents_cb)), "s_std": float(np.std(ents_cb, ddof=1))}

    # Also test C1 domain-demeaned test words projected onto raw sphere null comparison
    # (note: removing 6 means from 60 words removes 5 dims, check sphere null comparison roughly)
    # 4C: Domain-demeaned cosine with domain-demeaned C2 within each domain? Just report!
    report["section4_domain_ablations"] = {
        "between_domain_variance_frac_a": var_between_a,
        "between_domain_variance_frac_b": var_between_b,
        "c1_domain_demeaned_test_unrenorm": {
            "mantel": m_dd_unren,
            "cka_u": ck_dd_unren,
            "mantel_z_vs_c1_sphere": float((m_dd_unren["r_obs"] - c1_null_60["mantel_mean"]) / c1_null_60["mantel_std"]),
        },
        "c1_domain_demeaned_test_renorm": {
            "mantel": m_dd_ren,
            "cka_u": ck_dd_ren,
            "mantel_z_vs_c1_sphere": float((m_dd_ren["r_obs"] - c1_null_60["mantel_mean"]) / c1_null_60["mantel_std"]),
        },
        "retrieval_domain_demeaned_by_train_means": {
            "ridge_lam": lam_dd,
            "ridge": r_dd_by_tr,
            "procrustes": p_dd_by_tr,
        },
        "retrieval_fitted_on_6_domain_centroids_only": {
            "procrustes": p_cent_only,
            "hebbian": r_cent_only_hebb,
        },
        "domain_centroids_6x6_mantel_r": cent_mantel_r,
        "domain_centroids_6x6_cka_u": cent_cka_u,
        "same_domain_only_mantel_r_raw": r_same_only,
        "diff_domain_only_mantel_r_raw": r_diff_only,
        "same_domain_only_mantel_r_cr": r_same_cr,
        "diff_domain_only_mantel_r_cr": r_diff_cr,
        "per_domain_mantel_r_20words": per_dom_mantel_20,
        "c2_domdem_a_vs_std_null": c2_a_dd_cmp_std,
        "c2_domdem_b_vs_std_null": c2_b_dd_cmp_std,
        "c2_domdem_a_vs_dof_matched_null": c2_a_dd_cmp_dof,
        "c2_domdem_b_vs_dof_matched_null": c2_b_dd_cmp_dof,
        "c2_real_a_vs_6cluster_null": compare_c2(c2_a_rep, cluster_null_a),
        "c2_real_b_vs_6cluster_null": compare_c2(c2_b_rep, cluster_null_b),
    }
    print(f"[S4] between_dom_var A={var_between_a:.3f} B={var_between_b:.3f} | "
          f"domdem_mantel={m_dd_unren['r_obs']:.4f}(ren={m_dd_ren['r_obs']:.4f}) "
          f"domdem_cka={ck_dd_unren['obs']:.4f}(z={ck_dd_unren['z']:.1f}) | "
          f"dd_retr proc t1={p_dd_by_tr['top1']:.3f}/t5={p_dd_by_tr['top5']:.3f} "
          f"ridge t1={r_dd_by_tr['top1']:.3f}/t5={r_dd_by_tr['top5']:.3f} | "
          f"6cent_only proc t1={p_cent_only['top1']:.3f} dom={p_cent_only['domain_top1']:.3f} | "
          f"diff_dom_r={r_diff_only:.3f} same_dom_r={r_same_only:.3f} | "
          f"c2_dd A:red={c2_a_dd_cmp_dof['df_red_pct']:.2f}% s={c2_a_dd_cmp_dof['s_drop_nats']:.4f} pass={c2_a_dd_cmp_dof['pass']} | "
          f"c2_dd B:red={c2_b_dd_cmp_dof['df_red_pct']:.2f}% s={c2_b_dd_cmp_dof['s_drop_nats']:.4f} pass={c2_b_dd_cmp_dof['pass']} | "
          f"c2_vs_6clus A:red={report['section4_domain_ablations']['c2_real_a_vs_6cluster_null']['df_red_pct']:.2f}% pass={report['section4_domain_ablations']['c2_real_a_vs_6cluster_null']['pass']} "
          f"B:red={report['section4_domain_ablations']['c2_real_b_vs_6cluster_null']['df_red_pct']:.2f}% pass={report['section4_domain_ablations']['c2_real_b_vs_6cluster_null']['pass']}", flush=True)

    # ---- Section 5: Linguistic, morphological, length, frequency, norm confounds
    def confound_analysis(idx: Sequence[int], label: str) -> Dict[str, Any]:
        n = len(idx)
        iu = np.triu_indices(n, k=1)
        ws = [words[i] for i in idx]
        ds = [domains[i] for i in idx]
        tids = np.array([ids_a[i] for i in idx], dtype=np.float64)
        na = norms_a[idx]
        nb = norms_b[idx]
        bg = char_bigram_matrix(ws)
        bg_cos = (bg @ bg.T)[iu]
        ca_v = (xa_u[idx] @ xa_u[idx].T)[iu]
        cb_v = (xb_u[idx] @ xb_u[idx].T)[iu]

        same_d = np.array([1.0 if ds[i] == ds[j] else 0.0 for i, j in zip(iu[0], iu[1])])
        len_d = np.array([abs(len(ws[i]) - len(ws[j])) for i, j in zip(iu[0], iu[1])], dtype=np.float64)
        pref2 = np.array([1.0 if ws[i][:2] == ws[j][:2] else 0.0 for i, j in zip(iu[0], iu[1])])
        suff2 = np.array([1.0 if ws[i][-2:] == ws[j][-2:] else 0.0 for i, j in zip(iu[0], iu[1])])
        suff3 = np.array([1.0 if len(ws[i]) >= 3 and len(ws[j]) >= 3 and ws[i][-3:] == ws[j][-3:] else 0.0 for i, j in zip(iu[0], iu[1])])
        edit_sim = np.array([1.0 - levenshtein(ws[i], ws[j]) / max(len(ws[i]), len(ws[j])) for i, j in zip(iu[0], iu[1])])
        tid_d = np.abs(tids[iu[0]] - tids[iu[1]])
        ltid_d = np.abs(np.log1p(tids[iu[0]]) - np.log1p(tids[iu[1]]))
        na_d = np.abs(na[iu[0]] - na[iu[1]])
        nb_d = np.abs(nb[iu[0]] - nb[iu[1]])
        feats = {
            "same_domain": same_d,
            "len_diff": len_d,
            "char_bigram_cos": bg_cos,
            "prefix2": pref2,
            "suffix2": suff2,
            "suffix3": suff3,
            "norm_edit_sim": edit_sim,
            "tokid_diff": tid_d,
            "log_tokid_diff": ltid_d,
            "norm_diff_a": na_d,
            "norm_diff_b": nb_d,
        }
        r_raw = pearson_r(ca_v, cb_v)
        corrs = {}
        partial_r = {}
        for fn, fv in feats.items():
            corrs[fn] = {"with_a": pearson_r(fv, ca_v), "with_b": pearson_r(fv, cb_v)}
            ra = ols_residual(ca_v, [fv])
            rb = ols_residual(cb_v, [fv])
            partial_r[fn] = pearson_r(ra, rb)
        all_cols = list(feats.values())
        r_partial_all = pearson_r(ols_residual(ca_v, all_cols), ols_residual(cb_v, all_cols))
        morph_cols = [len_d, bg_cos, pref2, suff2, suff3, edit_sim, tid_d, ltid_d, na_d, nb_d]
        r_partial_nomatchdom = pearson_r(ols_residual(ca_v, morph_cols), ols_residual(cb_v, morph_cols))

        # Top 15 highest-cosine pairs in A and B
        top_a = np.argsort(-ca_v)[:15]
        top_b = np.argsort(-cb_v)[:15]
        top_pairs_a = [{"w1": ws[iu[0][t]], "w2": ws[iu[1][t]], "cos": float(ca_v[t]), "same_dom": bool(same_d[t])} for t in top_a]
        top_pairs_b = [{"w1": ws[iu[0][t]], "w2": ws[iu[1][t]], "cos": float(cb_v[t]), "same_dom": bool(same_d[t])} for t in top_b]

        return {
            "label": label,
            "r_raw": r_raw,
            "feature_corrs": corrs,
            "partial_r_single": partial_r,
            "partial_r_all_non_domain": r_partial_nomatchdom,
            "partial_r_all_incl_same_domain": r_partial_all,
            "norm_a_vs_log_tokid_r": pearson_r(na, np.log1p(tids)),
            "norm_b_vs_log_tokid_r": pearson_r(nb, np.log1p(tids)),
            "top15_pairs_a": top_pairs_a,
            "top15_pairs_b": top_pairs_b,
        }

    s5_te = confound_analysis(te_p, "primary_test_60")
    s5_all = confound_analysis(list(range(120)), "full_120")
    report["section5_confounds"] = {"primary_test_60": s5_te, "full_120": s5_all}
    print(f"[S5] test60 r_raw={s5_te['r_raw']:.4f} | partial(same_dom)={s5_te['partial_r_single']['same_domain']:.4f} "
          f"partial(bigram)={s5_te['partial_r_single']['char_bigram_cos']:.4f} "
          f"partial(edit)={s5_te['partial_r_single']['norm_edit_sim']:.4f} "
          f"partial(log_tid)={s5_te['partial_r_single']['log_tokid_diff']:.4f} "
          f"partial(all_nondom)={s5_te['partial_r_all_non_domain']:.4f} "
          f"partial(all)={s5_te['partial_r_all_incl_same_domain']:.4f}", flush=True)
    print(f"  norm_a vs log_tid r={s5_all['norm_a_vs_log_tokid_r']:.3f} | norm_b vs log_tid r={s5_all['norm_b_vs_log_tokid_r']:.3f} | "
          f"bigram vs A={s5_te['feature_corrs']['char_bigram_cos']['with_a']:.3f} B={s5_te['feature_corrs']['char_bigram_cos']['with_b']:.3f} | "
          f"edit vs A={s5_te['feature_corrs']['norm_edit_sim']['with_a']:.3f} B={s5_te['feature_corrs']['norm_edit_sim']['with_b']:.3f}", flush=True)

    # ---- Section 6: Uncurated random vocab, frequency bands, ABTT background anisotropy, C2 mundane nulls
    vocab_a = tok_a.get_vocab()
    alpha_pool: List[Tuple[int, str]] = []
    # Leading-space lowercase ASCII alpha words, len >= 3, single token in BOTH tokenizers
    seen_tid = set()
    re_alpha = re.compile(r"^[a-z]{3,}$")
    for tok_str, tid in vocab_a.items():
        if tid >= 151643 or tid in seen_tid:
            continue
        # Decode exact text (Qwen2 BPE uses G-dot \u0120 for leading space)
        if not tok_str.startswith("\u0120"):
            continue
        w = tok_str[1:]
        if not re_alpha.match(w):
            continue
        if w in words:
            continue
        ea = tok_a.encode(" " + w, add_special_tokens=False).ids
        if len(ea) != 1 or ea[0] != tid:
            continue
        # Note: identical tokenizer verified in S0, check only if not identical
        if not report["section0_integrity_repro"]["identical_tokenizers"]:
            eb = tok_b.encode(" " + w, add_special_tokens=False).ids
            if len(eb) != 1 or eb[0] != tid:
                continue
        seen_tid.add(tid)
        alpha_pool.append((int(tid), w))
    alpha_pool.sort()
    alpha_tids = np.array([p[0] for p in alpha_pool], dtype=np.int64)
    print(f"[S6] alpha_pool size={len(alpha_pool)}", flush=True)

    def eval_token_subset(tids: List[int], seed: int, n_mantel: int = 500, n_cka: int = 100) -> Dict[str, Any]:
        ra, _ = load_safetensors_rows(MODEL_A_DIR / "model.safetensors", "model.embed_tokens.weight", tids)
        rb, _ = load_catos_rows(MODEL_B_DIR / "qwen7b_catos_packed.bin", MODEL_B_DIR / "qwen7b_catos_meta.json", tids, "embed_tokens_bf16")
        if np.any(np.linalg.norm(ra, axis=1) == 0) or np.any(np.linalg.norm(rb, axis=1) == 0):
            return {"error": "zero_norm_row"}
        ua = l2_norm_rows(ra)
        ub = l2_norm_rows(rb)
        pm = np.random.default_rng(seed).permutation(len(tids))
        tr_i = sorted(int(x) for x in pm[:60])
        te_i = sorted(int(x) for x in pm[60:])
        c1 = eval_split_compact(ua, ub, tr_i, te_i, None, c1_null_60, seed + 1, n_mantel, n_cka)
        # C2 full 120
        ga = gram_metrics(ua, center=True, renorm=True)
        gb = gram_metrics(ub, center=True, renorm=True)
        ga_u = gram_metrics(ua, center=False, renorm=True)
        gb_u = gram_metrics(ub, center=False, renorm=True)
        ca = compare_c2(ga, c2_null_a)
        cb = compare_c2(gb, c2_null_b)
        return {
            "c1": c1,
            "c2_a": ca,
            "c2_b": cb,
            "c2_a_uncentered_df": ga_u["df"],
            "c2_b_uncentered_df": gb_u["df"],
            "raw_norm_corr": pearson_r(np.linalg.norm(ra, axis=1), np.linalg.norm(rb, axis=1)),
            "c1_pass": bool(c1["pass_all_c1_excl_10k_p"]),
            "c2_pass_both": bool(ca["pass"] and cb["pass"]),
        }

    # 6A: 10 uncurated random draws of 120 lowercase alpha words
    rng_s6 = np.random.default_rng(660001)
    rand_alpha = []
    for k in range(10):
        chosen = rng_s6.choice(len(alpha_pool), size=120, replace=False)
        tids = [alpha_pool[int(c)][0] for c in chosen]
        rand_alpha.append(eval_token_subset(tids, 661000 + k * 37))

    # 6B: 5 completely arbitrary token ID draws from [0, 151643)
    rand_any = []
    for k in range(5):
        tids = [int(x) for x in rng_s6.choice(151643, size=120, replace=False)]
        rand_any.append(eval_token_subset(tids, 662000 + k * 37))

    # 6C: 5 token-ID-matched random lowercase alpha words
    tid_matched = []
    used_base = set(ids_a)
    for k in range(5):
        picked = set()
        tids = []
        for tid in ids_a:
            pos = int(np.searchsorted(alpha_tids, tid))
            lo = max(0, pos - 40)
            hi = min(len(alpha_tids), pos + 40)
            cands = [int(alpha_tids[j]) for j in range(lo, hi) if int(alpha_tids[j]) not in picked and int(alpha_tids[j]) not in used_base]
            c = int(rng_s6.choice(cands))
            picked.add(c)
            tids.append(c)
        tid_matched.append(eval_token_subset(tids, 663000 + k * 37))

    # 6D: Frequency (token ID) strata for lowercase alpha words
    bands = [("0_10k", 0, 10000), ("10k_30k", 10000, 30000), ("30k_70k", 30000, 70000), ("70k_151k", 70000, 151643)]
    band_res = {}
    for bname, lo, hi in bands:
        pool_b = [tid for tid, _ in alpha_pool if lo <= tid < hi]
        tids = [int(x) for x in rng_s6.choice(pool_b, size=120, replace=False)]
        band_res[bname] = {"pool_size": len(pool_b), **eval_token_subset(tids, 664000 + lo)}

    # 6E: Background 5000-token sample anisotropy & All-but-the-Top (ABTT) ablation on curated 120 words
    bg_tids = [int(x) for x in rng_s6.choice(151643, size=5000, replace=False)]
    bg_a_raw, _ = load_safetensors_rows(MODEL_A_DIR / "model.safetensors", "model.embed_tokens.weight", bg_tids)
    bg_b_raw, _ = load_catos_rows(MODEL_B_DIR / "qwen7b_catos_packed.bin", MODEL_B_DIR / "qwen7b_catos_meta.json", bg_tids, "embed_tokens_bf16")
    bg_na = np.linalg.norm(bg_a_raw, axis=1)
    bg_nb = np.linalg.norm(bg_b_raw, axis=1)
    keep_bg = (bg_na > 0) & (bg_nb > 0)
    bg_a_raw, bg_b_raw = bg_a_raw[keep_bg], bg_b_raw[keep_bg]
    bg_tids_k = np.array(bg_tids)[keep_bg]
    bg_a_u = l2_norm_rows(bg_a_raw)
    bg_b_u = l2_norm_rows(bg_b_raw)
    mu_bg_a = np.mean(bg_a_u, axis=0, keepdims=True)
    mu_bg_b = np.mean(bg_b_u, axis=0, keepdims=True)
    bg_a_c = bg_a_u - mu_bg_a
    bg_b_c = bg_b_u - mu_bg_b
    _, s_bga, vt_bga = np.linalg.svd(bg_a_c, full_matrices=False)
    _, s_bgb, vt_bgb = np.linalg.svd(bg_b_c, full_matrices=False)

    # Background coordinate variance heterogeneity
    var_bga = np.var(bg_a_c, axis=0)
    var_bgb = np.var(bg_b_c, axis=0)
    var_120a = np.var(xa_c120, axis=0)
    var_120b = np.var(xb_c120, axis=0)
    # Outlier dimension participation ratio
    pr_var_120a = float((np.sum(var_120a) ** 2) / np.sum(var_120a ** 2))
    pr_var_120b = float((np.sum(var_120b) ** 2) / np.sum(var_120b ** 2))
    pr_var_bga = float((np.sum(var_bga) ** 2) / np.sum(var_bga ** 2))
    pr_var_bgb = float((np.sum(var_bgb) ** 2) / np.sum(var_bgb ** 2))

    # ABTT ablations on curated 120 words (remove mu_bg and top k background PCs)
    abtt_results = {}
    for k_pc in [0, 1, 3, 5, 10, 20]:
        xa_ab = xa_u - mu_bg_a
        xb_ab = xb_u - mu_bg_b
        if k_pc > 0:
            pa = vt_bga[:k_pc]
            pb = vt_bgb[:k_pc]
            xa_ab = xa_ab - (xa_ab @ pa.T) @ pa
            xb_ab = xb_ab - (xb_ab @ pb.T) @ pb
        xa_ab_u = l2_norm_rows(xa_ab)
        xb_ab_u = l2_norm_rows(xb_ab)
        c1_ab = eval_split_compact(xa_ab_u, xb_ab_u, tr_p, te_p, domains, c1_null_60, 665000 + k_pc, 1000, 100)
        ga_ab = compare_c2(gram_metrics(xa_ab_u, center=True, renorm=True), c2_null_a)
        gb_ab = compare_c2(gram_metrics(xb_ab_u, center=True, renorm=True), c2_null_b)
        abtt_results[f"k_{k_pc}"] = {"c1": c1_ab, "c2_a": ga_ab, "c2_b": gb_ab}

    # 6F: C2 mundane nulls - column-permuted (exact marginals, zero correlation) & variance-matched Gaussian!
    rng_m = np.random.default_rng(666001)
    def run_col_perm_null(x: np.ndarray, n_trials: int) -> Dict[str, Any]:
        dfs, sigs, ents = [], [], []
        n, d = x.shape
        for _ in range(n_trials):
            xp = x.copy()
            for j in range(d):
                rng_m.shuffle(xp[:, j])
            gm = gram_metrics(xp, center=True, renorm=True)
            dfs.append(gm["df"]); sigs.append(gm["sigma"]); ents.append(gm["nabla_s"])
        return {"df_mean": float(np.mean(dfs)), "df_std": float(np.std(dfs, ddof=1)),
                "sigma_mean": float(np.mean(sigs)), "sigma_std": float(np.std(sigs, ddof=1)),
                "s_mean": float(np.mean(ents)), "s_std": float(np.std(ents, ddof=1))}

    def run_varmatch_null(std_vec: np.ndarray, n: int, n_trials: int) -> Dict[str, Any]:
        dfs, sigs, ents = [], [], []
        for _ in range(n_trials):
            z = rng_m.standard_normal((n, std_vec.size)) * std_vec[None, :]
            gm = gram_metrics(z, center=True, renorm=True)
            dfs.append(gm["df"]); sigs.append(gm["sigma"]); ents.append(gm["nabla_s"])
        return {"df_mean": float(np.mean(dfs)), "df_std": float(np.std(dfs, ddof=1)),
                "sigma_mean": float(np.mean(sigs)), "sigma_std": float(np.std(sigs, ddof=1)),
                "s_mean": float(np.mean(ents)), "s_std": float(np.std(ents, ddof=1))}

    # Note: run column-permutation on raw unit vectors (preserving raw coordinate marginals/means/outliers)
    colperm_a = run_col_perm_null(xa_u, 100)
    colperm_b = run_col_perm_null(xb_u, 100)
    varmatch_120_a = run_varmatch_null(np.sqrt(var_120a), 120, 100)
    varmatch_120_b = run_varmatch_null(np.sqrt(var_120b), 120, 100)
    varmatch_bg_a = run_varmatch_null(np.sqrt(var_bga), 120, 100)
    varmatch_bg_b = run_varmatch_null(np.sqrt(var_bgb), 120, 100)

    # Coordinate-standardized (z-scored per dim using background std) real 120 words -> C2!
    xa_zbg = (xa_u - mu_bg_a) / np.sqrt(np.maximum(var_bga, 1e-12))[None, :]
    xb_zbg = (xb_u - mu_bg_b) / np.sqrt(np.maximum(var_bgb, 1e-12))[None, :]
    c2_a_zbg = compare_c2(gram_metrics(xa_zbg, center=True, renorm=True), c2_null_a)
    c2_b_zbg = compare_c2(gram_metrics(xb_zbg, center=True, renorm=True), c2_null_b)
    # Also C1 on background-z-scored embeddings
    c1_zbg = eval_split_compact(l2_norm_rows(xa_zbg), l2_norm_rows(xb_zbg), tr_p, te_p, domains, c1_null_60, 666111, 1000, 100)

    # Check raw-norm correlation and token-ID anisotropy on 5000 background tokens
    bg_cos_mu_a = bg_a_u @ l2_norm_rows(mu_bg_a)[0]
    bg_cos_mu_b = bg_b_u @ l2_norm_rows(mu_bg_b)[0]

    # Summarize random alpha (10), random any (5), tid-matched (5)
    def _sum_rand(lst: List[Dict[str, Any]]) -> Dict[str, Any]:
        good = [r for r in lst if "error" not in r]
        return {
            "n": len(good),
            "c1_pass_count": int(sum(r["c1_pass"] for r in good)),
            "c2_pass_both_count": int(sum(r["c2_pass_both"] for r in good)),
            "mantel_r_min": float(min(r["c1"]["mantel_r"] for r in good)),
            "mantel_r_mean": float(np.mean([r["c1"]["mantel_r"] for r in good])),
            "mantel_r_max": float(max(r["c1"]["mantel_r"] for r in good)),
            "cka_u_min": float(min(r["c1"]["cka_u"] for r in good)),
            "cka_u_mean": float(np.mean([r["c1"]["cka_u"] for r in good])),
            "cka_u_max": float(max(r["c1"]["cka_u"] for r in good)),
            "ridge_t1_mean": float(np.mean([r["c1"]["ridge_ab_top1"] for r in good])),
            "ridge_t5_mean": float(np.mean([r["c1"]["ridge_ab_top5"] for r in good])),
            "proc_t1_mean": float(np.mean([r["c1"]["proc_ab_top1"] for r in good])),
            "proc_t5_mean": float(np.mean([r["c1"]["proc_ab_top5"] for r in good])),
            "ridge_t1_min": float(min(r["c1"]["ridge_ab_top1"] for r in good)),
            "proc_t1_min": float(min(r["c1"]["proc_ab_top1"] for r in good)),
            "c2_a_df_mean": float(np.mean([r["c2_a"]["df"] for r in good])),
            "c2_a_red_pct_mean": float(np.mean([r["c2_a"]["df_red_pct"] for r in good])),
            "c2_a_s_drop_mean": float(np.mean([r["c2_a"]["s_drop_nats"] for r in good])),
            "c2_b_df_mean": float(np.mean([r["c2_b"]["df"] for r in good])),
            "c2_b_red_pct_mean": float(np.mean([r["c2_b"]["df_red_pct"] for r in good])),
            "c2_b_s_drop_mean": float(np.mean([r["c2_b"]["s_drop_nats"] for r in good])),
            "raw_norm_corr_mean": float(np.mean([r["raw_norm_corr"] for r in good])),
        }

    report["section6_random_vocab_and_mundane"] = {
        "alpha_pool_size": len(alpha_pool),
        "random_alpha_10_summary": _sum_rand(rand_alpha),
        "random_alpha_10_detail": rand_alpha,
        "random_any_5_summary": _sum_rand(rand_any),
        "tid_matched_alpha_5_summary": _sum_rand(tid_matched),
        "frequency_bands": band_res,
        "background_5k": {
            "n_nonzero": int(np.sum(keep_bg)),
            "raw_norm_corr_a_b": pearson_r(bg_na[keep_bg], bg_nb[keep_bg]),
            "norm_a_vs_log_tid_r": pearson_r(bg_na[keep_bg], np.log1p(bg_tids_k)),
            "norm_b_vs_log_tid_r": pearson_r(bg_nb[keep_bg], np.log1p(bg_tids_k)),
            "mu_bg_a_norm": float(np.linalg.norm(mu_bg_a)),
            "mu_bg_b_norm": float(np.linalg.norm(mu_bg_b)),
            "mean_cos_to_mu_a": float(np.mean(bg_cos_mu_a)),
            "mean_cos_to_mu_b": float(np.mean(bg_cos_mu_b)),
            "top10_sv_a": [float(v) for v in s_bga[:10]],
            "top10_sv_b": [float(v) for v in s_bgb[:10]],
            "coord_var_pr_bg_a": pr_var_bga,
            "coord_var_pr_bg_b": pr_var_bgb,
            "coord_var_pr_120_a": pr_var_120a,
            "coord_var_pr_120_b": pr_var_120b,
            "top5_coord_var_share_120_a": float(np.sum(np.sort(var_120a)[-5:]) / np.sum(var_120a)),
            "top5_coord_var_share_120_b": float(np.sum(np.sort(var_120b)[-5:]) / np.sum(var_120b)),
            "top5_coord_var_share_bg_a": float(np.sum(np.sort(var_bga)[-5:]) / np.sum(var_bga)),
            "top5_coord_var_share_bg_b": float(np.sum(np.sort(var_bgb)[-5:]) / np.sum(var_bgb)),
            "max_coord_var_over_med_120_a": float(np.max(var_120a) / np.median(var_120a)),
            "max_coord_var_over_med_120_b": float(np.max(var_120b) / np.median(var_120b)),
            "max_coord_var_over_med_bg_a": float(np.max(var_bga) / np.median(var_bga)),
            "max_coord_var_over_med_bg_b": float(np.max(var_bgb) / np.median(var_bgb)),
        },
        "abtt_curated_120": abtt_results,
        "c2_mundane_nulls": {
            "real_a_vs_col_perm_null": compare_c2(c2_a_rep, colperm_a),
            "real_b_vs_col_perm_null": compare_c2(c2_b_rep, colperm_b),
            "col_perm_a_raw": colperm_a,
            "col_perm_b_raw": colperm_b,
            "real_a_vs_varmatch_120_null": compare_c2(c2_a_rep, varmatch_120_a),
            "real_b_vs_varmatch_120_null": compare_c2(c2_b_rep, varmatch_120_b),
            "varmatch_120_a_raw": varmatch_120_a,
            "varmatch_120_b_raw": varmatch_120_b,
            "real_a_vs_varmatch_bg_null": compare_c2(c2_a_rep, varmatch_bg_a),
            "real_b_vs_varmatch_bg_null": compare_c2(c2_b_rep, varmatch_bg_b),
            "varmatch_bg_a_raw": varmatch_bg_a,
            "varmatch_bg_b_raw": varmatch_bg_b,
            "c2_a_bg_zscored_vs_sphere": c2_a_zbg,
            "c2_b_bg_zscored_vs_sphere": c2_b_zbg,
            "c1_bg_zscored": c1_zbg,
        },
    }

    for tag, sm in (
        ("rand_alpha_10", report["section6_random_vocab_and_mundane"]["random_alpha_10_summary"]),
        ("rand_any_5", report["section6_random_vocab_and_mundane"]["random_any_5_summary"]),
        ("tid_match_5", report["section6_random_vocab_and_mundane"]["tid_matched_alpha_5_summary"]),
    ):
        print(f"[S6] {tag}: c1_pass={sm['c1_pass_count']}/{sm['n']} c2_pass={sm['c2_pass_both_count']}/{sm['n']} | "
              f"r={sm['mantel_r_mean']:.3f}[{sm['mantel_r_min']:.3f},{sm['mantel_r_max']:.3f}] "
              f"cka={sm['cka_u_mean']:.3f}[{sm['cka_u_min']:.3f},{sm['cka_u_max']:.3f}] "
              f"ridge={sm['ridge_t1_mean']:.3f}/{sm['ridge_t5_mean']:.3f} proc={sm['proc_t1_mean']:.3f}/{sm['proc_t5_mean']:.3f} | "
              f"C2_A red={sm['c2_a_red_pct_mean']:.1f}% s={sm['c2_a_s_drop_mean']:.3f} | "
              f"C2_B red={sm['c2_b_red_pct_mean']:.1f}% s={sm['c2_b_s_drop_mean']:.3f}", flush=True)
    for bname, br in band_res.items():
        print(f"  band {bname} (pool={br['pool_size']}): r={br['c1']['mantel_r']:.3f} cka={br['c1']['cka_u']:.3f} "
              f"ridge={br['c1']['ridge_ab_top1']:.3f}/{br['c1']['ridge_ab_top5']:.3f} "
              f"proc={br['c1']['proc_ab_top1']:.3f}/{br['c1']['proc_ab_top5']:.3f} "
              f"C2_A red={br['c2_a']['df_red_pct']:.1f}% C2_B red={br['c2_b']['df_red_pct']:.1f}% "
              f"c1_pass={br['c1_pass']} c2_pass={br['c2_pass_both']}", flush=True)
    print(f"[S6-BG] norm_corr={report['section6_random_vocab_and_mundane']['background_5k']['raw_norm_corr_a_b']:.3f} "
          f"mu_a={report['section6_random_vocab_and_mundane']['background_5k']['mu_bg_a_norm']:.3f} "
          f"mu_b={report['section6_random_vocab_and_mundane']['background_5k']['mu_bg_b_norm']:.3f} "
          f"coord_var_pr_bg A={pr_var_bga:.1f}/1536 B={pr_var_bgb:.1f}/3584 "
          f"top5_var_share_120 A={report['section6_random_vocab_and_mundane']['background_5k']['top5_coord_var_share_120_a']:.3f} "
          f"B={report['section6_random_vocab_and_mundane']['background_5k']['top5_coord_var_share_120_b']:.3f}", flush=True)
    for k_pc in (0, 1, 3, 5, 10, 20):
        ar = abtt_results[f"k_{k_pc}"]
        print(f"  ABTT k={k_pc:2d}: r={ar['c1']['mantel_r']:.3f} cka={ar['c1']['cka_u']:.3f} "
              f"ridge={ar['c1']['ridge_ab_top1']:.3f}/{ar['c1']['ridge_ab_top5']:.3f} "
              f"proc={ar['c1']['proc_ab_top1']:.3f}/{ar['c1']['proc_ab_top5']:.3f} "
              f"C2_A red={ar['c2_a']['df_red_pct']:.1f}% C2_B red={ar['c2_b']['df_red_pct']:.1f}%", flush=True)
    cmn = report["section6_random_vocab_and_mundane"]["c2_mundane_nulls"]
    print(f"[S6-C2MUNDANE] colperm A df={colperm_a['df_mean']:.2f} vs real={c2_a_rep['df']:.2f} (red={cmn['real_a_vs_col_perm_null']['df_red_pct']:.2f}% pass={cmn['real_a_vs_col_perm_null']['pass']})", flush=True)
    print(f"[S6-C2MUNDANE] colperm B df={colperm_b['df_mean']:.2f} vs real={c2_b_rep['df']:.2f} (red={cmn['real_b_vs_col_perm_null']['df_red_pct']:.2f}% pass={cmn['real_b_vs_col_perm_null']['pass']})", flush=True)
    print(f"[S6-C2MUNDANE] varmatch120 A df={varmatch_120_a['df_mean']:.2f} | varmatch_bg A df={varmatch_bg_a['df_mean']:.2f}", flush=True)
    print(f"[S6-C2MUNDANE] varmatch120 B df={varmatch_120_b['df_mean']:.2f} | varmatch_bg B df={varmatch_bg_b['df_mean']:.2f}", flush=True)
    print(f"[S6-C2MUNDANE] zscored_by_bg A: red={c2_a_zbg['df_red_pct']:.2f}% s_drop={c2_a_zbg['s_drop_nats']:.4f} pass={c2_a_zbg['pass']} | "
          f"B: red={c2_b_zbg['df_red_pct']:.2f}% s_drop={c2_b_zbg['s_drop_nats']:.4f} pass={c2_b_zbg['pass']} | "
          f"C1_zbg r={c1_zbg['mantel_r']:.3f} cka={c1_zbg['cka_u']:.3f} proc={c1_zbg['proc_ab_top1']:.3f}/{c1_zbg['proc_ab_top5']:.3f}", flush=True)

    elapsed = float(time.perf_counter() - t0)
    report["runtime_seconds"] = elapsed
    OUT_JSON.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"REFUTE_Q34_STATS_DONE runtime_s={elapsed:.2f} out={OUT_JSON.relative_to(QDIR)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
