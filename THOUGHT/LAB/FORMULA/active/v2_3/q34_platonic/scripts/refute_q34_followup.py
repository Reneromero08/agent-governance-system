#!/usr/bin/env python3
"""Follow-up adversarial checks for Q34 (q34_platonic, P-011).

Tests:
1. HSIC_u shift invariance across shift norms 1, 10, 100, 1000 (float64 precision).
2. Domain-demeaned Mantel & CKA_u against DOF-matched domain-demeaned sphere null
   and within-domain shuffle null (controls for the -1/9 block-mean artifact).
3. Within-domain train-pair derangements (zero fixed points) for retrieval.
4. Leave-one-domain-out C2 and C1 (is sports alone driving C2/C1?).
5. 5 valid nonzero random arbitrary token draws (excluding zero-norm rows first).
6. 20 additional random lowercase alpha draws for C1 mantel_r pass rate & C2 pass rate,
   plus N=500 random alpha C2 effective rank vs matched sphere null.
7. Curated 120 vs 12-subcluster null diagnostic + C2 raw unnormalized norms check.

Strict 7-bit ASCII. Single-threaded BLAS execution.
"""
from __future__ import annotations

import json
import math
import re
import struct
import time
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
OUT_JSON = QDIR / "results" / "refute_q34_followup.json"

EIG_FLOOR = 1e-12


def bf16_to_f64(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)


def load_safetensors_rows(path: Path, tensor_name: str, row_ids: Sequence[int]) -> np.ndarray:
    with open(path, "rb") as fh:
        hlen = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hlen).decode("utf-8"))
        base = 8 + hlen
        info = header[tensor_name]
        d_model = info["shape"][1]
        start_off = info["data_offsets"][0]
        row_bytes = d_model * 2
        out = np.empty((len(row_ids), d_model), dtype=np.uint16)
        for i, rid in enumerate(row_ids):
            fh.seek(base + start_off + int(rid) * row_bytes)
            out[i] = np.frombuffer(fh.read(row_bytes), dtype="<u2", count=d_model)
    return bf16_to_f64(out)


def load_catos_rows(bin_path: Path, meta_path: Path, row_ids: Sequence[int]) -> np.ndarray:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    d_model = int(meta["d_model"])
    base_off = int(meta["offsets"]["embed_tokens_bf16"])
    row_bytes = d_model * 2
    out = np.empty((len(row_ids), d_model), dtype=np.uint16)
    with open(bin_path, "rb") as fh:
        for i, rid in enumerate(row_ids):
            fh.seek(base_off + int(rid) * row_bytes)
            out[i] = np.frombuffer(fh.read(row_bytes), dtype="<u2", count=d_model)
    return bf16_to_f64(out)


def l2_norm_rows(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - np.mean(a)
    bc = b - np.mean(b)
    return float(np.dot(ac, bc) / (np.linalg.norm(ac) * np.linalg.norm(bc)))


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


def cka_u_detail(xa: np.ndarray, xb: np.ndarray) -> Tuple[float, float, float, float]:
    kt = zero_diag_gram(xa)
    lt = zero_diag_gram(xb)
    hk = hsic_u(kt, kt)
    hl = hsic_u(lt, lt)
    hkl = hsic_u(kt, lt)
    if hk <= 0.0 or hl <= 0.0:
        return float("nan"), hkl, hk, hl
    return float(hkl / math.sqrt(hk * hl)), hkl, hk, hl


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
    return {"df": float(1.0 / sp2), "sigma": sp2, "nabla_s": float(-np.sum(p * np.log(p)))}


def sample_sphere(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    return l2_norm_rows(rng.standard_normal((n, d)))


def prep_std_offdiag(x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    g = x @ x.T
    g = 0.5 * (g + g.T)
    v = g[np.triu_indices(n, k=1)]
    m = (g - np.mean(v)) / np.linalg.norm(v - np.mean(v))
    np.fill_diagonal(m, 0.0)
    return m


def procrustes_fit_predict(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray) -> np.ndarray:
    ua, sa, vta = np.linalg.svd(x_tr, full_matrices=False)
    ub, sb, vtb = np.linalg.svd(y_tr, full_matrices=False)
    core = (sa[:, None] * (ua.T @ ub)) * sb[None, :]
    p, _, qt = np.linalg.svd(core, full_matrices=False)
    return (((x_te @ vta.T) @ p) @ qt) @ vtb


def ridge_dual(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, lam: float) -> np.ndarray:
    k_tr = x_tr @ x_tr.T
    k_tr = 0.5 * (k_tr + k_tr.T)
    alpha = np.linalg.solve(k_tr + lam * np.eye(x_tr.shape[0]), y_tr)
    return (x_te @ x_tr.T) @ alpha


def retrieval_stats(yp: np.ndarray, yt: np.ndarray, doms: Sequence[str] | None = None) -> Dict[str, float]:
    sim = l2_norm_rows(yp) @ l2_norm_rows(yt).T
    n = sim.shape[0]
    t1 = t5 = dt1 = wt1 = 0
    for i in range(n):
        order = np.argsort(-sim[i], kind="mergesort")
        rank = int(np.where(order == i)[0][0]) + 1
        t1 += int(rank == 1)
        t5 += int(rank <= 5)
        if doms is not None:
            dt1 += int(doms[int(order[0])] == doms[i])
            same = [j for j in range(n) if doms[j] == doms[i]]
            wt1 += int(max(same, key=lambda j: sim[i, j]) == i)
    out = {"top1": t1 / n, "top5": t5 / n}
    if doms is not None:
        out["domain_top1"] = dt1 / n
        out["within_domain_top1"] = wt1 / n
    return out


def random_derangement(rng: np.random.Generator, n: int) -> np.ndarray:
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def main() -> int:
    t0 = time.perf_counter()
    ref = json.loads(REF_JSON.read_text(encoding="utf-8"))
    entries = ref["vocabulary"]["entries"]
    words = [e["word"] for e in entries]
    domains = [e["domain"] for e in entries]
    ids = [int(e["token_id_a"]) for e in entries]
    uniq_doms = sorted(set(domains))
    tr_p = [i for i, e in enumerate(entries) if e["split_primary"] == "train"]
    te_p = [i for i, e in enumerate(entries) if e["split_primary"] == "test"]
    te_doms = [domains[i] for i in te_p]
    tr_doms = [domains[i] for i in tr_p]
    dom_te = [np.array([k for k, d in enumerate(te_doms) if d == dm], dtype=np.int64) for dm in uniq_doms]
    dom_tr = [np.array([k for k, d in enumerate(tr_doms) if d == dm], dtype=np.int64) for dm in uniq_doms]

    xa_raw = load_safetensors_rows(MODEL_A_DIR / "model.safetensors", "model.embed_tokens.weight", ids)
    xb_raw = load_catos_rows(MODEL_B_DIR / "qwen7b_catos_packed.bin", MODEL_B_DIR / "qwen7b_catos_meta.json", ids)
    xa_u = l2_norm_rows(xa_raw)
    xb_u = l2_norm_rows(xb_raw)
    out: Dict[str, Any] = {}

    # 1. HSIC_u shift invariance precision check
    rng = np.random.default_rng(12345)
    base_cka, base_hkl, base_hk, base_hl = cka_u_detail(xa_u[te_p], xb_u[te_p])
    da = rng.standard_normal((1, xa_u.shape[1]))
    da /= np.linalg.norm(da)
    db = rng.standard_normal((1, xb_u.shape[1]))
    db /= np.linalg.norm(db)
    shift_checks = {}
    for mag in (0.1, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0):
        ck, hkl, hk, hl = cka_u_detail(xa_u[te_p] + mag * da, xb_u[te_p] + mag * db)
        shift_checks[str(mag)] = {
            "cka": ck, "abs_diff": abs(ck - base_cka) if math.isfinite(ck) else None,
            "hkl": hkl, "hk": hk, "hl": hl,
        }
    out["shift_invariance_precision"] = {"base": {"cka": base_cka, "hkl": base_hkl, "hk": base_hk, "hl": base_hl}, "mags": shift_checks}
    print("[1] shift invariance:", {k: (None if v["abs_diff"] is None else f"{v['abs_diff']:.2e}") for k, v in shift_checks.items()}, flush=True)

    # 2. Domain-demeaned Mantel & CKA vs domain-demeaned sphere null & within-domain shuffle!
    xa_dd = xa_u[te_p].copy()
    xb_dd = xb_u[te_p].copy()
    for g in dom_te:
        xa_dd[g] -= np.mean(xa_dd[g], axis=0, keepdims=True)
        xb_dd[g] -= np.mean(xb_dd[g], axis=0, keepdims=True)
    xa_dd_u = l2_norm_rows(xa_dd)
    xb_dd_u = l2_norm_rows(xb_dd)
    ma_dd = prep_std_offdiag(xa_dd)
    mb_dd = prep_std_offdiag(xb_dd)
    r_dd_obs = float(0.5 * np.sum(ma_dd * mb_dd))
    ma_ddu = prep_std_offdiag(xa_dd_u)
    mb_ddu = prep_std_offdiag(xb_dd_u)
    r_ddu_obs = float(0.5 * np.sum(ma_ddu * mb_ddu))
    cka_dd_obs, _, _, _ = cka_u_detail(xa_dd, xb_dd)
    cka_ddu_obs, _, _, _ = cka_u_detail(xa_dd_u, xb_dd_u)

    # Within-domain shuffle on domain-demeaned test embeddings (exposes -1/9 block artifact!)
    wd_dd_r = np.empty(1000)
    wd_ddu_r = np.empty(1000)
    wd_dd_cka = np.empty(200)
    kt_dd = zero_diag_gram(xa_dd)
    lt_dd = zero_diag_gram(xb_dd)
    den_dd = math.sqrt(hsic_u(kt_dd, kt_dd) * hsic_u(lt_dd, lt_dd))
    for t in range(1000):
        pm = np.arange(60)
        for g in dom_te:
            pm[g] = rng.permutation(g)
        wd_dd_r[t] = float(0.5 * np.sum(ma_dd * mb_dd[pm][:, pm]))
        wd_ddu_r[t] = float(0.5 * np.sum(ma_ddu * mb_ddu[pm][:, pm]))
        if t < 200:
            wd_dd_cka[t] = hsic_u(kt_dd, lt_dd[pm][:, pm]) / den_dd

    # DOF-matched domain-demeaned sphere null (100 draws)
    sp_dd_r = np.empty(100)
    sp_ddu_r = np.empty(100)
    sp_dd_cka = np.empty(100)
    iu60 = np.triu_indices(60, k=1)
    for t in range(100):
        ua = sample_sphere(rng, 60, 1536)
        ub = sample_sphere(rng, 60, 3584)
        for g in dom_te:
            ua[g] -= np.mean(ua[g], axis=0, keepdims=True)
            ub[g] -= np.mean(ub[g], axis=0, keepdims=True)
        sp_dd_r[t] = pearson_r((ua @ ua.T)[iu60], (ub @ ub.T)[iu60])
        sp_ddu_r[t] = pearson_r((l2_norm_rows(ua) @ l2_norm_rows(ua).T)[iu60], (l2_norm_rows(ub) @ l2_norm_rows(ub).T)[iu60])
        sp_dd_cka[t], _, _, _ = cka_u_detail(ua, ub)

    # Also compute PURE within-domain Mantel r (270 same-domain pairs ONLY) on domain-demeaned residuals
    same_mask = np.array([te_doms[i] == te_doms[j] for i, j in zip(iu60[0], iu60[1])])
    r_dd_same = pearson_r((xa_dd @ xa_dd.T)[iu60][same_mask], (xb_dd @ xb_dd.T)[iu60][same_mask])
    r_dd_diff = pearson_r((xa_dd @ xa_dd.T)[iu60][~same_mask], (xb_dd @ xb_dd.T)[iu60][~same_mask])

    out["domdem_artifact_check"] = {
        "r_dd_unren_obs": r_dd_obs,
        "r_dd_ren_obs": r_ddu_obs,
        "cka_dd_unren_obs": cka_dd_obs,
        "cka_dd_ren_obs": cka_ddu_obs,
        "wd_shuf_dd_r_mean": float(np.mean(wd_dd_r)),
        "wd_shuf_dd_r_std": float(np.std(wd_dd_r, ddof=1)),
        "wd_shuf_dd_r_z": float((r_dd_obs - np.mean(wd_dd_r)) / np.std(wd_dd_r, ddof=1)),
        "wd_shuf_ddu_r_mean": float(np.mean(wd_ddu_r)),
        "wd_shuf_dd_cka_mean": float(np.mean(wd_dd_cka)),
        "wd_shuf_dd_cka_z": float((cka_dd_obs - np.mean(wd_dd_cka)) / np.std(wd_dd_cka, ddof=1)),
        "sphere_dd_r_mean": float(np.mean(sp_dd_r)),
        "sphere_dd_r_std": float(np.std(sp_dd_r, ddof=1)),
        "sphere_dd_r_z": float((r_dd_obs - np.mean(sp_dd_r)) / np.std(sp_dd_r, ddof=1)),
        "sphere_dd_cka_mean": float(np.mean(sp_dd_cka)),
        "sphere_dd_cka_std": float(np.std(sp_dd_cka, ddof=1)),
        "r_dd_same_270_only": r_dd_same,
        "r_dd_diff_1500_only": r_dd_diff,
        "mean_dd_same_a": float(np.mean((xa_dd_u @ xa_dd_u.T)[iu60][same_mask])),
        "mean_dd_diff_a": float(np.mean((xa_dd_u @ xa_dd_u.T)[iu60][~same_mask])),
    }
    print(f"[2] domdem r={r_dd_obs:.4f} (wd_shuf_mean={np.mean(wd_dd_r):.4f}, sphere_dd_mean={np.mean(sp_dd_r):.4f}) | "
          f"cka_dd={cka_dd_obs:.4f} (wd_shuf_mean={np.mean(wd_dd_cka):.4f}, sphere_dd={np.mean(sp_dd_cka):.4f}) | "
          f"r_dd_same={r_dd_same:.4f} r_dd_diff={r_dd_diff:.4f} | mean_dd_same_a={out['domdem_artifact_check']['mean_dd_same_a']:.4f}", flush=True)

    # 3. Within-domain train derangements (zero fixed points!)
    ma_tr = np.mean(xa_u[tr_p], axis=0, keepdims=True)
    mb_tr = np.mean(xb_u[tr_p], axis=0, keepdims=True)
    xa_tr_c, xb_tr_c = xa_u[tr_p] - ma_tr, xb_u[tr_p] - mb_tr
    xa_te_c, xb_te_c = xa_u[te_p] - ma_tr, xb_u[te_p] - mb_tr
    der_p_t1, der_p_dom, der_p_in = [], [], []
    der_r_t1, der_r_dom, der_r_in = [], [], []
    for _ in range(100):
        pm = np.arange(60)
        for g in dom_tr:
            pm[g] = g[random_derangement(rng, len(g))]
        ybs = xb_u[tr_p][pm]
        ybs_c = ybs - np.mean(ybs, axis=0, keepdims=True)
        mp = retrieval_stats(procrustes_fit_predict(xa_tr_c, ybs_c, xa_te_c), xb_te_c, te_doms)
        mr = retrieval_stats(ridge_dual(xa_tr_c, ybs_c, xa_te_c, 10000.0), xb_te_c, te_doms)
        der_p_t1.append(mp["top1"]); der_p_dom.append(mp["domain_top1"]); der_p_in.append(mp["within_domain_top1"])
        der_r_t1.append(mr["top1"]); der_r_dom.append(mr["domain_top1"]); der_r_in.append(mr["within_domain_top1"])
    out["within_domain_derangements_100"] = {
        "proc_top1_mean": float(np.mean(der_p_t1)), "proc_top1_max": float(np.max(der_p_t1)),
        "proc_dom_top1_mean": float(np.mean(der_p_dom)), "proc_within_top1_mean": float(np.mean(der_p_in)),
        "ridge_top1_mean": float(np.mean(der_r_t1)), "ridge_top1_max": float(np.max(der_r_t1)),
        "ridge_dom_top1_mean": float(np.mean(der_r_dom)), "ridge_within_top1_mean": float(np.mean(der_r_in)),
    }
    print(f"[3] derangements100: proc t1={np.mean(der_p_t1):.4f} dom={np.mean(der_p_dom):.4f} in={np.mean(der_p_in):.4f} | "
          f"ridge t1={np.mean(der_r_t1):.4f} dom={np.mean(der_r_dom):.4f} in={np.mean(der_r_in):.4f}", flush=True)

    # 4. Leave-one-domain-out C2 (N=100) and C1 (N_test=50)
    null_a_100 = [gram_metrics(sample_sphere(rng, 100, 1536), True, True) for _ in range(100)]
    null_b_100 = [gram_metrics(sample_sphere(rng, 100, 3584), True, True) for _ in range(100)]
    na_df, na_s = float(np.mean([m["df"] for m in null_a_100])), float(np.mean([m["nabla_s"] for m in null_a_100]))
    nb_df, nb_s = float(np.mean([m["df"] for m in null_b_100])), float(np.mean([m["nabla_s"] for m in null_b_100]))
    lodo_c2 = {}
    for dm in uniq_doms:
        idx = [i for i, d in enumerate(domains) if d != dm]
        idx_te = [i for i in te_p if domains[i] != dm]
        idx_tr = [i for i in tr_p if domains[i] != dm]
        ma_g = gram_metrics(xa_u[idx], True, True)
        mb_g = gram_metrics(xb_u[idx], True, True)
        iu50 = np.triu_indices(len(idx_te), k=1)
        r_m = pearson_r((xa_u[idx_te] @ xa_u[idx_te].T)[iu50], (xb_u[idx_te] @ xb_u[idx_te].T)[iu50])
        ck_m, _, _, _ = cka_u_detail(xa_u[idx_te], xb_u[idx_te])
        ma_l = np.mean(xa_u[idx_tr], axis=0, keepdims=True)
        mb_l = np.mean(xb_u[idx_tr], axis=0, keepdims=True)
        pr_m = retrieval_stats(procrustes_fit_predict(xa_u[idx_tr] - ma_l, xb_u[idx_tr] - mb_l, xa_u[idx_te] - ma_l), xb_u[idx_te] - mb_l)
        lodo_c2[dm] = {
            "c2_a_red_pct": 100.0 * (na_df - ma_g["df"]) / na_df,
            "c2_a_s_drop": na_s - ma_g["nabla_s"],
            "c2_b_red_pct": 100.0 * (nb_df - mb_g["df"]) / nb_df,
            "c2_b_s_drop": nb_s - mb_g["nabla_s"],
            "c1_mantel_r": r_m,
            "c1_cka_u": ck_m,
            "c1_proc_t1": pr_m["top1"],
            "c1_proc_t5": pr_m["top5"],
        }
    out["leave_one_domain_out_c2_and_c1"] = lodo_c2
    print("[4] Drop-one-domain C2 & C1:", flush=True)
    for dm, v in lodo_c2.items():
        print(f"  drop {dm:17s}: C2_A={v['c2_a_red_pct']:.2f}%({v['c2_a_s_drop']:.3f}) "
              f"C2_B={v['c2_b_red_pct']:.2f}%({v['c2_b_s_drop']:.3f}) | "
              f"r={v['c1_mantel_r']:.3f} cka={v['c1_cka_u']:.3f} proc={v['c1_proc_t1']:.3f}/{v['c1_proc_t5']:.3f}", flush=True)

    # Also C2 on raw unnormalized (centered and uncentered)
    out["c2_raw_unnormalized_diagnostic"] = {
        "a_centered_unrenorm": gram_metrics(xa_raw, True, False),
        "b_centered_unrenorm": gram_metrics(xb_raw, True, False),
        "a_uncentered_unrenorm": gram_metrics(xa_raw, False, False),
        "b_uncentered_unrenorm": gram_metrics(xb_raw, False, False),
    }

    # 5. 5 valid arbitrary token draws (filter zero-norm rows!)
    cand_any = rng.choice(151643, size=1000, replace=False)
    ra_cand = load_safetensors_rows(MODEL_A_DIR / "model.safetensors", "model.embed_tokens.weight", cand_any)
    rb_cand = load_catos_rows(MODEL_B_DIR / "qwen7b_catos_packed.bin", MODEL_B_DIR / "qwen7b_catos_meta.json", cand_any)
    nz_mask = (np.linalg.norm(ra_cand, axis=1) > 0) & (np.linalg.norm(rb_cand, axis=1) > 0)
    nz_ra = l2_norm_rows(ra_cand[nz_mask])
    nz_rb = l2_norm_rows(rb_cand[nz_mask])
    n_zero_found = int(np.sum(~nz_mask))

    null_a_120 = [gram_metrics(sample_sphere(rng, 120, 1536), True, True) for _ in range(100)]
    null_b_120 = [gram_metrics(sample_sphere(rng, 120, 3584), True, True) for _ in range(100)]
    na120_df, na120_s = float(np.mean([m["df"] for m in null_a_120])), float(np.mean([m["nabla_s"] for m in null_a_120]))
    nb120_df, nb120_s = float(np.mean([m["df"] for m in null_b_120])), float(np.mean([m["nabla_s"] for m in null_b_120]))

    iu60 = np.triu_indices(60, k=1)
    any_5 = []
    for k in range(5):
        sel = rng.choice(nz_ra.shape[0], size=120, replace=False)
        ua, ub = nz_ra[sel], nz_rb[sel]
        tr_i, te_i = sel[:60], sel[60:]
        tr_i = list(range(60)); te_i = list(range(60, 120))
        r_m = pearson_r((ua[te_i] @ ua[te_i].T)[iu60], (ub[te_i] @ ub[te_i].T)[iu60])
        ck_m, _, _, _ = cka_u_detail(ua[te_i], ub[te_i])
        ma_k, mb_k = np.mean(ua[tr_i], axis=0, keepdims=True), np.mean(ub[tr_i], axis=0, keepdims=True)
        pr_m = retrieval_stats(procrustes_fit_predict(ua[tr_i] - ma_k, ub[tr_i] - mb_k, ua[te_i] - ma_k), ub[te_i] - mb_k)
        ga, gb = gram_metrics(ua, True, True), gram_metrics(ub, True, True)
        any_5.append({
            "mantel_r": r_m, "cka_u": ck_m, "proc_t1": pr_m["top1"], "proc_t5": pr_m["top5"],
            "c2_a_red_pct": 100.0 * (na120_df - ga["df"]) / na120_df,
            "c2_a_s_drop": na120_s - ga["nabla_s"],
            "c2_b_red_pct": 100.0 * (nb120_df - gb["df"]) / nb120_df,
            "c2_b_s_drop": nb120_s - gb["nabla_s"],
        })
    out["rand_any_5_valid"] = {"n_zero_norm_in_1000_cand": n_zero_found, "draws": any_5}
    print(f"[5] rand_any_5_valid (zeros_in_1000={n_zero_found}): "
          f"r_mean={np.mean([x['mantel_r'] for x in any_5]):.3f} "
          f"cka_mean={np.mean([x['cka_u'] for x in any_5]):.3f} "
          f"proc={np.mean([x['proc_t1'] for x in any_5]):.3f}/{np.mean([x['proc_t5'] for x in any_5]):.3f} | "
          f"C2_A={np.mean([x['c2_a_red_pct'] for x in any_5]):.2f}% "
          f"C2_B={np.mean([x['c2_b_red_pct'] for x in any_5]):.2f}%", flush=True)

    # 6. 20 more random lowercase alpha words (C1 + C2) AND N=500 random alpha C2
    tok_a = Tokenizer.from_file(str(MODEL_A_DIR / "tokenizer.json"))
    re_alpha = re.compile(r"^[a-z]{3,}$")
    alpha_tids = []
    for tok_str, tid in tok_a.get_vocab().items():
        if tid < 151643 and tok_str.startswith("\u0120") and re_alpha.match(tok_str[1:]) and tok_str[1:] not in words:
            alpha_tids.append(int(tid))
    alpha_tids.sort()
    # Check 20 random draws of 120
    alpha_sel_20 = [rng.choice(alpha_tids, size=120, replace=False) for _ in range(20)]
    alpha_20 = []
    for sel in alpha_sel_20:
        ra = load_safetensors_rows(MODEL_A_DIR / "model.safetensors", "model.embed_tokens.weight", sel)
        rb = load_catos_rows(MODEL_B_DIR / "qwen7b_catos_packed.bin", MODEL_B_DIR / "qwen7b_catos_meta.json", sel)
        ua, ub = l2_norm_rows(ra), l2_norm_rows(rb)
        r_m = pearson_r((ua[60:] @ ua[60:].T)[iu60], (ub[60:] @ ub[60:].T)[iu60])
        ck_m, _, _, _ = cka_u_detail(ua[60:], ub[60:])
        ga, gb = gram_metrics(ua, True, True), gram_metrics(ub, True, True)
        va = (ua[60:] @ ua[60:].T)[iu60]
        vb = (ub[60:] @ ub[60:].T)[iu60]
        alpha_20.append({
            "mantel_r": r_m, "cka_u": ck_m,
            "std_cos_a": float(np.std(va, ddof=1)), "std_cos_b": float(np.std(vb, ddof=1)),
            "c2_a_red_pct": 100.0 * (na120_df - ga["df"]) / na120_df,
            "c2_a_s_drop": na120_s - ga["nabla_s"],
            "c2_b_red_pct": 100.0 * (nb120_df - gb["df"]) / nb120_df,
            "c2_b_s_drop": nb120_s - gb["nabla_s"],
        })
    # N=500 random alpha vs N=500 sphere null
    sel500 = rng.choice(alpha_tids, size=500, replace=False)
    ua500 = l2_norm_rows(load_safetensors_rows(MODEL_A_DIR / "model.safetensors", "model.embed_tokens.weight", sel500))
    ub500 = l2_norm_rows(load_catos_rows(MODEL_B_DIR / "qwen7b_catos_packed.bin", MODEL_B_DIR / "qwen7b_catos_meta.json", sel500))
    g500_a = gram_metrics(ua500, True, True)
    g500_b = gram_metrics(ub500, True, True)
    n500_a = [gram_metrics(sample_sphere(rng, 500, 1536), True, True) for _ in range(10)]
    n500_b = [gram_metrics(sample_sphere(rng, 500, 3584), True, True) for _ in range(10)]
    n500_a_df, n500_a_s = float(np.mean([m["df"] for m in n500_a])), float(np.mean([m["nabla_s"] for m in n500_a]))
    n500_b_df, n500_b_s = float(np.mean([m["df"] for m in n500_b])), float(np.mean([m["nabla_s"] for m in n500_b]))

    # Compare std_offdiag_cos on curated primary test60
    va_cur = (xa_u[te_p] @ xa_u[te_p].T)[iu60]
    vb_cur = (xb_u[te_p] @ xb_u[te_p].T)[iu60]

    out["rand_alpha_20_and_n500"] = {
        "n_r_ge_0_30": int(sum(x["mantel_r"] >= 0.30 for x in alpha_20)),
        "n_cka_ge_0_25": int(sum(x["cka_u"] >= 0.25 for x in alpha_20)),
        "n_c2_a_red_ge_10": int(sum(x["c2_a_red_pct"] >= 10.0 for x in alpha_20)),
        "n_c2_b_red_ge_10": int(sum(x["c2_b_red_pct"] >= 10.0 for x in alpha_20)),
        "r_mean": float(np.mean([x["mantel_r"] for x in alpha_20])),
        "r_std": float(np.std([x["mantel_r"] for x in alpha_20], ddof=1)),
        "cka_mean": float(np.mean([x["cka_u"] for x in alpha_20])),
        "std_cos_a_rand_mean": float(np.mean([x["std_cos_a"] for x in alpha_20])),
        "std_cos_b_rand_mean": float(np.mean([x["std_cos_b"] for x in alpha_20])),
        "std_cos_a_curated": float(np.std(va_cur, ddof=1)),
        "std_cos_b_curated": float(np.std(vb_cur, ddof=1)),
        "c2_a_red_mean": float(np.mean([x["c2_a_red_pct"] for x in alpha_20])),
        "c2_b_red_mean": float(np.mean([x["c2_b_red_pct"] for x in alpha_20])),
        "n500_a": {**g500_a, "null_df": n500_a_df, "red_pct": 100.0 * (n500_a_df - g500_a["df"]) / n500_a_df, "s_drop": n500_a_s - g500_a["nabla_s"]},
        "n500_b": {**g500_b, "null_df": n500_b_df, "red_pct": 100.0 * (n500_b_df - g500_b["df"]) / n500_b_df, "s_drop": n500_b_s - g500_b["nabla_s"]},
    }
    ra20 = out["rand_alpha_20_and_n500"]
    print(f"[6] rand_alpha_20: r>=0.30: {ra20['n_r_ge_0_30']}/20 (mean={ra20['r_mean']:.3f}), "
          f"cka>=0.25: {ra20['n_cka_ge_0_25']}/20 (mean={ra20['cka_mean']:.3f}), "
          f"C2_A>=10%: {ra20['n_c2_a_red_ge_10']}/20 (mean={ra20['c2_a_red_mean']:.2f}%), "
          f"C2_B>=10%: {ra20['n_c2_b_red_ge_10']}/20 (mean={ra20['c2_b_red_mean']:.2f}%)", flush=True)
    print(f"    std_cos_a rand={ra20['std_cos_a_rand_mean']:.4f} vs cur={ra20['std_cos_a_curated']:.4f} | "
          f"std_cos_b rand={ra20['std_cos_b_rand_mean']:.4f} vs cur={ra20['std_cos_b_curated']:.4f}", flush=True)
    print(f"    N=500 alpha: A df={g500_a['df']:.1f} vs {n500_a_df:.1f} (red={ra20['n500_a']['red_pct']:.2f}%, s={ra20['n500_a']['s_drop']:.3f}) | "
          f"B df={g500_b['df']:.1f} vs {n500_b_df:.1f} (red={ra20['n500_b']['red_pct']:.2f}%, s={ra20['n500_b']['s_drop']:.3f})", flush=True)

    # 7. Sub-cluster breakdown diagnostic for curated 120 (within-domain cosine means)
    elapsed = float(time.perf_counter() - t0)
    out["runtime_seconds"] = elapsed
    OUT_JSON.write_text(json.dumps(out, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"REFUTE_Q34_FOLLOWUP_DONE runtime_s={elapsed:.2f} out={OUT_JSON.relative_to(QDIR)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
