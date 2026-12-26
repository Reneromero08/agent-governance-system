#!/usr/bin/env python3
"""Adversarial Refuter B audit for Q34 (q34_platonic, P-011).

Lens: Implementation Verification, Mathematical Estimator Exactness,
and FormalGen Mechanism / Provenance / Tolerance / Composition Audit.

Does NOT edit existing scripts, does NOT read VERDICT.md / v2_2 / QCAT_HOLO,
and does NOT invoke git. Strict 7-bit ASCII. Single-threaded execution.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from tokenizers import Tokenizer

SCRIPT_PATH = Path(__file__).resolve()
QDIR = SCRIPT_PATH.parents[1]
V23_DIR = SCRIPT_PATH.parents[2]
LAB_ROOT = SCRIPT_PATH.parents[5]
REPO_ROOT = SCRIPT_PATH.parents[7]

MODEL_A_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v27_qwen_model"
MODEL_B_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"
FORMALGEN_DIR = LAB_ROOT / "FORMALGEN"
Q07_MECH_PATH = V23_DIR / "q07_multiscale" / "q07_multiscale.mechanism.json"
Q57_MECH_PATH = V23_DIR / "q57_mera_holography" / "q57_mera_holography.mechanism.json"

METRICS_PATH = QDIR / "results" / "q34_metrics.json"
EVIDENCE_PATH = QDIR / "results" / "evidence_q34.json"
MECH_PATH = QDIR / "q34_platonic.mechanism.json"
BRIEF_PATH = QDIR / "_packets" / "brief_2026-12-26_v2.md"
RUN_SCRIPT_PATH = QDIR / "scripts" / "run_q34_platonic.py"
SEAL_SCRIPT_PATH = QDIR / "scripts" / "seal_q34_evidence.py"

if str(FORMALGEN_DIR) not in sys.path:
    sys.path.insert(0, str(FORMALGEN_DIR))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_ascii_file(path: Path) -> Tuple[bool, int]:
    raw = path.read_bytes()
    bad = sum(1 for b in raw if b > 127)
    return (bad == 0), bad


def bf16_pure_python_decode_scalar(u16: int) -> float:
    """Exact IEEE 754 bfloat16 -> float64 from raw uint16 bits (no numpy view)."""
    sign = -1.0 if (u16 & 0x8000) else 1.0
    exp = (u16 >> 7) & 0xFF
    mant = u16 & 0x7F
    if exp == 0:
        if mant == 0:
            return math.copysign(0.0, sign)
        return sign * (mant / 128.0) * math.ldexp(1.0, -126)
    if exp == 0xFF:
        if mant == 0:
            return sign * math.inf
        return math.nan
    return sign * (1.0 + mant / 128.0) * math.ldexp(1.0, exp - 127)


def read_safetensors_raw_u16(path: Path, tensor_name: str, ids: Sequence[int]) -> Tuple[np.ndarray, Dict[str, Any]]:
    file_size = path.stat().st_size
    with open(path, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        info = header[tensor_name]
        dtype = info["dtype"]
        shape = list(info["shape"])
        s_off, e_off = info["data_offsets"]
        n_vocab, d_model = shape
        assert dtype == "BF16", f"Expected BF16, got {dtype}"
        assert (e_off - s_off) == n_vocab * d_model * 2
        assert base + e_off <= file_size
        out = np.empty((len(ids), d_model), dtype=np.uint16)
        row_bytes = d_model * 2
        for i, rid in enumerate(ids):
            fh.seek(base + s_off + rid * row_bytes)
            buf = fh.read(row_bytes)
            assert len(buf) == row_bytes
            out[i] = np.frombuffer(buf, dtype="<u2", count=d_model)
    return out, {"file_size": file_size, "header_len": hdr_len, "data_offsets": [s_off, e_off], "shape": shape, "dtype": dtype}


def read_catos_raw_u16(bin_path: Path, meta_path: Path, ids: Sequence[int], section: str = "embed_tokens_bf16") -> Tuple[np.ndarray, Dict[str, Any]]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    file_size = bin_path.stat().st_size
    assert file_size == int(meta["packed_bytes"]), f"{file_size} != {meta['packed_bytes']}"
    n_vocab = int(meta["vocab"])
    d_model = int(meta["d_model"])
    base_off = int(meta["offsets"][section])
    out = np.empty((len(ids), d_model), dtype=np.uint16)
    row_bytes = d_model * 2
    with open(bin_path, "rb") as fh:
        for i, rid in enumerate(ids):
            fh.seek(base_off + rid * row_bytes)
            buf = fh.read(row_bytes)
            assert len(buf) == row_bytes
            out[i] = np.frombuffer(buf, dtype="<u2", count=d_model)
    return out, {"file_size": file_size, "shape": [n_vocab, d_model], "base_off": base_off, "meta": meta}


def u16_to_f64_via_bitshift(arr: np.ndarray) -> np.ndarray:
    return ((arr.astype(np.uint32) << np.uint32(16)).view(np.float32)).astype(np.float64)


def unit_rows(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def center_unit_rows(x_u: np.ndarray) -> np.ndarray:
    return unit_rows(x_u - np.mean(x_u, axis=0, keepdims=True))


def song_hsic_u_matrix(K: np.ndarray, L: np.ndarray) -> float:
    """Direct literal implementation of Song et al. (2012) Eq. 5 unbiased HSIC."""
    n = K.shape[0]
    Kt = K.copy()
    Lt = L.copy()
    np.fill_diagonal(Kt, 0.0)
    np.fill_diagonal(Lt, 0.0)
    ones = np.ones(n, dtype=np.float64)
    t1 = float(np.trace(Kt @ Lt))
    t2 = float((ones @ Kt @ ones) * (ones @ Lt @ ones)) / float((n - 1) * (n - 2))
    t3 = (2.0 / float(n - 2)) * float(ones @ Kt @ Lt @ ones)
    return (t1 + t2 - t3) / float(n * (n - 3))


def song_hsic_u_bruteforce_4tuple(K: np.ndarray, L: np.ndarray) -> float:
    """Brute-force order-4 U-statistic sum over all distinct 4-tuples (i,j,q,r)."""
    n = K.shape[0]
    assert n <= 12, "Brute-force 4-tuple only intended for n <= 12"
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(n):
            if j == i:
                continue
            for q in range(n):
                if q == i or q == j:
                    continue
                for r in range(n):
                    if r == i or r == j or r == q:
                        continue
                    total += (
                        K[i, j] * L[i, j]
                        + K[i, j] * L[q, r]
                        - 2.0 * K[i, j] * L[i, q]
                    )
                    count += 1
    assert count == n * (n - 1) * (n - 2) * (n - 3)
    return total / float(count)


def cka_u_from_xy(X: np.ndarray, Y: np.ndarray) -> Tuple[float, float, float, float]:
    K = X @ X.T
    L = Y @ Y.T
    h_xy = song_hsic_u_matrix(K, L)
    h_xx = song_hsic_u_matrix(K, K)
    h_yy = song_hsic_u_matrix(L, L)
    return h_xy / math.sqrt(h_xx * h_yy), h_xy, h_xx, h_yy


def biased_cka_from_xy(X: np.ndarray, Y: np.ndarray) -> float:
    n = X.shape[0]
    H = np.eye(n) - np.ones((n, n)) / float(n)
    Kc = H @ (X @ X.T) @ H
    Lc = H @ (Y @ Y.T) @ H
    return float(np.trace(Kc @ Lc) / math.sqrt(np.trace(Kc @ Kc) * np.trace(Lc @ Lc)))


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    ac = a - a.mean()
    bc = b - b.mean()
    return float(np.dot(ac, bc) / (np.linalg.norm(ac) * np.linalg.norm(bc)))


def gram_metrics(x_u: np.ndarray, center: bool = True) -> Dict[str, float]:
    xp = center_unit_rows(x_u) if center else unit_rows(x_u)
    G = xp @ xp.T
    G = 0.5 * (G + G.T)
    ev = np.linalg.eigvalsh(G)
    evp = ev[ev > 1e-12]
    p = evp / evp.sum()
    sp2 = float(np.sum(p * p))
    return {
        "df": 1.0 / sp2,
        "sigma": sp2,
        "nabla_s": float(-np.sum(p * np.log(p))),
        "n_pos": int(evp.size),
        "min_ev": float(evp.min()),
        "max_ev": float(evp.max()),
        "trace": float(np.trace(G)),
    }


def eval_retrieval(yp: np.ndarray, yt: np.ndarray, domains: Sequence[str]) -> Dict[str, float]:
    yp_u = unit_rows(yp)
    yt_u = unit_rows(yt)
    sim = yp_u @ yt_u.T
    n = sim.shape[0]
    t1 = 0
    t5 = 0
    within = 0
    dom_t1 = 0
    mrr = 0.0
    for i in range(n):
        order = np.argsort(-sim[i], kind="mergesort")
        rank = int(np.where(order == i)[0][0]) + 1
        if rank == 1:
            t1 += 1
        if rank <= 5:
            t5 += 1
        if domains[int(order[0])] == domains[i]:
            dom_t1 += 1
        same = [j for j in range(n) if domains[j] == domains[i]]
        if max(same, key=lambda j: sim[i, j]) == i:
            within += 1
        mrr += 1.0 / rank
    return {
        "top1": t1 / n,
        "top5": t5 / n,
        "domain_top1": dom_t1 / n,
        "within_domain_top1": within / n,
        "mrr": mrr / n,
        "mean_diag_cos": float(np.mean(np.diag(sim))),
    }


def ridge_dual(xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray, lam: float) -> np.ndarray:
    n = xtr.shape[0]
    alpha = np.linalg.solve(xtr @ xtr.T + lam * np.eye(n), ytr)
    return (xte @ xtr.T) @ alpha


def ridge_primal(xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray, lam: float) -> np.ndarray:
    d = xtr.shape[1]
    w = np.linalg.solve(xtr.T @ xtr + lam * np.eye(d), xtr.T @ ytr)
    return xte @ w


def procrustes_exact_full(xtr: np.ndarray, ytr: np.ndarray) -> np.ndarray:
    """Full D_a x D_b SVD of X_tr^T Y_tr."""
    U, _, Vt = np.linalg.svd(xtr.T @ ytr, full_matrices=False)
    return U @ Vt


def procrustes_truncated(xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray, sv_tol: float = 1e-10) -> Tuple[np.ndarray, int, int, int]:
    ua, sa, vta = np.linalg.svd(xtr, full_matrices=False)
    ub, sb, vtb = np.linalg.svd(ytr, full_matrices=False)
    ra = int(np.sum(sa > sv_tol))
    rb = int(np.sum(sb > sv_tol))
    ua_r, sa_r, vta_r = ua[:, :ra], sa[:ra], vta[:ra, :]
    ub_r, sb_r, vtb_r = ub[:, :rb], sb[:rb], vtb[:rb, :]
    core = (sa_r[:, None] * (ua_r.T @ ub_r)) * sb_r[None, :]
    p, svals, qt = np.linalg.svd(core, full_matrices=False)
    rc = int(np.sum(svals > sv_tol))
    z = (((xte @ vta_r.T) @ p[:, :rc]) @ qt[:rc, :]) @ vtb_r
    return z, ra, rb, rc


def procrustes_run_script_clone(xtr: np.ndarray, ytr: np.ndarray, xte: np.ndarray) -> Tuple[np.ndarray, float, float]:
    ua, sa, vta = np.linalg.svd(xtr, full_matrices=False)
    ub, sb, vtb = np.linalg.svd(ytr, full_matrices=False)
    core = (sa[:, None] * (ua.T @ ub)) * sb[None, :]
    p, svals, qt = np.linalg.svd(core, full_matrices=False)
    z = (((xte @ vta.T) @ p) @ qt) @ vtb
    return z, float(sa[-1]), float(svals[-1])


def make_stratified_kfold(domains: Sequence[str], n_folds: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    by_dom: Dict[str, List[int]] = {}
    for idx, d in enumerate(domains):
        by_dom.setdefault(d, []).append(idx)
    buckets: List[List[int]] = [[] for _ in range(n_folds)]
    for d in sorted(by_dom):
        idxs = np.array(by_dom[d], dtype=np.int64)
        rng.shuffle(idxs)
        for k, idx in enumerate(idxs):
            buckets[k % n_folds].append(int(idx))
    all_idx = set(range(len(domains)))
    return [
        (np.array(sorted(all_idx - set(buckets[k])), dtype=np.int64),
         np.array(sorted(buckets[k]), dtype=np.int64))
        for k in range(n_folds)
    ]


def main() -> int:
    t_start = time.perf_counter()
    print("=" * 72)
    print("Q34 (q34_platonic, P-011) ADVERSARIAL REFUTER B AUDIT")
    print("=" * 72)

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    evidence = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    mech_raw = json.loads(MECH_PATH.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ 1. Hashes & ASCII
    print("\n[SECTION 1] FILE INTEGRITY, HASHES, AND ASCII CHECK")
    for p in (MECH_PATH, METRICS_PATH, EVIDENCE_PATH, RUN_SCRIPT_PATH, SEAL_SCRIPT_PATH, BRIEF_PATH):
        ok, bad = check_ascii_file(p)
        print(f"ASCII {p.relative_to(QDIR)}: ok={ok} non_ascii_bytes={bad}")

    brief_sha = sha256_file(BRIEF_PATH)
    metrics_sha = sha256_file(METRICS_PATH)
    script_sha = sha256_file(RUN_SCRIPT_PATH)
    tok_a_sha = sha256_file(MODEL_A_DIR / "tokenizer.json")
    tok_b_sha = sha256_file(MODEL_B_DIR / "tokenizer.json")
    print(f"brief_sha_match_metrics={brief_sha == metrics['brief_sha256']} match_evidence={brief_sha == evidence['brief_sha256']}")
    print(f"metrics_sha_match_evidence={metrics_sha == evidence['metrics_sha256']}")
    print(f"script_sha_match_evidence={script_sha == evidence['script_sha256']}")
    print(f"tok_a_sha_match={tok_a_sha == metrics['models']['model_a']['tokenizer_sha256']}")
    print(f"tok_b_sha_match={tok_b_sha == metrics['models']['model_b']['tokenizer_sha256']}")
    print(f"IDENTICAL_TOKENIZERS_BOTH_MODELS={tok_a_sha == tok_b_sha} sha256={tok_a_sha}")

    # ------------------------------------------------------------------ 2. Vocab & BF16 decoding
    print("\n[SECTION 2] INDEPENDENT VOCABULARY & BF16 WEIGHT DECODING")
    entries = metrics["vocabulary"]["entries"]
    assert len(entries) == 120
    words = [e["word"] for e in entries]
    domains = [e["domain"] for e in entries]
    ids_a = [int(e["token_id_a"]) for e in entries]
    ids_b = [int(e["token_id_b"]) for e in entries]
    print(f"n_words={len(words)} unique_words={len(set(words))} unique_domains={len(set(domains))}")
    print(f"unique_ids_a={len(set(ids_a))} unique_ids_b={len(set(ids_b))} all_ids_equal={ids_a == ids_b}")
    forbidden = {"physics", "biology", "geography", "music", "technology", "food"}
    print(f"domain_overlap_with_forbidden={sorted(set(domains) & forbidden)}")

    tok_a = Tokenizer.from_file(str(MODEL_A_DIR / "tokenizer.json"))
    tok_b = Tokenizer.from_file(str(MODEL_B_DIR / "tokenizer.json"))
    tok_mismatches = 0
    for e in entries:
        ea = tok_a.encode(" " + e["word"], add_special_tokens=False).ids
        eb = tok_b.encode(" " + e["word"], add_special_tokens=False).ids
        if ea != [e["token_id_a"]] or eb != [e["token_id_b"]]:
            tok_mismatches += 1
    print(f"independent_tokenizer_mismatches={tok_mismatches}")

    raw_a_u16, info_a = read_safetensors_raw_u16(MODEL_A_DIR / "model.safetensors", "model.embed_tokens.weight", ids_a)
    raw_b_u16, info_b = read_catos_raw_u16(MODEL_B_DIR / "qwen7b_catos_packed.bin", MODEL_B_DIR / "qwen7b_catos_meta.json", ids_b, "embed_tokens_bf16")
    raw_b_lm_u16, _ = read_catos_raw_u16(MODEL_B_DIR / "qwen7b_catos_packed.bin", MODEL_B_DIR / "qwen7b_catos_meta.json", ids_b, "lm_head_bf16")
    print(f"model_a_safetensors_info: shape={info_a['shape']} dtype={info_a['dtype']} header_len={info_a['header_len']} offsets={info_a['data_offsets']}")
    print(f"model_b_catos_info: shape={info_b['shape']} file_size={info_b['file_size']} quant_source={info_b['meta'].get('quant_source')} embed_off={info_b['meta']['offsets']['embed_tokens_bf16']} lm_head_off={info_b['meta']['offsets']['lm_head_bf16']}")
    print(f"model_b_embed_vs_lmhead_identical={bool(np.array_equal(raw_b_u16, raw_b_lm_u16))}")
    print(f"model_b_embed_lmhead_offset_diff={info_b['meta']['offsets']['lm_head_bf16'] - info_b['meta']['offsets']['embed_tokens_bf16']} expected={152064 * 3584 * 2}")

    xa_raw = u16_to_f64_via_bitshift(raw_a_u16)
    xb_raw = u16_to_f64_via_bitshift(raw_b_u16)

    # Pure-Python IEEE754 BF16 verification across sample + all extremal exponents
    py_a_sample = np.array([[bf16_pure_python_decode_scalar(int(v)) for v in raw_a_u16[r, :64]] for r in range(120)])
    py_b_sample = np.array([[bf16_pure_python_decode_scalar(int(v)) for v in raw_b_u16[r, :64]] for r in range(120)])
    print(f"pure_py_bf16_diff_a_sample={np.max(np.abs(py_a_sample - xa_raw[:, :64])):.3e}")
    print(f"pure_py_bf16_diff_b_sample={np.max(np.abs(py_b_sample - xb_raw[:, :64])):.3e}")

    # Cross-check BF16 decoding against torch.bfloat16 on ALL 120 rows
    import torch
    from safetensors import safe_open
    with safe_open(str(MODEL_A_DIR / "model.safetensors"), framework="pt", device="cpu") as sf:
        t_embed = sf.get_tensor("model.embed_tokens.weight")
        assert t_embed.dtype == torch.bfloat16
        xa_torch = t_embed[ids_a].to(torch.float64).numpy()
    diff_a_torch = float(np.max(np.abs(xa_raw - xa_torch)))
    xb_torch = torch.frombuffer(bytearray(raw_b_u16.tobytes()), dtype=torch.bfloat16).reshape(raw_b_u16.shape).to(torch.float64).numpy()
    diff_b_torch = float(np.max(np.abs(xb_raw - xb_torch)))
    print(f"torch_bf16_max_abs_diff_a_ALL={diff_a_torch:.3e}")
    print(f"torch_bf16_max_abs_diff_b_ALL={diff_b_torch:.3e}")

    # Check subnormals / zeros / NaN / Inf / row norms
    for name, arr_u16, arr_f64, mkey in (("A", raw_a_u16, xa_raw, "model_a"), ("B", raw_b_u16, xb_raw, "model_b")):
        exp = (arr_u16 >> 7) & 0xFF
        mant = arr_u16 & 0x7F
        n_sub = int(np.sum((exp == 0) & (mant != 0)))
        n_zero = int(np.sum((exp == 0) & (mant == 0)))
        n_nonfin = int(np.sum(~np.isfinite(arr_f64)))
        norms = np.linalg.norm(arr_f64, axis=1)
        mm = metrics["models"][mkey]
        print(
            f"model_{name}_bf16_stats: subnormals={n_sub} zeros={n_zero} nonfinite={n_nonfin} "
            f"norm_min_diff={abs(float(norms.min()) - mm['raw_row_norm_min']):.3e} "
            f"norm_max_diff={abs(float(norms.max()) - mm['raw_row_norm_max']):.3e} "
            f"norm_mean_diff={abs(float(norms.mean()) - mm['raw_row_norm_mean']):.3e}"
        )

    # Check Q8_0 quantization signature on model B embed_tokens (blocks of 32)
    q8_unique_counts = []
    q8_exact_grid_frac = []
    for r in range(20):
        for b in range(0, 3584, 32):
            blk = xb_raw[r, b : b + 32]
            amax = float(np.max(np.abs(blk)))
            if amax > 0:
                scale = amax / 127.0
                q = np.round(blk / scale)
                recon = q * scale
                rel_err = float(np.max(np.abs(recon - blk)) / amax)
                q8_exact_grid_frac.append(1.0 if rel_err < 0.008 else 0.0)
                q8_unique_counts.append(len(set(q.tolist())))
    print(f"model_b_q8_0_block32_check: frac_within_bf16_rounding_of_q8_grid={np.mean(q8_exact_grid_frac):.4f} mean_unique_q_per_32={np.mean(q8_unique_counts):.2f}")

    # Quick semantic sanity: nearest neighbor within 120 words for 4 anchor words
    xa_u = unit_rows(xa_raw)
    xb_u = unit_rows(xb_raw)
    for w in ("cathedral", "soccer", "jury", "hammer"):
        idx = words.index(w)
        sa = xa_u[idx] @ xa_u.T
        sb = xb_u[idx] @ xb_u.T
        sa[idx] = -2.0
        sb[idx] = -2.0
        nna = words[int(np.argmax(sa))]
        nnb = words[int(np.argmax(sb))]
        print(f"semantic_nn word={w}: model_a_nn={nna}({sa.max():.3f}) model_b_nn={nnb}({sb.max():.3f})")

    # Check Model B embedding row-wise correlation against Model A vs random shifted token IDs
    sa_full = xa_u @ xa_u.T
    sb_full = xb_u @ xb_u.T
    iu120 = np.triu_indices(120, k=1)
    r_120_true = pearson_r(sa_full[iu120], sb_full[iu120])
    # Also load 120 neighbors (token_id + 1) in model B to confirm no off-by-one
    ids_b_shift = [i + 1 for i in ids_b]
    raw_b_sh1, _ = read_catos_raw_u16(MODEL_B_DIR / "qwen7b_catos_packed.bin", MODEL_B_DIR / "qwen7b_catos_meta.json", ids_b_shift, "embed_tokens_bf16")
    xb_sh1_u = unit_rows(u16_to_f64_via_bitshift(raw_b_sh1))
    r_120_shift1 = pearson_r(sa_full[iu120], (xb_sh1_u @ xb_sh1_u.T)[iu120])
    print(f"off_by_one_check_120w: r_true={r_120_true:.6f} r_model_b_id_plus_1={r_120_shift1:.6f}")

    # ------------------------------------------------------------------ 3. Unbiased HSIC CKA exactness
    print("\n[SECTION 3] INDEPENDENT UNBIASED HSIC / CKA MATHEMATICAL EXACTNESS")
    rng_u = np.random.default_rng(424242)
    for n_bf in (6, 10, 12):
        xa_s = unit_rows(rng_u.standard_normal((n_bf, 37)))
        xb_s = unit_rows(rng_u.standard_normal((n_bf, 53)))
        K = xa_s @ xa_s.T
        L = xb_s @ xb_s.T
        h_mat = song_hsic_u_matrix(K, L)
        h_bf = song_hsic_u_bruteforce_4tuple(K, L)
        print(f"hsic_u_vs_4tuple_bruteforce n={n_bf}: mat={h_mat:.15e} bf={h_bf:.15e} abs_diff={abs(h_mat - h_bf):.3e}")

    # Translation invariance with large shift vector (||v|| ~ 1000)
    tr_p = [e["index"] for e in entries if e["split_primary"] == "train"]
    te_p = [e["index"] for e in entries if e["split_primary"] == "test"]
    dom_tr_p = [domains[i] for i in tr_p]
    dom_te_p = [domains[i] for i in te_p]
    assert set(tr_p).isdisjoint(set(te_p)) and len(tr_p) == 60 and len(te_p) == 60
    assert [words[i] for i in tr_p] == metrics["c1_primary"]["train_words"]
    assert [words[i] for i in te_p] == metrics["c1_primary"]["test_words"]

    cka_re, h_ab_re, h_aa_re, h_bb_re = cka_u_from_xy(xa_u[te_p], xb_u[te_p])
    cp = metrics["c1_primary"]["cka_unbiased"]
    print(f"cka_u_recompute_diff={abs(cka_re - cp['cka_u_obs']):.3e} hsic_ab_diff={abs(h_ab_re - cp['hsic_u_ab']):.3e}")
    print(f"cka_u_aa_diff={abs(h_aa_re - cp['hsic_u_aa']):.3e} cka_u_bb_diff={abs(h_bb_re - cp['hsic_u_bb']):.3e}")

    v_shift_a = rng_u.standard_normal(1536)
    v_shift_a = 1000.0 * v_shift_a / np.linalg.norm(v_shift_a)
    v_shift_b = rng_u.standard_normal(3584)
    v_shift_b = 1000.0 * v_shift_b / np.linalg.norm(v_shift_b)
    cka_huge_shift, h_huge, _, _ = cka_u_from_xy(xa_u[te_p] + v_shift_a, xb_u[te_p] + v_shift_b)
    # Note numerical precision loss when ||v||^2 = 1e6 >> 1 in float64!
    print(f"translation_invariance_norm1000: cka_orig={cka_re:.12f} cka_shift={cka_huge_shift:.12f} abs_diff={abs(cka_re - cka_huge_shift):.3e}")
    v_shift_a1 = 1.0 * v_shift_a / np.linalg.norm(v_shift_a)
    v_shift_b1 = 1.0 * v_shift_b / np.linalg.norm(v_shift_b)
    cka_s1, _, _, _ = cka_u_from_xy(xa_u[te_p] + v_shift_a1, xb_u[te_p] + v_shift_b1)
    print(f"translation_invariance_norm1: abs_diff={abs(cka_re - cka_s1):.3e}")

    # Isotropic random sphere zero-bias test (M = 1000 draws at n=60, plus n=10, n=20)
    rng_iso = np.random.default_rng(987654)
    for n_iso, m_iso in ((10, 1000), (20, 1000), (60, 1000)):
        hs = np.empty(m_iso)
        cs = np.empty(m_iso)
        bs = np.empty(m_iso)
        for t in range(m_iso):
            ua = unit_rows(rng_iso.standard_normal((n_iso, 1536)))
            ub = unit_rows(rng_iso.standard_normal((n_iso, 3584)))
            c_val, h_val, _, _ = cka_u_from_xy(ua, ub)
            hs[t] = h_val
            cs[t] = c_val
            bs[t] = biased_cka_from_xy(ua, ub)
        h_se = float(np.std(hs, ddof=1) / math.sqrt(m_iso))
        c_se = float(np.std(cs, ddof=1) / math.sqrt(m_iso))
        print(
            f"isotropic_sphere_null n={n_iso} M={m_iso}: "
            f"HSIC_u_mean={hs.mean():.3e} (t={hs.mean()/h_se:.2f}) | "
            f"CKA_u_mean={cs.mean():.5f} SE={c_se:.5f} (t={cs.mean()/c_se:.2f}) | "
            f"biased_CKA_mean={bs.mean():.5f} std={bs.std(ddof=1):.5f}"
        )

    # Also check exact Mantel r recomputation on primary & sensitivity
    iu60 = np.triu_indices(60, k=1)
    r_p_re = pearson_r((xa_u[te_p] @ xa_u[te_p].T)[iu60], (xb_u[te_p] @ xb_u[te_p].T)[iu60])
    te_s = [e["index"] for e in entries if e["split_sensitivity"] == "test"]
    r_s_re = pearson_r((xa_u[te_s] @ xa_u[te_s].T)[iu60], (xb_u[te_s] @ xb_u[te_s].T)[iu60])
    print(f"mantel_r_primary_diff={abs(r_p_re - metrics['c1_primary']['mantel_raw_unit']['r_obs']):.3e}")
    print(f"mantel_r_sensitivity_diff={abs(r_s_re - metrics['c1_sensitivity']['mantel_raw_unit']['r_obs']):.3e}")

    # Check biased CKA diagnostic recomputation
    bcka_re = biased_cka_from_xy(xa_u[te_p], xb_u[te_p])
    print(f"biased_cka_primary_diff={abs(bcka_re - cp['biased_cka_diagnostic']['obs']):.3e}")

    # Check C2 exact recomputation
    for name, xu, key in (("A", xa_u, "model_a"), ("B", xb_u, "model_b")):
        gm = gram_metrics(xu, center=True)
        rc = metrics["c2_spectral"][key]["real_centered"]
        print(
            f"c2_recompute_{name}: df_diff={abs(gm['df'] - rc['df_emb_01']):.3e} "
            f"sigma_diff={abs(gm['sigma'] - rc['sigma_emb_01']):.3e} "
            f"s_diff={abs(gm['nabla_s'] - rc['nabla_s_emb_01']):.3e} "
            f"n_pos={gm['n_pos']} min_ev={gm['min_ev']:.4f} trace={gm['trace']:.6f}"
        )

    # ------------------------------------------------------------------ 4. Ridge & Procrustes verification
    print("\n[SECTION 4] RETRIEVAL LEAKAGE, RIDGE BOUNDARY, AND PROCRUSTES RANK-59 AUDIT")
    xa_tr, xb_tr = xa_u[tr_p], xb_u[tr_p]
    xa_te, xb_te = xa_u[te_p], xb_u[te_p]
    mu_a_tr = xa_tr.mean(axis=0, keepdims=True)
    mu_b_tr = xb_tr.mean(axis=0, keepdims=True)
    xa_tr_c, xb_tr_c = xa_tr - mu_a_tr, xb_tr - mu_b_tr
    xa_te_c, xb_te_c = xa_te - mu_a_tr, xb_te - mu_b_tr

    # Check dual == primal ridge equivalence
    yp_dual = ridge_dual(xa_tr_c, xb_tr_c, xa_te_c, 10000.0)
    yp_primal = ridge_primal(xa_tr_c, xb_tr_c, xa_te_c, 10000.0)
    yp_dual_1 = ridge_dual(xa_tr_c, xb_tr_c, xa_te_c, 1.0)
    yp_primal_1 = ridge_primal(xa_tr_c, xb_tr_c, xa_te_c, 1.0)
    print(f"ridge_dual_vs_primal lam=1e4 max_abs_diff={np.max(np.abs(yp_dual - yp_primal)):.3e}")
    print(f"ridge_dual_vs_primal lam=1.0 max_abs_diff={np.max(np.abs(yp_dual_1 - yp_primal_1)):.3e}")

    # Full inner-CV curve extended far past 1e4 (up to 1e10)
    folds = make_stratified_kfold(dom_tr_p, 5, 700007)
    for itr, ival in folds:
        assert set(itr.tolist()).isdisjoint(set(ival.tolist()))
    print("RIDGE_A2B_INNER_CV_AND_TEST_CURVE:")
    ext_grid = [1e-3, 1e-2, 1e-1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 1e3, 1e4, 1e6, 1e10]
    for lam in ext_grid:
        cos_l = []
        mse_s = 0.0
        nt = 0
        for itr, ival in folds:
            mx = xa_tr[itr].mean(axis=0, keepdims=True)
            my = xb_tr[itr].mean(axis=0, keepdims=True)
            yv = xb_tr[ival] - my
            yp = ridge_dual(xa_tr[itr] - mx, xb_tr[itr] - my, xa_tr[ival] - mx, lam)
            mse_s += float(np.sum((yp - yv) ** 2))
            nt += yv.shape[0]
            sim = unit_rows(yp) @ unit_rows(yv).T
            cos_l.extend(np.diag(sim).tolist())
        yp_te = ridge_dual(xa_tr_c, xb_tr_c, xa_te_c, lam)
        mt = eval_retrieval(yp_te, xb_te_c, dom_te_p)
        print(f"  lam={lam:8.1e} cv_cos={np.mean(cos_l):.5f} cv_mse={mse_s/nt:.5f} | test_top1={mt['top1']:.4f} test_top5={mt['top5']:.4f} test_cos={mt['mean_diag_cos']:.5f}")

    # Pure cross-covariance (lambda -> infinity limit)
    yp_hebb = (xa_te_c @ xa_tr_c.T) @ xb_tr_c
    mt_hebb = eval_retrieval(yp_hebb, xb_te_c, dom_te_p)
    print(f"  lam=INFINITY (Hebbian X_te X_tr^T Y_tr): test_top1={mt_hebb['top1']:.4f} test_top5={mt_hebb['top5']:.4f} test_cos={mt_hebb['mean_diag_cos']:.5f}")
    # Also check B->A MSE-optimal lambda
    print("RIDGE_B2A_INNER_CV_AND_TEST_CURVE:")
    for lam in [1e-2, 1e-1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0, 1e4, 1e8]:
        cos_l = []
        mse_s = 0.0
        nt = 0
        for itr, ival in folds:
            mx = xb_tr[itr].mean(axis=0, keepdims=True)
            my = xa_tr[itr].mean(axis=0, keepdims=True)
            yv = xa_tr[ival] - my
            yp = ridge_dual(xb_tr[itr] - mx, xa_tr[itr] - my, xb_tr[ival] - mx, lam)
            mse_s += float(np.sum((yp - yv) ** 2))
            nt += yv.shape[0]
            sim = unit_rows(yp) @ unit_rows(yv).T
            cos_l.extend(np.diag(sim).tolist())
        yp_te = ridge_dual(xb_tr_c, xa_tr_c, xb_te_c, lam)
        mt = eval_retrieval(yp_te, xa_te_c, dom_te_p)
        print(f"  lam={lam:8.1e} cv_cos={np.mean(cos_l):.5f} cv_mse={mse_s/nt:.5f} | test_top1={mt['top1']:.4f} test_top5={mt['top5']:.4f} test_cos={mt['mean_diag_cos']:.5f}")

    # Explain test_plus_train_mean_vs_raw collapse to 1/60
    yp_1e4 = ridge_dual(xa_tr_c, xb_tr_c, xa_te_c, 1e4)
    print(f"ridge_1e4_pred_norm_mean={np.mean(np.linalg.norm(yp_1e4, axis=1)):.6e} vs mu_b_tr_norm={np.linalg.norm(mu_b_tr):.6e}")
    # Rescale to mean centered train norm before adding mu_b_tr
    scale_b = float(np.mean(np.linalg.norm(xb_tr_c, axis=1)))
    yp_1e4_rescaled = unit_rows(yp_1e4) * scale_b + mu_b_tr
    print(f"ridge_1e4_rescaled_plus_mu_b_tr_vs_raw={eval_retrieval(yp_1e4_rescaled, xb_te, dom_te_p)}")
    # Test Procrustes + mu_b_tr vs raw
    zp_clone, sa_last, sv_last = procrustes_run_script_clone(xa_tr_c, xb_tr_c, xa_te_c)
    print(f"procrustes_plus_mu_b_tr_vs_raw={eval_retrieval(zp_clone + mu_b_tr, xb_te, dom_te_p)}")

    # Compare centering choices (train-mean vs test-mean vs full-120-mean vs uncentered)
    mu_a_te, mu_b_te = xa_te.mean(axis=0, keepdims=True), xb_te.mean(axis=0, keepdims=True)
    mu_a_all, mu_b_all = xa_u.mean(axis=0, keepdims=True), xb_u.mean(axis=0, keepdims=True)
    for cname, ma, mb in (
        ("train_mean_clean", mu_a_tr, mu_b_tr),
        ("test_mean_oracle", mu_a_te, mu_b_te),
        ("full120_mean_leak", mu_a_all, mu_b_all),
    ):
        zp, _, _ = procrustes_run_script_clone(xa_tr - ma, xb_tr - mb, xa_te - ma)
        zr = ridge_dual(xa_tr - ma, xb_tr - mb, xa_te - ma, 1e4)
        mp_c = eval_retrieval(zp, xb_te - mb, dom_te_p)
        mr_c = eval_retrieval(zr, xb_te - mb, dom_te_p)
        print(f"centering_check {cname}: proc_top1={mp_c['top1']:.4f} proc_top5={mp_c['top5']:.4f} | ridge_top1={mr_c['top1']:.4f} ridge_top5={mr_c['top5']:.4f}")

    # Procrustes rank-59 vs rank-60 null-vector audit & full D_a x D_b SVD check
    zp_trunc, ra, rb, rc = procrustes_truncated(xa_tr_c, xb_tr_c, xa_te_c, sv_tol=1e-10)
    W_full = procrustes_exact_full(xa_tr_c, xb_tr_c)
    zp_full = xa_te_c @ W_full
    print(f"procrustes_rank_audit: sa_last={sa_last:.3e} svals_last={sv_last:.3e} effective_ranks=({ra},{rb},{rc})")
    print(f"procrustes_clone_vs_trunc59_max_abs_diff={np.max(np.abs(zp_clone - zp_trunc)):.3e}")
    print(f"procrustes_clone_vs_fullSVD_max_abs_diff={np.max(np.abs(zp_clone - zp_full)):.3e}")
    print(f"procrustes_trunc59_metrics={eval_retrieval(zp_trunc, xb_te_c, dom_te_p)}")
    print(f"procrustes_clone_metrics={eval_retrieval(zp_clone, xb_te_c, dom_te_p)}")
    print(f"procrustes_fullSVD_metrics={eval_retrieval(zp_full, xb_te_c, dom_te_p)}")
    # Test adding random orthogonal completion on null space of X_tr_c (1536 - 59 dims)
    ua, sa, vta = np.linalg.svd(xa_tr_c, full_matrices=True)
    ub, sb, vtb = np.linalg.svd(xb_tr_c, full_matrices=True)
    vta_null = vta[ra:, :]
    # Compare energy of x_te inside vs outside train rowspace
    e_in = float(np.mean(np.linalg.norm(xa_te_c @ vta[:ra, :].T, axis=1) ** 2))
    e_tot = float(np.mean(np.linalg.norm(xa_te_c, axis=1) ** 2))
    print(f"procrustes_test_energy_in_train_rowspace_frac={e_in / e_tot:.4f}")
    # Also check one random orthogonal completion W_comp
    rng_oc = np.random.default_rng(777)
    q_null_b, _ = np.linalg.qr(rng_oc.standard_normal((3584 - rb, 1536 - ra)))
    zp_comp = zp_trunc + (xa_te_c @ vta_null.T) @ q_null_b.T @ vtb[rb:, :]
    print(f"procrustes_random_full_orthogonal_completion_metrics={eval_retrieval(zp_comp, xb_te_c, dom_te_p)}")

    # ------------------------------------------------------------------ 5. Confounds & Ablations
    print("\n[SECTION 5] MUNDANE EXPLANATIONS, DOMAIN ABLATIONS, AND CONFOUNDERS")
    # 5a. Pure within-domain vs between-domain Mantel r (test set)
    ca_te = xa_te @ xa_te.T
    cb_te = xb_te @ xb_te.T
    va_te, vb_te = ca_te[iu60], cb_te[iu60]
    same_mask = np.array([dom_te_p[i] == dom_te_p[j] for i, j in zip(iu60[0], iu60[1])])
    r_within = pearson_r(va_te[same_mask], vb_te[same_mask])
    r_between = pearson_r(va_te[~same_mask], vb_te[~same_mask])
    print(f"mantel_raw_split: within_domain_r={r_within:.4f} (n={int(same_mask.sum())}) between_domain_r={r_between:.4f} (n={int((~same_mask).sum())})")

    # 5b. Residualize out domain centroids (test domain-centroid ablation)
    xa_te_domres = xa_te.copy()
    xb_te_domres = xb_te.copy()
    for d in sorted(set(dom_te_p)):
        idx = [i for i, dd in enumerate(dom_te_p) if dd == d]
        xa_te_domres[idx] -= xa_te[idx].mean(axis=0, keepdims=True)
        xb_te_domres[idx] -= xb_te[idx].mean(axis=0, keepdims=True)
    xa_tr_domres = xa_tr.copy()
    xb_tr_domres = xb_tr.copy()
    for d in sorted(set(dom_tr_p)):
        idx = [i for i, dd in enumerate(dom_tr_p) if dd == d]
        xa_tr_domres[idx] -= xa_tr[idx].mean(axis=0, keepdims=True)
        xb_tr_domres[idx] -= xb_tr[idx].mean(axis=0, keepdims=True)
    r_domres = pearson_r((unit_rows(xa_te_domres) @ unit_rows(xa_te_domres).T)[iu60], (unit_rows(xb_te_domres) @ unit_rows(xb_te_domres).T)[iu60])
    cka_domres, _, _, _ = cka_u_from_xy(unit_rows(xa_te_domres), unit_rows(xb_te_domres))
    zp_domres, _, _, _ = procrustes_truncated(xa_tr_domres, xb_tr_domres, xa_te_domres)
    zr_domres = ridge_dual(xa_tr_domres, xb_tr_domres, xa_te_domres, 1e4)
    print(f"domain_centroid_removed_ablation: mantel_r={r_domres:.4f} cka_u={cka_domres:.4f} proc_top1={eval_retrieval(zp_domres, xb_te_domres, dom_te_p)['top1']:.4f} ridge_top1={eval_retrieval(zr_domres, xb_te_domres, dom_te_p)['top1']:.4f}")

    # 5c. Within-domain block-permutation null (preserves 6 domains intact!)
    rng_blk = np.random.default_rng(111222)
    dom_groups = {d: [i for i, dd in enumerate(dom_te_p) if dd == d] for d in sorted(set(dom_te_p))}
    blk_r = np.empty(2000)
    blk_cka = np.empty(200)
    for t in range(2000):
        perm = np.arange(60)
        for d, idxs in dom_groups.items():
            perm[idxs] = rng_blk.permutation(idxs)
        blk_r[t] = pearson_r(va_te, cb_te[np.ix_(perm, perm)][iu60])
        if t < 200:
            blk_cka[t], _, _, _ = cka_u_from_xy(xa_te, xb_te[perm])
    z_blk_r = (r_p_re - blk_r.mean()) / blk_r.std(ddof=1)
    z_blk_cka = (cka_re - blk_cka.mean()) / blk_cka.std(ddof=1)
    print(f"within_domain_block_perm_null: mantel_r_obs={r_p_re:.4f} blk_mean={blk_r.mean():.4f} blk_std={blk_r.std(ddof=1):.4f} z={z_blk_r:.2f} | cka_u_obs={cka_re:.4f} blk_mean={blk_cka.mean():.4f} blk_std={blk_cka.std(ddof=1):.4f} z={z_blk_cka:.2f}")

    # 5d. Metadata confounders (token_id, log token_id, word length, raw norms)
    tids_te = np.array([ids_a[i] for i in te_p], dtype=np.float64)
    wlen_te = np.array([len(words[i]) for i in te_p], dtype=np.float64)
    na_te = np.linalg.norm(xa_raw[te_p], axis=1)
    nb_te = np.linalg.norm(xb_raw[te_p], axis=1)
    feats = {
        "abs_diff_token_id": np.abs(tids_te[:, None] - tids_te[None, :])[iu60],
        "abs_diff_log_token_id": np.abs(np.log(tids_te)[:, None] - np.log(tids_te)[None, :])[iu60],
        "abs_diff_word_len": np.abs(wlen_te[:, None] - wlen_te[None, :])[iu60],
        "abs_diff_norm_a": np.abs(na_te[:, None] - na_te[None, :])[iu60],
        "abs_diff_norm_b": np.abs(nb_te[:, None] - nb_te[None, :])[iu60],
        "same_domain": same_mask.astype(np.float64),
    }
    for fname, fv in feats.items():
        print(f"confound_corr {fname:22s}: r_vs_cosA={pearson_r(fv, va_te):+.4f} r_vs_cosB={pearson_r(fv, vb_te):+.4f}")
    Z = np.column_stack([np.ones_like(va_te)] + list(feats.values()))
    res_a = va_te - Z @ np.linalg.lstsq(Z, va_te, rcond=None)[0]
    res_b = vb_te - Z @ np.linalg.lstsq(Z, vb_te, rcond=None)[0]
    print(f"partial_mantel_r_after_ALL_confounds_including_same_domain={pearson_r(res_a, res_b):.4f}")

    # 5e. Leave-one-domain-out (LODO) generalization!
    print("LEAVE_ONE_DOMAIN_OUT_GENERALIZATION (train 5 domains=100w, test 1 unseen domain=20w):")
    for hold_dom in sorted(set(domains)):
        itr = [i for i in range(120) if domains[i] != hold_dom]
        ite = [i for i in range(120) if domains[i] == hold_dom]
        ma = xa_u[itr].mean(axis=0, keepdims=True)
        mb = xb_u[itr].mean(axis=0, keepdims=True)
        zp_l, _, _, _ = procrustes_truncated(xa_u[itr] - ma, xb_u[itr] - mb, xa_u[ite] - ma)
        zr_l = ridge_dual(xa_u[itr] - ma, xb_u[itr] - mb, xa_u[ite] - ma, 1e4)
        mp_l = eval_retrieval(zp_l, xb_u[ite] - mb, [domains[i] for i in ite])
        mr_l = eval_retrieval(zr_l, xb_u[ite] - mb, [domains[i] for i in ite])
        print(f"  hold={hold_dom:18s}: proc_top1={mp_l['top1']:.3f} top5={mp_l['top5']:.3f} | ridge1e4_top1={mr_l['top1']:.3f} top5={mr_l['top5']:.3f}")

    # 5f. Seed sensitivity across 20 stratified + 20 unstratified splits
    print("SEED_SENSITIVITY_20_STRATIFIED_SPLITS:")
    s_mant, s_cka, s_rt1, s_rt5, s_pt1, s_pt5, s_lam = [], [], [], [], [], [], []
    by_dom_all = {d: [i for i in range(120) if domains[i] == d] for d in sorted(set(domains))}
    lam_grid = np.logspace(-3.0, 4.0, 29)
    for seed in range(20260000, 20260020):
        rng_sp = np.random.default_rng(seed)
        tr_i, te_i = [], []
        for d in sorted(by_dom_all):
            pm = rng_sp.permutation(by_dom_all[d])
            tr_i.extend(sorted(int(x) for x in pm[:10]))
            te_i.extend(sorted(int(x) for x in pm[10:]))
        tr_i.sort()
        te_i.sort()
        dtr = [domains[i] for i in tr_i]
        dte = [domains[i] for i in te_i]
        ma, mb = xa_u[tr_i].mean(axis=0, keepdims=True), xb_u[tr_i].mean(axis=0, keepdims=True)
        xatr, xbtr = xa_u[tr_i] - ma, xb_u[tr_i] - mb
        xate, xbte = xa_u[te_i] - ma, xb_u[te_i] - mb
        s_mant.append(pearson_r((xa_u[te_i] @ xa_u[te_i].T)[iu60], (xb_u[te_i] @ xb_u[te_i].T)[iu60]))
        s_cka.append(cka_u_from_xy(xa_u[te_i], xb_u[te_i])[0])
        fl = make_stratified_kfold(dtr, 5, seed + 99)
        best_l, best_c = float(lam_grid[0]), -1e9
        for lv in lam_grid:
            cl = []
            for fi, fv in fl:
                fx = xa_u[tr_i][fi].mean(axis=0, keepdims=True)
                fy = xb_u[tr_i][fi].mean(axis=0, keepdims=True)
                ypv = ridge_dual(xa_u[tr_i][fi] - fx, xb_u[tr_i][fi] - fy, xa_u[tr_i][fv] - fx, float(lv))
                cl.extend(np.diag(unit_rows(ypv) @ unit_rows(xb_u[tr_i][fv] - fy).T).tolist())
            mc = float(np.mean(cl))
            if mc > best_c:
                best_c, best_l = mc, float(lv)
        s_lam.append(best_l)
        mr = eval_retrieval(ridge_dual(xatr, xbtr, xate, best_l), xbte, dte)
        mp = eval_retrieval(procrustes_truncated(xatr, xbtr, xate)[0], xbte, dte)
        s_rt1.append(mr["top1"])
        s_rt5.append(mr["top5"])
        s_pt1.append(mp["top1"])
        s_pt5.append(mp["top5"])
    n_pass_all = sum(1 for a, b, c, d, e, f in zip(s_mant, s_cka, s_rt1, s_rt5, s_pt1, s_pt5) if a >= 0.30 and b >= 0.25 and c >= 0.35 and d >= 0.75 and e >= 0.35 and f >= 0.75)
    print(f"  pass_count={n_pass_all}/20 | mantel=[{min(s_mant):.4f}, {max(s_mant):.4f}] | cka_u=[{min(s_cka):.4f}, {max(s_cka):.4f}]")
    print(f"  ridge_top1=[{min(s_rt1):.4f}, {max(s_rt1):.4f}] top5=[{min(s_rt5):.4f}, {max(s_rt5):.4f}] lam_eq_1e4={sum(1 for x in s_lam if x == 10000.0)}/20")
    print(f"  proc_top1=[{min(s_pt1):.4f}, {max(s_pt1):.4f}] top5=[{min(s_pt5):.4f}, {max(s_pt5):.4f}]")

    # 5g. C2 mundane explanation test: 120 RANDOM English-like ASCII tokens from vocab!
    vocab_dict = tok_a.get_vocab()
    ascii_word_ids = sorted(
        tid for tok, tid in vocab_dict.items()
        if tid < 151643 and tok.startswith("\u0120") and len(tok) >= 4
        and tok[1:].isascii() and tok[1:].islower() and tok[1:].isalpha()
        and tid not in set(ids_a)
    )
    print(f"C2_RANDOM_ASCII_WORDS_BASELINE (pool_size={len(ascii_word_ids)}, 5 draws of 120):")
    rng_rw = np.random.default_rng(555666)
    null_df_a = metrics["c2_spectral"]["model_a"]["null_centered"]["df_mean"]
    null_sg_a = metrics["c2_spectral"]["model_a"]["null_centered"]["sigma_mean"]
    null_s_a = metrics["c2_spectral"]["model_a"]["null_centered"]["nabla_s_mean"]
    null_df_b = metrics["c2_spectral"]["model_b"]["null_centered"]["df_mean"]
    null_sg_b = metrics["c2_spectral"]["model_b"]["null_centered"]["sigma_mean"]
    null_s_b = metrics["c2_spectral"]["model_b"]["null_centered"]["nabla_s_mean"]
    for draw in range(5):
        rids = sorted(int(x) for x in rng_rw.choice(ascii_word_ids, size=120, replace=False))
        ra_u = unit_rows(u16_to_f64_via_bitshift(read_safetensors_raw_u16(MODEL_A_DIR / "model.safetensors", "model.embed_tokens.weight", rids)[0]))
        rb_u = unit_rows(u16_to_f64_via_bitshift(read_catos_raw_u16(MODEL_B_DIR / "qwen7b_catos_packed.bin", MODEL_B_DIR / "qwen7b_catos_meta.json", rids)[0]))
        gma = gram_metrics(ra_u, center=True)
        gmb = gram_metrics(rb_u, center=True)
        r_rw = pearson_r((ra_u[:60] @ ra_u[:60].T)[np.triu_indices(60, k=1)], (rb_u[:60] @ rb_u[:60].T)[np.triu_indices(60, k=1)])
        cka_rw, _, _, _ = cka_u_from_xy(ra_u[:60], rb_u[:60])
        print(
            f"  draw={draw}: A(DF_red={100*(null_df_a-gma['df'])/null_df_a:.2f}%, SIG_rat={gma['sigma']/null_sg_a:.3f}x, S_drop={null_s_a-gma['nabla_s']:.4f}) "
            f"B(DF_red={100*(null_df_b-gmb['df'])/null_df_b:.2f}%, SIG_rat={gmb['sigma']/null_sg_b:.3f}x, S_drop={null_s_b-gmb['nabla_s']:.4f}) "
            f"60w_mantel={r_rw:.4f} 60w_cka_u={cka_rw:.4f}"
        )

    # Also test C2 vs feature-variance-matched anisotropic Gaussian null (marginal std matched)
    rng_an = np.random.default_rng(777888)
    for name, xu, rc_df, rc_sg, rc_s in (
        ("A", xa_u, metrics["c2_spectral"]["model_a"]["real_centered"]["df_emb_01"], metrics["c2_spectral"]["model_a"]["real_centered"]["sigma_emb_01"], metrics["c2_spectral"]["model_a"]["real_centered"]["nabla_s_emb_01"]),
        ("B", xb_u, metrics["c2_spectral"]["model_b"]["real_centered"]["df_emb_01"], metrics["c2_spectral"]["model_b"]["real_centered"]["sigma_emb_01"], metrics["c2_spectral"]["model_b"]["real_centered"]["nabla_s_emb_01"]),
    ):
        col_std = xu.std(axis=0, keepdims=True)
        col_mu = xu.mean(axis=0, keepdims=True)
        adfs, asgs, asns = [], [], []
        for _ in range(30):
            g = unit_rows(col_mu + rng_an.standard_normal(xu.shape) * col_std)
            m = gram_metrics(g, center=True)
            adfs.append(m["df"])
            asgs.append(m["sigma"])
            asns.append(m["nabla_s"])
        print(
            f"C2_MARGINAL_VAR_MATCHED_NULL_{name}: real_DF={rc_df:.2f} aniso_null_DF={np.mean(adfs):.2f}+-{np.std(adfs, ddof=1):.2f} "
            f"red={100*(np.mean(adfs)-rc_df)/np.mean(adfs):.2f}% | real_SIG={rc_sg:.5f} null_SIG={np.mean(asgs):.5f} rat={rc_sg/np.mean(asgs):.3f}x | "
            f"real_S={rc_s:.4f} null_S={np.mean(asns):.4f} drop={np.mean(asns)-rc_s:.4f}"
        )

    # Marchenko-Pastur scaling check for N=120 vs N=300 (showing SIGMA-EMB-01 ~ 1/N breaks q07!)
    for N_hyp in (120, 300, 500):
        df_mp_b = (N_hyp - 1) / (1.0 + (N_hyp - 1) / 3584.0)
        sig_mp_b = 1.0 / df_mp_b
        print(f"MP_SCALING_MODEL_B_N={N_hyp}: isotropic_DF~{df_mp_b:.2f} isotropic_SIGMA~{sig_mp_b:.6f} vs_q07_lower=0.00390625 inside_q07={sig_mp_b >= 0.00390625}")

    # ------------------------------------------------------------------ 6. FormalGen Audit
    print("\n[SECTION 6] FORMALGEN MECHANISM, PROVENANCE, DOMAIN, TOLERANCE, LEAN & COMPOSITION AUDIT")
    from formalgen import lean_certifier as lc
    from formalgen.equations import record_obligations
    from formalgen.loader import mechanism_from_json
    from formalgen.pipeline import FormalGenPipeline, source_review
    from formalgen.typing_and_feasibility import check_joint_feasibility, match_object_interfaces, point_in_domain

    lean_bin = lc.find_lean_binary()
    lean_ver_str = None
    if lean_bin:
        vr = subprocess.run([lean_bin, "--version"], capture_output=True, text=True, timeout=15)
        lean_ver_str = vr.stdout.strip()
    print(f"lean_toolchain_pinned={lc.pinned_lean_version()} lean_binary={lean_bin} lean_version={lean_ver_str!r}")
    print(f"seal_script_mentions_4_35={'4.35' in SEAL_SCRIPT_PATH.read_text(encoding='utf-8')}")

    mech = mechanism_from_json(MECH_PATH)
    mech_sha = mech.sha256()
    cert = evidence["formalgen_certification"]
    rec = evidence["receipt"]
    print(f"mechanism_record_sha256_match={mech_sha == cert['record_sha256']} sha={mech_sha}")

    rev = source_review(mech)
    print(f"source_review: passed={rev.passed} issues={rev.issues}")

    # Provenance audit
    for m in mech.morphisms:
        print(f"morphism: id={m.morphism_id} provenance={m.provenance!r} src={m.src} dst={m.dst} law={m.law_expr!r} assumptions={m.assumptions}")
    entry_fields = {f.name for f in mech.object_map()[mech.entry_object].fields}
    exit_fields = {f.name for f in mech.object_map()[mech.exit_object].fields}
    print(f"dropped_entry_fields_in_exit={sorted(entry_fields - exit_fields)}")

    # Lean skeleton + equation-witness verification
    sk_code, sk_lock = lc.generate_mechanism_lean(mech)
    sk_res = lc.certify_lean_source(sk_code)
    proof = record_obligations(mech)
    pt_code = proof.lean(mech_sha)
    pt_res = lc.certify_point(pt_code, timeout_seconds=60)
    pt_lock = lc.equation_lock_sha256(pt_code)
    print(f"lean_skeleton: status={sk_res.status} passed={sk_res.passed} lock={sk_lock}")
    print(f"lean_point: status={pt_res.status} passed={pt_res.passed} lock={pt_lock}")
    print(f"lean_lock_matches_evidence_point={pt_lock == cert['lean_lock_sha256']} matches_skeleton={sk_lock == cert['lean_lock_sha256']}")
    print(f"proof_evaluated_laws={proof.evaluated_laws} opaque_laws={proof.opaque_laws} unresolved={proof.unresolved}")

    # Receipt verification
    pipe = FormalGenPipeline()
    rmod = pipe.receipt_module
    rec_errs = rmod.verify_receipt(rec)
    clean_ev = {k: v for k, v in evidence.items() if k not in ("receipt", "formalgen_certification")}
    from formalgen.schema import sha256_record
    clean_sha = sha256_record(clean_ev)
    print(f"evidence_receipt_errors={rec_errs}")
    print(f"receipt_post_matches_clean_payload={rec['post_sha256'] == clean_sha}")
    print(f"receipt_pre_matches_record_sha={rec['pre_sha256'] == mech_sha}")
    print(f"receipt_parent_matches_mech_receipt={rec['parent_receipt_hash'] == cert['mechanism_receipt_hash']}")
    print(f"receipt_upstream_hash={cert['upstream_receipt_hash']!r} pure_catalytic={rec['pure_catalytic']} restored={rec['restored']}")

    # Domain box vacuity / impossible corners / isotropic null inside box!
    obj_in = mech.object_map()["embedding_gram_spectrum"]
    obj_out = mech.object_map()["cross_model_coherence_state"]
    test_points_in = [
        ("real_model_a", {"participation_ratio": metrics["c2_spectral"]["model_a"]["real_centered"]["df_emb_01"], "entropy_gradient": metrics["c2_spectral"]["model_a"]["real_centered"]["nabla_s_emb_01"]}),
        ("real_model_b", {"participation_ratio": metrics["c2_spectral"]["model_b"]["real_centered"]["df_emb_01"], "entropy_gradient": metrics["c2_spectral"]["model_b"]["real_centered"]["nabla_s_emb_01"]}),
        ("ISOTROPIC_NULL_A", {"participation_ratio": null_df_a, "entropy_gradient": null_s_a}),
        ("ISOTROPIC_NULL_B", {"participation_ratio": null_df_b, "entropy_gradient": null_s_b}),
        ("FLAT_UNIFORM_119", {"participation_ratio": 119.0, "entropy_gradient": math.log(119.0)}),
        ("IMPOSSIBLE_H_LT_LN_DF", {"participation_ratio": 120.0, "entropy_gradient": 0.5}),
        ("IMPOSSIBLE_H_GT_LN_120", {"participation_ratio": 80.0, "entropy_gradient": 5.0}),
    ]
    print("ENTRY_DOMAIN_BOX_ATTACK (embedding_gram_spectrum):")
    for label, pt in test_points_in:
        pt_rat = {k: Fraction(str(v)) for k, v in pt.items()}
        inside = point_in_domain(obj_in, pt_rat)
        h_min_theory = math.log(pt["participation_ratio"])
        h_max_119 = math.log(119.0)
        feasible_spectral = (h_min_theory - 1e-12 <= pt["entropy_gradient"] <= h_max_119 + 1e-12) and pt["participation_ratio"] <= 119.0
        print(f"  {label:24s}: in_box={str(inside):5s} physically_possible_centered120={str(feasible_spectral):5s} (DF={pt['participation_ratio']:.2f}, H={pt['entropy_gradient']:.4f}, lnDF={h_min_theory:.4f}, ln119={h_max_119:.4f})")

    test_points_out = [
        ("ISOTROPIC_NULL_A", {"participation_ratio": null_df_a, "coherence_sigma": 1.0 / null_df_a}),
        ("ISOTROPIC_NULL_B", {"participation_ratio": null_df_b, "coherence_sigma": 1.0 / null_df_b}),
        ("CORNER_120_TRUNC", {"participation_ratio": 120.0, "coherence_sigma": 0.008333333333}),
    ]
    print("EXIT_DOMAIN_BOX_ATTACK (cross_model_coherence_state):")
    for label, pt in test_points_out:
        pt_rat = {k: Fraction(str(v)) for k, v in pt.items()}
        inside = point_in_domain(obj_out, pt_rat)
        prod = pt["participation_ratio"] * pt["coherence_sigma"]
        print(f"  {label:24s}: in_box={str(inside):5s} product={prod:.15f}")

    # Check isotropic null against empirical_wire_bounds_both_models predicate!
    for label, dfv, sgv, sv in (
        ("ISOTROPIC_NULL_A", null_df_a, null_sg_a, null_s_a),
        ("ISOTROPIC_NULL_B", null_df_b, null_sg_b, null_s_b),
    ):
        passes_wire = (2.0 <= dfv <= 120.0) and (0.5 <= sv <= 5.0) and (0.008333333333 <= sgv <= 0.5)
        print(f"  wire_bounds_predicate_on_{label}: passes={passes_wire}")

    # NumericalTestSpec audit
    n_bool_gate = sum(1 for r in cert["numerical_results"] if r["rel_tol"] == 0.0 and r["predicted"] == 1.0 and r["actual"] == 1.0)
    print(f"numerical_tests_total={len(cert['numerical_results'])} boolean_gate_1_vs_1={n_bool_gate}")
    print(f"seal_recomputes_from_raw_weights={'safetensors' in SEAL_SCRIPT_PATH.read_text(encoding='utf-8') or 'catos' in SEAL_SCRIPT_PATH.read_text(encoding='utf-8')}")
    print(f"seal_tests_c1_sensitivity={'c1_sensitivity' in SEAL_SCRIPT_PATH.read_text(encoding='utf-8')}")
    print(f"seal_tests_reverse_b_to_a={'b_to_a' in SEAL_SCRIPT_PATH.read_text(encoding='utf-8')}")

    # Composition check: q34_platonic -> q07_multiscale
    q07 = mechanism_from_json(Q07_MECH_PATH)
    q07_in = q07.object_map()[q07.entry_object]
    tmatch = match_object_interfaces(obj_out, q07_in)
    feas = check_joint_feasibility(obj_out, q07_in, tmatch.matched_bindings)
    print(f"compose_interface q34->q07: all_required_filled={tmatch.all_required_filled} bindings={tmatch.matched_bindings} unfilled={tmatch.unfilled_required} feasible={feas.feasible} reason={feas.reason}")

    p_reg = FormalGenPipeline()
    r34 = p_reg.register_mechanism(mech)
    r07 = p_reg.register_mechanism(q07)
    print(f"register q34: accepted={r34.accepted} lean={r34.lean_certification['status']} eq_witness={r34.lean_certification['equation_witness_verified']}")
    print(f"register q07: accepted={r07.accepted} lean={r07.lean_certification['status']} eq_witness={r07.lean_certification['equation_witness_verified']}")
    # Run chain with default witness AND with Q34's actual Model A measured values
    ch_def = p_reg.certify_chain(("q34_platonic", "q07_multiscale"), require_equations=False)
    print(f"chain_q34_q07_default: certified={ch_def['certified']} reason={ch_def['reason']} scope={ch_def.get('scope')} opaque_laws={ch_def.get('opaque_laws')} model_conflicts={ch_def.get('model_conflicts')}")
    ch_real_a = p_reg.certify_chain(
        ("q34_platonic", "q07_multiscale"),
        initial_state={
            "participation_ratio": str(metrics["c2_spectral"]["model_a"]["real_centered"]["df_emb_01"]),
            "entropy_gradient": str(metrics["c2_spectral"]["model_a"]["real_centered"]["nabla_s_emb_01"]),
        },
        require_equations=False,
    )
    print(f"chain_q34_q07_modelA_real: certified={ch_real_a['certified']} reason={ch_real_a['reason']} scope={ch_real_a.get('scope')} opaque_laws={ch_real_a.get('opaque_laws')} final_state={ch_real_a['chain_proof']['exact_states'][-1] if ch_real_a.get('chain_proof') else None}")
    ch_req_eq = p_reg.certify_chain(("q34_platonic", "q07_multiscale"), require_equations=True)
    print(f"chain_q34_q07_require_eq: certified={ch_req_eq['certified']} reason={ch_req_eq['reason']}")

    # Compare q34 participation_ratio vs q07 fragment_df_a/b domain bounds
    print(f"domain_mismatch_check: q34_DF_measured_A={metrics['c2_spectral']['model_a']['real_centered']['df_emb_01']:.2f} q34_DF_measured_B={metrics['c2_spectral']['model_b']['real_centered']['df_emb_01']:.2f} vs q07_fragment_df_upper=8.0 q07_composed_df_upper=16.0")

    # Optional check: q34 -> q07 -> q57 if q57 exists
    if Q57_MECH_PATH.exists():
        q57 = mechanism_from_json(Q57_MECH_PATH)
        r57 = p_reg.register_mechanism(q57)
        ch_3 = p_reg.certify_chain(("q34_platonic", "q07_multiscale", "q57_mera_holography"), require_equations=False)
        print(f"chain_q34_q07_q57: r57_accepted={r57.accepted} certified={ch_3['certified']} reason={ch_3['reason']} scope={ch_3.get('scope')}")

    print(f"\nAUDIT_ELAPSED_SECONDS={time.perf_counter() - t_start:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
