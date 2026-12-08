#!/usr/bin/env python3
"""Adversarial Refuter #2 audit script for Living Formula v2.3 Q25 (q25_sigma).

Audit lenses:
  1. Implementation integrity & clean-room reproduction of run_q25_sigma.py
     and results/q25_metrics.json (no imports from run_q25_sigma.py).
  2. Permutation/shuffle, multi-seed sensitivity (25 seeds), full 255-mask
     position-invariance, intra-block byte independence, and PRF ablations.
  3. Multi-round DF-FEISTEL-01 swapped-Feistel attack (d = 1, 2, 3, 4 rounds):
     compares true swapped Feistel across 6 distinct observables (verifier
     zero-hit pair trajectory, end-to-end pair preservation, end-to-end single
     half, single-half pathwise survival, and non-Feistel independent
     perturbations) plus fixed-key / small-block coupling edge cases.
  4. FormalGen specification, provenance, linear/nonlinear bounds,
     NumericalTestSpec P-001 tolerance strictness, Lean 4.35.0 live
     re-certification, receipt chaining, tamper resistance, and downstream
     wire compatibility audit.

Read-only with respect to all original Q25 artifacts. Strictly ASCII-only.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import statistics
import struct
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

from scipy import stats

SCRIPT_PATH = Path(__file__).resolve()
Q25_DIR = SCRIPT_PATH.parent.parent
MECHANISM_PATH = Q25_DIR / "q25_sigma.mechanism.json"
METRICS_PATH = Q25_DIR / "results" / "q25_metrics.json"
EVIDENCE_PATH = Q25_DIR / "results" / "evidence_q25.json"

PINNED_MASKS: Tuple[int, ...] = (
    0x01,
    0x80,
    0x03,
    0x07,
    0x0F,
    0x55,
    0x1F,
    0x3F,
    0x7F,
    0xFF,
)
KEY_BYTES = 32
BIAS_BIT0_THRESHOLD_U8 = 218

# P-001 preregistered thresholds
C1_R2_MIN = 0.99
C1_SLOPE_MIN = 0.98
C1_SLOPE_MAX = 1.02
C1_ABS_INTERCEPT_MAX = 0.01
C2_Z_THRESHOLD = 3.0
C2_MAX_OUTLIERS = 1


def find_formalgen_dir(start: Path) -> Path:
    for cand in [start] + list(start.parents):
        fg = cand / "FORMALGEN"
        if (fg / "formalgen" / "pipeline.py").is_file():
            return fg
    raise RuntimeError(f"Could not locate FORMALGEN from {start}")


# --------------------------------------------------------------------------- #
# Clean-room Feistel and statistical primitives (no import from run_q25_sigma)
# --------------------------------------------------------------------------- #


def clean_sha256_ctr(key: bytes, data: bytes, length: int) -> bytes:
    buf = bytearray()
    ctr = 0
    while len(buf) < length:
        buf.extend(hashlib.sha256(key + data + struct.pack(">I", ctr)).digest())
        ctr += 1
    return bytes(buf[:length])


def clean_sha256_biased_bit0(key: bytes, data: bytes, length: int) -> bytes:
    base = clean_sha256_ctr(key, data, length)
    gate = clean_sha256_ctr(b"BIAS_BIT0:" + key, data, length)
    out = bytearray(length)
    for i in range(length):
        v = base[i]
        out[i] = (v | 0x01) if gate[i] < BIAS_BIT0_THRESHOLD_U8 else (v & 0xFE)
    return bytes(out)


def clean_feistel_fwd(
    left: bytes,
    right: bytes,
    key: bytes,
    mask: int,
    round_fn: Callable[[bytes, bytes, int], bytes] = clean_sha256_ctr,
) -> Tuple[bytes, bytes, bytes]:
    if len(left) != len(right):
        raise ValueError("Balanced Feistel halves must have equal length")
    pad = round_fn(key, right, len(left))
    mpad = bytes(b & mask for b in pad)
    left_out = right
    right_out = bytes(a ^ b for a, b in zip(left, mpad))
    return left_out, right_out, mpad


def clean_feistel_inv(
    left_out: bytes,
    right_out: bytes,
    key: bytes,
    mask: int,
    round_fn: Callable[[bytes, bytes, int], bytes] = clean_sha256_ctr,
) -> Tuple[bytes, bytes]:
    if len(left_out) != len(right_out):
        raise ValueError("Balanced Feistel halves must have equal length")
    pad = round_fn(key, left_out, len(right_out))
    mpad = bytes(b & mask for b in pad)
    right_rec = left_out
    left_rec = bytes(a ^ b for a, b in zip(right_out, mpad))
    return left_rec, right_rec


def clean_ols(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float]:
    res = stats.linregress(xs, ys)
    slope = float(res.slope)
    intercept = float(res.intercept)
    r2 = float(res.rvalue) ** 2
    return {"r2": r2, "slope": slope, "intercept": intercept}


def eval_single_mask_clean(
    mask: int,
    block_bytes: int,
    trials: int,
    rng: random.Random,
    round_fn: Callable[[bytes, bytes, int], bytes] = clean_sha256_ctr,
) -> Dict[str, Any]:
    h = mask.bit_count()
    sigma = 2.0 ** (-h)
    rates: List[float] = []
    rev_fail = 0
    total_hits = 0
    # Lag-1 adjacent byte correlation and counter-boundary (31 vs 32) correlation
    x_sum = y_sum = xy_sum = n_pairs = 0
    bx_sum = by_sum = bxy_sum = bn_pairs = 0

    for _ in range(trials):
        left = rng.randbytes(block_bytes)
        right = rng.randbytes(block_bytes)
        key = rng.randbytes(KEY_BYTES)
        l_out, r_out, mpad = clean_feistel_fwd(left, right, key, mask, round_fn=round_fn)
        l_rec, r_rec = clean_feistel_inv(l_out, r_out, key, mask, round_fn=round_fn)
        if l_rec != left or r_rec != right:
            rev_fail += 1
        hits_xor = [1 if r_out[j] == left[j] else 0 for j in range(block_bytes)]
        hits_pad = [1 if mpad[j] == 0 else 0 for j in range(block_bytes)]
        if hits_xor != hits_pad:
            raise AssertionError("XOR match vs masked pad zero mismatch")
        c = sum(hits_xor)
        total_hits += c
        rates.append(c / block_bytes)

        for j in range(block_bytes - 1):
            a = hits_xor[j]
            b = hits_xor[j + 1]
            x_sum += a
            y_sum += b
            xy_sum += a * b
            n_pairs += 1
        for blk in range(1, block_bytes // 32):
            a = hits_xor[blk * 32 - 1]
            b = hits_xor[blk * 32]
            bx_sum += a
            by_sum += b
            bxy_sum += a * b
            bn_pairs += 1

    p_hat = sum(rates) / trials
    se_th = math.sqrt(sigma * (1.0 - sigma) / (trials * block_bytes))
    se_emp = (statistics.stdev(rates) / math.sqrt(trials)) if trials > 1 else 0.0
    z_th = (p_hat - sigma) / se_th if se_th > 0.0 else 0.0
    z_emp = (p_hat - sigma) / se_emp if se_emp > 0.0 else 0.0
    if 0.0 < sigma < 1.0:
        binom_p = float(stats.binomtest(total_hits, trials * block_bytes, p=sigma).pvalue)
    else:
        binom_p = 1.0 if total_hits == trials * block_bytes else 0.0

    def _corr(sx: int, sy: int, sxy: int, n: int) -> float:
        if n <= 0:
            return 0.0
        mx = sx / n
        my = sy / n
        vx = mx * (1.0 - mx)
        vy = my * (1.0 - my)
        if vx <= 0.0 or vy <= 0.0:
            return 0.0
        return (sxy / n - mx * my) / math.sqrt(vx * vy)

    return {
        "mask": mask,
        "mask_hex": f"0x{mask:02X}",
        "h": h,
        "sigma": sigma,
        "p_hat": p_hat,
        "se_th": se_th,
        "se_emp": se_emp,
        "z_th": z_th,
        "z_emp": z_emp,
        "binom_p": binom_p,
        "rev_fail": rev_fail,
        "lag1_corr": _corr(x_sum, y_sum, xy_sum, n_pairs),
        "ctr_boundary_corr": _corr(bx_sum, by_sum, bxy_sum, bn_pairs),
    }


def eval_sweep_clean(
    masks: Sequence[int],
    block_bytes: int,
    trials: int,
    seed: int,
    round_fn: Callable[[bytes, bytes, int], bytes] = clean_sha256_ctr,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    rows = [
        eval_single_mask_clean(m, block_bytes, trials, rng, round_fn=round_fn)
        for m in masks
    ]
    xs = [r["sigma"] for r in rows]
    ys = [r["p_hat"] for r in rows]
    ols = clean_ols(xs, ys)
    c1_ok = (
        ols["r2"] >= C1_R2_MIN
        and C1_SLOPE_MIN <= ols["slope"] <= C1_SLOPE_MAX
        and abs(ols["intercept"]) <= C1_ABS_INTERCEPT_MAX
    )
    out_th = sum(1 for r in rows if abs(r["z_th"]) > C2_Z_THRESHOLD)
    out_emp = sum(1 for r in rows if abs(r["z_emp"]) > C2_Z_THRESHOLD)
    c2_ok = out_th <= C2_MAX_OUTLIERS and out_emp <= C2_MAX_OUTLIERS
    return {
        "rows": rows,
        "ols": ols,
        "c1_ok": c1_ok,
        "c2_ok": c2_ok,
        "out_th": out_th,
        "out_emp": out_emp,
        "rev_fail": sum(r["rev_fail"] for r in rows),
    }


# --------------------------------------------------------------------------- #
# Attack 1: Clean-room implementation integrity audit
# --------------------------------------------------------------------------- #


def attack_1_implementation_integrity(
    metrics: Dict[str, Any], evidence: Dict[str, Any]
) -> Dict[str, Any]:
    print("\n=== ATTACK 1: IMPLEMENTATION INTEGRITY & CLEAN-ROOM REPRODUCTION ===")
    failures: List[str] = []

    metrics_sha = hashlib.sha256(METRICS_PATH.read_bytes()).hexdigest()
    sha_match = metrics_sha == evidence["metrics_sha256"]
    print(f"metrics_sha256 match: {sha_match} ({metrics_sha})")
    if not sha_match:
        failures.append("metrics_sha256 mismatch between q25_metrics.json and evidence_q25.json")

    # Cross-check summary fields between q25_metrics.json and evidence_q25.json
    cross_checks = [
        ("primary.c1", metrics["primary_b256"]["c1"] == evidence["primary_b256_summary"]["c1"]),
        ("primary.c2", metrics["primary_b256"]["c2"] == evidence["primary_b256_summary"]["c2"]),
        ("primary.ols", metrics["primary_b256"]["ols"] == evidence["primary_b256_summary"]["ols"]),
        ("diag_b64.c1", metrics["diagnostic_b64"]["c1"] == evidence["diagnostic_b64_summary"]["c1"]),
        ("diag_b64.c2", metrics["diagnostic_b64"]["c2"] == evidence["diagnostic_b64_summary"]["c2"]),
        (
            "reversibility_summary",
            metrics["reversibility_summary"] == evidence["reversibility_summary"],
        ),
        (
            "verdict_evaluation",
            metrics["verdict_evaluation"] == evidence["verdict_evaluation"],
        ),
    ]
    for name, ok in cross_checks:
        if not ok:
            failures.append(f"Mismatch between metrics and evidence for {name}")
    print(f"Metrics/evidence summary parity: {all(ok for _, ok in cross_checks)} ({len(cross_checks)}/{len(cross_checks)})")

    # Clean-room reproduction of primary_b256, diagnostic_b64, known_answer, biased_hash
    seeds = metrics["config"]["seeds"]
    rep_primary = eval_sweep_clean(PINNED_MASKS, 256, 200, seeds["primary_b256"])
    rep_b64 = eval_sweep_clean(PINNED_MASKS, 64, 200, seeds["diagnostic_b64"])
    rep_biased = eval_sweep_clean(
        PINNED_MASKS, 256, 200, seeds["control_biased_hash"], round_fn=clean_sha256_biased_bit0
    )
    rep_m00 = eval_single_mask_clean(0x00, 256, 200, random.Random(seeds["control_known_answer_m00"]))

    def _max_sweep_err(rep: Dict[str, Any], rec: Dict[str, Any]) -> Tuple[float, float, float]:
        mp = max(abs(a["p_hat"] - b["p_hat"]) for a, b in zip(rep["rows"], rec["per_mask"]))
        mz = max(abs(a["z_th"] - b["z_theory"]) for a, b in zip(rep["rows"], rec["per_mask"]))
        mo = max(
            abs(rep["ols"]["r2"] - rec["ols"]["r2"]),
            abs(rep["ols"]["slope"] - rec["ols"]["slope"]),
            abs(rep["ols"]["intercept"] - rec["ols"]["intercept"]),
        )
        return mp, mz, mo

    p_err, z_err, o_err = _max_sweep_err(rep_primary, metrics["primary_b256"])
    b_err, bz_err, bo_err = _max_sweep_err(rep_b64, metrics["diagnostic_b64"])
    bi_err, biz_err, bio_err = _max_sweep_err(
        rep_biased, metrics["controls"]["biased_hash_negative"]
    )
    m00_err = abs(rep_m00["p_hat"] - metrics["controls"]["known_answer_m00"]["metrics"]["p_hat"])

    print(f"Clean-room primary_b256 max diff:  p_hat={p_err:.3e}, z={z_err:.3e}, ols={o_err:.3e}")
    print(f"Clean-room diagnostic_b64 max diff: p_hat={b_err:.3e}, z={bz_err:.3e}, ols={bo_err:.3e}")
    print(f"Clean-room biased_hash max diff:   p_hat={bi_err:.3e}, z={biz_err:.3e}, ols={bio_err:.3e}")
    print(f"Clean-room known_answer M=0x00 diff: {m00_err:.3e}")
    if max(p_err, z_err, o_err, b_err, bz_err, bo_err, bi_err, biz_err, bio_err, m00_err) > 1e-12:
        failures.append("Clean-room reproduction diverged from q25_metrics.json by > 1e-12")

    # Exact two-sided binomial p-values & intra-block byte correlations on primary_b256
    min_binom_p = min(r["binom_p"] for r in rep_primary["rows"])
    max_lag1 = max(abs(r["lag1_corr"]) for r in rep_primary["rows"])
    max_ctr_corr = max(abs(r["ctr_boundary_corr"]) for r in rep_primary["rows"])
    print(
        f"Exact binomtest min p-value across 10 masks: {min_binom_p:.6f} "
        f"(Bonferroni 0.05/10 = 0.005, 3-SE equiv ~ 0.0027)"
    )
    print(
        f"Intra-block byte independence: max|lag1_corr|={max_lag1:.5f}, "
        f"max|ctr_boundary_corr|={max_ctr_corr:.5f}"
    )

    # Reversibility stress test across varied block sizes and multi-round depths
    rng_rev = random.Random(20261299)
    rev_stress_trials = 0
    rev_stress_fail = 0
    for block_b in (1, 7, 32, 64, 256, 300):
        for depth in (1, 2, 3, 5, 8):
            for mask in (0x00, 0x01, 0x55, 0xFF):
                for rfn in (clean_sha256_ctr, clean_sha256_biased_bit0):
                    l0 = rng_rev.randbytes(block_b)
                    r0 = rng_rev.randbytes(block_b)
                    keys = [rng_rev.randbytes(KEY_BYTES) for _ in range(depth)]
                    cl, cr = l0, r0
                    for k in keys:
                        cl, cr, _ = clean_feistel_fwd(cl, cr, k, mask, round_fn=rfn)
                    il, ir = cl, cr
                    for k in reversed(keys):
                        il, ir = clean_feistel_inv(il, ir, k, mask, round_fn=rfn)
                    rev_stress_trials += 1
                    if il != l0 or ir != r0:
                        rev_stress_fail += 1
    print(f"Reversibility stress test: {rev_stress_trials - rev_stress_fail}/{rev_stress_trials} exact")
    if rev_stress_fail != 0:
        failures.append(f"Reversibility stress test failed on {rev_stress_fail} trials")

    return {"passed": len(failures) == 0, "failures": failures}


# --------------------------------------------------------------------------- #
# Attack 2: Multi-seed, 255-mask universe, permutation, and PRF ablation
# --------------------------------------------------------------------------- #


def attack_2_robustness_and_ablations(metrics: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== ATTACK 2: SEED SENSITIVITY, 255-MASK UNIVERSE, PERMUTATION & PRF ABLATION ===")
    failures: List[str] = []

    # 2a. 25-seed sensitivity sweep (B=256, T=200)
    n_seeds = 25
    c1_passes = 0
    c2_passes = 0
    r2_vals: List[float] = []
    slope_vals: List[float] = []
    int_vals: List[float] = []
    max_out_th = 0
    max_out_emp = 0
    for s in range(1001, 1001 + n_seeds):
        res = eval_sweep_clean(PINNED_MASKS, 256, 200, s)
        if res["c1_ok"]:
            c1_passes += 1
        if res["c2_ok"]:
            c2_passes += 1
        r2_vals.append(res["ols"]["r2"])
        slope_vals.append(res["ols"]["slope"])
        int_vals.append(res["ols"]["intercept"])
        max_out_th = max(max_out_th, res["out_th"])
        max_out_emp = max(max_out_emp, res["out_emp"])
    print(
        f"25-seed sweep (B=256, T=200): C1 pass={c1_passes}/{n_seeds}, "
        f"C2 pass={c2_passes}/{n_seeds}, "
        f"R2=[{min(r2_vals):.6f}, {max(r2_vals):.6f}], "
        f"slope=[{min(slope_vals):.5f}, {max(slope_vals):.5f}], "
        f"intercept=[{min(int_vals):+.5f}, {max(int_vals):+.5f}], "
        f"max_outliers(th/emp)={max_out_th}/{max_out_emp}"
    )
    if c1_passes < 24 or c2_passes < 24:
        failures.append(f"Seed sensitivity failure: C1={c1_passes}/{n_seeds}, C2={c2_passes}/{n_seeds}")

    # 2b. All 255 non-zero 8-bit masks (B=256, T=40 -> 10,240 bytes/mask)
    all_masks = tuple(range(1, 256))
    uni = eval_sweep_clean(all_masks, 256, 40, 20261255)
    uni_out_th = sum(1 for r in uni["rows"] if abs(r["z_th"]) > 3.0)
    by_h: Dict[int, List[float]] = {}
    for r in uni["rows"]:
        by_h.setdefault(r["h"], []).append(r["p_hat"])
    max_within_h_spread = 0.0
    print(
        f"All 255 non-zero masks (B=256, T=40): R2={uni['ols']['r2']:.8f}, "
        f"slope={uni['ols']['slope']:.6f}, intercept={uni['ols']['intercept']:+.6f}, "
        f"outliers>3SE={uni_out_th}/255 (expected ~0.69)"
    )
    for h in sorted(by_h):
        vals = by_h[h]
        spread = max(vals) - min(vals)
        max_within_h_spread = max(max_within_h_spread, spread)
        print(
            f"  h={h} (count={len(vals):2d}, theory={2.0**(-h):.6f}): "
            f"mean={sum(vals)/len(vals):.6f}, range=[{min(vals):.6f}, {max(vals):.6f}]"
        )
    if not uni["c1_ok"]:
        failures.append("Full 255-mask universe failed C1")

    # 2c. Permutation/shuffle control on primary_b256 (100 random non-identity permutations)
    xs = [r["sigma_theory"] for r in metrics["primary_b256"]["per_mask"]]
    ys = [r["p_hat"] for r in metrics["primary_b256"]["per_mask"]]
    rng_perm = random.Random(20261277)
    perm_c1_pass = 0
    perm_r2_max = -1.0
    for _ in range(100):
        ys_shuf = list(ys)
        while ys_shuf == ys:
            rng_perm.shuffle(ys_shuf)
        ols_p = clean_ols(xs, ys_shuf)
        perm_r2_max = max(perm_r2_max, ols_p["r2"])
        if (
            ols_p["r2"] >= C1_R2_MIN
            and C1_SLOPE_MIN <= ols_p["slope"] <= C1_SLOPE_MAX
            and abs(ols_p["intercept"]) <= C1_ABS_INTERCEPT_MAX
        ):
            perm_c1_pass += 1
    print(f"Permutation control (100 non-identity shuffles): C1 pass={perm_c1_pass}/100, max R2={perm_r2_max:.4f}")
    if perm_c1_pass != 0:
        failures.append(f"Permutation control unexpectedly passed C1 ({perm_c1_pass}/100)")

    # 2d. Structural PRF ablation: non-cryptographic low-entropy round function
    # F(R, key) = bytes(b & 0x0F for b in R) (upper nibble identically 0 -> violates uniformity)
    def low_entropy_round_fn(key: bytes, data: bytes, length: int) -> bytes:
        del key
        return bytes((data[i % len(data)] & 0x0F) for i in range(length))

    abl = eval_sweep_clean(PINNED_MASKS, 256, 200, 20261288, round_fn=low_entropy_round_fn)
    print(
        f"PRF ablation (upper-nibble zero round fn): C1_ok={abl['c1_ok']}, C2_ok={abl['c2_ok']}, "
        f"R2={abl['ols']['r2']:.5f}, slope={abl['ols']['slope']:.5f}, "
        f"intercept={abl['ols']['intercept']:+.5f}, outliers_th={abl['out_th']}/10"
    )
    if abl["c1_ok"] or abl["c2_ok"]:
        failures.append("PRF ablation failed to break C1/C2")

    return {"passed": len(failures) == 0, "failures": failures}


# --------------------------------------------------------------------------- #
# Attack 3: Multi-round DF-FEISTEL-01 swapped Feistel vs independent models
# --------------------------------------------------------------------------- #


def attack_3_multiround_feistel(metrics: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== ATTACK 3: MULTI-ROUND DF-FEISTEL-01 SWAPPED FEISTEL AUDIT ===")
    failures: List[str] = []

    # 3a. Exact clean-room reproduction of Control 3 (seed=20261212, M in {0x01,0x03}, d in {1,2,3})
    rec_c3 = metrics["controls"]["multiround_df_feistel"]
    rng_rep = random.Random(rec_c3["seed"])
    max_c3_diff = 0.0
    idx = 0
    for mask in (0x01, 0x03):
        for depth in (1, 2, 3):
            rates: List[float] = []
            for _ in range(200):
                l0 = rng_rep.randbytes(256)
                r0 = rng_rep.randbytes(256)
                keys = [rng_rep.randbytes(KEY_BYTES) for _ in range(depth)]
                surv = [True] * 256
                cl, cr = l0, r0
                for k in keys:
                    nl, nr, mpad = clean_feistel_fwd(cl, cr, k, mask)
                    for j in range(256):
                        if surv[j] and nr[j] != cl[j]:
                            surv[j] = False
                    cl, cr = nl, nr
                rates.append(sum(surv) / 256.0)
            p_hat = sum(rates) / 200.0
            max_c3_diff = max(max_c3_diff, abs(p_hat - rec_c3["conditions"][idx]["p_hat"]))
            idx += 1
    print(f"Clean-room reproduction of Control 3 (seed={rec_c3['seed']}): max |diff p_hat|={max_c3_diff:.3e}")
    if max_c3_diff > 1e-12:
        failures.append(f"Control 3 clean-room mismatch: {max_c3_diff}")

    # 3b. Compare ALL 6 multi-round observables on true swapped Feistel (d=1..4)
    print("\nSwapped Feistel multi-round observable decomposition (B=256, T=200, seed=20261230):")
    print("  Obs A  : Verifier zero-hit pair (all P_r[j]==0 for r=1..d)       [theory: 2^(-h*d)]")
    print("  Obs B  : E2E pair (L_d[j],R_d[j]) == parity_swap(L_0[j],R_0[j])  [theory: 2^(-h*min(d,2))]")
    print("  Obs C1 : E2E single-half L_0[j] preserved (parity-tracked)       [theory: 2^(-h)]")
    print("  Obs C3 : E2E avg byte preservation over all 2B bytes             [theory: (1+2^-h)/2 (d=1), 2^-h (d>=2)]")
    print("  Obs D1 : Pathwise never-hit L_0[j] only (odd rounds 1,3,...)     [theory: 2^(-h*ceil(d/2))]")
    print("  Obs F1 : Non-Feistel indep d perturbations, never-hit            [theory: 2^(-h*d)]")
    print("  Obs F2 : Non-Feistel indep d perturbations, E2E X_d == X_0       [theory: 2^(-h)]")

    rng_mr = random.Random(20261230)
    obs_a_outliers = 0
    obs_b_divergences = 0
    obs_d1_divergences = 0
    mr_rev_failures = 0
    total_mr_trials = 0

    for mask in (0x01, 0x03, 0x07):
        h = mask.bit_count()
        for depth in (1, 2, 3, 4):
            sigma_d = 2.0 ** (-h * depth)
            se_d = math.sqrt(sigma_d * (1.0 - sigma_d) / (200 * 256))
            vals_a: List[float] = []
            vals_b: List[float] = []
            vals_c1: List[float] = []
            vals_c3: List[float] = []
            vals_d1: List[float] = []
            vals_f1: List[float] = []
            vals_f2: List[float] = []

            for _ in range(200):
                l0 = rng_mr.randbytes(256)
                r0 = rng_mr.randbytes(256)
                keys = [rng_mr.randbytes(KEY_BYTES) for _ in range(depth)]
                cl, cr = l0, r0
                zero_all = [True] * 256
                zero_l0 = [True] * 256
                cur_x = l0
                indep_zero = [True] * 256

                for r_idx, k in enumerate(keys, start=1):
                    nl, nr, mpad = clean_feistel_fwd(cl, cr, k, mask)
                    for j in range(256):
                        if mpad[j] != 0:
                            zero_all[j] = False
                            if r_idx % 2 == 1:
                                zero_l0[j] = False
                    cl, cr = nl, nr

                    ipad = bytes(b & mask for b in clean_sha256_ctr(k, r0 + struct.pack(">I", r_idx), 256))
                    cur_x = bytes(a ^ b for a, b in zip(cur_x, ipad))
                    for j in range(256):
                        if ipad[j] != 0:
                            indep_zero[j] = False

                # Exact d-round Feistel inversion check
                il, ir = cl, cr
                for k in reversed(keys):
                    il, ir = clean_feistel_inv(il, ir, k, mask)
                total_mr_trials += 1
                if il != l0 or ir != r0:
                    mr_rev_failures += 1

                final_l0, final_r0 = (cr, cl) if (depth % 2 == 1) else (cl, cr)
                vals_a.append(sum(zero_all) / 256.0)
                c1_rate = sum(1 for a, b in zip(final_l0, l0) if a == b) / 256.0
                c2_rate = sum(1 for a, b in zip(final_r0, r0) if a == b) / 256.0
                vals_c1.append(c1_rate)
                vals_c3.append(0.5 * (c1_rate + c2_rate))
                vals_b.append(
                    sum(1 for j in range(256) if final_l0[j] == l0[j] and final_r0[j] == r0[j])
                    / 256.0
                )
                vals_d1.append(sum(zero_l0) / 256.0)
                vals_f1.append(sum(indep_zero) / 256.0)
                vals_f2.append(sum(1 for a, b in zip(cur_x, l0) if a == b) / 256.0)

            ma = sum(vals_a) / 200.0
            mb = sum(vals_b) / 200.0
            mc1 = sum(vals_c1) / 200.0
            mc3 = sum(vals_c3) / 200.0
            md1 = sum(vals_d1) / 200.0
            mf1 = sum(vals_f1) / 200.0
            mf2 = sum(vals_f2) / 200.0
            za = (ma - sigma_d) / se_d
            zb = (mb - sigma_d) / se_d
            zc1 = (mc1 - sigma_d) / se_d
            zd1 = (md1 - sigma_d) / se_d
            zf1 = (mf1 - sigma_d) / se_d

            if abs(za) > 3.0:
                obs_a_outliers += 1
            if depth >= 3 and abs(zb) > 10.0:
                obs_b_divergences += 1
            if depth >= 2 and abs(zd1) > 10.0:
                obs_d1_divergences += 1

            print(
                f"  M=0x{mask:02X}(h={h}) d={depth} sig^d={sigma_d:.6f} | "
                f"ObsA={ma:.6f}(z={za:+6.2f}) ObsB={mb:.6f}(z={zb:+7.2f}) "
                f"ObsC1={mc1:.6f}(z={zc1:+7.2f}) ObsD1={md1:.6f}(z={zd1:+7.2f}) "
                f"ObsF1={mf1:.6f}(z={zf1:+6.2f}) ObsF2={mf2:.6f}"
            )

    print(
        f"Multi-round summary (12 conditions, {total_mr_trials} trials): "
        f"rev_failures={mr_rev_failures}, ObsA >3SE={obs_a_outliers}/12, "
        f"ObsB >10SE at d>=3={obs_b_divergences}/6, ObsD1 >10SE at d>=2={obs_d1_divergences}/9"
    )
    if mr_rev_failures != 0 or obs_a_outliers > 1:
        failures.append(
            f"Swapped Feistel Obs A or reversibility failed (rev={mr_rev_failures}, out={obs_a_outliers})"
        )

    # 3c. High-power check (T=2000) to rule out negative bias in seed 20261212's 6 negative z-scores
    rng_hp = random.Random(20261231)
    hp_zs: List[float] = []
    for mask in (0x01, 0x03):
        h = mask.bit_count()
        for depth in (1, 2, 3):
            sigma_d = 2.0 ** (-h * depth)
            hits = 0
            total = 2000 * 256
            for _ in range(2000):
                cl = rng_hp.randbytes(256)
                cr = rng_hp.randbytes(256)
                surv = [True] * 256
                for _r in range(depth):
                    nl, nr, mpad = clean_feistel_fwd(cl, cr, rng_hp.randbytes(KEY_BYTES), mask)
                    for j in range(256):
                        if mpad[j] != 0:
                            surv[j] = False
                    cl, cr = nl, nr
                hits += sum(surv)
            rate = hits / total
            se = math.sqrt(sigma_d * (1.0 - sigma_d) / total)
            hp_zs.append((rate - sigma_d) / se)
    print(
        "High-power Obs A check (T=2000, N=512,000 bytes/cond) z-scores: "
        + ", ".join(f"{z:+.2f}" for z in hp_zs)
        + f" (mean={sum(hp_zs)/len(hp_zs):+.2f})"
    )
    if max(abs(z) for z in hp_zs) > 3.5:
        failures.append(f"High-power Obs A showed systematic bias: max|z|={max(abs(z) for z in hp_zs):.2f}")

    # 3d. Boundary check: fixed-key vs fresh-key at B=1 symmetric state (L0==R0) vs B=256
    print("Fixed-key / small-block round-coupling edge probe (M=0x0F, h=4, d=2, theory sigma^2=0.003906):")
    for label, block_b, fixed_key, sym_init, n_trials in (
        ("B=256 fresh_keys random", 256, False, False, 200),
        ("B=256 fixed_key  random", 256, True, False, 200),
        ("B=256 fixed_key  L0==R0", 256, True, True, 200),
        ("B=1   fresh_keys L0==R0", 1, False, True, 50000),
        ("B=1   fixed_key  L0==R0", 1, True, True, 50000),
    ):
        rng_e = random.Random(20261232)
        hits = 0
        total = n_trials * block_b
        for _ in range(n_trials):
            l0 = rng_e.randbytes(block_b)
            r0 = l0 if sym_init else rng_e.randbytes(block_b)
            k0 = rng_e.randbytes(KEY_BYTES)
            keys = [k0, k0] if fixed_key else [k0, rng_e.randbytes(KEY_BYTES)]
            cl, cr = l0, r0
            surv = [True] * block_b
            for k in keys:
                nl, nr, mpad = clean_feistel_fwd(cl, cr, k, 0x0F)
                for j in range(block_b):
                    if mpad[j] != 0:
                        surv[j] = False
                cl, cr = nl, nr
            hits += sum(surv)
        rate = hits / total
        th = 2.0 ** (-8)
        se = math.sqrt(th * (1.0 - th) / total)
        z = (rate - th) / se
        print(f"  {label:24s}: rate={rate:.6f} vs {th:.6f} (z={z:+8.2f})")

    return {"passed": len(failures) == 0, "failures": failures}


# --------------------------------------------------------------------------- #
# Attack 4: FormalGen specification, provenance, bounds, tolerances & custody
# --------------------------------------------------------------------------- #


def attack_4_formalgen_audit(
    metrics: Dict[str, Any], evidence: Dict[str, Any]
) -> Dict[str, Any]:
    print("\n=== ATTACK 4: FORMALGEN SPEC, PROVENANCE, BOUNDS, TOLERANCES & RECEIPT AUDIT ===")
    failures: List[str] = []

    fg_dir = find_formalgen_dir(Q25_DIR)
    if str(fg_dir) not in sys.path:
        sys.path.insert(0, str(fg_dir))

    from formalgen.composer import validate_mechanism_diagram
    from formalgen.diagnostics import audit_evidence_file
    from formalgen.lean_certifier import (
        audit_lean_certificate,
        certify_lean_source,
        find_lean_binary,
        generate_mechanism_lean,
        verify_repair_preserves_lock,
    )
    from formalgen.loader import mechanism_from_json, mechanism_to_json
    from formalgen.pipeline import (
        NumericalTestSpec,
        _load_receipt_module,
        certify_mechanism_with_evidence,
        run_numerical_test,
        source_review,
    )
    from formalgen.schema import DimensionVec, FieldSpec, ObjectSpec, sha256_record
    from formalgen.typing_and_feasibility import (
        check_joint_feasibility,
        field_signature,
        match_object_interfaces,
    )

    # 4a. Schema load, canonical round-trip, ASCII check, diagram & source_review
    raw_mech_text = MECHANISM_PATH.read_text(encoding="utf-8")
    raw_mech_text.encode("ascii")
    raw_mech_dict = json.loads(raw_mech_text)
    mech = mechanism_from_json(MECHANISM_PATH)
    roundtrip_exact = mech.to_dict() == raw_mech_dict
    canon_text_exact = mechanism_to_json(mech) == raw_mech_text
    rev = source_review(mech)
    diag_errs = validate_mechanism_diagram(mech)
    print(
        f"Mechanism schema/roundtrip: roundtrip_dict={roundtrip_exact}, "
        f"canonical_text={canon_text_exact}, source_review={rev.passed}, diag_errs={diag_errs}"
    )
    if not (roundtrip_exact and rev.passed and not diag_errs):
        failures.append("Mechanism schema/roundtrip/source_review check failed")

    # 4b. Provenance & assumptions audit
    for m in mech.morphisms:
        print(
            f"Morphism {m.morphism_id}: src={m.src} -> dst={m.dst}, "
            f"provenance={m.provenance!r}, law_expr={m.law_expr!r}, "
            f"assumptions={list(m.assumptions)}"
        )
        if m.provenance == "derived" and not m.assumptions:
            failures.append(f"Morphism {m.morphism_id} claims derived with empty assumptions")
    required_assumptions = {
        "uniform_independent_masked_hash_bits",
        "sha256_counter_mode_prf_pseudorandomness",
        "bytewise_xor_feistel_round_independence",
    }
    actual_assumptions = set(mech.morphisms[0].assumptions)
    if not required_assumptions.issubset(actual_assumptions):
        failures.append(f"Missing expected assumptions: {required_assumptions - actual_assumptions}")

    # 4c. Exact rational witness & secant linear-envelope audit + nonlinear constraint check
    exit_obj = mech.object_map()[mech.exit_object]
    entry_obj = mech.object_map()[mech.entry_object]
    for obj in (entry_obj, exit_obj):
        w = obj.witness_dict()
        if w is None:
            failures.append(f"Object {obj.object_id} missing witness")
            continue
        fmap = obj.field_map()
        for fname, fval in w.items():
            fspec = fmap[fname]
            fv = Fraction(fval).limit_denominator(10**9)
            if fspec.lower is not None and fv < Fraction(fspec.lower).limit_denominator(10**9):
                failures.append(f"Witness {obj.object_id}.{fname}={fval} below lower {fspec.lower}")
            if fspec.upper is not None and fv > Fraction(fspec.upper).limit_denominator(10**9):
                failures.append(f"Witness {obj.object_id}.{fname}={fval} above upper {fspec.upper}")
        for lc in obj.linear_constraints:
            lhs = sum(
                Fraction(c).limit_denominator(10**9) * Fraction(w[fn]).limit_denominator(10**9)
                for fn, c in lc.coeffs
            )
            rhs = Fraction(lc.rhs).limit_denominator(10**9)
            ok = (lhs <= rhs) if lc.sense == "<=" else ((lhs >= rhs) if lc.sense == ">=" else lhs == rhs)
            if not ok:
                failures.append(f"Witness violates linear constraint on {obj.object_id}: {lc.description}")
    w_exit = exit_obj.witness_dict()
    assert w_exit is not None
    nl_witness_ok = abs(w_exit["coherence_sigma"] - 2.0 ** (-w_exit["hash_entropy_bits"])) == 0.0
    print(f"Exit witness exact nonlinear check (sigma == 2^(-h)): {nl_witness_ok} ({w_exit})")
    if not nl_witness_ok:
        failures.append("Exit witness violates sigma == 2^(-h)")

    # Verify convexity secant sigma + (255/2048)*h <= 1 on 10,001 points across [0, 8]
    secant_slope = Fraction(255, 2048)
    assert float(secant_slope) == 0.12451171875
    max_secant_val = max(2.0 ** (-i / 1250.0) + float(secant_slope) * (i / 1250.0) for i in range(10001))
    end0 = 2.0 ** 0 + float(secant_slope) * 0.0
    end8 = 2.0 ** (-8) + float(secant_slope) * 8.0
    has_nl_decl = any("2**(-hash_entropy_bits)" in nc.expr for nc in exit_obj.nonlinear_constraints)
    print(
        f"Convexity secant audit: slope=255/2048={float(secant_slope)}, "
        f"g(0)={end0:.10f}, g(8)={end8:.10f}, max(0..8)={max_secant_val:.10f}, "
        f"nonlinear_declared={has_nl_decl}"
    )
    if max_secant_val > 1.0 + 1e-15 or not has_nl_decl:
        failures.append("Secant constraint invalid or nonlinear constraint missing")

    # 4d. NumericalTestSpec P-001 strictness & adversarial boundary audit
    num_results = evidence["formalgen_certification"]["numerical_results"]
    by_id = {r["test_id"]: r for r in num_results}
    print(f"NumericalTestSpec count: {len(num_results)} (all passed={all(r['passed'] for r in num_results)})")

    # Check exact tolerance alignment with P-001 via adversarial boundary injection
    # Note: for float64, abs(0.99 - 1.0) = 0.010000000000000009 > 0.01 (1 ULP stricter,
    # never looser). Use 1e-6 interior margins for pass probes and 1e-6 exterior margins
    # for fail-closed probes, and separately log the exact float64 edge behavior.
    boundary_probes = [
        # (test_id, failing_value, passing_interior_value)
        ("c1_ols_r2", 0.989999, 0.990001),
        ("c1_ols_slope", 0.979999, 0.980001),
        ("c1_ols_slope", 1.020001, 1.019999),
        ("c1_ols_intercept", 0.010001, 0.009999),
        ("c1_ols_intercept", -0.010001, -0.009999),
        ("c2_max_3se_outliers_theory", 2.0, 1.0),
        ("c2_max_3se_outliers_empirical", 2.0, 1.0),
        ("reversibility_residual_bytes", 1.0, 0.0),
        ("control_known_answer_m00", 0.999999, 1.0),
        ("control_biased_hash_fails_c1_or_c2", 0.0, 1.0),
        ("control_multiround_df_feistel_3se_outliers", 2.0, 1.0),
    ]
    boundary_ok = True
    for tid, fail_val, pass_val in boundary_probes:
        rec = by_id[tid]
        res_fail = run_numerical_test(
            NumericalTestSpec(
                test_id=tid,
                description=rec["description"],
                evaluator=(lambda v=fail_val: v),
                predicted=rec["predicted"],
                rel_tol=rec["rel_tol"],
            )
        )
        res_pass = run_numerical_test(
            NumericalTestSpec(
                test_id=tid,
                description=rec["description"],
                evaluator=(lambda v=pass_val: v),
                predicted=rec["predicted"],
                rel_tol=rec["rel_tol"],
            )
        )
        if res_fail["passed"] or not res_pass["passed"]:
            boundary_ok = False
            failures.append(
                f"NumericalTestSpec {tid} boundary defect: "
                f"fail_val={fail_val} -> {res_fail['passed']}, "
                f"pass_val={pass_val} -> {res_pass['passed']}"
            )
    print(f"Adversarial P-001 boundary fail-closed test ({len(boundary_probes)} probes): {boundary_ok}")
    print(
        "  IEEE-754 edge note: |0.99-1.0|="
        f"{abs(0.99 - 1.0):.17f} > 0.01, |0.98-1.0|={abs(0.98 - 1.0):.17f} > 0.02 "
        "(FormalGen float check is 1 ULP stricter than P-001, never looser)"
    )

    # 4e. Receipt custody, chaining, Lean 4.35.0 live re-certification & tamper checks
    audit_errs = audit_evidence_file(EVIDENCE_PATH)
    rcpt = evidence["receipt"]
    fg_cert = evidence["formalgen_certification"]
    parent_ok = (
        bool(str(rcpt.get("parent_receipt_hash", "")).strip())
        and rcpt["parent_receipt_hash"] == fg_cert["mechanism_receipt_hash"]
        and rcpt["metadata"]["mechanism_receipt_hash"] == fg_cert["mechanism_receipt_hash"]
    )
    pre_ok = rcpt["pre_sha256"] == mech.sha256() == fg_cert["record_sha256"]
    clean_payload = {
        k: v for k, v in evidence.items() if k not in ("receipt", "formalgen_certification")
    }
    post_ok = rcpt["post_sha256"] == sha256_record(clean_payload)

    lean_bin = find_lean_binary()
    lean_code, lock_sha = generate_mechanism_lean(mech)
    lean_res = certify_lean_source(lean_code)
    lean_audit_errs = audit_lean_certificate(lean_code)
    lock_match = (
        lean_res.passed
        and lean_res.status == "lean_kernel_verified"
        and lean_res.lock_sha256 == lock_sha == fg_cert["lean_lock_sha256"] == rcpt["metadata"]["lean_lock_sha256"]
        and not lean_audit_errs
    )

    # Re-run certify_mechanism_with_evidence in memory to verify bit-for-bit receipt reproduction
    re_specs = tuple(
        NumericalTestSpec(
            test_id=r["test_id"],
            description=r["description"],
            evaluator=(lambda v=r["actual"]: v),
            predicted=r["predicted"],
            rel_tol=r["rel_tol"],
        )
        for r in num_results
    )
    re_sealed = certify_mechanism_with_evidence(
        MECHANISM_PATH,
        clean_payload,
        numerical_tests=re_specs,
        upstream_receipt_hash=None,
        operation="evidence_q25_sigma",
        fail_on_reject=True,
    )
    re_mech_hash_ok = (
        re_sealed["formalgen_certification"]["mechanism_receipt_hash"]
        == fg_cert["mechanism_receipt_hash"]
    )
    re_ev_hash_ok = re_sealed["receipt"]["receipt_hash"] == rcpt["receipt_hash"]

    # Tamper resistance checks (in-memory)
    tampered_lean = lean_code.replace("0.00390625", "0.0")
    lock_tamper_caught = not verify_repair_preserves_lock(lean_code, tampered_lean)[0]
    lab_rec = _load_receipt_module()
    tampered_rcpt = copy.deepcopy(rcpt)
    tampered_rcpt["post_sha256"] = "0" * 64
    rcpt_tamper_caught = len(lab_rec.verify_receipt(tampered_rcpt)) > 0

    print(f"audit_evidence_file(evidence_q25.json): {audit_errs}")
    print(f"parent_receipt_hash == mechanism_receipt_hash: {parent_ok} ({rcpt['parent_receipt_hash']})")
    print(f"pre_sha256 == mech.sha256(): {pre_ok} ({mech.sha256()})")
    print(f"post_sha256 == sha256_record(clean_payload): {post_ok} ({rcpt['post_sha256']})")
    print(
        f"Live Lean 4.35 certification: bin={lean_bin}, status={lean_res.status}, "
        f"lock_match={lock_match} ({lean_res.lock_sha256})"
    )
    print(
        f"Bit-for-bit live receipt reproduction: mech_receipt_hash={re_mech_hash_ok}, "
        f"evidence_receipt_hash={re_ev_hash_ok}"
    )
    print(
        f"Tamper tests (in-memory): lean_lock_tamper_caught={lock_tamper_caught}, "
        f"receipt_tamper_caught={rcpt_tamper_caught}"
    )

    if audit_errs:
        failures.append(f"audit_evidence_file returned errors: {audit_errs}")
    if not (parent_ok and pre_ok and post_ok and lock_match and re_mech_hash_ok and re_ev_hash_ok):
        failures.append("Receipt chaining or live Lean 4.35 re-certification mismatch")
    if not (lock_tamper_caught and rcpt_tamper_caught):
        failures.append("Tamper resistance check failed")

    # 4f. Canonical exit wire signature & downstream composition tests
    sigma_field = exit_obj.field_map()["coherence_sigma"]
    actual_sig = field_signature(sigma_field)
    expected_sig = ("coherence_sigma", (0, 0, 0, 0, 0, 0, 0, "dimensionless"), "scalar")
    sig_ok = actual_sig == expected_sig
    print(f"Exit wire coherence_sigma signature: {actual_sig} (matches expected={sig_ok})")
    if not sig_ok:
        failures.append(f"Exit wire signature mismatch: {actual_sig} != {expected_sig}")

    # Consumer 1: standard downstream consumer expecting coherence_sigma in [0, 1]
    cons_valid = ObjectSpec(
        object_id="downstream_sigma_only",
        fields=(
            FieldSpec(
                name="sigma",
                label="coherence_sigma",
                dim=DimensionVec(domain_unit="dimensionless"),
                math_type="scalar",
                lower=0.0,
                upper=1.0,
                required=True,
            ),
        ),
    )
    tm1 = match_object_interfaces(exit_obj, cons_valid)
    fe1 = check_joint_feasibility(exit_obj, cons_valid, tm1.matched_bindings)

    # Consumer 2: infeasible upper-right consumer demanding h=8 AND sigma>=0.5 (blocked by secant!)
    cons_infeas = ObjectSpec(
        object_id="downstream_infeasible_secant",
        fields=(
            FieldSpec(
                name="sigma",
                label="coherence_sigma",
                dim=DimensionVec(domain_unit="dimensionless"),
                math_type="scalar",
                lower=0.5,
                upper=1.0,
                required=True,
            ),
            FieldSpec(
                name="h",
                label="catalytic_min_entropy_bits",
                dim=DimensionVec(domain_unit="bits"),
                math_type="scalar",
                lower=8.0,
                upper=8.0,
                required=True,
            ),
        ),
    )
    tm2 = match_object_interfaces(exit_obj, cons_infeas)
    fe2 = check_joint_feasibility(exit_obj, cons_infeas, tm2.matched_bindings)

    # Consumer 3: linear-relaxation lower-side probe (h=0, sigma=0.00390625 -> LP admits, NL flagged)
    cons_below = ObjectSpec(
        object_id="downstream_below_curve",
        fields=(
            FieldSpec(
                name="sigma",
                label="coherence_sigma",
                dim=DimensionVec(domain_unit="dimensionless"),
                math_type="scalar",
                lower=0.00390625,
                upper=0.00390625,
                required=True,
            ),
            FieldSpec(
                name="h",
                label="catalytic_min_entropy_bits",
                dim=DimensionVec(domain_unit="bits"),
                math_type="scalar",
                lower=0.0,
                upper=0.0,
                required=True,
            ),
        ),
    )
    tm3 = match_object_interfaces(exit_obj, cons_below)
    fe3 = check_joint_feasibility(exit_obj, cons_below, tm3.matched_bindings)

    # Consumer 4: dimension mismatch (bits instead of dimensionless) -> rejected by typing
    cons_bad_dim = ObjectSpec(
        object_id="downstream_bad_dim",
        fields=(
            FieldSpec(
                name="sigma",
                label="coherence_sigma",
                dim=DimensionVec(domain_unit="bits"),
                math_type="scalar",
                lower=0.0,
                upper=1.0,
                required=True,
            ),
        ),
    )
    tm4 = match_object_interfaces(exit_obj, cons_bad_dim)

    print(
        f"Downstream valid compose: filled={tm1.all_required_filled}, feasible={fe1.feasible}, "
        f"exact_rat={fe1.exact_rational_verified}, omitted_nl={fe1.omitted_nonlinear_constraints}"
    )
    print(
        f"Downstream secant-infeasible (h=8, sigma>=0.5): filled={tm2.all_required_filled}, "
        f"feasible={fe2.feasible}, reason={fe2.reason}"
    )
    print(
        f"Downstream below-curve LP probe (h=0, sigma=1/256): feasible={fe3.feasible}, "
        f"omitted_nl={fe3.omitted_nonlinear_constraints}"
    )
    print(f"Downstream mistyped dim='bits' compose: filled={tm4.all_required_filled}")

    if not (
        tm1.all_required_filled
        and fe1.feasible
        and fe1.exact_rational_verified
        and len(fe1.omitted_nonlinear_constraints) == 1
        and (not fe2.feasible)
        and (not tm4.all_required_filled)
    ):
        failures.append("Downstream wire composition or feasibility check failed")

    return {"passed": len(failures) == 0, "failures": failures}


def main() -> int:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    evidence = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))

    r1 = attack_1_implementation_integrity(metrics, evidence)
    r2 = attack_2_robustness_and_ablations(metrics)
    r3 = attack_3_multiround_feistel(metrics)
    r4 = attack_4_formalgen_audit(metrics, evidence)

    all_failures = r1["failures"] + r2["failures"] + r3["failures"] + r4["failures"]
    print("\n=== FINAL ADVERSARIAL REFUTER #2 SUMMARY ===")
    print(f"Attack 1 (Implementation integrity) : {'PASS (unrefuted)' if r1['passed'] else 'FAIL (refuted)'}")
    print(f"Attack 2 (Seeds/255-mask/perm/PRF)  : {'PASS (unrefuted)' if r2['passed'] else 'FAIL (refuted)'}")
    print(f"Attack 3 (Multi-round DF-FEISTEL-01): {'PASS (unrefuted, scope note)' if r3['passed'] else 'FAIL (refuted)'}")
    print(f"Attack 4 (FormalGen/Lean/receipts)  : {'PASS (unrefuted)' if r4['passed'] else 'FAIL (refuted)'}")
    verdict = "UNREFUTED" if not all_failures else "REFUTATION"
    if all_failures:
        print("Failures:")
        for f in all_failures:
            print(f"  - {f}")
    print(f"VERDICT: {verdict}")
    return 0 if verdict == "UNREFUTED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
