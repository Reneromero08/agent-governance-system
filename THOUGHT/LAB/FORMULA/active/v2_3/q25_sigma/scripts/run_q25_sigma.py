#!/usr/bin/env python3
"""Independent verifier implementation for Living Formula v2.3 Q25 (q25_sigma).

Tests whether the per-round byte survival factor sigma of a masked 8-bit
cryptographic Feistel fabric follows the first-principles combinatorial law
sigma = 2^(-h), where h = popcount(M) is the Hamming weight of the 8-bit mask M,
and extends across d independent rounds as sigma^d = 2^(-h * d).

Implements:
  1. Primary single-round sweep over 10 pinned 8-bit masks (h = 1..8) with
     B = 256 bytes/half, T = 200 independent trials/mask, keyed SHA-256
     counter-mode round function, and bit-identical inverse reversibility check.
  2. Diagnostic block-size sensitivity sweep at B = 64 bytes/half (T = 200).
  3. Three pinned in-experiment controls:
     - Known-answer control (M = 0x00, h = 0 -> exact 1.0),
     - Biased-hash negative control (bit 0 forced to 1 with p = 218/256 ~ 0.85),
     - Multi-round DF-FEISTEL-01 exponent check (M in {0x01, 0x03}, d in {1, 2, 3}).
  4. FormalGen Lean 4.35 certification and chained receipt sealing via
     certify_mechanism_with_evidence(...) into results/evidence_q25.json.

Pure Python 3 standard library + THOUGHT/LAB/FORMALGEN verification custody only.
Strictly ASCII-only and deterministic.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import struct
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

SCRIPT_PATH = Path(__file__).resolve()
Q25_DIR = SCRIPT_PATH.parent.parent
MECHANISM_PATH = Q25_DIR / "q25_sigma.mechanism.json"
RESULTS_DIR = Q25_DIR / "results"
METRICS_PATH = RESULTS_DIR / "q25_metrics.json"
EVIDENCE_PATH = RESULTS_DIR / "evidence_q25.json"

# Pinned measurement constants (from _packets/brief_2026-12-08.md)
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
PRIMARY_BLOCK_BYTES = 256
DIAGNOSTIC_BLOCK_BYTES = 64
TRIALS_PER_MASK = 200
KEY_BYTES = 32

# Deterministic implementer-chosen PRNG seeds (documented in VERDICT.md Provenance)
SEEDS: Dict[str, int] = {
    "primary_b256": 20261208,
    "diagnostic_b64": 20261209,
    "control_known_answer_m00": 20261210,
    "control_biased_hash": 20261211,
    "control_multiround_df": 20261212,
}

# Biased-hash negative control threshold: bit 0 set to 1 iff gate_byte < 218
# P(bit 0 = 1) = 218 / 256 = 0.8515625, P(bit 0 = 0) = 38 / 256 = 0.1484375.
BIAS_BIT0_THRESHOLD_U8 = 218
BIAS_BIT0_PROB_ONE = BIAS_BIT0_THRESHOLD_U8 / 256.0

# Preregistered P-001 falsifier thresholds
C1_R2_MIN = 0.99
C1_SLOPE_MIN = 0.98
C1_SLOPE_MAX = 1.02
C1_ABS_INTERCEPT_MAX = 0.01
C2_Z_THRESHOLD = 3.0
C2_MAX_OUTLIERS = 1

RoundFn = Callable[[bytes, bytes, int], bytes]


def _find_formalgen_dir(start: Path) -> Path:
    for cand in [start] + list(start.parents):
        fg_dir = cand / "FORMALGEN"
        if (fg_dir / "formalgen" / "pipeline.py").is_file():
            return fg_dir
    raise RuntimeError(f"Could not locate THOUGHT/LAB/FORMALGEN from {start}")


def sha256_ctr_stream(key: bytes, data: bytes, length: int) -> bytes:
    """Counter-mode SHA-256 stream over (key || data || counter_u32_be)."""
    out = bytearray()
    counter = 0
    while len(out) < length:
        block_input = key + data + struct.pack(">I", counter)
        out.extend(hashlib.sha256(block_input).digest())
        counter += 1
    return bytes(out[:length])


def sha256_biased_bit0_stream(key: bytes, data: bytes, length: int) -> bytes:
    """Deterministic biased round function setting bit 0 to 1 with p = 218/256.

    Because the bias gate is deterministically derived from (key, data), the
    Feistel round remains 100% bit-identically invertible while violating the
    uniform-bit assumption on every mask that includes bit 0.
    """
    base = sha256_ctr_stream(key, data, length)
    gate = sha256_ctr_stream(b"BIAS_BIT0:" + key, data, length)
    biased = bytearray(length)
    for idx in range(length):
        val = base[idx]
        if gate[idx] < BIAS_BIT0_THRESHOLD_U8:
            val |= 0x01
        else:
            val &= 0xFE
        biased[idx] = val
    return bytes(biased)


def feistel_round_forward(
    left: bytes,
    right: bytes,
    key: bytes,
    mask: int,
    round_fn: RoundFn = sha256_ctr_stream,
) -> Tuple[bytes, bytes, bytes]:
    """One masked balanced Feistel round: L_out = R, R_out = L XOR (F(R, key) AND M)."""
    pad = round_fn(key, right, len(left))
    masked_pad = bytes(b & mask for b in pad)
    left_out = right
    right_out = bytes(a ^ b for a, b in zip(left, masked_pad))
    return left_out, right_out, masked_pad


def feistel_round_inverse(
    left_out: bytes,
    right_out: bytes,
    key: bytes,
    mask: int,
    round_fn: RoundFn = sha256_ctr_stream,
) -> Tuple[bytes, bytes]:
    """Exact inverse of one masked balanced Feistel round."""
    pad = round_fn(key, left_out, len(right_out))
    masked_pad = bytes(b & mask for b in pad)
    right_rec = left_out
    left_rec = bytes(a ^ b for a, b in zip(right_out, masked_pad))
    return left_rec, right_rec


def residual_byte_count(a: bytes, b: bytes) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


def ols_fit(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float]:
    """Ordinary least squares fit y = slope * x + intercept with R2 and identity R2."""
    n = len(xs)
    if n < 2 or len(ys) != n:
        raise ValueError("ols_fit requires at least 2 paired points")
    x_bar = sum(xs) / n
    y_bar = sum(ys) / n
    s_xx = sum((x - x_bar) ** 2 for x in xs)
    s_xy = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys))
    if s_xx == 0.0:
        raise ValueError("ols_fit requires non-constant x values")
    slope = s_xy / s_xx
    intercept = y_bar - slope * x_bar
    y_pred = [slope * x + intercept for x in xs]
    ss_res = sum((y - yp) ** 2 for y, yp in zip(ys, y_pred))
    ss_tot = sum((y - y_bar) ** 2 for y in ys)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0
    ss_id = sum((y - x) ** 2 for x, y in zip(xs, ys))
    r2_identity = 1.0 - (ss_id / ss_tot) if ss_tot > 0.0 else 0.0
    abs_errs = [abs(y - x) for x, y in zip(xs, ys)]
    rmse_identity = math.sqrt(ss_id / n)
    return {
        "r2": r2,
        "r2_identity_line": r2_identity,
        "slope": slope,
        "intercept": intercept,
        "max_abs_deviation": max(abs_errs),
        "rmse_identity": rmse_identity,
    }


def evaluate_single_mask(
    mask: int,
    block_bytes: int,
    trials: int,
    rng: random.Random,
    round_fn: RoundFn = sha256_ctr_stream,
) -> Dict[str, Any]:
    """Run T independent single-round trials for one 8-bit mask M."""
    h = mask.bit_count()
    sigma_theory = 2.0 ** (-h)
    rates: List[float] = []
    reversibility_failures = 0
    total_residual_bytes = 0

    for _ in range(trials):
        left = rng.randbytes(block_bytes)
        right = rng.randbytes(block_bytes)
        key = rng.randbytes(KEY_BYTES)
        left_out, right_out, masked_pad = feistel_round_forward(
            left, right, key, mask, round_fn=round_fn
        )
        left_rec, right_rec = feistel_round_inverse(
            left_out, right_out, key, mask, round_fn=round_fn
        )
        res_bytes = residual_byte_count(left_rec, left) + residual_byte_count(
            right_rec, right
        )
        if res_bytes != 0:
            reversibility_failures += 1
            total_residual_bytes += res_bytes

        matches_xor = sum(1 for a, b in zip(right_out, left) if a == b)
        matches_pad = sum(1 for x in masked_pad if x == 0)
        if matches_xor != matches_pad:
            raise AssertionError(
                f"Internal match inconsistency for mask 0x{mask:02X}: "
                f"{matches_xor} != {matches_pad}"
            )
        rates.append(matches_xor / block_bytes)

    p_hat = sum(rates) / trials
    se_theory = math.sqrt(sigma_theory * (1.0 - sigma_theory) / (trials * block_bytes))
    trial_std = statistics.stdev(rates) if trials > 1 else 0.0
    se_empirical = trial_std / math.sqrt(trials)

    if se_theory > 0.0:
        z_theory = (p_hat - sigma_theory) / se_theory
    else:
        z_theory = 0.0 if p_hat == sigma_theory else math.copysign(1e12, p_hat - sigma_theory)

    if se_empirical > 0.0:
        z_empirical = (p_hat - sigma_theory) / se_empirical
    else:
        z_empirical = 0.0 if p_hat == sigma_theory else math.copysign(1e12, p_hat - sigma_theory)

    se_ratio = (se_empirical / se_theory) if se_theory > 0.0 else None

    return {
        "mask_int": mask,
        "mask_hex": f"0x{mask:02X}",
        "mask_bin": f"{mask:08b}",
        "h": h,
        "sigma_theory": sigma_theory,
        "p_hat": p_hat,
        "diff": p_hat - sigma_theory,
        "abs_diff": abs(p_hat - sigma_theory),
        "se_theory": se_theory,
        "se_empirical": se_empirical,
        "se_ratio_emp_over_theory": se_ratio,
        "trial_std": trial_std,
        "min_trial_rate": min(rates),
        "max_trial_rate": max(rates),
        "z_theory": z_theory,
        "z_empirical": z_empirical,
        "exceeds_3se_theory": abs(z_theory) > C2_Z_THRESHOLD,
        "exceeds_3se_empirical": abs(z_empirical) > C2_Z_THRESHOLD,
        "trials": trials,
        "block_bytes": block_bytes,
        "reversibility_failures": reversibility_failures,
        "total_residual_bytes": total_residual_bytes,
    }


def evaluate_mask_sweep(
    masks: Sequence[int],
    block_bytes: int,
    trials: int,
    seed: int,
    round_fn: RoundFn = sha256_ctr_stream,
) -> Dict[str, Any]:
    """Evaluate all 10 masks, OLS C1 fit, C2 3-SE counts, and position invariance."""
    rng = random.Random(seed)
    per_mask = [
        evaluate_single_mask(mask, block_bytes, trials, rng, round_fn=round_fn)
        for mask in masks
    ]

    xs = [row["sigma_theory"] for row in per_mask]
    ys = [row["p_hat"] for row in per_mask]
    ols = ols_fit(xs, ys)

    c1_r2_pass = ols["r2"] >= C1_R2_MIN
    c1_slope_pass = C1_SLOPE_MIN <= ols["slope"] <= C1_SLOPE_MAX
    c1_intercept_pass = abs(ols["intercept"]) <= C1_ABS_INTERCEPT_MAX
    c1_pass = c1_r2_pass and c1_slope_pass and c1_intercept_pass

    outliers_theory = sum(1 for row in per_mask if row["exceeds_3se_theory"])
    outliers_empirical = sum(1 for row in per_mask if row["exceeds_3se_empirical"])
    max_abs_z_theory = max(abs(row["z_theory"]) for row in per_mask)
    max_abs_z_empirical = max(abs(row["z_empirical"]) for row in per_mask)
    c2_pass_theory = outliers_theory <= C2_MAX_OUTLIERS
    c2_pass_empirical = outliers_empirical <= C2_MAX_OUTLIERS
    c2_pass = c2_pass_theory and c2_pass_empirical

    by_hex = {row["mask_hex"]: row for row in per_mask}
    position_invariance: List[Dict[str, Any]] = []
    for hex_a, hex_b in (("0x01", "0x80"), ("0x0F", "0x55")):
        if hex_a in by_hex and hex_b in by_hex:
            ra = by_hex[hex_a]
            rb = by_hex[hex_b]
            delta = ra["p_hat"] - rb["p_hat"]
            se_diff_th = math.hypot(ra["se_theory"], rb["se_theory"])
            se_diff_emp = math.hypot(ra["se_empirical"], rb["se_empirical"])
            z_diff_th = delta / se_diff_th if se_diff_th > 0.0 else 0.0
            z_diff_emp = delta / se_diff_emp if se_diff_emp > 0.0 else 0.0
            position_invariance.append(
                {
                    "h": ra["h"],
                    "mask_a": hex_a,
                    "mask_b": hex_b,
                    "p_hat_a": ra["p_hat"],
                    "p_hat_b": rb["p_hat"],
                    "delta": delta,
                    "se_diff_theory": se_diff_th,
                    "se_diff_empirical": se_diff_emp,
                    "z_diff_theory": z_diff_th,
                    "z_diff_empirical": z_diff_emp,
                }
            )

    total_rev_failures = sum(row["reversibility_failures"] for row in per_mask)
    total_res_bytes = sum(row["total_residual_bytes"] for row in per_mask)
    total_trials = sum(row["trials"] for row in per_mask)

    return {
        "seed": seed,
        "block_bytes": block_bytes,
        "trials_per_mask": trials,
        "mask_count": len(per_mask),
        "total_trials": total_trials,
        "per_mask": per_mask,
        "ols": ols,
        "c1": {
            "passed": c1_pass,
            "r2_passed": c1_r2_pass,
            "slope_passed": c1_slope_pass,
            "intercept_passed": c1_intercept_pass,
            "r2": ols["r2"],
            "slope": ols["slope"],
            "intercept": ols["intercept"],
        },
        "c2": {
            "passed": c2_pass,
            "passed_theory": c2_pass_theory,
            "passed_empirical": c2_pass_empirical,
            "outliers_3se_theory": outliers_theory,
            "outliers_3se_empirical": outliers_empirical,
            "max_abs_z_theory": max_abs_z_theory,
            "max_abs_z_empirical": max_abs_z_empirical,
        },
        "position_invariance": position_invariance,
        "reversibility": {
            "total_trials_checked": total_trials,
            "failed_trials": total_rev_failures,
            "total_residual_bytes": total_res_bytes,
            "bit_identical_all_trials": (total_rev_failures == 0 and total_res_bytes == 0),
        },
    }


def evaluate_multiround_control(
    masks: Sequence[int],
    depths: Sequence[int],
    block_bytes: int,
    trials: int,
    seed: int,
) -> Dict[str, Any]:
    """Multi-round DF-FEISTEL-01 exponent check: joint survival across d rounds vs 2^(-h*d)."""
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    total_rev_failures = 0
    total_res_bytes = 0
    total_trials = 0

    for mask in masks:
        h = mask.bit_count()
        for depth in depths:
            sigma_d_theory = 2.0 ** (-h * depth)
            rates: List[float] = []
            rev_failures = 0
            res_bytes_sum = 0

            for _ in range(trials):
                left0 = rng.randbytes(block_bytes)
                right0 = rng.randbytes(block_bytes)
                round_keys = [rng.randbytes(KEY_BYTES) for _ in range(depth)]

                survived = [True] * block_bytes
                cur_l, cur_r = left0, right0
                for key in round_keys:
                    next_l, next_r, masked_pad = feistel_round_forward(
                        cur_l, cur_r, key, mask
                    )
                    for j in range(block_bytes):
                        if survived[j] and (next_r[j] != cur_l[j]):
                            survived[j] = False
                        if (next_r[j] == cur_l[j]) != (masked_pad[j] == 0):
                            raise AssertionError("Multi-round match consistency failed")
                    cur_l, cur_r = next_l, next_r

                # Exact d-round Feistel inversion check
                inv_l, inv_r = cur_l, cur_r
                for key in reversed(round_keys):
                    inv_l, inv_r = feistel_round_inverse(inv_l, inv_r, key, mask)
                res_bytes = residual_byte_count(inv_l, left0) + residual_byte_count(
                    inv_r, right0
                )
                if res_bytes != 0:
                    rev_failures += 1
                    res_bytes_sum += res_bytes

                rates.append(sum(1 for flag in survived if flag) / block_bytes)

            p_hat = sum(rates) / trials
            se_theory = math.sqrt(
                sigma_d_theory * (1.0 - sigma_d_theory) / (trials * block_bytes)
            )
            trial_std = statistics.stdev(rates)
            se_empirical = trial_std / math.sqrt(trials)
            z_theory = (p_hat - sigma_d_theory) / se_theory
            z_empirical = (p_hat - sigma_d_theory) / se_empirical

            total_rev_failures += rev_failures
            total_res_bytes += res_bytes_sum
            total_trials += trials

            rows.append(
                {
                    "mask_int": mask,
                    "mask_hex": f"0x{mask:02X}",
                    "h": h,
                    "rounds_df": depth,
                    "sigma_d_theory": sigma_d_theory,
                    "p_hat": p_hat,
                    "diff": p_hat - sigma_d_theory,
                    "se_theory": se_theory,
                    "se_empirical": se_empirical,
                    "z_theory": z_theory,
                    "z_empirical": z_empirical,
                    "exceeds_3se_theory": abs(z_theory) > C2_Z_THRESHOLD,
                    "exceeds_3se_empirical": abs(z_empirical) > C2_Z_THRESHOLD,
                    "reversibility_failures": rev_failures,
                    "total_residual_bytes": res_bytes_sum,
                }
            )

    xs = [r["sigma_d_theory"] for r in rows]
    ys = [r["p_hat"] for r in rows]
    ols = ols_fit(xs, ys)
    outliers_th = sum(1 for r in rows if r["exceeds_3se_theory"])
    outliers_emp = sum(1 for r in rows if r["exceeds_3se_empirical"])

    return {
        "seed": seed,
        "block_bytes": block_bytes,
        "trials_per_condition": trials,
        "conditions": rows,
        "ols": ols,
        "outliers_3se_theory": outliers_th,
        "outliers_3se_empirical": outliers_emp,
        "max_abs_z_theory": max(abs(r["z_theory"]) for r in rows),
        "max_abs_z_empirical": max(abs(r["z_empirical"]) for r in rows),
        "reversibility": {
            "total_trials_checked": total_trials,
            "failed_trials": total_rev_failures,
            "total_residual_bytes": total_res_bytes,
            "bit_identical_all_trials": (total_rev_failures == 0 and total_res_bytes == 0),
        },
    }


def write_canonical_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    text.encode("ascii")
    path.write_text(text, encoding="ascii")


def main() -> int:
    fg_dir = _find_formalgen_dir(Q25_DIR)
    if str(fg_dir) not in sys.path:
        sys.path.insert(0, str(fg_dir))
    from formalgen.pipeline import NumericalTestSpec, certify_mechanism_with_evidence

    # 1. Primary B=256 single-round sweep over 10 pinned masks
    primary = evaluate_mask_sweep(
        masks=PINNED_MASKS,
        block_bytes=PRIMARY_BLOCK_BYTES,
        trials=TRIALS_PER_MASK,
        seed=SEEDS["primary_b256"],
        round_fn=sha256_ctr_stream,
    )

    # 2. Diagnostic sensitivity sweep at B=64 bytes per trial
    diagnostic_b64 = evaluate_mask_sweep(
        masks=PINNED_MASKS,
        block_bytes=DIAGNOSTIC_BLOCK_BYTES,
        trials=TRIALS_PER_MASK,
        seed=SEEDS["diagnostic_b64"],
        round_fn=sha256_ctr_stream,
    )

    # 3a. Control 1: Known-answer control (M = 0x00, h = 0 -> exact 1.0)
    ctrl_zero_rng = random.Random(SEEDS["control_known_answer_m00"])
    ctrl_zero = evaluate_single_mask(
        mask=0x00,
        block_bytes=PRIMARY_BLOCK_BYTES,
        trials=TRIALS_PER_MASK,
        rng=ctrl_zero_rng,
        round_fn=sha256_ctr_stream,
    )
    ctrl_zero_passed = (
        ctrl_zero["p_hat"] == 1.0
        and ctrl_zero["min_trial_rate"] == 1.0
        and ctrl_zero["max_trial_rate"] == 1.0
        and ctrl_zero["reversibility_failures"] == 0
        and ctrl_zero["total_residual_bytes"] == 0
    )

    # 3b. Control 2: Biased-hash negative control (bit 0 biased to 1 with p=218/256)
    ctrl_biased = evaluate_mask_sweep(
        masks=PINNED_MASKS,
        block_bytes=PRIMARY_BLOCK_BYTES,
        trials=TRIALS_PER_MASK,
        seed=SEEDS["control_biased_hash"],
        round_fn=sha256_biased_bit0_stream,
    )
    ctrl_biased["bias_model"] = {
        "description": "Deterministic SHA-256 bit-0 bias setting bit 0 to 1 iff gate_byte < 218",
        "bit0_prob_one": BIAS_BIT0_PROB_ONE,
        "bit0_prob_zero": 1.0 - BIAS_BIT0_PROB_ONE,
        "failed_c1": not ctrl_biased["c1"]["passed"],
        "failed_c2": not ctrl_biased["c2"]["passed"],
        "negative_control_failed_cleanly": (
            (not ctrl_biased["c1"]["passed"]) or (not ctrl_biased["c2"]["passed"])
        ),
    }

    # 3c. Control 3: Multi-round DF-FEISTEL-01 exponent check
    ctrl_multiround = evaluate_multiround_control(
        masks=(0x01, 0x03),
        depths=(1, 2, 3),
        block_bytes=PRIMARY_BLOCK_BYTES,
        trials=TRIALS_PER_MASK,
        seed=SEEDS["control_multiround_df"],
    )

    total_all_trials = (
        primary["reversibility"]["total_trials_checked"]
        + diagnostic_b64["reversibility"]["total_trials_checked"]
        + ctrl_zero["trials"]
        + ctrl_biased["reversibility"]["total_trials_checked"]
        + ctrl_multiround["reversibility"]["total_trials_checked"]
    )
    total_all_residual_bytes = (
        primary["reversibility"]["total_residual_bytes"]
        + diagnostic_b64["reversibility"]["total_residual_bytes"]
        + ctrl_zero["total_residual_bytes"]
        + ctrl_biased["reversibility"]["total_residual_bytes"]
        + ctrl_multiround["reversibility"]["total_residual_bytes"]
    )

    c1_status = "VERIFIED" if primary["c1"]["passed"] else "FALSIFIED"
    c2_status = "VERIFIED" if primary["c2"]["passed"] else "FALSIFIED"
    overall_status = "VERIFIED" if (c1_status == "VERIFIED" and c2_status == "VERIFIED") else "FALSIFIED"

    metrics_payload: Dict[str, Any] = {
        "question": "Q25",
        "slug": "q25_sigma",
        "registry_ids": ["SIGMA-FEISTEL-01", "DF-FEISTEL-01"],
        "prediction_ids": ["P-001"],
        "config": {
            "primary_block_bytes": PRIMARY_BLOCK_BYTES,
            "diagnostic_block_bytes": DIAGNOSTIC_BLOCK_BYTES,
            "trials_per_mask": TRIALS_PER_MASK,
            "key_bytes": KEY_BYTES,
            "counter_packing": "SHA-256(key_32B || R || counter_u32_be), counter=0,1,...",
            "pinned_masks_hex": [f"0x{m:02X}" for m in PINNED_MASKS],
            "seeds": SEEDS,
            "thresholds": {
                "c1_r2_min": C1_R2_MIN,
                "c1_slope_range": [C1_SLOPE_MIN, C1_SLOPE_MAX],
                "c1_abs_intercept_max": C1_ABS_INTERCEPT_MAX,
                "c2_z_threshold": C2_Z_THRESHOLD,
                "c2_max_outliers": C2_MAX_OUTLIERS,
            },
        },
        "primary_b256": primary,
        "diagnostic_b64": diagnostic_b64,
        "controls": {
            "known_answer_m00": {
                "passed": ctrl_zero_passed,
                "metrics": ctrl_zero,
            },
            "biased_hash_negative": ctrl_biased,
            "multiround_df_feistel": ctrl_multiround,
        },
        "reversibility_summary": {
            "total_trials_all_experiments": total_all_trials,
            "total_residual_bytes_all_experiments": total_all_residual_bytes,
            "bit_identical_all_experiments": total_all_residual_bytes == 0,
        },
        "verdict_evaluation": {
            "C1": c1_status,
            "C2": c2_status,
            "overall": overall_status,
        },
    }

    write_canonical_json(METRICS_PATH, metrics_payload)

    # 4. FormalGen Lean 4.35 certification + chained receipt sealing
    numerical_tests = (
        NumericalTestSpec(
            test_id="c1_ols_r2",
            description="C1 identity OLS R2 >= 0.99 across 10 pinned masks (B=256, T=200)",
            evaluator=lambda: float(primary["c1"]["r2"]),
            predicted=1.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c1_ols_slope",
            description="C1 identity OLS slope in [0.98, 1.02] across 10 pinned masks",
            evaluator=lambda: float(primary["c1"]["slope"]),
            predicted=1.0,
            rel_tol=0.02,
        ),
        NumericalTestSpec(
            test_id="c1_ols_intercept",
            description="C1 identity OLS abs(intercept) <= 0.01 across 10 pinned masks",
            evaluator=lambda: float(primary["c1"]["intercept"]),
            predicted=0.0,
            rel_tol=0.01,
        ),
        NumericalTestSpec(
            test_id="c2_max_3se_outliers_theory",
            description="C2 at most 1 of 10 masks exceeds 3 theoretical SE",
            evaluator=lambda: float(primary["c2"]["outliers_3se_theory"]),
            predicted=0.0,
            rel_tol=1.0,
        ),
        NumericalTestSpec(
            test_id="c2_max_3se_outliers_empirical",
            description="C2 at most 1 of 10 masks exceeds 3 empirical SE",
            evaluator=lambda: float(primary["c2"]["outliers_3se_empirical"]),
            predicted=0.0,
            rel_tol=1.0,
        ),
        NumericalTestSpec(
            test_id="reversibility_residual_bytes",
            description="Exact Feistel bit-identical reversibility (0 residual bytes across all trials)",
            evaluator=lambda: float(total_all_residual_bytes),
            predicted=0.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="control_known_answer_m00",
            description="Control 1 known-answer M=0x00 (h=0) yields p_hat == 1.0 identically",
            evaluator=lambda: float(ctrl_zero["p_hat"]),
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="control_biased_hash_fails_c1_or_c2",
            description="Control 2 biased-hash negative control fails C1 and/or C2 cleanly",
            evaluator=lambda: 1.0 if ctrl_biased["bias_model"]["negative_control_failed_cleanly"] else 0.0,
            predicted=1.0,
            rel_tol=0.0,
        ),
        NumericalTestSpec(
            test_id="control_multiround_df_feistel_3se_outliers",
            description="Control 3 multi-round DF-FEISTEL-01 (d=1..3, M=0x01,0x03) <= 1 of 6 points > 3 SE",
            evaluator=lambda: float(ctrl_multiround["outliers_3se_theory"]),
            predicted=0.0,
            rel_tol=1.0,
        ),
    )

    evidence_payload: Dict[str, Any] = {
        "question": "Q25",
        "slug": "q25_sigma",
        "registry_ids": ["SIGMA-FEISTEL-01", "DF-FEISTEL-01"],
        "prediction_ids": ["P-001"],
        "metrics_file": "results/q25_metrics.json",
        "metrics_sha256": hashlib.sha256(METRICS_PATH.read_bytes()).hexdigest(),
        "primary_b256_summary": {
            "c1": primary["c1"],
            "c2": primary["c2"],
            "ols": primary["ols"],
            "position_invariance": primary["position_invariance"],
            "reversibility": primary["reversibility"],
        },
        "diagnostic_b64_summary": {
            "c1": diagnostic_b64["c1"],
            "c2": diagnostic_b64["c2"],
            "ols": diagnostic_b64["ols"],
        },
        "controls_summary": {
            "known_answer_m00_p_hat": ctrl_zero["p_hat"],
            "known_answer_m00_passed": ctrl_zero_passed,
            "biased_hash_c1_passed": ctrl_biased["c1"]["passed"],
            "biased_hash_c2_passed": ctrl_biased["c2"]["passed"],
            "biased_hash_r2": ctrl_biased["c1"]["r2"],
            "biased_hash_slope": ctrl_biased["c1"]["slope"],
            "biased_hash_intercept": ctrl_biased["c1"]["intercept"],
            "biased_hash_outliers_3se_theory": ctrl_biased["c2"]["outliers_3se_theory"],
            "biased_hash_outliers_3se_empirical": ctrl_biased["c2"]["outliers_3se_empirical"],
            "multiround_ols_r2": ctrl_multiround["ols"]["r2"],
            "multiround_ols_slope": ctrl_multiround["ols"]["slope"],
            "multiround_ols_intercept": ctrl_multiround["ols"]["intercept"],
            "multiround_outliers_3se_theory": ctrl_multiround["outliers_3se_theory"],
            "multiround_outliers_3se_empirical": ctrl_multiround["outliers_3se_empirical"],
        },
        "reversibility_summary": metrics_payload["reversibility_summary"],
        "verdict_evaluation": metrics_payload["verdict_evaluation"],
    }

    sealed = certify_mechanism_with_evidence(
        MECHANISM_PATH,
        evidence_payload,
        numerical_tests=numerical_tests,
        upstream_receipt_hash=None,
        operation="evidence_q25_sigma",
        fail_on_reject=True,
    )
    write_canonical_json(EVIDENCE_PATH, sealed)

    # Print deterministic, ASCII-only report to stdout
    print("=== Q25 (q25_sigma) Feistel Survival Factor Verification ===")
    print(f"Primary config: B={PRIMARY_BLOCK_BYTES}, T={TRIALS_PER_MASK}, seed={SEEDS['primary_b256']}")
    print("Mask  h  sigma_th    p_hat       SE_th       SE_emp      z_th      z_emp     >3SE(th/emp)")
    for row in primary["per_mask"]:
        print(
            f"{row['mask_hex']}  {row['h']}  "
            f"{row['sigma_theory']:.8f}  {row['p_hat']:.8f}  "
            f"{row['se_theory']:.8f}  {row['se_empirical']:.8f}  "
            f"{row['z_theory']:+8.4f}  {row['z_empirical']:+8.4f}  "
            f"{int(row['exceeds_3se_theory'])}/{int(row['exceeds_3se_empirical'])}"
        )
    print(
        f"Primary C1 OLS: R2={primary['c1']['r2']:.8f}, "
        f"slope={primary['c1']['slope']:.6f}, "
        f"intercept={primary['c1']['intercept']:+.6f}, "
        f"R2_id={primary['ols']['r2_identity_line']:.8f} -> {c1_status}"
    )
    print(
        f"Primary C2 3-SE: outliers_theory={primary['c2']['outliers_3se_theory']}/10, "
        f"outliers_empirical={primary['c2']['outliers_3se_empirical']}/10, "
        f"max|z_th|={primary['c2']['max_abs_z_theory']:.4f}, "
        f"max|z_emp|={primary['c2']['max_abs_z_empirical']:.4f} -> {c2_status}"
    )
    for pair in primary["position_invariance"]:
        print(
            f"Position invariance (h={pair['h']}, {pair['mask_a']} vs {pair['mask_b']}): "
            f"delta={pair['delta']:+.6f}, z_diff_th={pair['z_diff_theory']:+.4f}, "
            f"z_diff_emp={pair['z_diff_empirical']:+.4f}"
        )
    print(
        f"Diagnostic B=64 (seed={SEEDS['diagnostic_b64']}): "
        f"R2={diagnostic_b64['c1']['r2']:.8f}, "
        f"slope={diagnostic_b64['c1']['slope']:.6f}, "
        f"intercept={diagnostic_b64['c1']['intercept']:+.6f}, "
        f"outliers_th={diagnostic_b64['c2']['outliers_3se_theory']}/10, "
        f"outliers_emp={diagnostic_b64['c2']['outliers_3se_empirical']}/10"
    )
    print(
        f"Control 1 (M=0x00, h=0, seed={SEEDS['control_known_answer_m00']}): "
        f"p_hat={ctrl_zero['p_hat']:.6f}, min={ctrl_zero['min_trial_rate']:.6f}, "
        f"max={ctrl_zero['max_trial_rate']:.6f}, rev_fail={ctrl_zero['reversibility_failures']} -> "
        f"{'PASS' if ctrl_zero_passed else 'FAIL'}"
    )
    print(
        f"Control 2 (biased bit0 p={BIAS_BIT0_PROB_ONE:.7f}, seed={SEEDS['control_biased_hash']}): "
        f"R2={ctrl_biased['c1']['r2']:.6f}, slope={ctrl_biased['c1']['slope']:.6f}, "
        f"intercept={ctrl_biased['c1']['intercept']:+.6f}, "
        f"outliers_th={ctrl_biased['c2']['outliers_3se_theory']}/10, "
        f"outliers_emp={ctrl_biased['c2']['outliers_3se_empirical']}/10, "
        f"C1_pass={ctrl_biased['c1']['passed']}, C2_pass={ctrl_biased['c2']['passed']} -> "
        f"{'PASS (failed cleanly)' if ctrl_biased['bias_model']['negative_control_failed_cleanly'] else 'FAIL'}"
    )
    print(f"Control 3 (multi-round DF-FEISTEL-01, seed={SEEDS['control_multiround_df']}):")
    for row in ctrl_multiround["conditions"]:
        print(
            f"  {row['mask_hex']} (h={row['h']}) d={row['rounds_df']}: "
            f"sigma^d={row['sigma_d_theory']:.6f}, p_hat={row['p_hat']:.6f}, "
            f"SE_th={row['se_theory']:.6f}, SE_emp={row['se_empirical']:.6f}, "
            f"z_th={row['z_theory']:+7.4f}, z_emp={row['z_empirical']:+7.4f}"
        )
    print(
        f"Control 3 summary: OLS R2={ctrl_multiround['ols']['r2']:.8f}, "
        f"slope={ctrl_multiround['ols']['slope']:.6f}, "
        f"intercept={ctrl_multiround['ols']['intercept']:+.6f}, "
        f"outliers_th={ctrl_multiround['outliers_3se_theory']}/6, "
        f"outliers_emp={ctrl_multiround['outliers_3se_empirical']}/6"
    )
    print(
        f"Reversibility (all experiments): {total_all_trials}/{total_all_trials} trials bit-identical, "
        f"residual_bytes={total_all_residual_bytes}"
    )
    fg_cert = sealed["formalgen_certification"]
    print(
        f"FormalGen certification: accepted={fg_cert['accepted']}, "
        f"lean_status={fg_cert['lean_status']}, "
        f"numerical_tests={sum(1 for r in fg_cert['numerical_results'] if r['passed'])}/{len(fg_cert['numerical_results'])}"
    )
    print(f"formalgen_lean_lock_sha256={fg_cert['lean_lock_sha256']}")
    print(f"formalgen_receipt_sha256={sealed['receipt']['receipt_hash']}")
    print(f"Overall earned status: {overall_status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
