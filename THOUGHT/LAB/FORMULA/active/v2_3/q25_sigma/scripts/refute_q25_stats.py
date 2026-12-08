#!/usr/bin/env python3
"""Adversarial Refuter #1 (Statistical, Seed, Hash-Primitive & Mundane-Artifact Lens)
for Living Formula v2.3 Q25 (q25_sigma).

Independently implements the Q25 masked Feistel protocol and subjects claims C1 and C2
to an exhaustive adversarial attack battery:
  Attack 0: Exact independent replication of results/q25_metrics.json (seed 20261208).
  Attack 1: Seed sensitivity across 25 independent fresh seeds + multi-round DF check
            (10 fresh seeds) + endpoint equality vs trajectory survival XOR-cancellation.
  Attack 2: Mask-selection / threshold gaming across 10 alternative random 10-mask sets
            (h=1..8), a strictly non-contiguous/sparse mask set (5 seeds), and 5
            weight-shifted leverage mask sets.
  Attack 3: Block-size / sample-size sensitivity (B in {1, 4, 16, 64, 256} x 25 seeds),
            exact binomial testing at B=1, zero-variance SE_emp collapse diagnosis,
            heteroscedasticity audit (OLS vs WLS vs log-linear OLS/WLS vs binomial MLE),
            and OLS tail-corruption blindness stress test.
  Attack 4: Hash-primitive universality (BLAKE2b-256, BLAKE2b-512, SHA-512, SHA3-256),
            mundane non-crypto keyed PRNG control, destructive controls (permutation
            shuffles, fixed key+input, fixed key/fresh input, stuck counter=0 ablation,
            weak non-PRF round function), and intra-block dispersion & byte-to-byte
            autocorrelation (lags 1, 4, 32, 64) audit.

Pure Python 3 standard library only. Strictly ASCII-only and deterministic.
Does NOT modify run_q25_sigma.py, q25_metrics.json, evidence_q25.json, or VERDICT.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

SCRIPT_PATH = Path(__file__).resolve()
Q25_DIR = SCRIPT_PATH.parent.parent
METRICS_PATH = Q25_DIR / "results" / "q25_metrics.json"

# Pinned Q25 protocol constants from _packets/brief_2026-12-08.md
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
PRIMARY_B = 256
TRIALS_T = 200
KEY_BYTES = 32
PRIMARY_SEED = 20261208

# Preregistered P-001 thresholds
C1_R2_MIN = 0.99
C1_SLOPE_MIN = 0.98
C1_SLOPE_MAX = 1.02
C1_ABS_INTERCEPT_MAX = 0.01
C2_Z_THRESH = 3.0
C2_MAX_OUTLIERS = 1

RoundFn = Callable[[bytes, bytes, int], bytes]


# ---------------------------------------------------------------------------
# Pure-stdlib statistical helpers (normal, binomial exact, chi-squared SF)
# ---------------------------------------------------------------------------

def derive_seed(tag: str) -> int:
    """Derive a deterministic 64-bit independent seed from an ASCII label."""
    digest = hashlib.sha256(tag.encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big")


def normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _gamma_p_series(a: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    gln = math.lgamma(a)
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(1000):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) < abs(total) * 1e-14:
            break
    return total * math.exp(-x + a * math.log(x) - gln)


def _gamma_q_cf(a: float, x: float) -> float:
    gln = math.lgamma(a)
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(x: float, df: int) -> float:
    """Upper tail survival function P(Chi2(df) >= x)."""
    if x <= 0.0:
        return 1.0
    a = 0.5 * df
    half_x = 0.5 * x
    if half_x < a + 1.0:
        return max(0.0, min(1.0, 1.0 - _gamma_p_series(a, half_x)))
    return max(0.0, min(1.0, _gamma_q_cf(a, half_x)))


def exact_binomial_two_sided_p(k: int, n: int, p: float) -> float:
    """Exact two-sided binomial p-value: sum_{i: P(i) <= P(k)} P(X = i)."""
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    lg_n1 = math.lgamma(n + 1)

    def log_pmf(i: int) -> float:
        return lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q

    lp_k = log_pmf(k)
    thresh = lp_k + 1e-12
    total = 0.0
    for i in range(n + 1):
        lpi = log_pmf(i)
        if lpi <= thresh:
            total += math.exp(lpi)
    return min(1.0, total)


def exact_binomial_upper_tail(k: int, n: int, p: float) -> float:
    """Exact P(Binomial(n, p) >= k)."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    lg_n1 = math.lgamma(n + 1)
    total = 0.0
    for i in range(k, n + 1):
        lpi = lg_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        total += math.exp(lpi)
    return min(1.0, total)


# ---------------------------------------------------------------------------
# Independent Feistel + Hash Primitives + Regression Engines
# ---------------------------------------------------------------------------

def make_hash_ctr_fn(hash_ctor: Callable[[bytes], Any]) -> RoundFn:
    def stream_fn(key: bytes, data: bytes, length: int) -> bytes:
        out = bytearray()
        counter = 0
        prefix = key + data
        while len(out) < length:
            out.extend(hash_ctor(prefix + struct.pack(">I", counter)).digest())
            counter += 1
        return bytes(out[:length])
    return stream_fn


sha256_ctr = make_hash_ctr_fn(hashlib.sha256)
sha512_ctr = make_hash_ctr_fn(hashlib.sha512)
sha3_256_ctr = make_hash_ctr_fn(hashlib.sha3_256)
blake2b_256_ctr = make_hash_ctr_fn(lambda b: hashlib.blake2b(b, digest_size=32))
blake2b_512_ctr = make_hash_ctr_fn(lambda b: hashlib.blake2b(b, digest_size=64))


def mt19937_keyed_stream(key: bytes, data: bytes, length: int) -> bytes:
    """Mundane non-cryptographic PRF: Python Mersenne Twister seeded from key||data."""
    local_rng = random.Random(key + data)
    return local_rng.randbytes(length)


def sha256_stuck_counter0(key: bytes, data: bytes, length: int) -> bytes:
    """Ablation: counter mode broken (counter stuck at 0, repeating 32-byte digest)."""
    block = hashlib.sha256(key + data + struct.pack(">I", 0)).digest()
    reps = (length + len(block) - 1) // len(block)
    return (block * reps)[:length]


def weak_identity_round_fn(key: bytes, data: bytes, length: int) -> bytes:
    """Weak non-PRF round function returning R XOR repeated key (deterministic, invertible)."""
    klen = len(key)
    return bytes(data[i] ^ key[i % klen] for i in range(length))


def feistel_forward(
    left: bytes,
    right: bytes,
    key: bytes,
    mask: int,
    round_fn: RoundFn = sha256_ctr,
) -> Tuple[bytes, bytes, bytes]:
    pad = round_fn(key, right, len(left))
    masked_pad = bytes(b & mask for b in pad)
    right_out = bytes(a ^ b for a, b in zip(left, masked_pad))
    return right, right_out, masked_pad


def feistel_inverse(
    left_out: bytes,
    right_out: bytes,
    key: bytes,
    mask: int,
    round_fn: RoundFn = sha256_ctr,
) -> Tuple[bytes, bytes]:
    pad = round_fn(key, left_out, len(right_out))
    masked_pad = bytes(b & mask for b in pad)
    left_rec = bytes(a ^ b for a, b in zip(right_out, masked_pad))
    return left_rec, left_out


def ols_fit(xs: Sequence[float], ys: Sequence[float]) -> Dict[str, float]:
    n = len(xs)
    x_bar = sum(xs) / n
    y_bar = sum(ys) / n
    s_xx = sum((x - x_bar) ** 2 for x in xs)
    s_xy = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys))
    slope = s_xy / s_xx
    intercept = y_bar - slope * x_bar
    ss_res = sum((y - (slope * x + intercept)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - y_bar) ** 2 for y in ys)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    ss_id = sum((y - x) ** 2 for x, y in zip(xs, ys))
    r2_id = 1.0 - ss_id / ss_tot if ss_tot > 0.0 else 0.0
    return {
        "r2": r2,
        "r2_identity": r2_id,
        "slope": slope,
        "intercept": intercept,
        "max_abs_dev": max(abs(y - x) for x, y in zip(xs, ys)),
        "rmse_id": math.sqrt(ss_id / n),
    }


def wls_fit(xs: Sequence[float], ys: Sequence[float], weights: Sequence[float]) -> Dict[str, float]:
    w_sum = sum(weights)
    x_w = sum(w * x for w, x in zip(weights, xs)) / w_sum
    y_w = sum(w * y for w, y in zip(weights, ys)) / w_sum
    s_xx = sum(w * (x - x_w) ** 2 for w, x in zip(weights, xs))
    s_xy = sum(w * (x - x_w) * (y - y_w) for w, x, y in zip(weights, xs, ys))
    slope = s_xy / s_xx
    intercept = y_w - slope * x_w
    ss_res = sum(w * (y - (slope * x + intercept)) ** 2 for w, x, y in zip(weights, xs, ys))
    ss_tot = sum(w * (y - y_w) ** 2 for w, y in zip(weights, ys))
    r2_w = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    chi2_id = sum(w * (y - x) ** 2 for w, x, y in zip(weights, xs, ys))
    se_slope = math.sqrt(1.0 / s_xx)
    se_intercept = math.sqrt((1.0 / w_sum) + (x_w ** 2) / s_xx)
    return {
        "r2_w": r2_w,
        "slope": slope,
        "se_slope": se_slope,
        "z_slope_vs_1": (slope - 1.0) / se_slope,
        "intercept": intercept,
        "se_intercept": se_intercept,
        "z_intercept_vs_0": intercept / se_intercept,
        "chi2_fit": ss_res,
        "chi2_fit_p": chi2_sf(ss_res, max(1, len(xs) - 2)),
        "chi2_identity": chi2_id,
        "chi2_identity_p": chi2_sf(chi2_id, len(xs)),
    }


def log_linear_fits(hs: Sequence[int], p_hats: Sequence[float], n_bytes: int) -> Dict[str, Any]:
    """Fit log2(p_hat) = a + b * (-h), ideal b=1.0, a=0.0 (both OLS and delta-method WLS)."""
    valid = [(h, p) for h, p in zip(hs, p_hats) if p > 0.0]
    if len(valid) < 2:
        return {"valid_points": len(valid), "ols": None, "wls": None}
    xs = [-float(h) for h, _ in valid]
    ys = [math.log2(p) for _, p in valid]
    ln2 = math.log(2.0)
    # Delta-method variance of log2(p_hat) under null sigma = 2^(-h):
    # Var(log2(p_hat)) ~ (1 - sigma) / (N * sigma * (ln 2)^2)
    ws = []
    for h, _ in valid:
        sig = 2.0 ** (-h)
        var_log2 = (1.0 - sig) / (n_bytes * sig * (ln2 ** 2))
        ws.append(1.0 / var_log2)
    return {
        "valid_points": len(valid),
        "ols": ols_fit(xs, ys),
        "wls": wls_fit(xs, ys, ws),
    }


def binomial_mle_exponent(hs: Sequence[int], ks: Sequence[int], n_bytes: int) -> Dict[str, float]:
    """Exact 1-parameter binomial MLE for p(h) = 2^(-beta * h), testing H0: beta = 1."""
    ln2 = math.log(2.0)
    beta = 1.0
    for _ in range(50):
        score = 0.0
        info = 0.0
        for h, k in zip(hs, ks):
            p = 2.0 ** (-beta * h)
            q = max(1e-15, 1.0 - p)
            score += -ln2 * h * (k - n_bytes * p) / q
            # Expected Fisher information (always positive)
            info += (ln2 ** 2) * (h ** 2) * n_bytes * p / q
        step = score / info
        beta += step
        if abs(step) < 1e-13:
            break

    # Fisher info at beta_hat and at beta=1
    info_hat = sum(
        (ln2 ** 2) * (h ** 2) * n_bytes * (2.0 ** (-beta * h)) / (1.0 - 2.0 ** (-beta * h))
        for h in hs
    )
    se_beta = 1.0 / math.sqrt(info_hat)

    def deviance(b: float) -> float:
        dev = 0.0
        for h, k in zip(hs, ks):
            p = 2.0 ** (-b * h)
            mu = n_bytes * p
            if k > 0:
                dev += 2.0 * k * math.log(k / mu)
            if k < n_bytes:
                dev += 2.0 * (n_bytes - k) * math.log((n_bytes - k) / (n_bytes - mu))
        return dev

    dev_null = deviance(1.0)
    dev_mle = deviance(beta)
    lrt = max(0.0, dev_null - dev_mle)
    return {
        "beta_hat": beta,
        "se_beta": se_beta,
        "z_beta_vs_1": (beta - 1.0) / se_beta,
        "p_beta_vs_1": normal_two_sided_p((beta - 1.0) / se_beta),
        "deviance_beta1": dev_null,
        "deviance_beta1_p": chi2_sf(dev_null, len(hs)),
        "deviance_mle": dev_mle,
        "lrt_beta1": lrt,
        "lrt_p": chi2_sf(lrt, 1),
    }


def eval_c1_c2(per_mask: List[Dict[str, Any]]) -> Dict[str, Any]:
    xs = [r["sigma_theory"] for r in per_mask]
    ys = [r["p_hat"] for r in per_mask]
    ols = ols_fit(xs, ys)
    c1_r2 = ols["r2"] >= C1_R2_MIN
    c1_slope = C1_SLOPE_MIN <= ols["slope"] <= C1_SLOPE_MAX
    c1_int = abs(ols["intercept"]) <= C1_ABS_INTERCEPT_MAX
    c1_pass = c1_r2 and c1_slope and c1_int

    out_th = sum(1 for r in per_mask if abs(r["z_th"]) > C2_Z_THRESH)
    out_emp = sum(1 for r in per_mask if abs(r["z_emp"]) > C2_Z_THRESH)
    c2_th = out_th <= C2_MAX_OUTLIERS
    c2_emp = out_emp <= C2_MAX_OUTLIERS
    c2_pass = c2_th and c2_emp

    return {
        "ols": ols,
        "c1_pass": c1_pass,
        "c1_r2_pass": c1_r2,
        "c1_slope_pass": c1_slope,
        "c1_intercept_pass": c1_int,
        "c2_pass": c2_pass,
        "c2_pass_th": c2_th,
        "c2_pass_emp": c2_emp,
        "outliers_th": out_th,
        "outliers_emp": out_emp,
        "max_abs_z_th": max(abs(r["z_th"]) for r in per_mask),
        "max_abs_z_emp": max(abs(r["z_emp"]) for r in per_mask),
        "chi2_10": sum(r["z_th"] ** 2 for r in per_mask),
        "chi2_10_p": chi2_sf(sum(r["z_th"] ** 2 for r in per_mask), len(per_mask)),
    }


def run_mask_sweep(
    masks: Sequence[int],
    block_bytes: int,
    trials: int,
    seed: int,
    round_fn: RoundFn = sha256_ctr,
    fixed_key: bytes | None = None,
    fixed_lr: Tuple[bytes, bytes] | None = None,
    structured_lr_mode: str | None = None,
    check_reversibility: bool = True,
    compute_autocorr_lags: Sequence[int] = (),
) -> Dict[str, Any]:
    """Run one full Q25 mask sweep with optional ablations and intra-block diagnostics."""
    rng = random.Random(seed)
    per_mask: List[Dict[str, Any]] = []
    rev_failures = 0
    total_res_bytes = 0

    for mask in masks:
        h = mask.bit_count()
        sigma = 2.0 ** (-h)
        rates: List[float] = []
        total_matches = 0
        lag_prod_sums = {lag: (0, 0, 0) for lag in compute_autocorr_lags}
        lag_counts = {lag: 0 for lag in compute_autocorr_lags}

        for t_idx in range(trials):
            if fixed_lr is not None:
                left, right = fixed_lr
            elif structured_lr_mode == "ascii_counter":
                left = bytes(((t_idx + j) % 26) + 65 for j in range(block_bytes))
                right = bytes(((t_idx * 3 + j) % 26) + 97 for j in range(block_bytes))
            elif structured_lr_mode == "zeros":
                left = bytes(block_bytes)
                right = bytes(block_bytes)
            else:
                left = rng.randbytes(block_bytes)
                right = rng.randbytes(block_bytes)

            key = fixed_key if fixed_key is not None else rng.randbytes(KEY_BYTES)
            left_out, right_out, masked_pad = feistel_forward(
                left, right, key, mask, round_fn=round_fn
            )
            if check_reversibility:
                l_rec, r_rec = feistel_inverse(
                    left_out, right_out, key, mask, round_fn=round_fn
                )
                if l_rec != left or r_rec != right:
                    rev_failures += 1
                    total_res_bytes += sum(1 for a, b in zip(l_rec, left) if a != b)
                    total_res_bytes += sum(1 for a, b in zip(r_rec, right) if a != b)

            matches = sum(1 for a, b in zip(right_out, left) if a == b)
            total_matches += matches
            rates.append(matches / block_bytes)

            if compute_autocorr_lags:
                # Store raw 0/1 match indicators for exact sample Pearson lag autocorr
                for lag in compute_autocorr_lags:
                    if lag < block_bytes:
                        # Accumulate sum(I_j * I_{j+lag}), sum(I_j), sum(I_{j+lag})
                        p_sum = 0
                        x_sum = 0
                        y_sum = 0
                        for j in range(block_bytes - lag):
                            a = 1 if masked_pad[j] == 0 else 0
                            b = 1 if masked_pad[j + lag] == 0 else 0
                            p_sum += a * b
                            x_sum += a
                            y_sum += b
                        lag_prod_sums[lag] = (
                            lag_prod_sums[lag][0] + p_sum,
                            lag_prod_sums[lag][1] + x_sum,
                            lag_prod_sums[lag][2] + y_sum,
                        )
                        lag_counts[lag] += block_bytes - lag

        n_bytes = trials * block_bytes
        p_hat = sum(rates) / trials
        se_th = math.sqrt(sigma * (1.0 - sigma) / n_bytes)
        trial_std = statistics.stdev(rates) if trials > 1 else 0.0
        se_emp = trial_std / math.sqrt(trials)

        if se_th > 0.0:
            z_th = (p_hat - sigma) / se_th
        else:
            z_th = 0.0 if p_hat == sigma else math.copysign(1e12, p_hat - sigma)

        zero_var_collapse = False
        if se_emp > 0.0:
            z_emp = (p_hat - sigma) / se_emp
        else:
            zero_var_collapse = (p_hat != sigma)
            z_emp = 0.0 if p_hat == sigma else math.copysign(1e12, p_hat - sigma)

        vr = (se_emp / se_th) ** 2 if se_th > 0.0 else 1.0
        q_disp = (trials - 1) * vr
        # Exact variance of VR = s^2 / v_th for Binomial(B, sigma) trials:
        # Var(VR) = 2/(T-1) + kappa_4 / T, where kappa_4 = (1 - 6*sigma*(1-sigma))/(B*sigma*(1-sigma))
        if 0.0 < sigma < 1.0:
            kappa4 = (1.0 - 6.0 * sigma * (1.0 - sigma)) / (block_bytes * sigma * (1.0 - sigma))
            sd_vr = math.sqrt(2.0 / (trials - 1) + kappa4 / trials)
            z_vr = (vr - 1.0) / sd_vr
        else:
            sd_vr = 0.0
            z_vr = 0.0

        autocorr = {}
        if compute_autocorr_lags and 0.0 < sigma < 1.0:
            for lag in compute_autocorr_lags:
                cnt = lag_counts[lag]
                if cnt > 0:
                    xy, sx, sy = lag_prod_sums[lag]
                    mx = sx / cnt
                    my = sy / cnt
                    vx = mx * (1.0 - mx)
                    vy = my * (1.0 - my)
                    denom = math.sqrt(vx * vy)
                    r_lag = ((xy / cnt) - mx * my) / denom if denom > 0.0 else 0.0
                    autocorr[lag] = {
                        "r": r_lag,
                        "se": 1.0 / math.sqrt(cnt),
                        "z": r_lag * math.sqrt(cnt),
                        "n_pairs": cnt,
                    }

        row: Dict[str, Any] = {
            "mask": mask,
            "mask_hex": f"0x{mask:02X}",
            "h": h,
            "sigma_theory": sigma,
            "total_matches": total_matches,
            "n_bytes": n_bytes,
            "p_hat": p_hat,
            "se_th": se_th,
            "se_emp": se_emp,
            "se_ratio": (se_emp / se_th) if se_th > 0.0 else None,
            "vr": vr,
            "q_disp": q_disp,
            "z_vr_kurtosis_adj": z_vr,
            "z_th": z_th,
            "z_emp": z_emp,
            "zero_var_collapse": zero_var_collapse,
            "autocorr": autocorr,
        }
        if n_bytes <= 1000:
            row["exact_binom_p"] = exact_binomial_two_sided_p(total_matches, n_bytes, sigma)
        per_mask.append(row)

    summary = eval_c1_c2(per_mask)
    ws_th = [1.0 / (r["se_th"] ** 2) for r in per_mask]
    ws_emp = [1.0 / (r["se_emp"] ** 2) if r["se_emp"] > 0.0 else 1.0 / (r["se_th"] ** 2) for r in per_mask]
    xs = [r["sigma_theory"] for r in per_mask]
    ys = [r["p_hat"] for r in per_mask]
    wls_th = wls_fit(xs, ys, ws_th)
    wls_emp = wls_fit(xs, ys, ws_emp)
    log_fits = log_linear_fits(
        [r["h"] for r in per_mask],
        [r["p_hat"] for r in per_mask],
        trials * block_bytes,
    )
    mle = binomial_mle_exponent(
        [r["h"] for r in per_mask],
        [r["total_matches"] for r in per_mask],
        trials * block_bytes,
    )
    return {
        "seed": seed,
        "block_bytes": block_bytes,
        "trials": trials,
        "per_mask": per_mask,
        "eval": summary,
        "wls_th": wls_th,
        "wls_emp": wls_emp,
        "log_linear": log_fits,
        "mle": mle,
        "rev_failures": rev_failures,
        "total_res_bytes": total_res_bytes,
    }


def is_contiguous_mask(mask: int) -> bool:
    """True iff all 1-bits of an 8-bit mask form a single contiguous run."""
    if mask == 0:
        return True
    shifted = mask
    while (shifted & 1) == 0:
        shifted >>= 1
    return (shifted & (shifted + 1)) == 0


def generate_random_mask_sets(n_sets: int, base_seed: int) -> List[List[int]]:
    """Generate n_sets random 10-mask sets matching pinned weight multiplicity
    [1, 1, 2, 3, 4, 4, 5, 6, 7, 8], prioritizing diverse/non-contiguous bit layouts."""
    by_h: Dict[int, List[int]] = {h: [] for h in range(1, 9)}
    for m in range(1, 256):
        by_h[m.bit_count()].append(m)

    rng = random.Random(base_seed)
    weight_profile = [1, 1, 2, 3, 4, 4, 5, 6, 7, 8]
    sets: List[List[int]] = []
    seen = {tuple(sorted(PINNED_MASKS))}

    while len(sets) < n_sets:
        chosen: List[int] = []
        used_per_h: Dict[int, set] = {h: set() for h in range(1, 9)}
        for h in weight_profile:
            pool = [m for m in by_h[h] if m not in used_per_h[h]]
            # Prefer non-contiguous layouts when h in 2..7 on half of choices
            non_contig = [m for m in pool if not is_contiguous_mask(m)]
            if non_contig and len(sets) >= n_sets // 2:
                pick = rng.choice(non_contig)
            else:
                pick = rng.choice(pool)
            used_per_h[h].add(pick)
            chosen.append(pick)
        key = tuple(sorted(chosen))
        if key not in seen:
            seen.add(key)
            sets.append(chosen)
    return sets


def evaluate_multiround_comparison(
    masks: Sequence[int],
    depths: Sequence[int],
    block_bytes: int,
    trials: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Compare trajectory non-perturbation survival (2^(-h*d)) against
    endpoint state preservation ((L_d, R_d) == swap^d(L_0, R_0)) where XOR
    self-cancellation causes saturation at 2^(-2h) for d >= 2."""
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for mask in masks:
        h = mask.bit_count()
        for depth in depths:
            traj_theory = 2.0 ** (-h * depth)
            # Endpoint full-state match:
            # d=1: L1==R0 (always), R1==L0 iff m1==0 -> 2^(-h)
            # d>=2: both halves XORed by >=1 independent round mask -> 2^(-2h)
            end_theory = 2.0 ** (-h) if depth == 1 else 2.0 ** (-2 * h)
            traj_rates: List[float] = []
            end_rates: List[float] = []
            for _ in range(trials):
                left0 = rng.randbytes(block_bytes)
                right0 = rng.randbytes(block_bytes)
                keys = [rng.randbytes(KEY_BYTES) for _ in range(depth)]
                survived = [True] * block_bytes
                cl, cr = left0, right0
                for key in keys:
                    nl, nr, mpad = feistel_forward(cl, cr, key, mask, sha256_ctr)
                    for j in range(block_bytes):
                        if survived[j] and (mpad[j] != 0):
                            survived[j] = False
                    cl, cr = nl, nr
                traj_rates.append(sum(1 for f in survived if f) / block_bytes)

                # Compare final state against swapped/unswapped initial state
                exp_l, exp_r = (right0, left0) if (depth % 2 == 1) else (left0, right0)
                end_matches = sum(
                    1 for j in range(block_bytes) if (cl[j] == exp_l[j] and cr[j] == exp_r[j])
                )
                end_rates.append(end_matches / block_bytes)

            n_bytes = trials * block_bytes
            traj_p = sum(traj_rates) / trials
            end_p = sum(end_rates) / trials
            se_traj = math.sqrt(traj_theory * (1.0 - traj_theory) / n_bytes)
            se_end_vs_traj = se_traj
            se_end_vs_end = math.sqrt(end_theory * (1.0 - end_theory) / n_bytes)
            rows.append(
                {
                    "mask_hex": f"0x{mask:02X}",
                    "h": h,
                    "d": depth,
                    "traj_theory": traj_theory,
                    "traj_p_hat": traj_p,
                    "traj_z": (traj_p - traj_theory) / se_traj,
                    "end_p_hat": end_p,
                    "end_vs_traj_z": (end_p - traj_theory) / se_end_vs_traj,
                    "end_theory_xor_cancel": end_theory,
                    "end_vs_cancel_z": (end_p - end_theory) / se_end_vs_end,
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Main Adversarial Battery Execution
# ---------------------------------------------------------------------------

def main() -> int:
    t0 = time.monotonic()

    # Self-check chi2_sf accuracy against reference critical values
    assert abs(chi2_sf(3.841458820694124, 1) - 0.05) < 1e-8
    assert abs(chi2_sf(18.307038053275146, 10) - 0.05) < 1e-8

    print("=" * 78)
    print("Q25 (q25_sigma) ADVERSARIAL REFUTATION BATTERY #1")
    print("Lens: Statistical, Seed, Mask, Block-Size, Hash-Primitive & Mundane Controls")
    print("=" * 78)

    # ------------------------------------------------------------------
    # ATTACK 0: Independent Exact Replication of results/q25_metrics.json
    # ------------------------------------------------------------------
    print("\n--- ATTACK 0: Independent Exact Replication of Primary q25_metrics.json ---")
    saved_metrics = json.loads(METRICS_PATH.read_text(encoding="ascii"))
    rep = run_mask_sweep(
        PINNED_MASKS,
        PRIMARY_B,
        TRIALS_T,
        PRIMARY_SEED,
        round_fn=sha256_ctr,
        compute_autocorr_lags=(1, 4, 32, 64),
    )
    saved_rows = saved_metrics["primary_b256"]["per_mask"]
    max_p_diff = max(
        abs(a["p_hat"] - b["p_hat"]) for a, b in zip(rep["per_mask"], saved_rows)
    )
    max_z_diff = max(
        abs(a["z_th"] - b["z_theory"]) for a, b in zip(rep["per_mask"], saved_rows)
    )
    ols_diff = max(
        abs(rep["eval"]["ols"]["r2"] - saved_metrics["primary_b256"]["c1"]["r2"]),
        abs(rep["eval"]["ols"]["slope"] - saved_metrics["primary_b256"]["c1"]["slope"]),
        abs(rep["eval"]["ols"]["intercept"] - saved_metrics["primary_b256"]["c1"]["intercept"]),
    )
    print(f"Replicated seed={PRIMARY_SEED}, B={PRIMARY_B}, T={TRIALS_T}")
    print(f"max|p_hat diff| = {max_p_diff:.3e}, max|z_th diff| = {max_z_diff:.3e}, max|OLS diff| = {ols_diff:.3e}")
    print(
        f"Primary OLS: R2={rep['eval']['ols']['r2']:.8f}, slope={rep['eval']['ols']['slope']:.6f}, "
        f"intercept={rep['eval']['ols']['intercept']:+.6f}, C1={rep['eval']['c1_pass']}, C2={rep['eval']['c2_pass']}"
    )
    print(
        f"Primary WLS (1/SE_th^2): R2_w={rep['wls_th']['r2_w']:.8f}, "
        f"slope={rep['wls_th']['slope']:.6f} +/- {rep['wls_th']['se_slope']:.6f} "
        f"(z={rep['wls_th']['z_slope_vs_1']:+.3f}), "
        f"intercept={rep['wls_th']['intercept']:+.6f} +/- {rep['wls_th']['se_intercept']:.6f} "
        f"(z={rep['wls_th']['z_intercept_vs_0']:+.3f}), "
        f"chi2_id(df=10)={rep['wls_th']['chi2_identity']:.4f} (p={rep['wls_th']['chi2_identity_p']:.4f})"
    )
    print(
        f"Primary WLS (1/SE_emp^2): R2_w={rep['wls_emp']['r2_w']:.8f}, "
        f"slope={rep['wls_emp']['slope']:.6f} +/- {rep['wls_emp']['se_slope']:.6f} "
        f"(z={rep['wls_emp']['z_slope_vs_1']:+.3f}), "
        f"intercept={rep['wls_emp']['intercept']:+.6f} +/- {rep['wls_emp']['se_intercept']:.6f} "
        f"(z={rep['wls_emp']['z_intercept_vs_0']:+.3f}), "
        f"chi2_id(df=10)={rep['wls_emp']['chi2_identity']:.4f} (p={rep['wls_emp']['chi2_identity_p']:.4f})"
    )
    ll_ols = rep["log_linear"]["ols"]
    ll_wls = rep["log_linear"]["wls"]
    print(
        f"Primary Log2 OLS (log2(p_hat) vs -h): R2={ll_ols['r2']:.8f}, "
        f"slope={ll_ols['slope']:.6f}, intercept={ll_ols['intercept']:+.6f}"
    )
    print(
        f"Primary Log2 WLS (delta-var): R2_w={ll_wls['r2_w']:.8f}, "
        f"slope={ll_wls['slope']:.6f} +/- {ll_wls['se_slope']:.6f} (z={ll_wls['z_slope_vs_1']:+.3f}), "
        f"intercept={ll_wls['intercept']:+.6f} +/- {ll_wls['se_intercept']:.6f} (z={ll_wls['z_intercept_vs_0']:+.3f})"
    )
    mle0 = rep["mle"]
    print(
        f"Primary Binomial MLE (sigma=2^(-beta*h)): beta_hat={mle0['beta_hat']:.6f} +/- {mle0['se_beta']:.6f} "
        f"(z={mle0['z_beta_vs_1']:+.4f}, p={mle0['p_beta_vs_1']:.4f}), "
        f"deviance(beta=1)={mle0['deviance_beta1']:.4f} (p={mle0['deviance_beta1_p']:.4f})"
    )

    # ------------------------------------------------------------------
    # ATTACK 1: Seed Sensitivity (25 Independent Fresh Seeds)
    # ------------------------------------------------------------------
    print("\n--- ATTACK 1: Seed Sensitivity (25 Independent Fresh Seeds, B=256, T=200) ---")
    n_seeds = 25
    seed_runs: List[Dict[str, Any]] = []
    for i in range(1, n_seeds + 1):
        sd = derive_seed(f"q25_refute_attack1_seed_{i:02d}")
        res = run_mask_sweep(PINNED_MASKS, PRIMARY_B, TRIALS_T, sd, round_fn=sha256_ctr)
        seed_runs.append(res)

    c1_passes = sum(1 for r in seed_runs if r["eval"]["c1_pass"])
    c2_passes_th = sum(1 for r in seed_runs if r["eval"]["c2_pass_th"])
    c2_passes_emp = sum(1 for r in seed_runs if r["eval"]["c2_pass_emp"])
    c2_passes = sum(1 for r in seed_runs if r["eval"]["c2_pass"])
    both_passes = sum(1 for r in seed_runs if r["eval"]["c1_pass"] and r["eval"]["c2_pass"])
    total_rev_fail_a1 = sum(r["rev_failures"] for r in seed_runs)

    r2s = [r["eval"]["ols"]["r2"] for r in seed_runs]
    slopes = [r["eval"]["ols"]["slope"] for r in seed_runs]
    intercepts = [r["eval"]["ols"]["intercept"] for r in seed_runs]
    wls_slopes = [r["wls_th"]["slope"] for r in seed_runs]
    wls_intercepts = [r["wls_th"]["intercept"] for r in seed_runs]
    log_ols_slopes = [r["log_linear"]["ols"]["slope"] for r in seed_runs]
    log_wls_slopes = [r["log_linear"]["wls"]["slope"] for r in seed_runs]
    mle_betas = [r["mle"]["beta_hat"] for r in seed_runs]

    all_z_th = [row["z_th"] for r in seed_runs for row in r["per_mask"]]
    all_z_emp = [row["z_emp"] for r in seed_runs for row in r["per_mask"]]
    all_vrs = [row["vr"] for r in seed_runs for row in r["per_mask"]]
    all_z_vr = [row["z_vr_kurtosis_adj"] for r in seed_runs for row in r["per_mask"]]

    tot_out_th = sum(1 for z in all_z_th if abs(z) > 3.0)
    tot_out_emp = sum(1 for z in all_z_emp if abs(z) > 3.0)
    p_tail_z3 = normal_two_sided_p(3.0)  # 0.002699796
    exp_out_th = len(all_z_th) * p_tail_z3
    binom_p_out_th = exact_binomial_upper_tail(tot_out_th, len(all_z_th), p_tail_z3)
    chi2_250 = sum(z * z for z in all_z_th)
    chi2_250_p = chi2_sf(chi2_250, len(all_z_th))

    print(f"C1 pass: {c1_passes}/{n_seeds} | C2(th) pass: {c2_passes_th}/{n_seeds} | "
          f"C2(emp) pass: {c2_passes_emp}/{n_seeds} | C2(both) pass: {c2_passes}/{n_seeds} | "
          f"Joint C1&C2 pass: {both_passes}/{n_seeds}")
    print(f"Reversibility failures across {n_seeds * 10 * TRIALS_T} trials: {total_rev_fail_a1}")
    print(f"OLS R2       : min={min(r2s):.8f}, mean={statistics.mean(r2s):.8f}, max={max(r2s):.8f}")
    print(f"OLS slope    : min={min(slopes):.6f}, mean={statistics.mean(slopes):.6f}, "
          f"sd={statistics.stdev(slopes):.6f}, max={max(slopes):.6f}")
    print(f"OLS intercept: min={min(intercepts):+.6f}, mean={statistics.mean(intercepts):+.6f}, "
          f"sd={statistics.stdev(intercepts):.6f}, max={max(intercepts):+.6f}")
    print(f"WLS slope    : min={min(wls_slopes):.6f}, mean={statistics.mean(wls_slopes):.6f}, "
          f"sd={statistics.stdev(wls_slopes):.6f}, max={max(wls_slopes):.6f}")
    print(f"WLS intercept: min={min(wls_intercepts):+.6f}, mean={statistics.mean(wls_intercepts):+.6f}, "
          f"sd={statistics.stdev(wls_intercepts):.6f}, max={max(wls_intercepts):+.6f}")
    print(f"Log2 OLS slp : min={min(log_ols_slopes):.6f}, mean={statistics.mean(log_ols_slopes):.6f}, "
          f"sd={statistics.stdev(log_ols_slopes):.6f}, max={max(log_ols_slopes):.6f}")
    print(f"Log2 WLS slp : min={min(log_wls_slopes):.6f}, mean={statistics.mean(log_wls_slopes):.6f}, "
          f"sd={statistics.stdev(log_wls_slopes):.6f}, max={max(log_wls_slopes):.6f}")
    print(f"MLE beta_hat : min={min(mle_betas):.6f}, mean={statistics.mean(mle_betas):.6f}, "
          f"sd={statistics.stdev(mle_betas):.6f}, max={max(mle_betas):.6f}")
    print(
        f"Pooled 250 z_th: mean={statistics.mean(all_z_th):+.4f}, sd={statistics.stdev(all_z_th):.4f}, "
        f"max|z_th|={max(abs(z) for z in all_z_th):.4f}, max|z_emp|={max(abs(z) for z in all_z_emp):.4f}"
    )
    print(
        f"Outliers >3SE across 250 mask runs: theory={tot_out_th}/250 "
        f"(null expected={exp_out_th:.3f}, exact upper-tail p={binom_p_out_th:.4f}), "
        f"empirical={tot_out_emp}/250"
    )
    print(f"Pooled chi2(df=250) = {chi2_250:.2f} (two-sided/upper p={chi2_250_p:.4f})")

    # Print any seed with an outlier or failure
    flagged_seeds = [
        (i + 1, r) for i, r in enumerate(seed_runs)
        if (not r["eval"]["c1_pass"]) or (not r["eval"]["c2_pass"])
        or r["eval"]["outliers_th"] > 0 or r["eval"]["outliers_emp"] > 0
    ]
    if flagged_seeds:
        print("Seeds with >=1 mask >3SE or any C1/C2 failure:")
        for idx, r in flagged_seeds:
            flagged_masks = [
                f"{row['mask_hex']}(h={row['h']},p={row['p_hat']:.6f},z_th={row['z_th']:+.3f},z_emp={row['z_emp']:+.3f})"
                for row in r["per_mask"]
                if abs(row["z_th"]) > 3.0 or abs(row["z_emp"]) > 3.0
            ]
            print(
                f"  Seed#{idx:02d} ({r['seed']}): C1={r['eval']['c1_pass']}, C2={r['eval']['c2_pass']}, "
                f"out_th={r['eval']['outliers_th']}, out_emp={r['eval']['outliers_emp']}, "
                f"masks=[{', '.join(flagged_masks)}]"
            )
    else:
        print("Seeds with >=1 mask >3SE or any C1/C2 failure: NONE (0/25)")

    # Sub-attack 1B: Check multi-round Control 3 across 10 fresh seeds (check all-negative sign quirk)
    # and compare trajectory survival vs endpoint state preservation (XOR cancellation).
    print("\n--- ATTACK 1B: Multi-round DF-FEISTEL-01 (10 Fresh Seeds + Endpoint XOR-Cancellation) ---")
    mr_z_all: List[float] = []
    mr_neg_count = 0
    for i in range(1, 11):
        sd = derive_seed(f"q25_refute_multiround_seed_{i:02d}")
        rows = evaluate_multiround_comparison((0x01, 0x03), (1, 2, 3), PRIMARY_B, TRIALS_T, sd)
        for row in rows:
            mr_z_all.append(row["traj_z"])
            if row["traj_z"] < 0:
                mr_neg_count += 1
    mr_chi2 = sum(z * z for z in mr_z_all)
    print(
        f"Trajectory survival across 10 seeds x 6 conditions = 60 checks: "
        f"neg_signs={mr_neg_count}/60 (expected 30), mean_z={statistics.mean(mr_z_all):+.4f}, "
        f"sd_z={statistics.stdev(mr_z_all):.4f}, >3SE={sum(1 for z in mr_z_all if abs(z) > 3.0)}/60, "
        f"chi2(df=60)={mr_chi2:.2f} (p={chi2_sf(mr_chi2, 60):.4f})"
    )
    # Show endpoint vs trajectory divergence at d=1..4 on one fresh seed
    mr_demo = evaluate_multiround_comparison(
        (0x01, 0x03), (1, 2, 3, 4), PRIMARY_B, TRIALS_T, derive_seed("q25_refute_mr_endpoint")
    )
    print("Trajectory non-perturbation (2^(-h*d)) vs Endpoint equality ((L_d,R_d)==swap^d(L0,R0)):")
    for row in mr_demo:
        print(
            f"  {row['mask_hex']} (h={row['h']}) d={row['d']}: "
            f"traj_p={row['traj_p_hat']:.5f} vs 2^(-hd)={row['traj_theory']:.5f} (z={row['traj_z']:+6.2f}) | "
            f"end_p={row['end_p_hat']:.5f} vs 2^(-hd) (z={row['end_vs_traj_z']:+7.2f}) "
            f"vs end_th={row['end_theory_xor_cancel']:.5f} (z={row['end_vs_cancel_z']:+6.2f})"
        )

    # ------------------------------------------------------------------
    # ATTACK 2: Mask-Selection / Threshold Gaming
    # ------------------------------------------------------------------
    print("\n--- ATTACK 2: Mask-Selection & Layout Gaming (10 Random 10-Mask Sets, h=1..8) ---")
    alt_sets = generate_random_mask_sets(10, derive_seed("q25_refute_mask_sets_v1"))
    a2_c1_pass = 0
    a2_c2_pass = 0
    for idx, mset in enumerate(alt_sets, 1):
        sd = derive_seed(f"q25_refute_attack2_set_{idx:02d}")
        res = run_mask_sweep(mset, PRIMARY_B, TRIALS_T, sd, round_fn=sha256_ctr)
        non_contig_cnt = sum(1 for m in mset if 2 <= m.bit_count() <= 7 and not is_contiguous_mask(m))
        ev = res["eval"]
        if ev["c1_pass"]:
            a2_c1_pass += 1
        if ev["c2_pass"]:
            a2_c2_pass += 1
        hex_list = ",".join(f"0x{m:02X}" for m in mset)
        print(
            f"  Set#{idx:02d} (non_contig_h2..7={non_contig_cnt}/7) [{hex_list}]: "
            f"R2={ev['ols']['r2']:.6f}, slp={ev['ols']['slope']:.5f}, int={ev['ols']['intercept']:+.5f}, "
            f"out(th/emp)={ev['outliers_th']}/{ev['outliers_emp']}, max|z_th|={ev['max_abs_z_th']:.3f}, "
            f"chi2={ev['chi2_10']:.2f} -> C1={ev['c1_pass']}, C2={ev['c2_pass']}"
        )
    print(f"Attack 2A summary (10 random layout sets): C1 pass={a2_c1_pass}/10, C2 pass={a2_c2_pass}/10")

    # Attack 2B: Maximally sparse / strictly non-contiguous mask set across 5 fresh seeds
    sparse_masks = (0x04, 0x40, 0x81, 0x92, 0xAA, 0x99, 0xD5, 0xDB, 0xEF, 0xFF)
    sparse_non_contig = sum(1 for m in sparse_masks if 2 <= m.bit_count() <= 7 and not is_contiguous_mask(m))
    print(
        f"\n--- ATTACK 2B: Strictly Non-Contiguous Sparse Mask Set "
        f"(non_contig_h2..7={sparse_non_contig}/7) x 5 Seeds ---"
    )
    sp_c1 = sp_c2 = 0
    for idx in range(1, 6):
        sd = derive_seed(f"q25_refute_attack2b_sparse_{idx:02d}")
        res = run_mask_sweep(sparse_masks, PRIMARY_B, TRIALS_T, sd, round_fn=sha256_ctr)
        ev = res["eval"]
        sp_c1 += int(ev["c1_pass"])
        sp_c2 += int(ev["c2_pass"])
        print(
            f"  Sparse#{idx}: R2={ev['ols']['r2']:.7f}, slp={ev['ols']['slope']:.6f}, "
            f"int={ev['ols']['intercept']:+.6f}, out(th/emp)={ev['outliers_th']}/{ev['outliers_emp']}, "
            f"max|z_th|={ev['max_abs_z_th']:.3f}, beta_mle={res['mle']['beta_hat']:.5f} -> "
            f"C1={ev['c1_pass']}, C2={ev['c2_pass']}"
        )
    print(f"Attack 2B summary (sparse masks): C1 pass={sp_c1}/5, C2 pass={sp_c2}/5")

    # Attack 2C: Weight-shifted 10-mask sets (only ONE h=1 mask, extra masks at high h=5..7)
    weight_shifted_sets = [
        (0x08, 0x24, 0x49, 0x5A, 0x6D, 0xB5, 0xBD, 0xDB, 0xDF, 0xFF),  # extra at h=5,6
        (0x10, 0x84, 0x94, 0xA5, 0xD6, 0xAD, 0xED, 0xFD, 0xF7, 0xFF),  # extra at h=6,7
        (0x20, 0x42, 0xA2, 0xC3, 0xE5, 0x5B, 0xB7, 0x7D, 0xFE, 0xFF),  # extra at h=5,7
        (0x02, 0x18, 0x85, 0x2A, 0x66, 0x95, 0xB6, 0x6F, 0xFB, 0xFF),  # extra at h=3,4
        (0x40, 0x90, 0xA8, 0xC6, 0x3A, 0x5E, 0x7B, 0xBE, 0xEF, 0xFF),  # extra at h=4,7
    ]
    print("\n--- ATTACK 2C: Weight-Shifted 10-Mask Sets (Single h=1, Reduced OLS Leverage) ---")
    ws_c1 = ws_c2 = 0
    for idx, mset in enumerate(weight_shifted_sets, 1):
        sd = derive_seed(f"q25_refute_attack2c_wshift_{idx:02d}")
        res = run_mask_sweep(mset, PRIMARY_B, TRIALS_T, sd, round_fn=sha256_ctr)
        ev = res["eval"]
        ws_c1 += int(ev["c1_pass"])
        ws_c2 += int(ev["c2_pass"])
        hs_str = ",".join(str(m.bit_count()) for m in mset)
        print(
            f"  WShift#{idx} (h=[{hs_str}]): R2={ev['ols']['r2']:.7f}, slp={ev['ols']['slope']:.6f}, "
            f"int={ev['ols']['intercept']:+.6f}, out(th/emp)={ev['outliers_th']}/{ev['outliers_emp']}, "
            f"max|z_th|={ev['max_abs_z_th']:.3f} -> C1={ev['c1_pass']}, C2={ev['c2_pass']}"
        )
    print(f"Attack 2C summary (weight-shifted): C1 pass={ws_c1}/5, C2 pass={ws_c2}/5")

    # ------------------------------------------------------------------
    # ATTACK 3: Block-Size Sensitivity (B=1,4,16,64,256) & Heteroscedasticity
    # ------------------------------------------------------------------
    print("\n--- ATTACK 3A: Block-Size Sensitivity Sweep (B in {1, 4, 16, 64, 256}, T=200, 25 Seeds Each) ---")
    # Compute analytical OLS slope/intercept SD under true binomial variance for each B
    xs_pin = [2.0 ** (-m.bit_count()) for m in PINNED_MASKS]
    x_bar = sum(xs_pin) / len(xs_pin)
    s_xx = sum((x - x_bar) ** 2 for x in xs_pin)
    print("B    N=T*B  th_SD(slp) emp_SD(slp) C1_pass  C2_th  C2_emp  C2_both  zeroVar_runs  max|slp-1|")
    b1_exact_pvals: List[float] = []
    b1_zero_var_masks = 0
    b1_c1_fail_reasons = {"r2": 0, "slope": 0, "intercept": 0}
    b1_example = None

    for B in (1, 4, 16, 64, 256):
        n_b = TRIALS_T * B
        # Exact theoretical SD of OLS slope under heteroscedastic binomial variance
        var_slp = sum(((x - x_bar) ** 2) * (x * (1.0 - x) / n_b) for x in xs_pin) / (s_xx ** 2)
        th_sd_slp = math.sqrt(var_slp)

        b_runs = []
        for i in range(1, 26):
            sd = derive_seed(f"q25_refute_attack3_B{B}_seed_{i:02d}")
            b_runs.append(run_mask_sweep(PINNED_MASKS, B, TRIALS_T, sd, round_fn=sha256_ctr))
        if B == 1:
            b1_example = b_runs[0]
            for r in b_runs:
                if not r["eval"]["c1_r2_pass"]:
                    b1_c1_fail_reasons["r2"] += 1
                if not r["eval"]["c1_slope_pass"]:
                    b1_c1_fail_reasons["slope"] += 1
                if not r["eval"]["c1_intercept_pass"]:
                    b1_c1_fail_reasons["intercept"] += 1
                for row in r["per_mask"]:
                    b1_exact_pvals.append(row["exact_binom_p"])
                    if row["zero_var_collapse"]:
                        b1_zero_var_masks += 1

        c1_p = sum(1 for r in b_runs if r["eval"]["c1_pass"])
        c2_th_p = sum(1 for r in b_runs if r["eval"]["c2_pass_th"])
        c2_emp_p = sum(1 for r in b_runs if r["eval"]["c2_pass_emp"])
        c2_b_p = sum(1 for r in b_runs if r["eval"]["c2_pass"])
        zv_runs = sum(1 for r in b_runs if any(row["zero_var_collapse"] for row in r["per_mask"]))
        slps = [r["eval"]["ols"]["slope"] for r in b_runs]
        emp_sd_slp = statistics.stdev(slps)
        max_slp_err = max(abs(s - 1.0) for s in slps)
        print(
            f"{B:<4d} {n_b:<6d} {th_sd_slp:<10.5f} {emp_sd_slp:<11.5f} "
            f"{c1_p:>2d}/25    {c2_th_p:>2d}/25  {c2_emp_p:>2d}/25   {c2_b_p:>2d}/25    "
            f"{zv_runs:>2d}/25         {max_slp_err:.5f}"
        )

    b1_exact_out_0027 = sum(1 for p in b1_exact_pvals if p < 0.0027)
    b1_exact_out_05 = sum(1 for p in b1_exact_pvals if p < 0.05)
    print(
        f"B=1 deep diagnosis (25 seeds x 10 masks = 250 Bernoulli-200 tests):\n"
        f"  C1 failure breakdown (out of 25 seeds): R2<0.99={b1_c1_fail_reasons['r2']}, "
        f"slope_out={b1_c1_fail_reasons['slope']}, intercept_out={b1_c1_fail_reasons['intercept']}\n"
        f"  Zero-variance SE_emp collapse (p_hat=0 -> z_emp=-1e12): {b1_zero_var_masks}/250 masks\n"
        f"  Exact two-sided binomial test at B=1: p<0.0027 (3-sigma equiv)={b1_exact_out_0027}/250 "
        f"(null expected <=0.675), p<0.05={b1_exact_out_05}/250 (null expected <=12.5)\n"
        f"  B=1 Seed#1 example: R2={b1_example['eval']['ols']['r2']:.6f}, "
        f"slope={b1_example['eval']['ols']['slope']:.5f}, "
        f"intercept={b1_example['eval']['ols']['intercept']:+.5f}, "
        f"out_th={b1_example['eval']['outliers_th']}/10, out_emp={b1_example['eval']['outliers_emp']}/10"
    )

    # Attack 3B: Heteroscedasticity & OLS Tail-Corruption Blindness Stress Test
    print("\n--- ATTACK 3B: Heteroscedasticity Ratio & OLS Tail-Corruption Blindness Stress Test ---")
    v_h1 = 0.5 * 0.5 / (TRIALS_T * PRIMARY_B)
    v_h8 = (1.0 / 256.0) * (255.0 / 256.0) / (TRIALS_T * PRIMARY_B)
    print(f"Linear-space variance ratio Var(p_hat|h=1) / Var(p_hat|h=8) = {v_h1 / v_h8:.2f}x (SE ratio = {math.sqrt(v_h1 / v_h8):.2f}x)")
    # Log2-space variance ratio (delta method)
    ln2 = math.log(2.0)
    vl_h1 = (1.0 - 0.5) / (TRIALS_T * PRIMARY_B * 0.5 * ln2 * ln2)
    vl_h8 = (1.0 - 1.0 / 256.0) / (TRIALS_T * PRIMARY_B * (1.0 / 256.0) * ln2 * ln2)
    print(f"Log2-space variance ratio Var(log2(p_hat)|h=8) / Var(log2(p_hat)|h=1) = {vl_h8 / vl_h1:.2f}x (reversed!)")

    # Stress test: corrupt h>=6 (3 masks: 0x3F, 0x7F, 0xFF) to 0.000 (100% tail breakdown!)
    corrupt_rows = []
    for row in rep["per_mask"]:
        r2 = dict(row)
        if r2["h"] >= 6:
            r2["p_hat"] = 0.0
            r2["total_matches"] = 0
            r2["z_th"] = (0.0 - r2["sigma_theory"]) / r2["se_th"]
            r2["z_emp"] = -1e12
        corrupt_rows.append(r2)
    c_eval = eval_c1_c2(corrupt_rows)
    c_wls = wls_fit(
        [r["sigma_theory"] for r in corrupt_rows],
        [r["p_hat"] for r in corrupt_rows],
        [1.0 / (r["se_th"] ** 2) for r in corrupt_rows],
    )
    print(
        f"Synthetic corruption (h=6,7,8 zeroed to 0.0, 100% wrong in tail):\n"
        f"  C1 OLS: R2={c_eval['ols']['r2']:.6f}, slope={c_eval['ols']['slope']:.5f}, "
        f"intercept={c_eval['ols']['intercept']:+.5f} -> C1_PASS={c_eval['c1_pass']} (OLS IS BLIND!)\n"
        f"  C2 3-SE: outliers_th={c_eval['outliers_th']}/10, max|z_th|={c_eval['max_abs_z_th']:.2f} "
        f"-> C2_PASS={c_eval['c2_pass']} (C2 CATCHES IT!)\n"
        f"  WLS: slope={c_wls['slope']:.5f}, intercept={c_wls['intercept']:+.5f}, "
        f"chi2_id={c_wls['chi2_identity']:.1f} (p={c_wls['chi2_identity_p']:.2e}) (WLS CATCHES IT!)"
    )

    # ------------------------------------------------------------------
    # ATTACK 4: Hash-Primitive Ablation, Mundane Controls & Dispersion Audit
    # ------------------------------------------------------------------
    print("\n--- ATTACK 4A: Hash-Primitive Universality & Non-Crypto PRNG Control ---")
    primitives: List[Tuple[str, RoundFn]] = [
        ("SHA-256 (pinned baseline)", sha256_ctr),
        ("BLAKE2b-256 (32B digest)", blake2b_256_ctr),
        ("BLAKE2b-512 (64B digest)", blake2b_512_ctr),
        ("SHA-512 (64B digest)", sha512_ctr),
        ("SHA3-256 (32B digest)", sha3_256_ctr),
        ("MT19937 keyed PRNG (non-crypto)", mt19937_keyed_stream),
    ]
    for label, fn in primitives:
        sd = derive_seed(f"q25_refute_attack4a_{label}")
        res = run_mask_sweep(PINNED_MASKS, PRIMARY_B, TRIALS_T, sd, round_fn=fn)
        ev = res["eval"]
        mean_vr = statistics.mean(row["vr"] for row in res["per_mask"])
        print(
            f"  {label:<32s}: R2={ev['ols']['r2']:.7f}, slp={ev['ols']['slope']:.5f}, "
            f"int={ev['ols']['intercept']:+.5f}, out(th/emp)={ev['outliers_th']}/{ev['outliers_emp']}, "
            f"chi2={ev['chi2_10']:.2f}, mean_VR={mean_vr:.4f}, rev_fail={res['rev_failures']} "
            f"-> C1={ev['c1_pass']}, C2={ev['c2_pass']}"
        )

    print("\n--- ATTACK 4B: Destructive Ablations & Permutation Controls (MUST FAIL) ---")
    # 1. Permutation / label-shuffle control on primary p_hat vector
    base_sigmas = [r["sigma_theory"] for r in rep["per_mask"]]
    base_phats = [r["p_hat"] for r in rep["per_mask"]]
    base_ses = [r["se_th"] for r in rep["per_mask"]]

    # Reversed derangement
    rev_phats = list(reversed(base_phats))
    rev_ols = ols_fit(base_sigmas, rev_phats)
    rev_out = sum(1 for s, p, se in zip(base_sigmas, rev_phats, base_ses) if abs(p - s) / se > 3.0)
    rev_c1 = (
        rev_ols["r2"] >= C1_R2_MIN
        and C1_SLOPE_MIN <= rev_ols["slope"] <= C1_SLOPE_MAX
        and abs(rev_ols["intercept"]) <= C1_ABS_INTERCEPT_MAX
    )
    print(
        f"  Perm-Reversed (exact reverse): R2={rev_ols['r2']:.6f}, slp={rev_ols['slope']:+.5f}, "
        f"int={rev_ols['intercept']:+.5f}, out_th={rev_out}/10 -> C1={rev_c1}, C2={rev_out <= 1}"
    )

    # 1000 random sigma-altering permutations
    perm_rng = random.Random(derive_seed("q25_refute_perm_1000"))
    n_perm = 1000
    perm_c1_pass = 0
    perm_c2_pass = 0
    perm_both_pass = 0
    perm_r2s: List[float] = []
    drawn = 0
    while drawn < n_perm:
        idx = list(range(len(base_phats)))
        perm_rng.shuffle(idx)
        # Require at least one sigma_theory mismatch (exclude pure within-h=1 / within-h=4 tie swaps)
        if all(base_sigmas[i] == base_sigmas[j] for i, j in enumerate(idx)):
            continue
        drawn += 1
        shuf_p = [base_phats[j] for j in idx]
        pols = ols_fit(base_sigmas, shuf_p)
        perm_r2s.append(pols["r2"])
        p_c1 = (
            pols["r2"] >= C1_R2_MIN
            and C1_SLOPE_MIN <= pols["slope"] <= C1_SLOPE_MAX
            and abs(pols["intercept"]) <= C1_ABS_INTERCEPT_MAX
        )
        p_out = sum(1 for s, p, se in zip(base_sigmas, shuf_p, base_ses) if abs(p - s) / se > 3.0)
        p_c2 = p_out <= C2_MAX_OUTLIERS
        perm_c1_pass += int(p_c1)
        perm_c2_pass += int(p_c2)
        perm_both_pass += int(p_c1 and p_c2)
    print(
        f"  Perm-Random (1000 sigma-altering shuffles): C1_pass={perm_c1_pass}/1000, "
        f"C2_pass={perm_c2_pass}/1000, Both={perm_both_pass}/1000, "
        f"median_R2={statistics.median(perm_r2s):.4f}, max_R2={max(perm_r2s):.4f}"
    )

    # 2. Fixed key + fixed identical (L, R) across all 200 trials
    fk = hashlib.sha256(b"FIXED_KEY_ABLATION").digest()
    rng_f = random.Random(derive_seed("q25_refute_fixed_lr"))
    fixed_lr = (rng_f.randbytes(PRIMARY_B), rng_f.randbytes(PRIMARY_B))
    ab_fixed_both = run_mask_sweep(
        PINNED_MASKS, PRIMARY_B, TRIALS_T, derive_seed("ab_fixed_both"),
        round_fn=sha256_ctr, fixed_key=fk, fixed_lr=fixed_lr
    )
    ev_fb = ab_fixed_both["eval"]
    print(
        f"  Ablation Fixed(key+L+R) across 200 trials: R2={ev_fb['ols']['r2']:.6f}, "
        f"slp={ev_fb['ols']['slope']:.5f}, int={ev_fb['ols']['intercept']:+.5f}, "
        f"out(th/emp)={ev_fb['outliers_th']}/{ev_fb['outliers_emp']}, "
        f"max|z_th|={ev_fb['max_abs_z_th']:.2f} -> C1={ev_fb['c1_pass']}, C2={ev_fb['c2_pass']}"
    )

    # 3. Fixed key with fresh random (L, R) per trial (diagnostic: R still varies)
    ab_fixed_key = run_mask_sweep(
        PINNED_MASKS, PRIMARY_B, TRIALS_T, derive_seed("ab_fixed_key_fresh_lr"),
        round_fn=sha256_ctr, fixed_key=fk
    )
    ev_fk = ab_fixed_key["eval"]
    print(
        f"  Control Fixed(key) + Fresh(L,R): R2={ev_fk['ols']['r2']:.7f}, "
        f"slp={ev_fk['ols']['slope']:.5f}, int={ev_fk['ols']['intercept']:+.5f}, "
        f"out(th/emp)={ev_fk['outliers_th']}/{ev_fk['outliers_emp']}, "
        f"max|z_th|={ev_fk['max_abs_z_th']:.3f} -> C1={ev_fk['c1_pass']}, C2={ev_fk['c2_pass']}"
    )

    # 4. Fixed all-zero (L, R) with fresh random keys (verifies independence from L, R)
    ab_zero_lr = run_mask_sweep(
        PINNED_MASKS, PRIMARY_B, TRIALS_T, derive_seed("ab_zero_lr_fresh_key"),
        round_fn=sha256_ctr, structured_lr_mode="zeros"
    )
    ev_zl = ab_zero_lr["eval"]
    print(
        f"  Control Zero(L=R=0) + Fresh(key): R2={ev_zl['ols']['r2']:.7f}, "
        f"slp={ev_zl['ols']['slope']:.5f}, int={ev_zl['ols']['intercept']:+.5f}, "
        f"out(th/emp)={ev_zl['outliers_th']}/{ev_zl['outliers_emp']}, "
        f"max|z_th|={ev_zl['max_abs_z_th']:.3f} -> C1={ev_zl['c1_pass']}, C2={ev_zl['c2_pass']}"
    )

    # 5. Counter-mode ablation (stuck counter=0 repeating 32B digest 8x) across 10 seeds
    sc_c1_pass = sc_c2_th_pass = sc_c2_emp_pass = 0
    sc_se_ratios: List[float] = []
    sc_lag32_rs: List[float] = []
    for i in range(1, 11):
        sd = derive_seed(f"q25_refute_stuck_ctr_{i:02d}")
        lags = (1, 4, 32, 64) if i == 1 else ()
        res = run_mask_sweep(
            PINNED_MASKS, PRIMARY_B, TRIALS_T, sd,
            round_fn=sha256_stuck_counter0, compute_autocorr_lags=lags
        )
        sc_c1_pass += int(res["eval"]["c1_pass"])
        sc_c2_th_pass += int(res["eval"]["c2_pass_th"])
        sc_c2_emp_pass += int(res["eval"]["c2_pass_emp"])
        for row in res["per_mask"]:
            sc_se_ratios.append(row["se_ratio"])
            if 32 in row["autocorr"]:
                sc_lag32_rs.append(row["autocorr"][32]["r"])
    print(
        f"  Ablation Counter-Stuck-0 (10 seeds): C1_pass={sc_c1_pass}/10, "
        f"C2_th_pass={sc_c2_th_pass}/10, C2_emp_pass={sc_c2_emp_pass}/10, "
        f"mean(SE_emp/SE_th)={statistics.mean(sc_se_ratios):.4f} (expected sqrt(8)=2.8284), "
        f"mean_lag32_r={statistics.mean(sc_lag32_rs):+.4f} (detector validated!)"
    )

    # 6. Weak non-PRF round function on structured ASCII inputs with fixed key
    ab_weak = run_mask_sweep(
        PINNED_MASKS, PRIMARY_B, TRIALS_T, derive_seed("ab_weak_ascii"),
        round_fn=weak_identity_round_fn, fixed_key=b"\x00" * KEY_BYTES,
        structured_lr_mode="ascii_counter"
    )
    ev_wk = ab_weak["eval"]
    print(
        f"  Ablation Weak-NonPRF (F=R on ASCII): R2={ev_wk['ols']['r2']:.6f}, "
        f"slp={ev_wk['ols']['slope']:+.5f}, int={ev_wk['ols']['intercept']:+.5f}, "
        f"out(th/emp)={ev_wk['outliers_th']}/{ev_wk['outliers_emp']}, "
        f"rev_fail={ab_weak['rev_failures']} -> C1={ev_wk['c1_pass']}, C2={ev_wk['c2_pass']}"
    )

    # ------------------------------------------------------------------
    # ATTACK 4C: Intra-Block Dispersion & Byte Autocorrelation Audit
    # ------------------------------------------------------------------
    print("\n--- ATTACK 4C: Hidden Intra-Block Correlation & Dispersion Audit (SHA-256 CTR) ---")
    print("Primary seed (20261208) per-mask dispersion & lag autocorrelation:")
    print("Mask  h  SE_emp/SE_th  VR       z_VR(k4)  r(lag1)   r(lag4)   r(lag32)  r(lag64)")
    for row in rep["per_mask"]:
        ac = row["autocorr"]
        print(
            f"{row['mask_hex']}  {row['h']}  {row['se_ratio']:<12.5f}  {row['vr']:<7.4f}  "
            f"{row['z_vr_kurtosis_adj']:+8.3f}  "
            f"{ac[1]['r']:+8.5f}  {ac[4]['r']:+8.5f}  {ac[32]['r']:+8.5f}  {ac[64]['r']:+8.5f}"
        )
    # Check max |z| across all 40 primary lag autocorrelations
    all_ac_z = [
        (row["mask_hex"], lag, d["r"], d["z"])
        for row in rep["per_mask"]
        for lag, d in row["autocorr"].items()
    ]
    worst_ac = max(all_ac_z, key=lambda t: abs(t[3]))
    ac_chi2 = sum(t[3] ** 2 for t in all_ac_z)
    print(
        f"Primary 40 lag-autocorr checks: worst={worst_ac[0]} lag={worst_ac[1]} "
        f"r={worst_ac[2]:+.5f} (z={worst_ac[3]:+.3f}), sum(z^2)={ac_chi2:.2f} "
        f"(df=40, p={chi2_sf(ac_chi2, 40):.4f})"
    )

    # Pooled dispersion across all 250 fresh-seed runs (Attack 1: 12,800,000 bytes)
    mean_vr_250 = statistics.mean(all_vrs)
    se_mean_vr_250 = statistics.stdev(all_vrs) / math.sqrt(len(all_vrs))
    z_mean_vr_250 = (mean_vr_250 - 1.0) / se_mean_vr_250
    vr_z_gt3 = sum(1 for z in all_z_vr if abs(z) > 3.0)
    vr_chi2_250 = sum(z * z for z in all_z_vr)
    print(
        f"Pooled 25-seed dispersion (250 mask runs, 50,000 trials, 12.8M bytes):\n"
        f"  mean(VR)={mean_vr_250:.5f} +/- {se_mean_vr_250:.5f} "
        f"(z vs 1.0 = {z_mean_vr_250:+.3f}, p={normal_two_sided_p(z_mean_vr_250):.4f})\n"
        f"  min(VR)={min(all_vrs):.4f}, max(VR)={max(all_vrs):.4f}, "
        f"|z_VR|>3={vr_z_gt3}/250, sum(z_VR^2)={vr_chi2_250:.2f} (df=250, p={chi2_sf(vr_chi2_250, 250):.4f})"
    )

    elapsed = time.monotonic() - t0
    print("\n" + "=" * 78)
    print(f"Completed full adversarial statistical battery in {elapsed:.2f}s (exit code 0).")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
