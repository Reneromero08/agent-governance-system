"""Independent zero-flint mpmath audit of Band 230 48-product panel, clocks230 designs, and drifting-gain sign rule.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B band230_product_and_drift_audit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent zero-flint verification of measure230 48-product panel and drifting-gain sign bound
BRANCH_STATUS: OPEN
OFF_MOONSHOT: answering PRIMON-20261214035723 and PRIMONSIGN-20261214035550 without flint or peer imports

Imports ZERO flint modules and ZERO peer Band 230 Python code. Reads follow230.json, clocks230.json,
and measure230.json purely as JSON data, and independently verifies in 40-digit mpmath:
  1. All 48 fresh product targets from the raw registration seed in follow230.json (144/144 interval
     memberships against measure230.json["reference"]["fresh"]), including index 21's exact gap.
  2. Direct Gaussian-prime Euler product log-magnitudes at the two opposite sign heights +/-753*U
     and all 48 sign decisions (47/48 correct, 0 wrong, exact 1 abstention on index 21).
  3. Full ranking of all 5 schedules in clocks230.json["designs"] across clean/plus/minus arms.
  4. Quantitative drifting-gain falsifier for the 2-height sign rule (exact critical linear log-gain
     slope where wrong signs appear, plus a 4-height linear-drift-canceling odd contrast control).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from fractions import Fraction as Q
from pathlib import Path

import mpmath as mp

ONE_DIGIT = Path(__file__).resolve().parents[2] / "automorphic_instruments" / "one_digit"
TICK = 10**12


def is_int_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def gaussian_primes_upto_norm(norm_max: int) -> list[tuple[int, int, int]]:
    """One representative per unit orbit of Gaussian primes with N(p) <= norm_max."""
    primes = [(1, 1, 2)]
    lim = int(math.isqrt(norm_max))
    # Inert rational primes p == 3 (mod 4), norm = p^2
    for p in range(3, lim + 1, 4):
        if is_int_prime(p):
            primes.append((p, 0, p * p))
    # Split primes p == 1 (mod 4): a > b > 0 with a^2 + b^2 = p, include both a+bi and a-bi
    for a in range(2, lim + 1):
        for b in range(1, a):
            n = a * a + b * b
            if n <= norm_max and n % 4 == 1 and is_int_prime(n):
                primes.append((a, b, n))
                primes.append((a, -b, n))
    primes.sort(key=lambda x: (x[2], x[0], -x[1]))
    return primes


def mp_targets_from_seed(seed_hex: str, j: int, dps: int = 50):
    """Exact 50-digit mpmath recomputation of the 3 character targets from raw registration seed."""
    raw = hashlib.sha256(bytes.fromhex(seed_hex) + j.to_bytes(1, "big")).hexdigest()
    tau_num = (int(raw[:4], 16) % 4096) + 1
    omega = 4 * j + 4
    with mp.workdps(dps):
        tau = mp.mpf(tau_num) / 32
        out = []
        for u, v in ((1, 1), (2, 1), (2, -1)):
            z = mp.mpc(u, v)
            val = 2 * mp.cos(omega * mp.arg(z) + tau * mp.log(abs(z)))
            out.append(val)
    return out, tau_num, omega


def mp_euler_log_mag(
    primes: list[tuple[int, int, int]],
    tau_num: int,
    omega: int,
    t_val,
    sigma: int = 6,
    n_ang: int = 12,
    dps: int = 35,
):
    """Direct Gaussian-prime Euler product log |L(sigma + i*t, chi_{omega, tau})| in mpmath."""
    with mp.workdps(dps):
        tau = mp.mpf(tau_num) / 32
        s = mp.mpc(sigma, t_val)
        total = mp.mpf(0)
        for u, v, _ in primes:
            z = mp.mpc(u, v)
            r = abs(z)
            unit = z / r
            chi = (unit ** omega) * mp.exp(mp.mpc(0, tau * mp.log(r)))
            ap = 2 * mp.re(chi)
            zp = (mp.conj(unit) ** n_ang) * mp.exp(-s * mp.log(r))
            fac = 1 - ap * zp + zp * zp
            total -= mp.log(abs(fac))
        return total


def main() -> int:
    t0 = time.perf_counter()
    follow = json.loads((ONE_DIGIT / "follow230.json").read_text(encoding="utf-8"))
    clocks = json.loads((ONE_DIGIT / "clocks230.json").read_text(encoding="utf-8"))
    measure = json.loads((ONE_DIGIT / "measure230.json").read_text(encoding="utf-8"))

    seed_hex = follow["seed"]
    fresh_reads = follow["fresh"]
    fresh_refs = measure["reference"]["fresh"]
    assert len(fresh_reads) == 48 and len(fresh_refs) == 48

    # 1. Recompute all 48 x 3 = 144 fresh targets from raw seed in 50-digit mpmath
    targets_enclosed = 0
    max_target_mid_diff = 0.0
    gaps_48 = []
    tau_omegas = []
    for j in range(48):
        ts, tau_num, omega = mp_targets_from_seed(seed_hex, j, dps=50)
        tau_omegas.append((tau_num, omega))
        for k in range(3):
            lo, hi = fresh_refs[j][k]
            val_tick = float(ts[k] * TICK)
            if lo <= val_tick <= hi:
                targets_enclosed += 1
            mid = 0.5 * (lo + hi) / TICK
            max_target_mid_diff = max(max_target_mid_diff, abs(float(ts[k]) - mid))
        gaps_48.append(float(ts[1] - ts[2]))

    # 2. Direct Euler product check at +/- 753*U and sign-rule audit (zero flint)
    primes = gaussian_primes_upto_norm(200)
    with mp.workdps(40):
        U = mp.pi / (30 * mp.log(5))
        t_pos = 753 * U
        t_neg = -753 * U
        # Secondary height pair for 4-height linear-drift cancelation test
        t2_pos = 2 * t_pos
        t2_neg = 2 * t_neg

    sign_thresh = clocks["sign"]["error"] / TICK  # 0.000484780426
    sign_positive = 1 if clocks["sign"]["positive"] else -1

    max_sign_contrast_diff = 0.0
    sign_correct = 0
    sign_wrong = []
    sign_abstain = []
    true_contrasts = []
    true_contrasts_2t = []

    for j in range(48):
        tau_num, omega = tau_omegas[j]
        lp = mp_euler_log_mag(primes, tau_num, omega, t_pos, dps=35)
        ln = mp_euler_log_mag(primes, tau_num, omega, t_neg, dps=35)
        contrast_mp = float((lp - ln) * sign_positive)
        true_contrasts.append(contrast_mp)

        # Also compute 2t odd contrast for 4-height linear-drift-canceling repair
        lp2 = mp_euler_log_mag(primes, tau_num, omega, t2_pos, dps=35)
        ln2 = mp_euler_log_mag(primes, tau_num, omega, t2_neg, dps=35)
        true_contrasts_2t.append(float((lp2 - ln2) * sign_positive))

        # Compare against stored follow230 logs (common gain cancels in logs[-1] - logs[-2])
        rec_logs = fresh_reads[j]["logs"]
        contrast_rec = ((rec_logs[-1] - rec_logs[-2]) / follow["ticks"]) * sign_positive
        max_sign_contrast_diff = max(max_sign_contrast_diff, abs(contrast_mp - contrast_rec))

        # Apply exact sign rule to independent mpmath contrast
        pred_sign = (1 if contrast_mp > 0 else -1) if abs(contrast_mp) > sign_thresh else 0
        assert pred_sign == fresh_reads[j]["pred"]["choice"], f"Sign mismatch at j={j}"
        true_gap = gaps_48[j]
        if pred_sign == 0:
            sign_abstain.append({"index": j, "true_gap": round(true_gap, 9), "contrast": round(contrast_mp, 9)})
        elif pred_sign * true_gap > 0:
            sign_correct += 1
        else:
            sign_wrong.append({"index": j, "true_gap": round(true_gap, 9), "contrast": round(contrast_mp, 9)})

    # 3. Independently verify all 5 designs in clocks230.json["designs"] across clean/plus/minus
    designs_summary = {}
    for dname, dinfo in clocks["designs"].items():
        ceilings = [c / TICK for c in dinfo["ceiling"]]
        arm_peaks = {}
        for arm in ("clean", "plus", "minus"):
            peak_err = 0.0
            above_03 = 0
            above_ceil = 0
            for j in range(48):
                preds = fresh_reads[j]["pred"][dname][arm]
                ts, _, _ = mp_targets_from_seed(seed_hex, j, dps=35)
                for k in range(3):
                    err = abs(float(Q(preds[k])) - float(ts[k]))
                    peak_err = max(peak_err, err)
                    if err > 0.03:
                        above_03 += 1
                    if err > ceilings[k]:
                        above_ceil += 1
            arm_peaks[arm] = {
                "peak_abs_err": round(peak_err, 9),
                "above_03": above_03,
                "above_ceiling": above_ceil,
            }
        designs_summary[dname] = {
            "n_sites": len(dinfo["heights"]),
            "worst_ceiling": round(max(ceilings), 9),
            "fresh_48_arms": arm_peaks,
        }

    # 4. Drifting-gain falsifier on 2-height sign rule + 4-height linear-drift-canceling repair
    # Linear log-gain drift: log_obs(t) = log_true(t) + g0 + slope * t
    # => 2-height contrast shifts by +2 * slope * t_pos * sign_positive!
    t_pos_f = float(t_pos)
    crit_slope_thresh = sign_thresh / (2.0 * t_pos_f)
    drift_sweep = []
    for slope in (0.0, 1e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4):
        bias_2h = 2.0 * slope * t_pos_f * sign_positive
        # For 4-height linear-drift-free combination: C_4h = 2*C(t) - C(2t)
        # Since C(t) gets +2*slope*t and C(2t) gets +4*slope*t, 2*C(t) - C(2t) cancels slope*t IDENTICALLY!
        w2, c2, a2 = 0, 0, 0
        w4, c4, a4 = 0, 0, 0
        # 4-height threshold conservatively 3x single-pair threshold (triangle inequality |2*e1| + |e2|)
        thresh_4h = 3.0 * sign_thresh
        for j in range(48):
            true_gap = gaps_48[j]
            # 2-height under linear drift
            obs_2h = true_contrasts[j] + bias_2h
            s2 = (1 if obs_2h > 0 else -1) if abs(obs_2h) > sign_thresh else 0
            if s2 == 0:
                a2 += 1
            elif s2 * true_gap > 0:
                c2 += 1
            else:
                w2 += 1
            # 4-height linear-drift-canceled contrast (exact cancelation of slope*t)
            obs_4h = (2.0 * (true_contrasts[j] + bias_2h)) - (true_contrasts_2t[j] + 2.0 * bias_2h)
            s4 = (1 if obs_4h > 0 else -1) if abs(obs_4h) > thresh_4h else 0
            if s4 == 0:
                a4 += 1
            elif s4 * true_gap > 0:
                c4 += 1
            else:
                w4 += 1
        drift_sweep.append({
            "drift_slope": slope,
            "bias_on_2h_contrast": round(abs(bias_2h), 9),
            "two_height": {"correct": c2, "wrong": w2, "abstain": a2},
            "four_height_drift_canceled": {"correct": c4, "wrong": w4, "abstain": a4},
        })

    out = {
        "benchmark": "band230_48product_mpmath_and_drift_audit",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "flint_imported": False,
        "peer_modules_imported": False,
        "registration_seed": seed_hex,
        "targets_enclosed_144": f"{targets_enclosed}/144",
        "max_target_mid_diff": max_target_mid_diff,
        "sign_rule_audit": {
            "threshold": sign_thresh,
            "max_euler_vs_follow230_contrast_diff": max_sign_contrast_diff,
            "correct": sign_correct,
            "wrong": sign_wrong,
            "abstain": sign_abstain,
        },
        "clocks230_designs_audit": designs_summary,
        "drifting_gain_falsifier": {
            "t_pos": round(t_pos_f, 9),
            "critical_slope_hitting_threshold": crit_slope_thresh,
            "sweep": drift_sweep,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = Path(__file__).with_name("band230_product_drift_results.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(
        f"[Band230 48-prod] targets={targets_enclosed}/144 max_mid_diff={max_target_mid_diff:.2e} "
        f"sign=({sign_correct} ok, {len(sign_wrong)} wrong, abstain={sign_abstain}) "
        f"euler_diff={max_sign_contrast_diff:.2e}",
        flush=True,
    )
    for dname, info in designs_summary.items():
        print(
            f"  design={dname:6s} sites={info['n_sites']} ceil={info['worst_ceiling']:.6f} "
            f"clean_peak={info['fresh_48_arms']['clean']['peak_abs_err']:.6f} "
            f"plus_peak={info['fresh_48_arms']['plus']['peak_abs_err']:.6f} "
            f"above03={info['fresh_48_arms']['clean']['above_03']}/{info['fresh_48_arms']['plus']['above_03']}/{info['fresh_48_arms']['minus']['above_03']}",
            flush=True,
        )
    print(f"  drift critical_slope={crit_slope_thresh:.3e}", flush=True)
    for row in drift_sweep:
        print(
            f"  slope={row['drift_slope']:.1e} 2h={row['two_height']} 4h_canceled={row['four_height_drift_canceled']}",
            flush=True,
        )
    print(f"Wrote {out_path} in {out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
