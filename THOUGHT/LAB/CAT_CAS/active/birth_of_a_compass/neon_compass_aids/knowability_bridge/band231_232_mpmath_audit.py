"""Independent zero-flint mpmath audit of Band 231 (clock drift / 4 angular channels) and Band 232 (finite angular bands).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B band231_232_mpmath_audit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent zero-flint verification of Band 231 and Band 232 fresh panels and scores
BRANCH_STATUS: OPEN
OFF_MOONSHOT: independent 50-digit mpmath target and Euler-product verification of Band 231 and Band 232

Imports ZERO flint modules and ZERO peer Band 231/232 Python code. Reads panel231/blind231/grade231
and panel232/blind232/grade232 purely as JSON data, and independently verifies in 50-digit mpmath:
  1. Band 231 (OFFSET=192, powers 196..384): recomputes all 48x3=144 targets from panel231["seed"],
     verifies 144/144 interval enclosures against grade231["refs"]["fresh"], independently computes
     Gaussian-prime Euler product log-magnitudes on compact (-168,-40,-76,52) & wide (56,184,-340,-212)
     channels at t=1 (zero lattice sums!), and independently re-scores all 4 designs (four, neon,
     compact, wide) across clean, common, jitter, and equal-drift (+/-0.1%) contrast arms.
  2. Band 232 (OFFSET=384, powers 388..576): recomputes all 48x3=144 targets from panel232["seed"],
     verifies 144/144 interval enclosures against grade232["refs"]["fresh"], and independently
     re-scores all 4 checked angular band caps (N in {72, 92, 396, 1372}) across all 5 calibrated
     arms plus the reversed-order negative control.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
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


def gaussian_primes_upto_norm(norm_max: int) -> list[tuple[int, int]]:
    primes = [(1, 1)]
    lim = int(math.isqrt(norm_max))
    for p in range(3, lim + 1, 4):
        if is_int_prime(p):
            primes.append((p, 0))
    for a in range(2, lim + 1):
        for b in range(1, a):
            n = a * a + b * b
            if n <= norm_max and n % 4 == 1 and is_int_prime(n):
                primes.append((a, b))
                primes.append((a, -b))
    return primes


def mp_targets_offset(seed_hex: str, j: int, offset: int, dps: int = 50):
    raw = hashlib.sha256(bytes.fromhex(seed_hex) + j.to_bytes(1, "big")).digest()
    tau_num = (int.from_bytes(raw[:2], "big") % 4096) + 1
    g_exp = (raw[2] % 17) - 8
    omega = 4 * (j + 1) + offset
    with mp.workdps(dps):
        tau = mp.mpf(tau_num) / 32
        out = []
        for u, v in ((1, 1), (2, 1), (2, -1)):
            z = mp.mpc(u, v)
            r = abs(z)
            chi = ((z / r) ** omega) * mp.exp(mp.mpc(0, tau * mp.log(r)))
            out.append(float(2 * mp.re(chi)))
    return out, tau_num, omega, g_exp


def mp_euler_log(primes: list[tuple[int, int]], tau_num: int, omega: int, g_exp: int, n_ang: int, t_val: float, dps: int = 32) -> float:
    with mp.workdps(dps):
        tau = mp.mpf(tau_num) / 32
        s = mp.mpc(6, t_val)
        total = g_exp * mp.log(2)
        for u, v in primes:
            z = mp.mpc(u, v)
            r = abs(z)
            unit = z / r
            chi = (unit ** omega) * mp.exp(mp.mpc(0, tau * mp.log(r)))
            ap = 2 * mp.re(chi)
            zp = (mp.conj(unit) ** n_ang) * mp.exp(-s * mp.log(r))
            total -= mp.log(abs(1 - ap * zp + zp * zp))
        return float(total)


def score_231_arm(preds_48, truth_48: list[list[float]], unit: int) -> dict:
    """Score a Band 231 arm (each entry may be a single 3-vec or list of variant 3-vecs)."""
    coord_pass = 0
    coord_total = 0
    peak_err = 0.0
    for j in range(48):
        entry = preds_48[j]
        variants = [entry] if (entry and isinstance(entry[0], int)) else entry
        for k in range(3):
            coord_total += 1
            worst_v = max(abs(v[k] / unit - truth_48[j][k]) for v in variants)
            peak_err = max(peak_err, worst_v)
            if worst_v <= 0.03:
                coord_pass += 1
    return {"pass_144": f"{coord_pass}/{coord_total}", "peak_abs_err": round(peak_err, 6)}


def audit_band231() -> dict:
    panel = json.loads((ONE_DIGIT / "panel231.json").read_text(encoding="utf-8"))
    blind = json.loads((ONE_DIGIT / "blind231.json").read_text(encoding="utf-8"))
    grade = json.loads((ONE_DIGIT / "grade231.json").read_text(encoding="utf-8"))
    seed_hex = panel["seed"]
    unit = blind["unit"]
    refs = grade["refs"]["fresh"]

    truth_48 = []
    meta_48 = []
    enclosed = 0
    max_mid_diff = 0.0
    for j in range(48):
        ts, tau_num, omega, g_exp = mp_targets_offset(seed_hex, j, offset=192, dps=50)
        truth_48.append(ts)
        meta_48.append((tau_num, omega, g_exp))
        for k in range(3):
            lo, hi = refs[j][k]
            if lo <= ts[k] * TICK <= hi:
                enclosed += 1
            max_mid_diff = max(max_mid_diff, abs(ts[k] - 0.5 * (lo + hi) / TICK))

    # Independent Euler-product check of Band 231 compact (-168,-40,-76,52) clean channel readings
    # on first 6 rows (zero flint, zero unfactored lattice sums!)
    primes = gaussian_primes_upto_norm(220)
    compact_idx = panel["index"]["compact"]["clean"][0]
    wide_idx = panel["index"]["wide"]["clean"][0]
    ticks = panel["ticks"]
    max_euler_compact_diff = 0.0
    max_euler_wide_diff = 0.0
    compact_angs = (-168, -40, -76, 52)
    wide_angs = (56, 184, -340, -212)
    for j in range(6):
        tau_num, omega, g_exp = meta_48[j]
        row_logs = panel["fresh"][j]
        for ang, idx_pos in zip(compact_angs, compact_idx):
            mp_val = mp_euler_log(primes, tau_num, omega, g_exp, ang, 1.0, dps=32)
            rec_val = row_logs[idx_pos] / ticks
            max_euler_compact_diff = max(max_euler_compact_diff, abs(mp_val - rec_val))
        for ang, idx_pos in zip(wide_angs, wide_idx):
            mp_val = mp_euler_log(primes, tau_num, omega, g_exp, ang, 1.0, dps=32)
            rec_val = row_logs[idx_pos] / ticks
            max_euler_wide_diff = max(max_euler_wide_diff, abs(mp_val - rec_val))

    # Independently re-score all 4 designs x 4 arms against 50-digit mpmath ground truth
    design_scores = {}
    for dname in ("four", "neon", "compact", "wide"):
        design_scores[dname] = {}
        for arm in ("clean", "common", "jitter", "contrast"):
            design_scores[dname][arm] = score_231_arm(blind["predictions"][dname]["fresh"][arm], truth_48, unit)

    return {
        "seed": seed_hex,
        "targets_enclosed_144": f"{enclosed}/144",
        "max_target_mid_diff": max_mid_diff,
        "euler_vs_lattice_6rows_compact_max_diff": max_euler_compact_diff,
        "euler_vs_lattice_6rows_wide_max_diff": max_euler_wide_diff,
        "design_scores": design_scores,
    }


def audit_band232() -> dict:
    panel = json.loads((ONE_DIGIT / "panel232.json").read_text(encoding="utf-8"))
    blind = json.loads((ONE_DIGIT / "blind232.json").read_text(encoding="utf-8"))
    grade = json.loads((ONE_DIGIT / "grade232.json").read_text(encoding="utf-8"))
    seed_hex = panel["seed"]
    unit = blind["unit"]
    variants = blind["variants"]
    refs = grade["refs"]["fresh"]

    truth_48 = []
    enclosed = 0
    max_mid_diff = 0.0
    for j in range(48):
        ts, _, _, _ = mp_targets_offset(seed_hex, j, offset=384, dps=50)
        truth_48.append(ts)
        for k in range(3):
            lo, hi = refs[j][k]
            if lo <= ts[k] * TICK <= hi:
                enclosed += 1
            max_mid_diff = max(max_mid_diff, abs(ts[k] - 0.5 * (lo + hi) / TICK))

    cap_scores = {}
    for cap in ("18", "23", "99", "343"):
        rows = blind["predictions"][cap]["fresh"]
        calib_pass = 0
        calib_peak = 0.0
        rev_pass = 0
        rev_peak = 0.0
        rev_idx = len(variants) - 1
        for j in range(48):
            for k in range(3):
                cal_err = max(abs(rows[j][vi][k] / unit - truth_48[j][k]) for vi in range(rev_idx))
                calib_peak = max(calib_peak, cal_err)
                if cal_err <= 0.03:
                    calib_pass += 1
                r_err = abs(rows[j][rev_idx][k] / unit - truth_48[j][k])
                rev_peak = max(rev_peak, r_err)
                if r_err <= 0.03:
                    rev_pass += 1
        cap_scores[f"N_{int(cap) * 4}"] = {
            "cap_m": int(cap),
            "calibrated_5arms_pass_144": f"{calib_pass}/144",
            "calibrated_peak_err": round(calib_peak, 6),
            "reversed_control_pass_144": f"{rev_pass}/144",
            "reversed_control_peak_err": round(rev_peak, 6),
        }

    return {
        "seed": seed_hex,
        "variants": variants,
        "targets_enclosed_144": f"{enclosed}/144",
        "max_target_mid_diff": max_mid_diff,
        "band_cap_scores": cap_scores,
    }


def main() -> int:
    t0 = time.perf_counter()
    b231 = audit_band231()
    b232 = audit_band232()
    out = {
        "benchmark": "band231_232_independent_zero_flint_mpmath_audit",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "flint_imported": False,
        "peer_modules_imported": False,
        "band231": b231,
        "band232": b232,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = Path(__file__).with_name("band231_232_mpmath_results.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(
        f"[Band231 mpmath] targets={b231['targets_enclosed_144']} mid_diff={b231['max_target_mid_diff']:.2e} "
        f"euler_compact={b231['euler_vs_lattice_6rows_compact_max_diff']:.2e} "
        f"euler_wide={b231['euler_vs_lattice_6rows_wide_max_diff']:.2e}",
        flush=True,
    )
    for dname, arms in b231["design_scores"].items():
        print(f"  231 {dname:8s} clean={arms['clean']['pass_144']} common={arms['common']['pass_144']} jitter={arms['jitter']['pass_144']} contrast_0.1pct={arms['contrast']['pass_144']}", flush=True)
    print(f"[Band232 mpmath] targets={b232['targets_enclosed_144']} mid_diff={b232['max_target_mid_diff']:.2e}", flush=True)
    for cname, info in b232["band_cap_scores"].items():
        print(f"  232 {cname:6s} calib={info['calibrated_5arms_pass_144']} (peak={info['calibrated_peak_err']}) rev_ctrl={info['reversed_control_pass_144']} (peak={info['reversed_control_peak_err']})", flush=True)
    print(f"Wrote {out_path} in {out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
