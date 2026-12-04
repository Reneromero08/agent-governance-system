#!/usr/bin/env python3
"""
Experiment V25 - the arithmetic phase space, not the SAT shadow.

V24 found that the violated-clause objective is misaligned with the factor:
near-solutions at 1-4 violated clauses sit 21-40 bit flips from the witness and
are repair-locked.

V25 replaces the Tseitin multiplier with the arithmetic phase space and asks:

  A  gradient ascent on the Fourier spectrum of s(x) = a^x mod N. Does every
     start reach the witness, or are there false floors?
  B  the residual landscape J(r) = |a^r mod N - 1|_circ / N. Are the local
     minima the witness set, and how wide are their basins?
  C  the divisor comb: what is the alignment invariant, and what does a scan
     cost?
  D  sample cost: minimum spectral budget for the order readout.

Readout discipline: from a spectral peak k of an M-point FFT, the continued
fraction of k/M gives a denominator den, and only den and its first few
multiples are tested. Testing all multiples up to N would be a brute-force
search masquerading as a readout, so it is excluded.

NumPy only.
"""
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "exp_v25_phase_space_results.json"
MAX_MULT = 8
BUDGET_CAP = 1 << 20


def true_order(a, N):
    x = 1
    for r in range(1, N + 1):
        x = (x * a) % N
        if x == 1:
            return r
    return None


def sequence(a, N, M):
    s = np.empty(M, dtype=float)
    x = 1 % N
    for i in range(M):
        s[i] = x
        x = (x * a) % N
    return s


def candidates_from_peak(k, M, a, N):
    out = set()
    if k <= 0:
        return out
    den = Fraction(int(k), int(M)).limit_denominator(N).denominator
    if den <= 0:
        return out
    for t in range(1, MAX_MULT + 1):
        r = den * t
        if r > N:
            break
        if pow(a, r, N) == 1:
            out.add(r)
    return out


def factor_from_order(a, N, r):
    if r is None or r % 2 != 0:
        return None
    g = math.gcd(pow(a, r // 2, N) - 1, N)
    return g if 1 < g < N else None


def local_extrema(x):
    d = np.diff(x)
    maxima = np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0)) + 1
    minima = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0)) + 1
    return maxima, minima


def spectrum_basins(a, N, M, starts, rng):
    s = sequence(a, N, M)
    s = s - s.mean()
    spec = np.abs(np.fft.rfft(s))
    spec[0] = 0.0
    maxima, minima = local_extrema(spec)
    r_true = true_order(a, N)
    if len(maxima) == 0:
        return {"hit_rate": 0.0, "n_maxima": 0, "n_minima": 0,
                "basin_width_median": None, "r_true": r_true,
                "expected_maxima": (r_true - 1) if r_true else None}
    # practical readout: do the top global peaks contain the true order?
    top8 = np.argsort(spec)[::-1][:8]
    top8_hit = any(r_true in candidates_from_peak(int(k), M, a, N)
                   for k in top8)
    hits = 0
    widths = []
    for _ in range(starts):
        i = int(rng.integers(1, len(spec) - 1))
        lo = minima[minima < i]
        hi = minima[minima > i]
        left = lo[-1] if len(lo) else 0
        right = hi[0] if len(hi) else len(spec) - 1
        seg = spec[left:right + 1]
        k = left + int(np.argmax(seg))
        widths.append(right - left)
        if r_true in candidates_from_peak(k, M, a, N):
            hits += 1
    return {
        "hit_rate": hits / starts,
        "n_maxima": int(len(maxima)),
        "n_minima": int(len(minima)),
        "basin_width_median": float(np.median(widths)),
        "basin_width_mean": float(np.mean(widths)),
        "r_true": r_true,
        "expected_maxima_half_spectrum": (r_true - 1) / 2 if r_true else None,
        "top8_hit": bool(top8_hit),
    }


def residual_landscape(a, N):
    r_true = true_order(a, N)
    res = np.full(N, np.inf)
    for r in range(2, N):
        v = pow(a, r, N)
        res[r] = min(v, N - v) / N
    local = []
    for r in range(3, N - 1):
        if res[r] <= res[r - 1] and res[r] <= res[r + 1] and res[r] < res[r - 1]:
            local.append(r)
    success = 0
    total = 0
    steps_list = []
    for start in range(3, N - 1):
        r = start
        steps = 0
        while steps < N:
            if r > 2 and res[r - 1] < res[r] and (
                    r + 1 >= N or res[r - 1] <= res[r + 1]):
                r -= 1
            elif r + 1 < N and res[r + 1] < res[r]:
                r += 1
            else:
                break
            steps += 1
        total += 1
        steps_list.append(steps)
        if r_true and r % r_true == 0:
            success += 1
    small = [r for r in range(2, N) if res[r] < 0.05]
    return {
        "N": N, "r_true": r_true,
        "local_minima": len(local),
        "local_minima_on_witness_multiples": sum(
            1 for r in local if r_true and r % r_true == 0),
        "descent_success_rate": success / total if total else 0.0,
        "descent_steps_median": float(np.median(steps_list)) if steps_list else None,
        "descent_steps_mean": float(np.mean(steps_list)) if steps_list else None,
        "descent_steps_max": int(np.max(steps_list)) if steps_list else None,
        "small_residual": len(small),
        "small_residual_on_multiples": sum(
            1 for r in small if r_true and r % r_true == 0),
        "basin_width_estimate": N / max(1, len(local)),
    }


def comb_scan(N):
    """The comb invariant is gcd(d, N). Scan until the first real divisor."""
    scanned = 0
    first = None
    aligned = 0
    for d in range(2, int(math.isqrt(N)) + 1):
        scanned += 1
        if math.gcd(d, N) > 1:
            aligned += 1
            if first is None:
                first = d
            if N % d == 0:
                return {"N": N, "candidates_to_factor": scanned,
                        "factor_found": d, "aligned_candidates": aligned,
                        "sqrt_N": int(math.isqrt(N)), "hit": True}
    return {"N": N, "candidates_to_factor": scanned, "factor_found": first,
            "aligned_candidates": aligned, "sqrt_N": int(math.isqrt(N)),
            "hit": first is not None}


def min_budget(a, N):
    r_true = true_order(a, N)
    lo, hi = 4, int(math.log2(BUDGET_CAP))
    best = None
    while lo <= hi:
        mid = (lo + hi) // 2
        M = 1 << mid
        s = sequence(a, N, M)
        s = s - s.mean()
        spec = np.abs(np.fft.rfft(s))
        spec[0] = 0.0
        cands = set()
        for k in np.argsort(spec)[::-1][:8]:
            cands |= candidates_from_peak(int(k), M, a, N)
        if r_true in cands:
            best = M
            hi = mid - 1
        else:
            lo = mid + 1
    return best, r_true


def main():
    print("=" * 108)
    print("EXPERIMENT V25 - THE ARITHMETIC PHASE SPACE")
    print("=" * 108)
    Ns = [15, 21, 35, 55, 77, 91, 143, 187, 221, 247, 323, 391, 437,
          493, 551, 589, 667, 713, 779, 851, 899, 943, 1073, 1147,
          1247, 1349, 1457, 1517, 1633, 1763, 1909, 2021]
    a = 2
    rng = np.random.default_rng(20261129)
    out = {"A": [], "B": [], "C": [], "D": []}

    print("\n  A. gradient ascent on the spectrum (budget 4 r^2, capped)")
    print(f"  {'N':>5} {'r':>4} {'M':>8} {'hit rate':>9} {'maxima':>7} "
          f"{'exp/2':>7} {'basin med':>10} {'factor':>7}")
    print("  " + "-" * 62)
    for N in Ns:
        if math.gcd(a, N) != 1:
            continue
        r_true = true_order(a, N)
        need = 4.0 * r_true * r_true
        if need > BUDGET_CAP:
            print(f"  {N:>5} {r_true:>4} {'skip':>8} "
                  f"{'needs M > 2^20':>9}")
            out["A"].append({"N": N, "r_true": r_true, "M": None,
                             "hit_rate": None, "skipped": True})
            continue
        M = 1 << int(math.ceil(math.log2(max(64, need))))
        b = spectrum_basins(a, N, M, 300, rng)
        f = factor_from_order(a, N, r_true)
        print(f"  {N:>5} {r_true:>4} {M:>8} {b['hit_rate']:>8.1%} "
              f"{b['n_maxima']:>7} {str(b['expected_maxima_half_spectrum']):>7} "
              f"{b['basin_width_median']:>10.0f} {str(f):>7}")
        b.update({"N": N, "M": M, "factor": f})
        out["A"].append(b)

    print("\n  B. residual landscape J(r) = |a^r mod N - 1|_circ / N")
    print(f"  {'N':>5} {'r':>4} {'minima':>7} {'on witness':>11} "
          f"{'descent hit':>12} {'steps med':>10} {'basin width':>12}")
    print("  " + "-" * 70)
    for N in Ns[:20]:
        if math.gcd(a, N) != 1:
            continue
        b = residual_landscape(a, N)
        print(f"  {N:>5} {b['r_true']:>4} {b['local_minima']:>7} "
              f"{b['local_minima_on_witness_multiples']:>11} "
              f"{b['descent_success_rate']:>11.1%} "
              f"{b['descent_steps_median']:>10.0f} "
              f"{b['basin_width_estimate']:>12.1f}")
        out["B"].append(b)

    print("\n  C. divisor comb scan: the invariant is gcd(d, N)")
    print(f"  {'N':>5} {'sqrt N':>7} {'scanned':>8} {'factor':>7} "
          f"{'scanned/sqrtN':>14}")
    print("  " + "-" * 48)
    for N in Ns[:16]:
        c = comb_scan(N)
        print(f"  {N:>5} {c['sqrt_N']:>7} {c['candidates_to_factor']:>8} "
              f"{str(c['factor_found']):>7} "
              f"{c['candidates_to_factor'] / max(1, c['sqrt_N']):>14.2f}")
        out["C"].append(c)

    print("\n  D. minimum spectral budget M_min (CF readout, <= 8 multiples)")
    print(f"  {'N':>5} {'r':>5} {'M_min':>9} {'M/N':>8} {'M/r':>9} {'M/r^2':>8}")
    print("  " + "-" * 50)
    for N in Ns:
        if math.gcd(a, N) != 1:
            continue
        m, r_true = min_budget(a, N)
        if m:
            print(f"  {N:>5} {r_true:>5} {m:>9} {m / N:>8.2f} "
                  f"{m / r_true:>9.2f} {m / (r_true ** 2):>8.3f}")
            out["D"].append({"N": N, "r_true": r_true, "M_min": m,
                             "M_over_N": m / N, "M_over_r": m / r_true,
                             "M_over_r2": m / (r_true ** 2)})
        else:
            print(f"  {N:>5} {r_true:>5} {'>cap':>9}")
            out["D"].append({"N": N, "r_true": r_true, "M_min": None})

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)

    print()
    done = [d for d in out["D"] if d["M_min"]]
    if done:
        Nn = np.array([d["N"] for d in done], float)
        Mm = np.array([d["M_min"] for d in done], float)
        rr = np.array([d["r_true"] for d in done], float)
        sN, _ = np.polyfit(np.log(Nn), np.log(Mm), 1)
        sr, _ = np.polyfit(np.log(rr), np.log(Mm), 1)
        print(f"  M_min ~ N^{sN:.3f} over {len(done)} instances")
        print(f"  M_min ~ r^{sr:.3f}")
    good = [x for x in out["A"] if x["hit_rate"] is not None]
    if good:
        t8 = [x["top8_hit"] for x in good]
        print(f"  top-8 peak readout hit rate: {np.mean(t8):.4f} "
              f"({sum(t8)}/{len(t8)})")
        h = [x["hit_rate"] for x in good]
        print(f"  spectral hit rate at sufficient budget: mean {np.mean(h):.4f}, "
              f"min {np.min(h):.4f}, max {np.max(h):.4f}, n={len(h)}")
    if out["B"]:
        s_ = [x["descent_success_rate"] for x in out["B"]]
        st = [x["descent_steps_median"] for x in out["B"]]
        print(f"  residual descent hit: mean {np.mean(s_):.4f}, "
              f"min {np.min(s_):.4f}")
        print(f"  residual descent steps: median {np.median(st):.1f}, "
              f"max {np.max(st):.0f}")
    if out["C"]:
        cc = [x for x in out["C"] if x["hit"]]
        print(f"  comb scan candidates to a factor: median "
              f"{np.median([x['candidates_to_factor'] for x in cc]):.0f}, "
              f"max {max(x['candidates_to_factor'] for x in cc)}")
    print(f"  wrote {OUT}")


if __name__ == "__main__":
    main()
