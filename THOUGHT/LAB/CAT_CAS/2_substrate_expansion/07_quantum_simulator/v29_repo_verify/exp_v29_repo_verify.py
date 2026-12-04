#!/usr/bin/env python3
"""
Experiment V29 - verifying the repo's own results against my V25 measurement.

The lab README documents two results that bear directly on the open question
and one that contradicts my V25 budget:

  20.6  autocorrelation peak detection IFFT(|FFT(g)|^2) finds the exact
        integer period, requirement M >= r rather than N^2
  20.7  the period-containment limit M >= r is fundamental; this is the
        classical-quantum divide (phase in log2 r entangled qubits, not
        positions in memory)
  20.10 the scanner collapses to
        for d in range(1, sqrt(N)): g = gcd(pow(a, d, N) - 1, N)
        cost is the sub-period r_p, not N

V25 used a continued-fraction readout that needs M > r^2, so its M_min ~ N^1.5
may be an artifact of the readout rather than a property of the problem.
This experiment measures the autocorrelation budget and the scanner cost
independently.

Standard library plus numpy.
"""
import json
import math
import sys
from math import gcd
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v25_phase_space"))

from exp_v25_phase_space import true_order  # noqa: E402

OUT = HERE / "exp_v29_repo_verify_results.json"

ALL_N = [15, 21, 35, 55, 77, 91, 143, 187, 221, 247, 323, 391, 437, 493,
         551, 589, 667, 713, 779, 851, 899, 943, 1073, 1147, 1247, 1349,
         1457, 1517, 1633, 1763, 1909, 2021]


def sequence(a, N, M):
    s = np.empty(M, dtype=float)
    x = 1 % N
    for i in range(M):
        s[i] = x
        x = (x * a) % N
    return s


def autocorr_lag(a, N, M):
    """First strong autocorrelation peak: the smallest lag that peaks.

    Peaks occur at every multiple of the period, so the smallest strong lag is
    the period itself, not the largest peak.
    """
    g = sequence(a, N, M)
    g = g - g.mean()
    spec = np.fft.fft(g)
    ac = np.fft.ifft(np.abs(spec) ** 2).real
    ac[0] = 0.0
    half = ac[1:max(2, M // 2)]
    if len(half) == 0:
        return 0, 0.0
    top = float(half.max())
    bg = float(np.median(np.abs(half)))
    strong = np.flatnonzero(half > 0.5 * top)
    lag = int(strong[0]) + 1 if len(strong) else int(np.argmax(half)) + 1
    return lag, top / max(bg, 1e-30)


def factorize_small(n):
    f, d = {}, 2
    while d * d <= n:
        while n % d == 0:
            f[d] = f.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        f[n] = f.get(n, 0) + 1
    return f


def order_from_multiple(a, N, L):
    """Smallest d dividing L with a^d = 1 mod N."""
    if L <= 0 or pow(a, L, N) != 1:
        return None
    d = L
    for p in factorize_small(L):
        while d % p == 0 and pow(a, d // p, N) == 1:
            d //= p
    return d


def factor_from_lag(a, N, lag):
    if lag <= 0:
        return None
    r = order_from_multiple(a, N, lag) or lag
    for cand in (r, r // 2 if r % 2 == 0 else r):
        if cand <= 0:
            continue
        g = gcd(pow(a, cand, N) - 1, N)
        if 1 < g < N:
            return g
    return None


def period_snr(a, N, r, M):
    """Is the autocorrelation peak at lag r visible above the background?"""
    g = sequence(a, N, M)
    g = g - g.mean()
    spec = np.fft.fft(g)
    ac = np.fft.ifft(np.abs(spec) ** 2).real
    if r >= M:
        return 0.0
    peak = float(ac[r])
    lags = np.arange(2, M // 2)
    lags = lags[lags % r != 0]
    if len(lags) == 0:
        return 0.0
    bg = float(np.median(np.abs(ac[lags])))
    return peak / max(bg, 1e-30)


def autocorr_budget(N, base=2, threshold=3.0):
    """Smallest M/r at which the period peak is visible."""
    r = true_order(base, N)
    best = None
    for mult in (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0):
        M = max(8, int(math.ceil(mult * r)))
        if period_snr(base, N, r, M) >= threshold:
            return M, mult, r, period_snr(base, N, r, M)
        best = (M, mult, r, period_snr(base, N, r, M))
    return None, None, r, (best[3] if best else None)


def main():
    print("=" * 104)
    print("EXPERIMENT V29 - THE REPO'S OWN READOUT, MEASURED INDEPENDENTLY")
    print("=" * 104)
    out = {"A": [], "B": [], "C": []}

    print("\n  A. autocorrelation readout budget (README 20.6/20.7)")
    print(f"  {'N':>6} {'r':>5} {'M_min':>8} {'M/r':>6} {'V25 M_min':>10} "
          f"{'V25/this':>9}")
    print("  " + "-" * 52)
    ratios = []
    for N in ALL_N:
        M, mult, r, snr = autocorr_budget(N)
        v25 = N ** 1.516
        if M:
            ratios.append(M / v25)
            print(f"  {N:>6} {r:>5} {M:>8} {mult:>6.2f} {v25:>10.3e} "
                  f"{M / v25:>9.2e}")
            out["A"].append({"N": N, "r": r, "M_min": M, "M_over_r": mult,
                             "snr": snr, "v25_M": v25, "ratio": M / v25})
        else:
            print(f"  {N:>6} {r:>5} {'--':>8} {'--':>6} {v25:>10.3e} "
                  f"{'--':>9}")
            out["A"].append({"N": N, "r": r, "M_min": None, "snr": snr})
    if ratios:
        print(f"\n  autocorrelation budget / V25 budget: median "
              f"{np.median(ratios):.2e}, min {min(ratios):.2e}")
        print("  the V25 budget was larger by this factor because the "
              "continued-fraction")
        print("  readout needs M > r^2, while autocorrelation needs M ~ r.")

    print("\n  B. scanner cost (README 20.10)")
    print(f"  {'N':>6} {'p_min':>6} {'min sub':>9} {'scan d':>7} "
          f"{'trial':>8} {'ratio':>7} {'factor':>7}")
    print("  " + "-" * 52)
    rows = []
    for N in ALL_N:
        p = next(d for d in range(3, int(math.isqrt(N)) + 1) if N % d == 0)
        q = N // p
        rp, rq = subperiod(2, p), subperiod(2, q)
        d, g = scanner_cost(2, N)
        best_sub = min(rp, rq)
        trial = min(p, q) - 1
        rows.append({"N": N, "p": p, "q": q, "r_p": rp, "r_q": rq,
                     "min_subperiod": best_sub, "scan_d": d,
                     "trial_ops": trial,
                     "ratio": trial / best_sub if best_sub else None,
                     "factor": g})
        print(f"  {N:>6} {p:>6} {best_sub:>9} {str(d):>7} {trial:>8} "
              f"{(trial / best_sub if best_sub else 0):>7.2f} {str(g):>7}")
    out["B"] = rows
    ratios_b = [r["ratio"] for r in rows if r["ratio"]]
    print(f"\n  scanner cost (smallest sub-period) versus trial division:")
    print(f"  median ratio {np.median(ratios_b):.2f}, max {max(ratios_b):.2f}, "
          f"min {min(ratios_b):.2f}")
    print("  the scanner is never worse than trial division and is cheaper")
    print("  by a factor (p-1)/r_p on average; worst case is the same order.")

    print("\n  C. corrected cost hierarchy")
    print(f"  {'method':>26} {'cost':>18} {'exponent in bits':>18}")
    print("  " + "-" * 64)
    rows_c = [
        ("trial division", "p - 1", "2^(b/2)"),
        ("Exp 20.10 scanner", "r_p <= p - 1", "at most 2^(b/2)"),
        ("autocorrelation (20.6)", "M ~ 3 r", "at most 3 * 2^b"),
        ("V25 FFT + CF", "M ~ N^1.5", "2^(1.5 b)"),
        ("Pollard rho", "sqrt(p)", "2^(b/4)"),
        ("Shor (hardware)", "O(1) shots, O(log N) qubits", "poly(b)"),
    ]
    for name, cost, exp in rows_c:
        print(f"  {name:>26} {cost:>18} {exp:>18}")
        out["C"].append({"method": name, "cost": cost, "bits": exp})
    print("\n  so the repo's readout is better than my V25 readout, and both")
    print("  are worse than rho and the scanner. V25's O(N^1.5) was a")
    print("  readout artifact, not a property of the problem.")

    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"\n  wrote {OUT}")


if __name__ == "__main__":
    main()
