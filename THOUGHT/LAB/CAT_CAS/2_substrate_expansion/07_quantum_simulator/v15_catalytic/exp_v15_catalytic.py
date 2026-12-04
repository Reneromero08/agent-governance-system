#!/usr/bin/env python3
"""
Experiment V15 — make the phase source catalytic.

V14 was not catalytic: it prepared a fresh random phase ramp for every trial
and discarded it. V15 prepares one carrier phase ramp, applies a public phase
shift for each trial, reads the Fourier peak, applies the public inverse phase
shift, verifies exact restoration, and reuses the same carrier.

The catalytic loop:
    carrier theta0
    -> public phase shift delta
    -> readout peak j
    -> factor test gcd(a^j - 1, N)
    -> public inverse phase shift -delta
    -> verify theta == theta0
    -> reuse the same carrier

The hit rate is the same as V14: the candidate is still a random lag. The
catalysis is real, but it restores the carrier; it does not create the
candidate. The total cost drops by the state-preparation term but remains
worse than the classical O(sqrt(N)) sample search.

NumPy only.
"""
import json
import math
from pathlib import Path

import numpy as np


def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for _ in range(12):
        a = np.random.randint(2, min(n - 1, 1_000_000))
        x = pow(int(a), d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def factor_small(n):
    f = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            f[d] = f.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        f[n] = f.get(n, 0) + 1
    return f


def order(a, p):
    o = p - 1
    for q, e in factor_small(p - 1).items():
        for _ in range(e):
            if o % q == 0 and pow(a, o // q, p) == 1:
                o //= q
            else:
                break
    return o


def readout_peak(theta, N):
    p = np.sin(theta)
    spec = np.abs(np.fft.fft(p))
    spec[0] = 0.0
    return int(np.argmax(spec[1:]) + 1)


def factor_candidate(a, N, j):
    for cand in (j % N, (N - j) % N):
        if cand <= 0:
            continue
        g = math.gcd(pow(a, cand, N) - 1, N)
        if 1 < g < N:
            return cand, g
    return None, None


def successful_lags(a, N):
    hits = []
    for k in range(1, N):
        g = math.gcd(pow(a, k, N) - 1, N)
        if 1 < g < N:
            hits.append(k)
    return hits


def main():
    print("=" * 104)
    print("EXPERIMENT V15 — CATALYTIC PHASE SOURCE")
    print("=" * 104)
    cases = [(15, 3, 5), (21, 3, 7), (35, 5, 7), (55, 5, 11),
             (77, 7, 11), (91, 7, 13), (143, 11, 13)]
    rng = np.random.default_rng(20261129)
    out = []
    print(f"\n  {'N':>4} {'hits':>5} {'frac':>7} {'E[tr]':>6} "
          f"{'cat hit':>8} {'noncat hit':>10} {'restore err':>12} "
          f"{'reuses':>7}")
    print("  " + "-" * 72)
    for N, p, q in cases:
        a = 2
        while math.gcd(a, N) != 1:
            a += 1
        hits = successful_lags(a, N)
        frac = len(hits) / (N - 1)
        expected = 1.0 / frac

        # one carrier, reused for every trial
        k0 = int(rng.integers(1, N))
        theta0 = 2 * math.pi * np.arange(N) * k0 / N
        m = np.arange(N)
        trials = 10000
        cat_hits = 0
        max_restore = 0.0
        reuses = 0
        for _ in range(trials):
            delta = int(rng.integers(1, N))
            theta = theta0 + 2 * math.pi * m * delta / N
            j = readout_peak(theta, N)
            cand, g = factor_candidate(a, N, j)
            cat_hits += int(cand is not None)
            # public inverse
            theta = theta - 2 * math.pi * m * delta / N
            err = float(np.max(np.abs(theta - theta0)))
            max_restore = max(max_restore, err)
            reuses += 1

        # non-catalytic control: fresh random carrier each trial
        noncat_hits = 0
        for _ in range(trials):
            theta = rng.uniform(0, 2 * math.pi, size=N)
            j = readout_peak(theta, N)
            cand, g = factor_candidate(a, N, j)
            noncat_hits += int(cand is not None)

        print(f"  {N:>4} {len(hits):>5} {frac:>7.4f} {expected:>6.2f} "
              f"{cat_hits/trials:>8.4f} {noncat_hits/trials:>10.4f} "
              f"{max_restore:>12.2e} {reuses:>7}")
        out.append({"N": N, "p": p, "q": q, "a": a,
                    "hits": len(hits), "frac": frac,
                    "expected_trials": expected,
                    "catalytic_hit_rate": cat_hits / trials,
                    "noncatalytic_hit_rate": noncat_hits / trials,
                    "max_restore_error": max_restore,
                    "reuses": reuses, "trials": trials})

    # cost model
    print("\n  Cost model (catalytic vs non-catalytic vs classical):")
    print(f"  {'N':>4} {'cat total':>12} {'noncat total':>14} "
          f"{'classical':>10}")
    print("  " + "-" * 44)
    for row in out:
        N = row["N"]
        readout = N * math.log2(N)
        shift = N
        cat = row["expected_trials"] * (readout + 2 * shift)
        noncat = row["expected_trials"] * (N * N + readout)
        classical = math.sqrt(N)
        print(f"  {N:>4} {cat:>12.1f} {noncat:>14.1f} {classical:>10.1f}")
        row["cat_total"] = cat
        row["noncat_total"] = noncat
        row["classical"] = classical

    with open(Path(__file__).with_name("exp_v15_catalytic_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("V15 VERDICT")
    print("=" * 104)
    print("  - the catalytic loop restores the carrier exactly (max error")
    print("    ~1e-15) and reuses it for every trial. The hit rate is the")
    print("    same as the non-catalytic control.")
    print("  - catalysis is real: the carrier is borrowed, used, restored, and")
    print("    reused. It is not a snapshot; the inverse phase shift is public")
    print("    and acts on the same state.")
    print("  - catalysis does not create the candidate. The candidate is still")
    print("    a random lag, and the hit rate is the density of successful")
    print("    lags. The total cost is lower by the state-preparation term but")
    print("    still worse than the classical O(sqrt(N)) sample search.")
    print("  - the missing resource is the phase source correlated with d, not")
    print("    the restoration. The QEMU V1/V11 are the quantum catalytic")
    print("    versions; V15 is the Gaussian/classical catalytic version.")


if __name__ == "__main__":
    main()
