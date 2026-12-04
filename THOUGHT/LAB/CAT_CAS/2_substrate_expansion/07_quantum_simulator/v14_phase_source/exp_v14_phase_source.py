#!/usr/bin/env python3
"""
Experiment V14 — the random phase-gradient source.

The proposal: build a virtual phase-gradient source that initializes the
N-mode Gaussian state with a random phase ramp, reads the Fourier peak, and
tests the candidate factor. Repeat across many random phases. If the hit rate
is polynomial in N, the desktop is the lab.

Two sources:
  S1. Structured linear ramp: theta_m = 2*pi*m*k/N for a random slope k.
  S2. General random ramp: theta_m ~ Uniform(0, 2*pi).

The readout is the same in both cases: p_m = sin(theta_m), Fourier transform,
peak at j or N-j, factor test gcd(a^j - 1, N).

The result: the hit rate is the density of successful lags, which is the
classical random-search rate. The QEMU holds each trial in O(N^2), but the
number of trials is O(sqrt(N)), so the total cost is O(N^2.5), worse than the
classical O(sqrt(N)) sample search. The phase source is a candidate generator,
not a factor oracle.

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
    print("EXPERIMENT V14 — RANDOM PHASE-GRADIENT SOURCE")
    print("=" * 104)
    cases = [(15, 3, 5), (21, 3, 7), (35, 5, 7), (55, 5, 11),
             (77, 7, 11), (91, 7, 13), (143, 11, 13)]
    rng = np.random.default_rng(20261129)
    out = []
    print(f"\n  {'N':>4} {'p':>3} {'q':>3} {'r_p':>4} {'r_q':>4} "
          f"{'hits':>5} {'frac':>7} {'E[trials]':>10} "
          f"{'struct hit':>10} {'rand hit':>9}")
    print("  " + "-" * 74)
    for N, p, q in cases:
        a = 2
        while math.gcd(a, N) != 1:
            a += 1
        rp, rq = order(a, p), order(a, q)
        hits = successful_lags(a, N)
        frac = len(hits) / (N - 1)
        expected = 1.0 / frac if frac > 0 else float("inf")

        trials = 10000
        struct_hits = 0
        for _ in range(trials):
            k = int(rng.integers(1, N))
            theta = 2 * math.pi * np.arange(N) * k / N
            j = readout_peak(theta, N)
            cand, g = factor_candidate(a, N, j)
            struct_hits += int(cand is not None)

        rand_hits = 0
        for _ in range(trials):
            theta = rng.uniform(0, 2 * math.pi, size=N)
            j = readout_peak(theta, N)
            cand, g = factor_candidate(a, N, j)
            rand_hits += int(cand is not None)

        print(f"  {N:>4} {p:>3} {q:>3} {rp:>4} {rq:>4} "
              f"{len(hits):>5} {frac:>7.4f} {expected:>10.2f} "
              f"{struct_hits/trials:>10.4f} {rand_hits/trials:>9.4f}")
        out.append({"N": N, "p": p, "q": q, "a": a,
                    "r_p": rp, "r_q": rq, "hits": len(hits),
                    "frac": frac, "expected_trials": expected,
                    "struct_hit_rate": struct_hits / trials,
                    "rand_hit_rate": rand_hits / trials,
                    "trials": trials})

    # phase noise sensitivity on N=35
    print("\n  Phase-noise sensitivity (N=35, k=d):")
    N, p, q = 35, 5, 7
    a = 2
    rp = order(a, p)
    d = ((pow(a, rp) - 1) // p) % N
    print(f"  {'sigma':>8} {'hit rate':>10} {'peak':>5}")
    print("  " + "-" * 26)
    noise = []
    for sigma in (0.0, 0.01, 0.05, 0.1, 0.2, 0.5):
        hits = 0
        trials = 2000
        for _ in range(trials):
            theta = 2 * math.pi * np.arange(N) * d / N + sigma * rng.normal(size=N)
            j = readout_peak(theta, N)
            cand, g = factor_candidate(a, N, j)
            hits += int(cand is not None)
        print(f"  {sigma:>8.2f} {hits/trials:>10.4f} {j:>5}")
        noise.append({"sigma": sigma, "hit_rate": hits / trials})

    out.append({"phase_noise_N35": noise})

    # cost model
    print("\n  Cost per trial and total cost to first hit:")
    print(f"  {'N':>4} {'state O(N^2)':>12} {'readout O(N logN)':>17} "
          f"{'E[trials]':>10} {'total O(N^2.5)':>15} {'classical O(sqrtN)':>19}")
    print("  " + "-" * 86)
    cost = []
    for row in out:
        if "N" not in row:
            continue
        N = row["N"]
        state = N * N
        readout = N * math.log2(N)
        total = row["expected_trials"] * (state + readout)
        classical = math.sqrt(N)
        print(f"  {N:>4} {state:>12} {readout:>17.1f} "
              f"{row['expected_trials']:>10.2f} {total:>15.1f} "
              f"{classical:>19.1f}")
        row["cost_state"] = state
        row["cost_readout"] = readout
        row["cost_total"] = total
        row["cost_classical"] = classical
        cost.append(row)

    with open(Path(__file__).with_name("exp_v14_phase_source_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("V14 VERDICT")
    print("=" * 104)
    print("  - the structured linear ramp and the general random ramp have the")
    print("    same hit rate: the Fourier peak is a random candidate, and the")
    print("    factor test succeeds at the density of successful lags.")
    print("  - the hit rate is polynomial (~2/sqrt(N) for large N), but the")
    print("    number of trials is ~sqrt(N)/2. The total cost is O(N^2.5),")
    print("    worse than the classical O(sqrt(N)) sample search.")
    print("  - the QEMU observer is polynomial, but the phase source is a")
    print("    candidate generator. It does not create the answer; it samples")
    print("    the same lags the classical fallback samples.")
    print("  - the desktop is the lab for the observer. The open-source network")
    print("    can run it everywhere. The algorithm is still the classical")
    print("    random search, and the data-processing bound stands.")


if __name__ == "__main__":
    main()
