#!/usr/bin/env python3
"""
Experiment A (expanded) — nonlinear maps whose fixed point is the factor.

A1. The 49_14 hidden-phase clock: f(x)=x if verify(x) else x+1.
A2. The gcd map: verify(x) = 1 < gcd(a^x-1,N) < N. First accept = min(r_p,r_q).
A3. Natural contraction candidates:
      Newton for sqrt(N)      -> converges to sqrt(N), not a factor
      Fermat                  -> steps = (p+q)/2 - ceil(sqrt(N))
      x -> x^2 mod N          -> periodic, not a contraction
      x -> (x + N/x)/2        -> same fixed point as Newton
A4. A fixed-point search built only from the public verifier: count how many
    candidate evaluations are needed to find the unique accept.

The point: every map whose unique stable fixed point is the factor gets there
by evaluating a verifier whose peak is the answer. The iteration count is the
search. The "CTC" version replaces the search with an oracle; it does not
produce a classical poly(log N) iteration.
"""
import json
import math
import random
import time
from math import gcd
from pathlib import Path

import numpy as np

random.seed(20261128)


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
        a = random.randrange(2, min(n - 1, 1_000_000))
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def semiprime(bits):
    while True:
        p = random.getrandbits(bits // 2) | (1 << (bits // 2 - 1)) | 1
        if is_prime(p):
            break
    while True:
        q = random.getrandbits(bits // 2) | (1 << (bits // 2 - 1)) | 1
        if is_prime(q) and q != p:
            break
    return p * q, p, q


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


# ---------------------------------------------------------------------------
# A1: 49_14 clock
# ---------------------------------------------------------------------------
def coset_samples(N, d, M, rng):
    k = rng.integers(0, N, size=M)
    p = (1 + np.cos(2 * np.pi * k * d / N)) / 2
    b = np.where(rng.random(M) < p, 1.0, -1.0)
    return k, b


def make_score(k, b, N):
    def S(x):
        return float(np.dot(b, np.cos(2 * np.pi * k * x / N)))
    return S


def run_a1():
    print("=" * 104)
    print("A1. 49_14 CLOCK — f(x)=x if S(x)>M/4 else x+1")
    print("=" * 104)
    print(f"  {'n':>3} {'N':>8} {'M':>6} {'clock_steps':>12} {'steps/N':>8} "
          f"{'local_max':>10} {'ascent_ok':>10}")
    print("  " + "-" * 72)
    rows = []
    rng = np.random.default_rng(514)
    for n in (8, 10, 12, 14, 16):
        N = 1 << n
        M = max(4 * int(math.ceil(math.sqrt(N))), 48 * n)
        trials = 12
        clock_steps, local_maxima, ascent_ok = [], [], 0
        for _ in range(trials):
            d = int(rng.integers(1, N))
            target = min(d % N, (N - d) % N)
            k, b = coset_samples(N, d, M, rng)
            S = make_score(k, b, N)
            x = 1
            for step in range(N):
                if S(x) > M / 4.0:
                    break
                x = (x + 1) % N
            clock_steps.append(step)
            vals = np.cos(2 * np.pi * np.outer(k, np.arange(N)) / N).T @ b
            left, right = np.roll(vals, 1), np.roll(vals, -1)
            lm = int(np.sum((vals > left) & (vals >= right)))
            local_maxima.append(lm)
            # local ascent from 8 random starts
            best = None
            for _s in range(8):
                x0 = int(rng.integers(0, N))
                xx = x0
                for st in range(N):
                    l, r = (xx - 1) % N, (xx + 1) % N
                    if vals[l] > vals[xx] and vals[l] >= vals[r]:
                        xx = l
                    elif vals[r] > vals[xx]:
                        xx = r
                    else:
                        break
                if best is None or vals[xx] > vals[best]:
                    best = xx
            ascent_ok += int(abs(best - target) <= 1)
        med = float(np.median(clock_steps))
        print(f"  {n:>3} {N:>8,} {M:>6} {med:>12.0f} {med/N:>8.3f} "
              f"{np.median(local_maxima):>10.0f} {ascent_ok}/{trials:<8}")
        rows.append({"n": n, "N": N, "M": M, "clock_steps": med,
                     "clock_frac": med / N, "local_max": float(np.median(local_maxima)),
                     "ascent_ok": ascent_ok, "trials": trials})
    return rows


# ---------------------------------------------------------------------------
# A2: gcd map, 20 instances per size
# ---------------------------------------------------------------------------
def run_a2():
    print("\n" + "=" * 104)
    print("A2. GCD MAP — first x with 1<gcd(a^x-1,N)<N; 20 semiprimes per size")
    print("=" * 104)
    print(f"  {'bits':>5} {'median min_r':>13} {'max min_r':>11} {'med/sqrtN':>10} "
          f"{'max/sqrtN':>10} {'med steps':>10}")
    print("  " + "-" * 68)
    rows = []
    for bits in (20, 24, 28, 32, 36, 40):
        random.seed(bits)
        mins, steps = [], []
        for _ in range(20):
            N, p, q = semiprime(bits)
            a = 2
            while gcd(a, N) != 1:
                a += 1
            rp, rq = order(a, p), order(a, q)
            mr = min(rp, rq)
            mins.append(mr)
            # the map's first accept is exactly min(r_p, r_q)
            steps.append(mr)
        med = float(np.median(mins))
        mx = float(np.max(mins))
        sn = math.sqrt(2 ** bits)
        print(f"  {bits:>5} {med:>13,.0f} {mx:>11,.0f} {med/sn:>10.3f} "
              f"{mx/sn:>10.3f} {float(np.median(steps)):>10,.0f}")
        rows.append({"bits": bits, "median_min_r": med, "max_min_r": mx,
                     "median_over_sqrtN": med / sn, "max_over_sqrtN": mx / sn,
                     "median_steps": float(np.median(steps))})
    return rows


# ---------------------------------------------------------------------------
# A3: natural contraction candidates
# ---------------------------------------------------------------------------
def newton_sqrt(N, max_iter=200):
    x = float(N)
    for i in range(max_iter):
        xn = 0.5 * (x + N / x)
        if abs(xn - x) < 1e-12:
            return xn, i + 1
        x = xn
    return x, max_iter


def fermat(N, cap=5_000_000):
    a = math.isqrt(N)
    if a * a < N:
        a += 1
    for i in range(cap):
        b2 = a * a - N
        b = math.isqrt(b2)
        if b * b == b2:
            return a - b, i + 1
        a += 1
    return None, cap


def run_a3():
    print("\n" + "=" * 104)
    print("A3. NATURAL CONTRACTION CANDIDATES — do they converge to a factor?")
    print("=" * 104)
    print(f"  {'bits':>5} {'N':>12} {'newton_iters':>12} {'newton_limit':>13} "
          f"{'fermat_iters':>12} {'fermat_factor?':>14}")
    print("  " + "-" * 76)
    rows = []
    for bits in (20, 24, 28, 32, 36, 40, 44, 48):
        random.seed(1000 + bits)
        N, p, q = semiprime(bits)
        lim, it = newton_sqrt(N)
        fac, fit = fermat(N)
        ok = fac is not None and 1 < fac < N and N % fac == 0
        print(f"  {bits:>5} {N:>12,} {it:>12} {lim:>13.2f} "
              f"{fit:>12,} {str(ok):>14}")
        rows.append({"bits": bits, "N": N, "newton_iters": it,
                     "newton_limit": lim, "fermat_iters": fit,
                     "fermat_factor": bool(ok)})

    # Fermat worst case: p near 2^(bits/2), q near 2^(bits/2-1).
    print("\n  Fermat worst case (p and q at opposite ends of the half-range):")
    print(f"  {'bits':>5} {'fermat_iters':>12} {'iters/sqrtN':>12} {'factor?':>8}")
    print("  " + "-" * 44)
    worst = []
    for bits in (20, 24, 28, 32, 36, 40):
        random.seed(2000 + bits)
        lo = 1 << (bits // 2 - 1)
        hi = 1 << (bits // 2)
        q = lo + 1
        while not is_prime(q):
            q += 2
        p = hi - 1
        while not is_prime(p):
            p -= 2
        N = p * q
        fac, fit = fermat(N)
        ok = fac is not None and 1 < fac < N and N % fac == 0
        print(f"  {bits:>5} {fit:>12,} {fit/math.sqrt(N):>12.3f} {str(ok):>8}")
        worst.append({"bits": bits, "fermat_iters": fit,
                      "iters_over_sqrtN": fit / math.sqrt(N),
                      "fermat_factor": bool(ok)})
    return {"random": rows, "worst": worst}


# ---------------------------------------------------------------------------
# A4: verifier evaluations to find the unique accept
# ---------------------------------------------------------------------------
def run_a4():
    print("\n" + "=" * 104)
    print("A4. SCAN COST OF THE 49_14 VERIFIER (public data only)")
    print("=" * 104)
    print(f"  {'n':>3} {'N':>8} {'M':>6} {'scan_median':>11} {'scan/N':>8} "
          f"{'S(d)/M':>8} {'S(N-d)/M':>9} {'S(rand)/M':>10}")
    print("  " + "-" * 72)
    rows = []
    rng = np.random.default_rng(991)
    for n in (8, 10, 12, 14, 16):
        N = 1 << n
        M = max(4 * int(math.ceil(math.sqrt(N))), 48 * n)
        scans, sd, snd, sr = [], [], [], []
        for _ in range(10):
            d = int(rng.integers(1, N))
            k, b = coset_samples(N, d, M, rng)
            S = make_score(k, b, N)
            scans.append(min(d % N, (N - d) % N))
            sd.append(S(d) / M)
            snd.append(S((N - d) % N) / M)
            sr.append(S(int(rng.integers(0, N))) / M)
        print(f"  {n:>3} {N:>8,} {M:>6} {np.median(scans):>11.0f} "
              f"{np.median(scans)/N:>8.3f} {np.median(sd):>8.3f} "
              f"{np.median(snd):>9.3f} {np.median(sr):>10.3f}")
        rows.append({"n": n, "N": N, "M": M,
                     "scan_median": float(np.median(scans)),
                     "scan_frac": float(np.median(scans)) / N,
                     "S_d": float(np.median(sd)),
                     "S_Nd": float(np.median(snd)),
                     "S_rand": float(np.median(sr))})
    return rows


def main():
    t0 = time.perf_counter()
    a1 = run_a1()
    a2 = run_a2()
    a3 = run_a3()
    a4 = run_a4()
    out = {"a1": a1, "a2": a2, "a3": a3, "a4": a4,
           "elapsed_s": time.perf_counter() - t0}
    with open(Path(__file__).with_name("exp_a_maps_results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"\n  total {out['elapsed_s']:.1f}s")
    print("\n  A verdict:")
    print("  - the only map with the factor as its unique fixed point is the")
    print("    verifier map; its forward iteration is the search (O(N) for the")
    print("    49_14 clock, O(min(r_p,r_q)) ~ O(sqrt N) for the gcd map).")
    print("  - Newton converges to sqrt(N), which does not factor a semiprime;")
    print("    Fermat is fast only when p and q are close, and its step count is")
    print("    (p+q)/2 - ceil(sqrt N), not poly(log N) in the worst case.")
    print("  - a CTC oracle returns the fixed point in one step. That is the")
    print("    externalized resource; it is not a classical iteration.")


if __name__ == "__main__":
    main()
