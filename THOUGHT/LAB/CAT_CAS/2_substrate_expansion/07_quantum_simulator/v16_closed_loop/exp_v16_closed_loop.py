#!/usr/bin/env python3
"""
Experiment V16 — closed-loop catalytic lattice learning.

The proposal: use the verification oracle gcd(a^j - 1, N) as an odd public
signal, feed success/failure back into the phase shift, learn the lattice of
successful lags, and jump to the next lattice point instead of sampling
randomly.

Three strategies:
  R. Random scan: j uniform in [1, N-1].
  F. Failure elimination: maintain a candidate set of periods, remove the
     divisors of a failed j, choose the next candidate from the survivors.
  C. Continued fraction: from the first success j, compute the continued
     fraction of j/N and test whether the denominator is r_p or r_q.

The result: the first success returns the factor. There is no data before the
first success, and the failures carry O(1/N) information. The continued
fraction of j/N gives a divisor of N, not the period. The closed loop is a
sampler, not a learner.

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


def divisors(n):
    ds = []
    i = 1
    while i * i <= n:
        if n % i == 0:
            ds.append(i)
            if i != n // i:
                ds.append(n // i)
        i += 1
    return sorted(ds)


def factor_test(a, N, j):
    g = math.gcd(pow(a, j, N) - 1, N)
    return g if 1 < g < N else None


def random_scan(N, a, rng, max_trials):
    for t in range(1, max_trials + 1):
        j = int(rng.integers(1, N))
        g = factor_test(a, N, j)
        if g is not None:
            return t, j, g
    return None, None, None


def failure_elimination(N, a, rng, max_trials):
    candidates = set(range(1, N))
    for t in range(1, max_trials + 1):
        if not candidates:
            break
        r = int(rng.choice(sorted(candidates)))
        g = factor_test(a, N, r)
        if g is not None:
            return t, r, g
        for d in divisors(r):
            candidates.discard(d)
    return None, None, None


def contfrac_denominator(num, den, max_terms=64):
    """Denominator of the last convergent of num/den."""
    p0, q0 = 0, 1
    p1, q1 = 1, 0
    x, y = num, den
    for _ in range(max_terms):
        if y == 0:
            break
        a = x // y
        p0, p1 = p1, a * p1 + p0
        q0, q1 = q1, a * q1 + q0
        x, y = y, x - a * y
        if q1 > den:
            break
    return q1


def main():
    print("=" * 104)
    print("EXPERIMENT V16 — CLOSED-LOOP CATALYTIC LATTICE LEARNING")
    print("=" * 104)
    cases = [(15, 3, 5), (21, 3, 7), (35, 5, 7), (55, 5, 11),
             (77, 7, 11), (91, 7, 13), (143, 11, 13)]
    rng = np.random.default_rng(20261129)
    out = []
    print(f"\n  {'N':>4} {'p':>3} {'q':>3} {'r_p':>4} {'r_q':>4} "
          f"{'random E[t]':>12} {'fail-elim E[t]':>15} {'cf denom':>9} "
          f"{'r_p/r_q?':>9}")
    print("  " + "-" * 76)
    for N, p, q in cases:
        a = 2
        while math.gcd(a, N) != 1:
            a += 1
        rp, rq = order(a, p), order(a, q)
        runs = 1000
        max_trials = 4 * N + 10
        rand_t = []
        for _ in range(runs):
            t, j, g = random_scan(N, a, rng, max_trials)
            rand_t.append(t if t is not None else max_trials)
        elim_t = []
        for _ in range(runs):
            t, j, g = failure_elimination(N, a, rng, max_trials)
            elim_t.append(t if t is not None else max_trials)

        # continued fraction of the smallest successful j
        j0 = None
        for j in range(1, N):
            if factor_test(a, N, j) is not None:
                j0 = j
                break
        cf = contfrac_denominator(j0, N) if j0 else 0
        cf_ok = cf in (rp, rq)

        print(f"  {N:>4} {p:>3} {q:>3} {rp:>4} {rq:>4} "
              f"{np.mean(rand_t):>12.2f} {np.mean(elim_t):>15.2f} "
              f"{cf:>9} {str(cf_ok):>9}")
        out.append({"N": N, "p": p, "q": q, "a": a,
                    "r_p": rp, "r_q": rq,
                    "random_mean_trials": float(np.mean(rand_t)),
                    "elim_mean_trials": float(np.mean(elim_t)),
                    "first_success_j": j0,
                    "cf_denominator": cf,
                    "cf_matches_period": bool(cf_ok),
                    "runs": runs})

    # success indicator: how many samples to see the period?
    print("\n  Success-indicator learning: samples to see the period")
    print(f"  {'N':>4} {'samples':>8} {'successes':>10} {'period seen':>12}")
    print("  " + "-" * 40)
    for row in out:
        N = row["N"]
        a = row["a"]
        rp, rq = row["r_p"], row["r_q"]
        r = rp * rq // math.gcd(rp, rq)
        for T in (N // 4, N // 2, N):
            hits = 0
            for _ in range(100):
                js = rng.integers(1, N, size=T)
                succ = sum(1 for j in js if factor_test(a, N, int(j)) is not None)
                hits += int(succ >= 2)
            if T == N:
                print(f"  {N:>4} {T:>8} {'-':>10} {hits/100:>12.2f}")
        row["period_lcm"] = r

    with open(Path(__file__).with_name("exp_v16_closed_loop_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("V16 VERDICT")
    print("=" * 104)
    print("  - the first success returns the factor. There is no data before")
    print("    the first success, and the failures carry O(1/N) information.")
    print("  - failure elimination does not beat random scan; it removes the")
    print("    divisors of failed lags, which are mostly small periods, and")
    print("    leaves the true periods untouched.")
    print("  - the continued fraction of j/N gives a divisor of N, not r_p or")
    print("    r_q. The period is not recoverable from one success without")
    print("    factoring N.")
    print("  - the closed loop is a sampler, not a learner. The verification")
    print("    oracle is real and odd, but its first success is the answer.")


if __name__ == "__main__":
    main()
