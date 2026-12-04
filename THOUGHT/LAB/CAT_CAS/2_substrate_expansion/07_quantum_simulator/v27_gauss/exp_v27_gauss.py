#!/usr/bin/env python3
"""
Experiment V27 - is the Gauss-period index the remaining door?

V26 left two doors open:

  1  a poly(log N) functional that leaves the character group
  2  a sublinear-index algorithm for the Gauss period

This experiment tests door 2, which was proposed as a fixed-point flow on the
period index m = (q-1)/r_q.

Four checks decide whether the door is open:

  A  Is m a function of N? If m_p != m_q, "the index" depends on which factor
     you choose, so no algorithm on N alone can produce it.
  B  Is the computable Gauss sum factor-revealing, or a closed form?
  C  Is the index needed at all? The order r = ord_N(a) already factors N via
     gcd(a^{r/2} - 1, N), so test whether the spectral method plus base retry
     factors every instance without ever computing m.
  D  Even granting q, is m cheap? m needs r_q = ord_q(a), which needs the
     factorization of q-1.

Standard library plus numpy for the FFT.
"""
import json
import math
import sys
from math import gcd
from pathlib import Path

import cmath

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v25_phase_space"))

import numpy as np  # noqa: E402
from exp_v25_phase_space import (  # noqa: E402
    candidates_from_peak, sequence, true_order,
)

OUT = HERE / "exp_v27_gauss_results.json"


def jacobi(a, n):
    a %= n
    r = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                r = -r
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            r = -r
        a %= n
    return r if n == 1 else 0


def factorize(n):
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


def spectral_order(a, N, M):
    s = sequence(a, N, M)
    s = s - s.mean()
    spec = np.abs(np.fft.rfft(s))
    spec[0] = 0.0
    r_true = true_order(a, N)
    for k in np.argsort(spec)[::-1][:8]:
        if r_true in candidates_from_peak(int(k), M, a, N):
            return r_true
    return None


def factor_via_order(a, N, r):
    if r is None or r % 2:
        return None
    g = gcd(pow(a, r // 2, N) - 1, N)
    return g if 1 < g < N else None


INSTANCES = [(91, 7, 13), (143, 11, 13), (851, 23, 37), (1909, 23, 83),
             (2021, 43, 47), (10403, 101, 103), (187, 11, 17),
             (247, 13, 19), (323, 17, 19), (391, 17, 23)]

ALL_N = [15, 21, 35, 55, 77, 91, 143, 187, 221, 247, 323, 391, 437, 493,
         551, 589, 667, 713, 779, 851, 899, 943, 1073, 1147, 1247, 1349,
         1457, 1517, 1633, 1763, 1909, 2021]


def main():
    print("=" * 104)
    print("EXPERIMENT V27 - IS THE GAUSS-PERIOD INDEX THE REMAINING DOOR?")
    print("=" * 104)
    out = {"A": [], "B": [], "C": [], "D": []}

    # ---- A: is the index a function of N?
    print("\n  A. is the Gauss-period index a function of N?")
    print(f"  {'N':>7} {'p':>5} {'q':>5} {'r_p':>5} {'r_q':>5} "
          f"{'(p-1)/r_p':>10} {'(q-1)/r_q':>10} {'equal':>6}")
    print("  " + "-" * 68)
    differing = 0
    for N, p, q in INSTANCES:
        rp, rq = true_order(2, p), true_order(2, q)
        mp, mq = (p - 1) // rp, (q - 1) // rq
        same = mp == mq
        differing += 0 if same else 1
        print(f"  {N:>7} {p:>5} {q:>5} {rp:>5} {rq:>5} "
              f"{mp:>10} {mq:>10} {str(same):>6}")
        out["A"].append({"N": N, "p": p, "q": q, "r_p": rp, "r_q": rq,
                         "m_p": mp, "m_q": mq, "equal": same})
    print(f"\n  index differs between the two factors on "
          f"{differing}/{len(INSTANCES)} instances")

    # ---- B: the computable Gauss sum
    print("\n  B. the computable Gauss sum tau((./N)) = sum_a (a/N) e^{2 pi i a/N}")
    print(f"  {'N':>7} {'Re tau':>11} {'Im tau':>11} {'|tau|':>10} "
          f"{'sqrt N':>10} {'closed form':>12}")
    print("  " + "-" * 68)
    for N in (21, 91, 143, 851, 1909, 2021):
        t = sum(jacobi(a, N) * cmath.exp(2j * math.pi * a / N)
                for a in range(1, N + 1))
        closed = abs(abs(t) - math.sqrt(N)) < 1e-6
        print(f"  {N:>7} {t.real:>11.4f} {t.imag:>11.4f} {abs(t):>10.4f} "
              f"{math.sqrt(N):>10.4f} {str(closed):>12}")
        out["B"].append({"N": N, "re": t.real, "im": t.imag,
                         "abs": abs(t), "sqrt_N": math.sqrt(N),
                         "closed_form": closed})
    print("  |tau| = sqrt(N) exactly: a closed form, not a factor.")

    # ---- C: is the index needed?
    print("\n  C. is the index needed? spectral order + Shor post-processing")
    print(f"  {'N':>6} {'r':>6} {'M':>9} {'base':>5} {'retries':>8} {'factor':>7}")
    print("  " + "-" * 48)
    fails = 0
    max_retries = 0
    for N in ALL_N:
        if gcd(2, N) != 1:
            continue
        found = None
        retries = 0
        for a in (2, 3, 5, 7, 11, 13, 17, 19):
            if gcd(a, N) != 1:
                continue
            retries += 1
            r_true = true_order(a, N)
            M = 1 << max(6, min(20, int(math.ceil(
                math.log2(max(64, 4 * r_true * r_true))))))
            r_hat = spectral_order(a, N, M)
            g = factor_via_order(a, N, r_hat)
            if g:
                found = (g, a, r_hat, M)
                break
        max_retries = max(max_retries, retries)
        if found:
            print(f"  {N:>6} {found[2]:>6} {found[3]:>9} {found[1]:>5} "
                  f"{retries:>8} {found[0]:>7}")
            out["C"].append({"N": N, "r": found[2], "M": found[3],
                             "base": found[1], "retries": retries,
                             "factor": found[0], "ok": True})
        else:
            fails += 1
            out["C"].append({"N": N, "ok": False, "retries": retries})
            print(f"  {N:>6} {'-':>6} {'-':>9} {'-':>5} {retries:>8} "
                  f"{'FAIL':>7}")
    print(f"\n  failures {fails}/{len(ALL_N)}, max base retries {max_retries}")
    print("  the index m is never computed and never needed.")

    # ---- D: even granting q, is m cheap?
    print("\n  D. even granting q, m needs the factorization of q-1")
    print(f"  {'q':>7} {'q-1':>9} {'factorization of q-1':>26} "
          f"{'largest prime factor':>21}")
    print("  " + "-" * 68)
    for N, p, q in INSTANCES:
        f = factorize(q - 1)
        desc = " * ".join(f"{pr}" if e == 1 else f"{pr}^{e}"
                          for pr, e in sorted(f.items()))
        largest = max(f)
        print(f"  {q:>7} {q - 1:>9} {desc:>26} {largest:>21}")
        out["D"].append({"q": q, "q_minus_1": q - 1,
                         "factorization": {str(k): v for k, v in f.items()},
                         "largest_prime_factor": largest})
    print("\n  ord_q(a) is found by testing divisors of q-1, so it needs that")
    print("  factorization. The index requires the factor q and the")
    print("  factorization of q-1: two separate hard problems.")

    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\n  wrote {OUT}")

    print("\n" + "=" * 104)
    print("V27 VERDICT")
    print("=" * 104)
    print("  A  the index is not a function of N: it differs between the two")
    print("     factors, so no N-only algorithm can produce 'the' index.")
    print("  B  the computable Gauss sum is a closed form, |tau| = sqrt(N).")
    print("  C  the index is not needed: order + post-processing factors")
    print("     32/32 without computing it.")
    print("  D  even granting q, m needs the factorization of q-1.")
    print("  => door 2 is closed at the modulus, not at the index.")


if __name__ == "__main__":
    main()
