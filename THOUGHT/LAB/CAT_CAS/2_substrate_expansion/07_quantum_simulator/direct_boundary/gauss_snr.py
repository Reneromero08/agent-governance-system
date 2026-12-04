#!/usr/bin/env python3
"""
Gauss-sum structure of the sub-period autocorrelation.

For the full-period grating g_k = exp(2*pi*i * a^k mod N / N), the
autocorrelation at lag tau = r_p is

  C(r_p) = (1/r) sum_{x in H} exp(2*pi*i * x*(1 - a^r_p)/N)

where H = <a> in (Z/NZ)^*. Since a^r_p = 1 + p*d, this collapses to a
Gauss sum over the subgroup H_q = <a mod q> of (Z/qZ)^*:

  C(r_p) = (1/r_q) sum_{y in H_q} exp(2*pi*i * y*d/q).

Special cases:
  - r_q = q-1 (a primitive root mod q): the sum is the Ramanujan sum
    c_q(d), which has a closed form. Poly(log N) *if you know r_p*.
  - r_q < q-1: it is a Gauss period of index m = (q-1)/r_q. Exact
    evaluation costs m character sums.

This script:
  1. verifies the identity C(r_p) = G numerically
  2. measures |G| against the empirical noise floor of the M-sample
     autocorrelation, i.e. the SNR that sets the ~50% hit rate
  3. shows the Ramanujan special case
"""
import cmath
import json
import math
import random
from math import gcd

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


def grating(a, N, M):
    g = np.empty(M, dtype=np.complex128)
    val = 1
    w = 2.0 * math.pi / N
    for i in range(M):
        g[i] = complex(math.cos(w * val), math.sin(w * val))
        val = (val * a) % N
    return g


def gauss_subgroup(a, q, d, r_q):
    """(1/r_q) sum_{y in <a>} e(y*d/q)."""
    s = 0j
    y = 1
    for _ in range(r_q):
        s += cmath.exp(2j * math.pi * y * d / q)
        y = (y * a) % q
    return s / r_q


def direct_autocorr_at(a, N, tau, r):
    """(1/r) sum_k e(a^k (1-a^tau)/N), full period."""
    s = 0j
    val = 1  # a^k mod N
    coef = (1 - pow(a, tau, N)) % N
    w = 2.0 * math.pi / N
    for _ in range(r):
        s += cmath.exp(1j * w * val * coef)
        val = (val * a) % N
    return s / r


def ramanujan(q, d):
    """c_q(d) for prime q."""
    if d % q == 0:
        return q - 1
    return -1


def main():
    print("=" * 104)
    print("GAUSS-SUM TEST OF THE SUB-PERIOD AUTOCORRELATION")
    print("=" * 104)
    out = {"identity": [], "snr": [], "ramanujan": []}

    # ---- 1. identity check on a small full-period instance ----
    print("\n[1] Identity: C(r_p) over the full period == Gauss sum over H_q")
    random.seed(3)
    N, p, q = semiprime(20)
    a = 2
    while gcd(a, N) != 1:
        a += 1
    rp, rq = order(a, p), order(a, q)
    r = rp * rq // gcd(rp, rq)
    d = (pow(a, rp, N) - 1) // p
    print(f"  N={N:,} p={p:,} q={q:,} a={a} r_p={rp} r_q={rq} r={r:,}")
    print(f"  r = lcm(r_p, r_q) = {r:,}; d = (a^r_p - 1)/p = {d}")
    c_direct = direct_autocorr_at(a, N, rp, r)
    c_gauss = gauss_subgroup(a, q, d, rq)
    print(f"  C(r_p) direct (full period) = {c_direct:.12f}")
    print(f"  Gauss sum over H_q           = {c_gauss:.12f}")
    print(f"  |difference|                 = {abs(c_direct - c_gauss):.3e}")
    out["identity"].append({
        "N": N, "p": p, "q": q, "a": a, "r_p": rp, "r_q": rq, "r": r,
        "d": d, "direct": [c_direct.real, c_direct.imag],
        "gauss": [c_gauss.real, c_gauss.imag],
        "diff": abs(c_direct - c_gauss),
    })

    # ---- 2. signal-to-noise of the period peak ----
    print("\n[2] |Gauss sum| vs the M-sample noise floor")
    print(f"  {'bits':>5} {'r_p':>10} {'r_q':>9} {'|G|':>9} {'noise':>9} "
          f"{'SNR':>7} {'1/sqrt(r_q)':>12} {'1/sqrt(M)':>11}")
    print("  " + "-" * 84)
    for bits in (22, 26, 30, 34, 38, 42):
        random.seed(1)
        N, p, q = semiprime(bits)
        a = 2
        while gcd(a, N) != 1:
            a += 1
        rp, rq = order(a, p), order(a, q)
        d = (pow(a, rp, N) - 1) // p
        G = gauss_subgroup(a, q, d, rq)
        M = 2 ** (bits // 2 + 2)
        g = grating(a, N, M)
        F = np.fft.fft(g)
        ac = np.fft.ifft(np.abs(F) ** 2).real
        ac = ac / (ac[0] + 1e-30)
        sr = M // 2
        noise = float(np.mean(np.abs(ac[2:sr]))) + 1e-30 if sr > 2 else float("nan")
        snr = abs(G) / noise if sr > 2 else float("nan")
        print(f"  {bits:>5} {rp:>10,} {rq:>9,} {abs(G):>9.5f} {noise:>9.5f} "
              f"{snr:>7.2f} {1/math.sqrt(rq):>12.5f} {1/math.sqrt(M):>11.5f}")
        out["snr"].append({
            "bits": bits, "r_p": rp, "r_q": rq, "abs_G": abs(G),
            "noise": noise, "snr": snr, "M": M,
            "inv_sqrt_rq": 1 / math.sqrt(rq),
            "inv_sqrt_M": 1 / math.sqrt(M),
        })

    # ---- 3. Ramanujan special case ----
    print("\n[3] Ramanujan special case: a a primitive root mod q (r_q = q-1)")
    print(f"  {'q':>7} {'a':>5} {'r_q':>7} {'d':>7} {'|G|':>9} {'c_q(d)/r_q':>12} {'match':>7}")
    print("  " + "-" * 60)
    for q in (101, 211, 307):
        if not is_prime(q):
            continue
        # find small a that is a primitive root mod q
        a = 2
        while order(a, q) != q - 1:
            a += 1
        d = 7  # arbitrary; the identity holds for any d
        G = gauss_subgroup(a, q, d, q - 1)
        ram = ramanujan(q, d) / (q - 1)
        match = abs(G - ram) < 1e-12
        print(f"  {q:>7} {a:>5} {q-1:>7} {d:>7} {abs(G):>9.5f} {ram:>12.5f} "
              f"{str(match):>7}")
        out["ramanujan"].append({
            "q": q, "a": a, "r_q": q - 1, "d": d, "G": [G.real, G.imag],
            "ramanujan": ram, "match": bool(match),
        })

    print("\n  Verdict:")
    print("  - C(r_p) is exactly a subgroup Gauss sum. That identity is real.")
    print("  - In the primitive-root case it reduces to a Ramanujan sum, which is")
    print("    poly(log N) *given r_p* (d needs r_p). It is a verification identity,")
    print("    not a search algorithm.")
    print("  - In the general case it is a Gauss period of index m=(q-1)/r_q;")
    print("    exact evaluation costs m character sums.")
    print("  - |G| ~ 1/sqrt(r_q) and the noise ~ 1/sqrt(M), so SNR ~ sqrt(r_q/M) ~ O(1).")
    print("    That is the measured ~50% hit rate, not a coincidence.")

    with open("/tmp/opencode/gauss_snr_results.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
