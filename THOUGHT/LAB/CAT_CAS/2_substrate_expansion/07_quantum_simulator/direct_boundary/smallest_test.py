#!/usr/bin/env python3
"""
Smallest falsifiable .holo instance.

The 20.11 observation matrix needs M > L, with L = 2048 fixed. Since
M = 2^(bits//2 + 2), the .holo route is undefined below ~20 bits.
This script finds the exact boundary and records what the eigenvector
route does there, plus the dominant frequency of the top eigenvector.
"""
import json
import math
import random
from math import gcd

import numpy as np

random.seed(20261128)
L = 2048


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
        ang = w * val
        g[i] = complex(math.cos(ang), math.sin(ang))
        val = (val * a) % N
    return g


def top_evecs(g, stride):
    M = len(g)
    n = min(4096, (M - L) // stride)
    if n < 2:
        return None, n
    obs = np.empty((n, L), dtype=np.complex128)
    for i in range(n):
        obs[i] = g[i * stride:i * stride + L]
    X = obs - obs.mean(axis=0, keepdims=True)
    _, _, Vh = np.linalg.svd(X, full_matrices=False)
    return Vh[:8].conj().T, n


def try_factor(a, tau, N):
    if tau < 2:
        return None
    for cand in (tau, tau // 2 if tau % 2 == 0 else None):
        if cand and cand > 1:
            g = gcd(pow(a, cand, N) - 1, N)
            if 1 < g < N:
                return g, N // g
    g = gcd(pow(a, tau, N) + 1, N)
    if 1 < g < N:
        return g, N // g
    return None


def evec_period(evecs, a, N):
    for i in range(evecs.shape[1]):
        e = evecs[:, i]
        eac = np.fft.ifft(np.abs(np.fft.fft(e, n=2 * L)) ** 2).real[:L // 2]
        eac = eac / (eac[0] + 1e-30)
        idx = np.argsort(np.abs(eac[2:]))[-4:] + 2
        for tau in idx:
            tau = int(tau)
            f = try_factor(a, tau, N)
            if f:
                return f[0], f[1], tau, i
            for m in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64):
                tm = tau * m
                if tm > L * 4:
                    break
                f = try_factor(a, tm, N)
                if f:
                    return f[0], f[1], tm, i
    return None, None, None, None


def fallback(g, a, N):
    M = len(g)
    F = np.fft.fft(g)
    ac = np.fft.ifft(np.abs(F) ** 2).real
    ac = ac / (ac[0] + 1e-30)
    sr = M // 2
    if sr <= 2:
        return None, None, None
    ac_abs = np.abs(ac[2:sr])
    noise = ac_abs.mean() * 2.0
    peaks = np.nonzero(ac_abs > noise)[0]
    if len(peaks) > 50:
        peaks = peaks[np.argsort(ac_abs[peaks])[-50:]]
    for p_idx in peaks:
        tau = int(p_idx) + 2
        f = try_factor(a, tau, N)
        if f:
            return f[0], f[1], tau
        for m in (2, 3, 4):
            tm = tau * m
            if tm < sr:
                f = try_factor(a, tm, N)
                if f:
                    return f[0], f[1], tm
    return None, None, None


def main():
    print("=" * 100)
    print("SMALLEST FALSIFIABLE .holo INSTANCE")
    print("  L = 2048 fixed; observation matrix needs M > L")
    print("=" * 100)
    print(f"  {'bits':>5} {'M':>7} {'n':>4} {'r_p':>7} {'r_q':>7} {'min_r':>7} "
          f"{'evec':>6} {'fallback':>9} {'top_bin':>8} {'period_bin':>10}")
    print("  " + "-" * 96)
    rows = []
    for bits in (18, 19, 20, 21, 22, 23, 24):
        for seed in (1, 2):
            random.seed(seed)
            N, p, q = semiprime(bits)
            a = 2
            while gcd(a, N) != 1:
                a += 1
            rp, rq = order(a, p), order(a, q)
            min_r = min(rp, rq)
            M = 2 ** (bits // 2 + 2)
            g = grating(a, N, M)
            stride = max(1, L // 8)
            evecs, n = top_evecs(g, stride)
            if evecs is None:
                print(f"  {bits:>5} {M:>7,} {n:>4} {rp:>7,} {rq:>7,} {min_r:>7,} "
                      f"{'--':>6} {'--':>9} {'--':>8} {'--':>10}")
                rows.append({"bits": bits, "seed": seed, "M": M, "n": n,
                             "r_p": rp, "r_q": rq, "min_r": min_r,
                             "evec_ok": None, "fallback_ok": None,
                             "note": "M <= L, no windows"})
                continue
            e1, e2, etau, eidx = evec_period(evecs, a, N)
            eok = e1 is not None and {e1, e2} == {p, q}
            f1, f2, ftau = fallback(g, a, N)
            fok = f1 is not None and {f1, f2} == {p, q}
            # dominant frequency of top eigenvector
            spec = np.abs(np.fft.fft(evecs[:, 0], n=L))
            top_bin = int(np.argmax(spec[1:L // 2]) + 1)
            period_bin = round(L / min_r) if min_r < L else 0
            print(f"  {bits:>5} {M:>7,} {n:>4} {rp:>7,} {rq:>7,} {min_r:>7,} "
                  f"{str(eok):>6} {str(fok):>9} {top_bin:>8} {period_bin:>10}")
            rows.append({"bits": bits, "seed": seed, "M": M, "n": n,
                         "r_p": rp, "r_q": rq, "min_r": min_r,
                         "evec_ok": bool(eok), "evec_tau": etau,
                         "fallback_ok": bool(fok), "fallback_tau": ftau,
                         "top_bin": top_bin, "period_bin": period_bin})
    with open("/tmp/opencode/smallest_test_results.json", "w") as f:
        json.dump(rows, f, indent=1)
    print("\n  Note: n is the number of windows; n < 2 means the .holo route is undefined.")
    print("  n=0 at 18 bits because M=2048=L. The format starts at 20 bits (M=4096, n=8).")


if __name__ == "__main__":
    main()
