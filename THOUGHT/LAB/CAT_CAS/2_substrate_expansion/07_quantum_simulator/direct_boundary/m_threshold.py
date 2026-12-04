#!/usr/bin/env python3
"""
M-threshold test: the grating fallback needs M > 2*tau, where tau is the
factor-producing autocorrelation lag (a multiple of r_p or r_q).

This is the sample-complexity lower bound for the .holo: you cannot resolve
a lag you have not sampled. If tau ~ sqrt(N), the method is Omega(sqrt(N)).
"""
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
        ang = w * val
        g[i] = complex(math.cos(ang), math.sin(ang))
        val = (val * a) % N
    return g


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


def regenerate(bits, seed):
    random.seed(seed)
    N, p, q = semiprime(bits)
    a = 2
    while gcd(a, N) != 1:
        a += 1
    return N, p, q, a


def main():
    print("=" * 88)
    print("M-THRESHOLD TEST — the fallback needs M > 2*tau")
    print("=" * 88)
    out = []

    for bits, seed, taus in ((38, 1, [596_852]), (42, 1, [1_193_706])):
        N, p, q, a = regenerate(bits, seed)
        rp, rq = order(a, p), order(a, q)
        M_max = 2 ** (bits // 2 + 2)
        g = grating(a, N, M_max)
        print(f"\n  bits={bits} seed={seed} N={N} p={p} q={q}")
        print(f"  r_p={rp} r_q={rq} M_max={M_max:,}")
        for tau in taus:
            print(f"  target tau={tau:,}; threshold M > {2*tau:,}")
            print(f"  {'M':>12} {'M/(2tau)':>10} {'ok':>6} {'found_tau':>12} {'method':>12}")
            rows = []
            # sweep powers of two around the threshold
            k0 = max(8, int(math.log2(2 * tau)) - 2)
            k1 = int(math.log2(M_max)) + 1
            for k in range(k0, k1):
                M = 2 ** k
                if M > M_max:
                    break
                f1, f2, ftau = fallback(g[:M], a, N)
                ok = f1 is not None and {f1, f2} == {p, q}
                rows.append({"M": M, "ratio": M / (2 * tau),
                             "ok": bool(ok), "tau": ftau})
                print(f"  {M:>12,} {M/(2*tau):>10.2f} {str(ok):>6} "
                      f"{str(ftau):>12} {'grating_ac' if ok else 'fail':>12}")
            out.append({"bits": bits, "seed": seed, "N": N, "p": p, "q": q,
                        "a": a, "r_p": rp, "r_q": rq, "target_tau": tau,
                        "rows": rows})

    with open("/tmp/opencode/m_threshold_results.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
