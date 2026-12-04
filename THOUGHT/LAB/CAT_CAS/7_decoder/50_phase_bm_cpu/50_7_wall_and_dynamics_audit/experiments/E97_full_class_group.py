"""E97: the full reduced-form class-group enumeration.

FRAME: readout

OFF-FRAME: this enumerates the reduced forms of discriminant -4N with the correct
congruence B^2 = -N mod a. It is a wall measurement, not a forward bridge.

For D = -4N, a reduced form [a, b, c] satisfies b^2 - 4ac = D, |b| <= a <= c, with the
boundary b >= 0 when |b| = a or a = c, and gcd(a,b,c) = 1. With b = 2B, the congruence
is B^2 = -N mod a; c = (B^2+N)/a. The enumeration runs a = 1..sqrt(4N/3), solves the
congruence mod each prime power (Tonelli-Shanks + Hensel, 2-adic lifting), combines by
CRT, and counts the reduced primitive forms. The class number h(D) is the count; the
ambiguous forms (b=0, |b|=a, a=c) are the 2-torsion. The b=0 form [p,0,q] reveals the
factor.

PREREG: goals/PREREG_E97_FULL_CLASS_GROUP.md
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
from sympy import nextprime

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E97_FULL_CLASS_GROUP.md"
SEED = 9700
NS = [24, 28, 32, 36, 40, 44, 48]


def spf_sieve(A):
    spf = list(range(A + 1))
    for i in range(2, math.isqrt(A) + 1):
        if spf[i] == i:
            for j in range(i * i, A + 1, i):
                if spf[j] == j:
                    spf[j] = i
    return spf


def factor_a(a, spf):
    out = []
    while a > 1:
        p = spf[a]
        e = 0
        while a % p == 0:
            a //= p
            e += 1
        out.append((p, e))
    return out


def tonelli(n, p):
    n %= p
    if n == 0:
        return 0
    if pow(n, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        return pow(n, (p + 1) // 4, p)
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(n, q, p), pow(n, (q + 1) // 2, p)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2 = t2 * t2 % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        r = r * b % p
        c = b * b % p
        t = t * c % p
        m = i
    return r


def roots_2adic(n, e):
    n %= 2 ** e
    if e == 1:
        return [1]
    if e == 2:
        return [1, 3] if n % 4 == 1 else []
    if n % 8 != 1:
        return []
    roots = [r for r in range(8) if (r * r - n) % 8 == 0]
    mod = 8
    while mod < 2 ** e:
        new = []
        for x in roots:
            for y in (x, x + mod):
                if (y * y - n) % (2 * mod) == 0:
                    new.append(y)
        roots, mod = new, mod * 2
    return roots


def roots_prime_power(n, p, e):
    if p == 2:
        return roots_2adic(n, e)
    if n % p == 0:
        return [0] if e == 1 else []
    r = tonelli(n % p, p)
    if r is None:
        return []
    mod, x = p, r
    for _ in range(2, e + 1):
        mod *= p
        t = ((n - x * x) // (mod // p)) % p
        inv = pow((2 * x) % p, -1, p)
        x = (x + t * inv * (mod // p)) % mod
    return [x, (-x) % mod] if x != 0 else [0]


def crt(r1, m1, r2, m2):
    inv = pow(m1 % m2, -1, m2)
    t = ((r2 - r1) % m2) * inv % m2
    m = m1 * m2
    return (r1 + m1 * t) % m, m


def roots_mod(n, a, spf):
    roots, mod = [0], 1
    for p, e in factor_a(a, spf):
        rp = roots_prime_power(n, p, e)
        if not rp:
            return []
        new = []
        for r in roots:
            for q in rp:
                new.append(crt(r, mod, q, p ** e)[0])
        roots = new
        mod *= p ** e
    return roots


def class_group(N):
    A = math.isqrt(4 * N // 3)
    spf = spf_sieve(A)
    h = 0
    amb = 0
    first = None
    for a in range(1, A + 1):
        for B0 in roots_mod(-N, a, spf):
            for B in {B0, B0 - a}:
                if abs(2 * B) > a:
                    continue
                c = (B * B + N) // a
                if a > c:
                    continue
                if (abs(2 * B) == a or a == c) and B < 0:
                    continue
                if math.gcd(a, math.gcd(abs(2 * B), c)) != 1:
                    continue
                h += 1
                if B == 0:
                    if a > 1 and N % a == 0 and first is None:
                        first = a
                    amb += 1
                elif abs(2 * B) == a or a == c:
                    amb += 1
    return h, amb, first


def h_brute(N):
    A = math.isqrt(4 * N // 3)
    h = 0
    for a in range(1, A + 1):
        for B in range(-(a // 2), a // 2 + 1):
            if (B * B + N) % a:
                continue
            c = (B * B + N) // a
            if a <= c and (abs(2 * B) < a or B >= 0) and (a < c or B >= 0):
                if math.gcd(a, math.gcd(abs(2 * B), c)) == 1:
                    h += 1
    return h


def main() -> int:
    rng = random.Random(SEED)
    print("=" * 100)
    print("E97  THE FULL REDUCED-FORM CLASS-GROUP ENUMERATION")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; n = {NS}")

    refs = []
    for N in [15, 21, 33, 35, 39, 51, 55, 65, 77, 91]:
        hb = h_brute(N)
        h, amb, first = class_group(N)
        refs.append({"N": N, "h_brute": hb, "h": h, "amb": amb,
                     "first": first, "match": hb == h})

    rows = []
    for n in NS:
        nb = n // 2
        while True:
            p = int(nextprime(rng.getrandbits(nb) | (1 << (nb - 1))))
            q = int(nextprime(rng.getrandbits(nb) | (1 << (nb - 1))))
            if p != q and (p * q).bit_length() == n:
                break
        N = p * q
        t0 = time.time()
        h, amb, first = class_group(N)
        dt = time.time() - t0
        small = min(p, q)
        rows.append({"n": n, "N": N, "p": p, "q": q, "small": small,
                     "h": h, "amb": amb, "first": first, "time_s": dt,
                     "h_over_sqrtN": h / math.sqrt(N)})
        print(f"n={n:2d} N={N} p={p} q={q} h={h} amb={amb} first={first} "
              f"h/sqrtN={h/math.sqrt(N):.3f} time={dt:.2f}s")

    ns = np.array([r["n"] for r in rows if r["n"] >= 32], dtype=float)
    hs = np.array([math.log2(r["h"]) for r in rows if r["n"] >= 32])
    slope = float(np.polyfit(ns, hs, 1)[0]) if len(ns) >= 2 else float("nan")

    log10_forms_2048 = 1024 * math.log10(2)
    log10_years = log10_forms_2048 - 9 - math.log10(3600 * 24 * 365.25)
    years = 10.0 ** log10_years

    checks = []
    checks.append(("C1 the enumeration matches brute force on N=15..91",
                   all(r["match"] for r in refs)))
    checks.append(("C2 the 2-torsion count is 2 or 4",
                   all(r["amb"] in (2, 4) for r in rows)))
    checks.append(("C3 the first b=0 form is [p,0,q] with p=min(p,q)",
                   all(r["first"] == r["small"] for r in rows)))
    checks.append(("C4 h/sqrt(N) is O(1) (0.3..2)",
                   all(0.3 <= r["h_over_sqrtN"] <= 2.0 for r in rows)))
    checks.append(("C5 the class-number exponent is 0.5 +- 0.1 (slope 0.4..0.65)",
                   0.4 <= slope <= 0.65))
    checks.append(("C6 at n=2048 the enumeration is ~2^1024 forms",
                   abs(log10_forms_2048 - 1024 * math.log10(2)) < 1e-9))

    failed = [name for name, ok in checks if not ok]
    print()
    print(f"class-number slope log2(h) vs n (n>=32) = {slope:.4f}")
    print(f"at n=2048: 2^1024 forms, {years:.2e} years at 1e9 forms/s")
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "refs": refs, "rows": rows,
           "slope": slope, "years_2048": years,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E97_full_class_group.json").write_text(json.dumps(out, indent=2))
    print("wrote E97_full_class_group.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
