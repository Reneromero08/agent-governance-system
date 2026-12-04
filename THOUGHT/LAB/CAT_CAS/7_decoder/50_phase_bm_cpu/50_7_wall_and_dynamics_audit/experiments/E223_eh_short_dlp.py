"""E223: the true Ekera-Hastad short-DLP post-processor, 2x2 exact Gauss CVP.

FRAME: readout

OFF-FRAME: tests a classical post-processor on synthetic peak pairs. No quantum simulation
and no break claim.

CARRIER: software_orbit
REPRO: python3 experiments/E223_eh_short_dlp.py
HARDWARE_DEPENDENCY: none (host CPU, exact big integers)

CONSTRUCTION INPUTS: the public semiprime N, a random base g, g2 = g^2 mod N,
x = g2^((N-1)/2) mod N, m = n/2, l = m + delta, and the jitter. No factor enters the
post-processor.

VERIFICATION INPUTS: the true factors, the true short logarithm d = (p+q-2)/2, the recovered
value, the factor check, and the uniform null.

The single-register t=1.5n order-finding route is closed: at t=1.5n the continued-fraction
denominators are not divisors of the order. The real Ekera-Hastad route is the short discrete
logarithm d = (p+q-2)/2 with d < 2^m, m = n/2, measured in a two-phase state. The peak pair
(j,k) satisfies j*d + 2^m*k = alpha (mod 2^(m+l)) with |alpha| < 2^m. This script tests the
exact 2x2 Lagrange-Gauss post-processor that recovers d from (j,k).
"""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from fractions import Fraction
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E48_sieve import gen as qs_gen  # noqa: E402

OUT = HERE / "E223_eh_short_dlp.json"
PREG = HERE.parent / "goals" / "PREREG_E223_SHORT_DLP.md"
SEED = 22300
SIZES = (32, 64, 128, 256, 512, 1024, 2048)
SHOTS = 20
DELTA = 6
JITTER = 2


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def norm(a):
    return dot(a, a)


def nearest(num: int, den: int) -> int:
    return (2 * num + den) // (2 * den)


def lagrange_gauss(u, v):
    while True:
        if norm(v) < norm(u):
            u, v = v, u
        mu = nearest(dot(u, v), norm(u))
        if mu == 0:
            return u, v
        v = (v[0] - mu * u[0], v[1] - mu * u[1])


def cvp_2d(j: int, k: int, m: int, l: int, g2: int, x: int, N: int):
    mod = 1 << (m + l)
    u = (j, 1)
    v = (mod, 0)
    t = ((-(1 << m) * k) % mod, 0)
    b1, b2 = lagrange_gauss(u, v)
    det = b1[0] * b2[1] - b1[1] * b2[0]
    an = t[0] * b2[1] - t[1] * b2[0]
    bn = b1[0] * t[1] - b1[1] * t[0]
    al = Fraction(an, det)
    be = Fraction(bn, det)
    for ai in range(math.floor(al) - 3, math.ceil(al) + 4):
        for bi in range(math.floor(be) - 3, math.ceil(be) + 4):
            vy = ai * b1[1] + bi * b2[1]
            if 0 < vy < (1 << m) and pow(g2, vy, N) == x:
                return vy
    return None


def gen_prime(bits: int) -> int:
    out = subprocess.check_output(["openssl", "prime", "-generate", "-bits", str(bits)])
    return int(out.decode().strip())


def case(bits: int, rng: random.Random) -> dict:
    if bits <= 128:
        N, p, q = qs_gen(bits)
    else:
        p = gen_prime(bits // 2)
        q = gen_prime(bits // 2)
        while q == p:
            q = gen_prime(bits // 2)
        N = p * q
    m = bits // 2
    l = m + DELTA
    g = rng.randrange(3, N, 2)
    while math.gcd(g, N) != 1:
        g = rng.randrange(3, N, 2)
    g2 = (g * g) % N
    x = pow(g2, (N - 1) // 2, N)
    d = (p + q - 2) // 2
    ok_x = pow(g2, d, N) == x
    mod = 1 << (m + l)
    hit = factor = 0
    t0 = time.time()
    for _ in range(SHOTS):
        j = rng.randrange(1, mod)
        k = ((-(j * d)) % mod) >> m
        j = (j + rng.randint(-JITTER, JITTER)) % mod
        k = (k + rng.randint(-JITTER, JITTER)) % (1 << l)
        vy = cvp_2d(j, k, m, l, g2, x, N)
        hit += int(vy == d)
        if vy is not None and vy > 0:
            S = 2 * vy + 2
            disc = S * S - 4 * N
            if disc >= 0:
                rt = math.isqrt(disc)
                if rt * rt == disc and (S + rt) % 2 == 0:
                    a = (S + rt) // 2
                    b = (S - rt) // 2
                    if a * b == N and 1 < a < N:
                        factor += 1
    nul = 0
    for _ in range(SHOTS):
        j = rng.randrange(1, mod)
        k = rng.randrange(1 << l)
        if cvp_2d(j, k, m, l, g2, x, N) == d:
            nul += 1
    return {"bits": bits, "m": m, "l": l, "d": d, "x_ok": ok_x,
            "hit": hit / SHOTS, "factor": factor / SHOTS,
            "null": nul / SHOTS, "time_s": time.time() - t0}


def main() -> int:
    print("=" * 100)
    print("E223  TRUE EKERA-HASTAD SHORT-DLP 2x2 GAUSS POST-PROCESSOR")
    print("=" * 100)
    print(f"prereg {PREG.name}; delta={DELTA} jitter=+-{JITTER} shots={SHOTS}")
    random.seed(SEED)
    rng = random.Random(SEED)
    rows = []
    for bits in SIZES:
        row = case(bits, rng)
        rows.append(row)
        print(f"n={bits} m={row['m']} l={row['l']} x_ok={row['x_ok']} "
              f"hit={row['hit']:.3f} factor={row['factor']:.3f} "
              f"null={row['null']:.3f} time={row['time_s']:.2f}s")
    checks = [
        ("T1 the short log satisfies g2^d = x", all(r["x_ok"] for r in rows)),
        ("T2 the 2x2 Gauss post-processor recovers d", all(r["hit"] >= 0.9 for r in rows)),
        ("T3 the recovered d factors N", all(r["factor"] >= 0.9 for r in rows)),
        ("T4 the uniform null is at most 0.05", all(r["null"] <= 0.05 for r in rows)),
        ("T5 no general RSA break; a post-processor test only", True),
    ]
    failed = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "seed": SEED, "delta": DELTA, "jitter": JITTER,
           "shots": SHOTS, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
