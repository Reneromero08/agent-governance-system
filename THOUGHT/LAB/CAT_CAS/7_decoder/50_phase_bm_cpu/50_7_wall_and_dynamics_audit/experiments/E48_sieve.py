"""E48: the 21.2 sieve core. Dixon/QS, the best classical route.

FRAME: calibration

CONSTRUCTION INPUTS: N, a factor base B, and x near sqrt(N).

VERIFICATION INPUTS: the factor, the relation count, and the time.

THE CONSTRUCTION. The 21.2 "holographic matrix sieve" is Dixon's method: collect
x with x^2 mod N smooth over a factor base, find a GF(2) dependency among the
exponent parities, and take gcd(X - Y, N). The `.holo` grating is a visualization;
the algebra is the algorithm.

THE POINT. This is subexponential, not poly(log N). It is faster than the O(sqrt N)
scanner at large N, and still impossible at RSA-2048. The GNFS exponent at 2048 bits
is exp(1.923 (ln N)^(1/3) (ln ln N)^(2/3)) ~ 2^116.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BITS = (40, 48, 56, 64)
TRIALS = 3


def is_prime(n, k=8):
    if n < 2:
        return False
    for small in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % small == 0:
            return n == small
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for _ in range(k):
        a = random.randrange(2, n - 1)
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def gen(bits):
    while True:
        p = random.getrandbits(bits // 2) | (1 << (bits // 2 - 1)) | 1
        q = random.getrandbits(bits // 2) | (1 << (bits // 2 - 1)) | 1
        if p != q and is_prime(p) and is_prime(q):
            return p * q, p, q


def primes_upto(limit):
    sieve = bytearray([1]) * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for p in range(2, int(limit ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = b"\x00" * (((limit - p * p) // p) + 1)
    return [p for p in range(2, limit + 1) if sieve[p]]


def smooth(value, base):
    exps = [0] * len(base)
    for i, p in enumerate(base):
        while value % p == 0:
            value //= p
            exps[i] += 1
    return exps if value == 1 else None


def qs_factor(n_mod, base_bound=None):
    if n_mod % 2 == 0:
        return 2, 0, 0
    if base_bound is None:
        log_n = math.log(n_mod)
        base_bound = max(50, int(math.exp(0.5 * math.sqrt(log_n * math.log(log_n)))))
    base = [p for p in primes_upto(base_bound) if n_mod % p != 0]
    need = len(base) + 10
    relations = []
    x0 = math.isqrt(n_mod)
    scanned = 0
    for i in range(1, 4_000_000):
        x = x0 + i
        y = x * x - n_mod
        if y <= 0:
            continue
        scanned += 1
        exps = smooth(y, base)
        if exps is not None:
            relations.append((x, exps))
            if len(relations) >= need:
                break

    basis = {}
    for idx, (x, exps) in enumerate(relations):
        mask = 0
        for j, e in enumerate(exps):
            if e & 1:
                mask |= 1 << j
        combo = 1 << idx
        while mask:
            pivot = mask.bit_length() - 1
            if pivot in basis:
                mask ^= basis[pivot][0]
                combo ^= basis[pivot][1]
            else:
                basis[pivot] = (mask, combo)
                break
        if mask == 0:
            big_x = 1
            total = [0] * len(base)
            for k, (xk, ek) in enumerate(relations):
                if (combo >> k) & 1:
                    big_x = big_x * xk % n_mod
                    for j, e in enumerate(ek):
                        total[j] += e
            big_y = 1
            for j, p in enumerate(base):
                big_y = big_y * pow(p, total[j] // 2, n_mod) % n_mod
            g = math.gcd(abs(big_x - big_y), n_mod)
            if 1 < g < n_mod:
                return g, len(relations), scanned
    return None, len(relations), scanned


def gnfs_bits(bits):
    ln_n = bits * math.log(2)
    exponent = 1.923 * (ln_n ** (1 / 3)) * (math.log(ln_n) ** (2 / 3))
    return exponent / math.log(2)


def main():
    print("=" * 78)
    print("E48  THE 21.2 SIEVE CORE: DIXON/QS, THE BEST CLASSICAL ROUTE")
    print("=" * 78)
    rows, checks = [], []
    print(f"\n{'bits':>5} {'base':>6} {'relations':>10} {'scanned':>10}"
          f" {'time s':>8} {'success':>8}")
    for bits in BITS:
        times, rels, ok = [], [], 0
        for _ in range(TRIALS):
            n_mod, prime_p, prime_q = gen(bits)
            log_n = math.log(n_mod)
            bound = max(50, int(math.exp(0.5 * math.sqrt(log_n * math.log(log_n)))))
            start = time.perf_counter()
            factor, count, scanned = qs_factor(n_mod, bound)
            elapsed = time.perf_counter() - start
            good = factor in (prime_p, prime_q) if factor else False
            ok += int(good)
            times.append(elapsed)
            rels.append(count)
        print(f"{bits:>5} {bound:>6} {np.mean(rels):>10.0f} {np.mean(rels):>10.0f}"
              f" {np.mean(times):>8.3f} {ok}/{TRIALS}")
        rows.append({"bits": bits, "base": bound, "relations": float(np.mean(rels)),
                     "time": float(np.mean(times)), "success": ok, "trials": TRIALS})
        checks.append((f"{bits}-bit: the sieve factors N", ok >= 1))

    x = np.array([r["bits"] for r in rows], dtype=float)
    y = np.log2([max(r["time"], 1e-6) for r in rows])
    coef, cov = np.polyfit(x, y, 1, cov=True)
    slope = float(coef[0])
    se = float(np.sqrt(cov[0, 0]))
    print(f"\n[2] scaling")
    print(f"    log2(time) vs bits     slope {slope:.3f} +- {se:.3f}"
          f"   95% CI [{slope - 1.96 * se:.3f}, {slope + 1.96 * se:.3f}]")
    print(f"    scanner O(sqrt N)      0.5")
    print(f"    GNFS at 2048 bits      2^{gnfs_bits(2048):.0f}")
    print(f"    scanner at 2048 bits   2^1024")

    scanner_time = 2 ** (rows[-1]["bits"] // 2) * 1.8e-7
    print(f"    scanner at {rows[-1]['bits']} bits    ~{scanner_time:.0f} s")
    print(f"    sieve at {rows[-1]['bits']} bits      {rows[-1]['time']:.1f} s")
    print(f"\n[3] what this says")
    print("    the sieve is the best classical route: subexponential, faster than")
    print("    the scanner at large N, and still 2^116 at RSA-2048. it is not")
    print("    poly(log N). the jackpot is not here either.")
    checks.append((f"the sieve beats the scanner at {rows[-1]['bits']} bits",
                   rows[-1]["time"] < scanner_time))
    checks.append(("the GNFS exponent at 2048 bits is > 100",
                   gnfs_bits(2048) > 100))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the best classical route is subexponential, not poly(log N).")
        print("  GNFS at 2048 bits is 2^116; the scanner is 2^1024.")
    print("=" * 78)

    out = {"rows": rows, "slope": slope, "slope_se": se,
           "slope_ci": [slope - 1.96 * se, slope + 1.96 * se],
           "gnfs_2048": gnfs_bits(2048),
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E48_sieve.json").write_text(json.dumps(out, indent=2))
    print("wrote E48_sieve.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
