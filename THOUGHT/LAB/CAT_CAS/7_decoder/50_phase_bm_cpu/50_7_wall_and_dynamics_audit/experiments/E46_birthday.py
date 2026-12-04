"""E46: the latent-lattice core. Birthday collisions in the exponent.

FRAME: calibration

CONSTRUCTION INPUTS: N, a, and K random exponents x in [0, N).

VERIFICATION INPUTS: the factor from gcd(a^|dx| - 1, N), the K needed, and the time.

THE CONSTRUCTION. Sample y = a^x mod N at random x. A collision y_i = y_j means
x_i - x_j is a multiple of the order r. Then gcd(a^(dx/2) - 1, N) factors N. This is
the birthday bound: a collision needs K ~ sqrt(r) ~ N^(1/4), better than the 20.x
scanner's O(sqrt N).

The `.holo` lattice wrapper in 8_latent_lattice.py is not the handle. The phase
sequence a^x mod N is pseudorandom in x; no projection compresses the collision bound.
The core is the collision, and this measures it.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BITS = (24, 28, 32, 36, 40)
TRIALS = 5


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


def collide_factor(n_mod, base, cap, rng):
    seen = {}
    for step in range(1, cap + 1):
        x = random.randrange(0, n_mod)
        y = pow(base, x, n_mod)
        if y in seen and seen[y] != x:
            dx = abs(x - seen[y])
            for mult in (1, 2, 4):
                r = dx * mult
                if r % 2 == 0 and pow(base, r, n_mod) == 1:
                    g = math.gcd(pow(base, r // 2, n_mod) - 1, n_mod)
                    if 1 < g < n_mod:
                        return g, step
        seen.setdefault(y, x)
    return None, cap


def wilson(k, n, z=1.96):
    p = k / n
    den = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def main():
    print("=" * 78)
    print("E46  THE LATENT-LATTICE CORE: BIRTHDAY COLLISIONS")
    print("=" * 78)
    rng = np.random.default_rng(20261202)
    rows, checks = [], []
    print(f"\n{'bits':>5} {'K cap':>10} {'median K':>10} {'time s':>8}"
          f" {'success':>8} {'95% CI':>14}")
    for bits in BITS:
        cap = 1 << (bits // 2 + 2)
        ks, times, ok = [], [], 0
        for _ in range(TRIALS):
            n_mod, prime_p, prime_q = gen(bits)
            start = time.perf_counter()
            factor, steps = collide_factor(n_mod, 2, cap, rng)
            elapsed = time.perf_counter() - start
            good = factor in (prime_p, prime_q) if factor else False
            ok += int(good)
            ks.append(steps)
            times.append(elapsed)
        med = float(np.median(ks))
        lo, hi = wilson(ok, TRIALS)
        print(f"{bits:>5} {cap:>10} {med:>10.0f} {np.mean(times):>8.3f}"
              f" {ok}/{TRIALS:<6} [{lo:.2f},{hi:.2f}]")
        rows.append({"bits": bits, "cap": cap, "median_K": med,
                     "time": float(np.mean(times)), "success": ok,
                     "trials": TRIALS, "ci": [lo, hi]})
        checks.append((f"{bits}-bit: the collision factors N",
                       ok >= max(1, TRIALS // 2)))

    x = np.array([r["bits"] for r in rows], dtype=float)
    y = np.log2([max(r["median_K"], 1) for r in rows])
    coef, cov = np.polyfit(x, y, 1, cov=True)
    slope = float(coef[0])
    se = float(np.sqrt(cov[0, 0]))
    print(f"\n[2] scaling")
    print(f"    log2(K) vs bits        slope {slope:.3f} +- {se:.3f}"
          f"   95% CI [{slope - 1.96 * se:.3f}, {slope + 1.96 * se:.3f}]")
    print(f"    scanner O(sqrt N)       0.5")
    print(f"    2048-bit at slope 0.5   2^1024 ~ 1.8e308")
    print(f"    2048-bit at measured    2^{slope * 2048:.0f}")
    checks.append(("the collision scales no better than sqrt(N)",
                   slope > 0.4))
    checks.append(("the collision is not better than the scanner at 40 bits",
                   rows[-1]["median_K"] >= 2 ** (rows[-1]["bits"] // 2 - 1)))

    print(f"\n[3] what this says")
    print("    the collision is mod N, and ord_N(2) ~ N. so K ~ sqrt(N), not")
    print("    N^(1/4). the N^(1/4) bound applies mod p, but p is the unknown")
    print("    factor. the .holo lattice wrapper does not change this; the phase")
    print("    is pseudorandom. this construction is the scanner, not better.")

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the latent-lattice core is O(sqrt N), same as the scanner.")
        print("  N^(1/4) would need the unknown p. the jackpot is not here.")
    print("=" * 78)

    out = {"rows": rows, "slope": slope, "slope_se": se,
           "slope_ci": [slope - 1.96 * se, slope + 1.96 * se],
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E46_birthday.json").write_text(json.dumps(out, indent=2))
    print("wrote E46_birthday.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
