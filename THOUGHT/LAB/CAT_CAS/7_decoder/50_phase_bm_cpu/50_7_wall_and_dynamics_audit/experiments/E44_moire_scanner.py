"""E44: the Moire/CRT scanner. The lab's own construction, run and measured.

FRAME: calibration

CONSTRUCTION INPUTS: random semiprimes of 40 to 56 bits.

VERIFICATION INPUTS: the factor, the order r_p, and the wall time.

THE CONSTRUCTION (20.x series, `3_physics_complexity/20_catalytic_eigen_shor`).
Instead of the order r mod N, find the order r_p mod p. Since p < sqrt(N), the scan
is O(sqrt N), not O(N). The phase-cavity experiments reduce the memory to O(sqrt N);
the scanner below is O(1) memory and O(sqrt N) time.

    for d in range(1, sqrt(N)):
        g = gcd(a^d - 1, N)
        if 1 < g < N: return g

This is the construction that exists. It is not poly(log N). The time is the order
r_p, which is a divisor of p-1 and can be as large as sqrt(N) = 2^(bits/2).

The 20.x report's own conclusion: "No further classical compression is possible --
r_p divides phi(N), and finding it without factoring N is the discrete-log hardness
assumption. Quantum phase estimation (Shor) is still required."
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BITS = (40, 44, 48, 52, 56)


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


def scan(n_mod, bases=(2, 3, 5, 7, 11, 13)):
    lim = math.isqrt(n_mod) + 1
    for base in bases:
        if math.gcd(base, n_mod) != 1:
            return math.gcd(base, n_mod), 0
        x = 1
        for d in range(1, lim):
            x = x * base % n_mod
            g = math.gcd(x - 1, n_mod)
            if 1 < g < n_mod:
                return g, d
    return None, lim


def main():
    print("=" * 78)
    print("E44  THE MOIRE/CRT SCANNER, RUN")
    print("=" * 78)
    print(f"\n{'bits':>5} {'digits':>7} {'order r_p':>14} {'time s':>9}"
          f" {'factor ok':>10}")
    rows, checks = [], []
    for bits in BITS:
        n_mod, prime_p, prime_q = gen(bits)
        start = time.perf_counter()
        factor, order = scan(n_mod)
        elapsed = time.perf_counter() - start
        ok = factor in (prime_p, prime_q) if factor else False
        print(f"{bits:>5} {len(str(n_mod)):>7} {order:>14} {elapsed:>9.3f}"
              f" {str(ok):>10}")
        rows.append({"bits": bits, "order": order, "time": elapsed, "ok": ok})
        checks.append((f"{bits}-bit factor is correct", bool(ok)))

    x = np.array([r["bits"] for r in rows], dtype=float)
    y = np.log2([max(r["time"], 1e-6) for r in rows])
    coef, cov = np.polyfit(x, y, 1, cov=True)
    slope = float(coef[0])
    se = float(np.sqrt(cov[0, 0]))
    print(f"\n[2] scaling")
    print(f"    log2(time) vs bits        slope {slope:.3f} +- {se:.3f}")
    print(f"    expected for O(sqrt N)    0.5")
    log10_time = (math.log10(rows[-1]["time"])
                  + (1024 - math.log2(rows[-1]["order"])) * math.log10(2))
    print(f"    2048-bit order bound      2^1024 ~ 1.8e308")
    print(f"    order bits at 2048        1024")
    print(f"    2048-bit at 56-bit rate   ~1e{log10_time:.0f} s")

    checks.append(("the time scales as sqrt(N), slope in [0.2, 0.8]",
                   0.2 < slope < 0.8))
    checks.append(("the construction is not poly(log N)",
                   slope > 0.2))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the construction exists and is O(sqrt N), not poly(log N).")
        print("  the cost is the order r_p ~ 2^(bits/2). at 2048 bits it is 2^1024.")
        print("  the poly(log N) route is quantum phase estimation, not this scanner.")
    print("=" * 78)

    out = {"rows": rows, "slope": slope, "slope_se": se,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E44_moire_scanner.json").write_text(json.dumps(out, indent=2))
    print("wrote E44_moire_scanner.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
