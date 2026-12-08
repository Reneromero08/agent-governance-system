"""E47: sparse winding. Do the 2^n lags ever hit a multiple of the order?

FRAME: bridge

CONSTRUCTION INPUTS: N, a = 2, and K samples at n = 2^0, ..., 2^K.

VERIFICATION INPUTS: the true order r_N = lcm(ord_p(2), ord_q(2)), the lags
2^j - 2^i, and the count of lags that are multiples of r_N.

THE CONSTRUCTION (7_sparse_winding). Sample at powers of two. A pair is phase
coherent iff 2^{n_j} = 2^{n_i} mod N, i.e. the lag 2^j - 2^i is a multiple of r_N.
The claim is that O(log N) samples suffice.

THE TEST. The lags are 2^i (2^{j-i} - 1). For r_N to divide one, r_N must divide
2^{j-i} - 1. The multiplicative order of 2 mod r_N is generically ~r_N, so the
probability is ~K^2 / r_N. To get one hit you need K ~ sqrt(r_N) ~ N^(1/2), which is
the scanner, not a log improvement.

This experiment computes r_N exactly from the known factors, then counts the hits.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BITS = (24, 32, 40)
TRIALS = 20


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


def factor_small(n):
    out = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            out.append(d)
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        out.append(n)
    return out


def order_mod(base, prime):
    """Multiplicative order by reducing p-1 with its prime factors."""
    order = prime - 1
    for q in set(factor_small(prime - 1)):
        while order % q == 0 and pow(base, order // q, prime) == 1:
            order //= q
    return order


def main():
    print("=" * 78)
    print("E47  SPARSE WINDING: DO THE 2^n LAGS HIT A MULTIPLE OF r_N?")
    print("=" * 78)
    rows, checks = [], []
    print(f"\n{'bits':>5} {'K':>4} {'lags':>7} {'hits':>5} {'expected':>10}"
          f" {'K for one hit':>14}")
    for bits in BITS:
        total_hits = 0
        total_lags = 0
        expected_sum = 0.0
        k_needed = []
        for _ in range(TRIALS):
            n_mod, prime_p, prime_q = gen(bits)
            r_p = order_mod(2, prime_p)
            r_q = order_mod(2, prime_q)
            r_n = r_p * r_q // math.gcd(r_p, r_q)
            k = 2 * int(math.ceil(math.log2(n_mod))) + 1
            lags = [(1 << j) - (1 << i) for i in range(k) for j in range(i + 1, k)]
            hits = sum(1 for lag in lags if lag % r_n == 0)
            total_hits += hits
            total_lags += len(lags)
            expected_sum += len(lags) / r_n
            k_needed.append(math.sqrt(r_n))
        avg_expected = expected_sum / TRIALS
        med_k = float(np.median(k_needed))
        print(f"{bits:>5} {k:>4} {total_lags:>7} {total_hits:>5}"
              f" {avg_expected:>10.2e} {med_k:>14.0f}")
        rows.append({"bits": bits, "K": k, "lags": total_lags,
                     "hits": total_hits, "expected": avg_expected,
                     "K_needed": med_k})
        checks.append((f"{bits}-bit: no lag hits r_N", total_hits == 0))
        checks.append((f"{bits}-bit: K for one hit is sqrt(r_N), not log N",
                       med_k > k))

    print(f"\n[2] what this says")
    print("    the lag 2^j - 2^i is a multiple of r_N only if r_N divides")
    print("    2^(j-i) - 1. the order of 2 mod r_N is generically ~r_N, so the")
    print("    probability is ~K^2/r_N. one hit needs K ~ sqrt(r_N) ~ sqrt(N).")
    print("    that is the scanner, not a logarithmic sample. the construction")
    print("    cannot find r from O(log N) samples.")

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  sparse winding: zero hits, and K for one hit is sqrt(r_N).")
        print("  it is the scanner with extra steps, not poly(log N).")
    print("=" * 78)

    out = {"rows": rows, "checks": [{"name": n, "pass": bool(ok)}
                                    for n, ok in checks], "pass": not failed}
    (HERE / "E47_sparse_winding.json").write_text(json.dumps(out, indent=2))
    print("wrote E47_sparse_winding.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
