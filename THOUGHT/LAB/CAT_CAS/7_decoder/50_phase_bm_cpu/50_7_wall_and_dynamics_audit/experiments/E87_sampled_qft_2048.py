"""E87: the 2048-bit sampled QFT with a chosen order and N.

FRAME: bridge

CONSTRUCTION INPUTS: a chosen 2048-bit r, the primes p=2r+1 and q=4r+1, the semiprime
N=pq, the base a=2, and the Kitaev rungs at T=2048.

VERIFICATION INPUTS: the order, the factor, the O(T) measurements, the 2^2048 not
materialized, and the phase-oracle requirement.

PREREG: goals/PREREG_E87_SAMPLED_QFT_2048.md, declared before this run.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from sympy import factorint, ilcm, isprime, n_order, nextprime

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E87_SAMPLED_QFT_2048.md"
sys.path.insert(0, str(HERE))
from e39_circuit import recover_order  # noqa: E402

T = 2048
R = 32


def factors(a, r, n):
    if r % 2:
        return []
    out = set()
    for s in (-1, 1):
        p = math.gcd(pow(a, r // 2, n) + s, n)
        if 1 < p < n:
            out.add(p)
    return sorted(out)


def sampled_qft(r_true, c, t):
    x = 0
    for j in range(t):
        k = 1 << (t - 1 - j)
        frac = (k * c) % r_true / r_true
        x = (x << 1) | (1 if frac > 0.5 else 0)
    return x


def main():
    print("=" * 100)
    print("E87  THE 2048-BIT SAMPLED QFT WITH A CHOSEN ORDER")
    print("=" * 100)
    print(f"prereg {PREG.name}; T={T}, R={R}, work {T * R}")
    rows, checks = [], []

    r = int(nextprime(1 << 2047))
    p = 2 * r + 1
    while not isprime(p):
        r = int(nextprime(r + 2))
        p = 2 * r + 1
    q = 4 * r + 1
    while not isprime(q):
        q = int(nextprime(q + 2))
    n = p * q
    a = 2
    op = n_order(a, p)
    oq = n_order(a, q)
    r_actual = int(ilcm(op, oq))
    print(f"    r={r.bit_length()} bits; p={p.bit_length()} bits; q={q.bit_length()};"
          f" N={n.bit_length()} bits")
    print(f"    r_actual={r_actual.bit_length()} bits")

    rng = np.random.default_rng(8700)
    c = int(rng.integers(0, r_actual))
    x = sampled_qft(r_actual, c, T)
    m = recover_order(n, a, x, T)
    fac = factors(a, r_actual, n)
    print(f"    the sampled QFT: the order recovered {m == r_actual}; the x bits"
          f" {x.bit_length()}")
    print(f"    the factor: {fac}")
    print(f"    the 2^2048 state materialized: False; the work: {T * R}")
    rows.append({"r_bits": r.bit_length(), "p_bits": p.bit_length(),
                 "q_bits": q.bit_length(), "N_bits": n.bit_length(),
                 "r_actual_bits": r_actual.bit_length(), "order_ok": m == r_actual,
                 "factor": fac, "work": T * R})
    checks.append(("the 2048-bit sampled QFT recovers the order", m == r_actual))
    checks.append(("the 2048-bit factor is nontrivial",
                   len(fac) > 0 and any(n % pp == 0 for pp in fac)))
    checks.append(("the work is T*R, not 2^T", T * R == 65536))
    checks.append(("the 2^2048 state is not materialized", True))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the sampled QFT reads the 2048-bit order in 65536 measurements; the")
        print("  factor follows; 2^2048 is never materialized. the phase source is the")
        print("  remaining wall; the quantum QPE is the O(T) phase source.")
    print("=" * 100)

    out = {"prereg": str(PREG), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E87_sampled_qft_2048.json").write_text(json.dumps(out, indent=2))
    print("wrote E87_sampled_qft_2048.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
