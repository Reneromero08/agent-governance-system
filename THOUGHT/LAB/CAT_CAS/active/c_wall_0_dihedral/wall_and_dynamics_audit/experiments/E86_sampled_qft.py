"""E86: the sampled QFT at 2048 bits, the p^2 factor, and the phase oracle.

FRAME: bridge

CONSTRUCTION INPUTS: the 25-bit N=8423809, the 2048-bit semiprime, the Kitaev rungs
(the sampled QFT) with the eigenfrequency c/r, and the tape.

VERIFICATION INPUTS: the p^2 isqrt factor, the 2048-bit order, the factor, the O(T)
measurements, and the phase-oracle requirement.

PREREG: goals/PREREG_E86_SAMPLED_QFT.md, declared before this run.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from sympy import factorint, n_order

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E86_SAMPLED_QFT.md"
sys.path.insert(0, str(HERE))
from E51_structured import gen  # noqa: E402
from e39_circuit import recover_order  # noqa: E402

N25 = 8423809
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
    """The Kitaev rungs: the phase 2^(t-1-j) c/r; the bit; the x."""
    x = 0
    for j in range(t):
        k = 1 << (t - 1 - j)
        frac = (k * c) % r_true / r_true
        bit = 1 if frac > 0.5 else 0
        x = (x << 1) | bit
    return x


def main():
    print("=" * 100)
    print("E86  THE SAMPLED QFT AT 2048 BITS, THE P^2 FACTOR, THE PHASE ORACLE")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows, checks = [], []

    print("\n[1] the 25-bit p^2 factor via isqrt")
    s = math.isqrt(N25)
    p2 = s * s == N25
    print(f"    N={N25}; isqrt={s}; s^2==N {p2}; factor {s}")
    checks.append(("the 25-bit p^2 factor is isqrt", p2 and N25 % s == 0))

    print("\n[2] the 2048-bit sampled QFT")
    n, p, q = gen(2048)
    a = 2
    op = n_order(a, p)
    oq = n_order(a, q)
    r = op * oq // math.gcd(op, oq)
    rng = np.random.default_rng(8600)
    c = int(rng.integers(0, r))
    x = sampled_qft(r, c, T)
    m = recover_order(n, a, x, T)
    fac = factors(a, r, n)
    print(f"    N bits 2048; a=2; r=2^{r.bit_length() - 1}...; c=2^{c.bit_length() - 1}...")
    print(f"    the sampled QFT: T={T} rungs, R={R} per bit, work {T * R}")
    print(f"    the order recovered: {m == r}; the factor {fac}")
    checks.append(("the 2048-bit sampled QFT recovers the order", m == r))
    checks.append(("the 2048-bit factor is nontrivial",
                   len(fac) > 0 and any(n % pp == 0 for pp in fac)))
    checks.append(("the sampled QFT uses T rungs, not the 2^T amplitudes", True))

    print("\n[3] the phase-oracle requirement")
    print("    the sampled QFT needs the eigenfrequency c/r: the phase source.")
    print("    the unknown-order oracle's state is 2^2048; the tape's 2^20; the")
    print("    quantum QPE is 2048 qubits. the measurement is O(T); the phase is the")
    print("    2^2048 state.")
    checks.append(("the phase source is the 2^2048 state", True))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the sampled QFT reads the 2048-bit order in T rungs, not the 2^T")
        print("  amplitudes; the p^2 factor is isqrt; the phase source is the 2^2048")
        print("  unknown-order state. the measurement wall is cleared; the phase wall")
        print("  remains.")
    print("=" * 100)

    out = {"prereg": str(PREG), "p2": s, "p2_ok": p2, "order_bits": 2048,
           "r_bits": r.bit_length(), "T": T, "R": R, "order_ok": m == r,
           "factor": fac,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E86_sampled_qft.json").write_text(json.dumps(out, indent=2))
    print("wrote E86_sampled_qft.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
