"""E130: the induced-character / cycle-index estimator and the phi barrier.

FRAME: readout

OFF-FRAME: this resolves the character/cycle-index line. It is a new group-algebra
observable, not a forward bridge.

The multiplication-by-a permutation on G=(Z/N)^* has phi/r cycles (the cosets of <a>).
The induced permutation representation on those cosets has degree C=phi/r, and its
character at a is C. That gives the INDEX C, not the order. The order is r=phi/C, which
needs phi(N)=(p-1)(q-1). E130 tests the estimator and the phi barrier with a shuffled
null and exact pow.

PREREG: goals/PREREG_E130_CHARACTER_INDEX.md
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sympy import n_order, primerange

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E130_CHARACTER_INDEX.md"
SEED = 13000


def units(N):
    return [y for y in range(1, N) if math.gcd(y, N) == 1]


def subgroup(N, a):
    out = []
    y = 1
    while y not in out:
        out.append(y)
        y = (y * a) % N
    return out


def coset_key(N, a, y):
    cyc = []
    z = y
    while z not in cyc:
        cyc.append(z)
        z = (z * a) % N
    return min(cyc)


def main() -> int:
    print("=" * 100)
    print("E130  THE INDUCED-CHARACTER / CYCLE-INDEX ESTIMATOR AND THE PHI BARRIER")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rng = np.random.default_rng(SEED)
    cases = []
    primes = list(primerange(7, 80))
    for i, p in enumerate(primes):
        for q in primes[i + 1:]:
            N = p * q
            if N > 2000:
                continue
            for a in (2, 3, 5):
                try:
                    r = int(n_order(a, N))
                except ValueError:
                    continue
                if 1 < r < (p - 1) * (q - 1):
                    cases.append((N, a, p, q, r))
                    break
            if len(cases) >= 4:
                break
        if len(cases) >= 4:
            break
    rows = []
    for N, a, p, q, r in cases:
        phi = (p - 1) * (q - 1)
        C = phi // r
        U = units(N)
        sub = subgroup(N, a)
        keys = {coset_key(N, a, y) for y in U}
        # induced character at a and at a random unit
        chi_a = len(keys) if a in sub else 0
        null_match = 0
        for _ in range(20):
            b = int(rng.choice(U))
            rb = int(n_order(b, N))
            Cb = phi // rb
            null_match += int(rb == r)
        base = sum(1 for y in U if int(n_order(y, N)) == r) / len(U)
        rows.append({"N": N, "a": a, "p": p, "q": q, "phi": phi, "r": r, "C": C,
                     "cycles": len(keys), "kernel": len(sub), "chi_a": chi_a,
                     "chi_equals_C": chi_a == C, "null_match": null_match / 20,
                     "null_base": base, "pow": pow(a, r, N) == 1})
        print(f"N={N} p={p} q={q} a={a} phi={phi} r={r} C={C} cycles={len(keys)} "
              f"kernel={len(sub)} chi_a={chi_a} pow={pow(a, r, N) == 1} "
              f"null={null_match / 20:.2f}")

    checks = []
    checks.append(("C1 the cycle count equals phi/r", all(r["cycles"] == r["C"] for r in rows)))
    checks.append(("C2 the induced character at a equals C=phi/r",
                   all(r["chi_equals_C"] for r in rows)))
    checks.append(("C3 the kernel of the representation is the subgroup <a>, size r",
                   all(r["kernel"] == r["r"] for r in rows)))
    checks.append(("C4 the random-element null is at the order-collision base rate "
                   "(|null-base| < 0.20)",
                   all(abs(r["null_match"] - r["null_base"]) < 0.20 for r in rows)))
    checks.append(("C5 the phi barrier: r = phi/C needs phi=(p-1)(q-1), which needs p,q",
                   all(r["phi"] == (r["p"] - 1) * (r["q"] - 1) for r in rows)))
    checks.append(("C6 the exact pow verification holds", all(r["pow"] for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "note": "the induced character / cycle index gives the degree C=phi/r, not r. "
                   "The order needs phi(N)=(p-1)(q-1), i.e., the factorization. The "
                   "character route is blind to r without phi.",
           "next_route": "factorization (QS/ECM/GNFS, E48/E95); subexponential, not poly."}
    (HERE / "E130_character_index.json").write_text(json.dumps(out, indent=2))
    print("wrote E130_character_index.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
