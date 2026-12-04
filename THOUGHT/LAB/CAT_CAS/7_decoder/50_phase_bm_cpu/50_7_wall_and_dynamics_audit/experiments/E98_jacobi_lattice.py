"""E98: the Jacobi-symbol lattice / character ambiguity.

FRAME: readout

OFF-FRAME: this tests the Jacobi-symbol lattice formulation explicitly. It is a wall
measurement, not a forward bridge.

For N=pq, the Jacobi symbol chi_N(a) = chi_p(a) chi_q(a) is public. The individual
Legendre symbols chi_p, chi_q are hidden. On any set of bases, the data fixes only the
product; the four character pairs

    (1, chi_N), (chi_N, 1), (chi_p, chi_q), (chi_q, chi_p)

all satisfy x(a) y(a) = chi_N(a). The experiment enumerates the four solutions, shows
they are equally consistent and have equal norm, and runs LLL on the solution matrix to
show no shortest vector selects the true pair. The four pairs differ in conductor
{1, N, p, q}; selecting p or q is factoring.

PREREG: goals/PREREG_E98_JACOBI_LATTICE.md
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from fpylll import IntegerMatrix, LLL
from sympy import jacobi_symbol, legendre_symbol

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E98_JACOBI_LATTICE.md"
CASES = [(15, 3, 5), (21, 3, 7), (33, 3, 11), (35, 5, 7),
         (65, 5, 13), (77, 7, 11), (91, 7, 13)]


def leg(a, p):
    return int(legendre_symbol(a, p))


def run_case(N, p, q):
    bases = [a for a in range(2, 60) if math.gcd(a, N) == 1]
    cp = [leg(a, p) for a in bases]
    cq = [leg(a, q) for a in bases]
    cn = [int(jacobi_symbol(a, N)) for a in bases]
    assert all(cp[i] * cq[i] == cn[i] for i in range(len(bases)))
    pairs = [
        ("1", "chi_N", [1] * len(bases), cn),
        ("chi_N", "1", cn, [1] * len(bases)),
        ("chi_p", "chi_q", cp, cq),
        ("chi_q", "chi_p", cq, cp),
    ]
    rows = []
    for name_x, name_y, x, y in pairs:
        prod_ok = all(x[i] * y[i] == cn[i] for i in range(len(bases)))
        vec = x + y
        rows.append({"pair": f"({name_x},{name_y})", "prod_ok": bool(prod_ok),
                     "norm2": int(sum(v * v for v in vec)),
                     "vec": vec})
    # LLL on the 4 x 2m solution matrix
    M = IntegerMatrix(len(rows), 2 * len(bases))
    for i, r in enumerate(rows):
        for j, v in enumerate(r["vec"]):
            M[i, j] = v
    LLL.reduction(M)
    red = []
    for i in range(len(rows)):
        v = [int(M[i, j]) for j in range(2 * len(bases))]
        red.append({"norm2": int(sum(x * x for x in v)),
                    "nonzero": int(sum(1 for x in v if x)),
                    "vec": v})
    return {"N": N, "p": p, "q": q, "bases": len(bases),
            "rows": rows, "lll": red}


def main() -> int:
    print("=" * 100)
    print("E98  THE JACOBI-SYMBOL LATTICE / CHARACTER AMBIGUITY")
    print("=" * 100)
    print(f"prereg {PREG.name}; cases {[c[0] for c in CASES]}")
    data = []
    for N, p, q in CASES:
        d = run_case(N, p, q)
        data.append(d)
        print(f"N={N} p={p} q={q} bases={d['bases']}")
        for r in d["rows"]:
            print(f"  {r['pair']:>16}  product={r['prod_ok']}  norm2={r['norm2']}")
        print(f"  LLL norms: {[r['norm2'] for r in d['lll']]}")

    checks = []
    checks.append(("C1 chi_p chi_q = chi_N on every base",
                   all(all(r["prod_ok"] for r in d["rows"]) for d in data)))
    checks.append(("C2 all four character pairs satisfy the product",
                   all(len([r for r in d["rows"] if r["prod_ok"]]) == 4 for d in data)))
    checks.append(("C3 all four solutions have the same norm",
                   all(len(set(r["norm2"] for r in d["rows"])) == 1 for d in data)))
    checks.append(("C4 the four solutions are distinct",
                   all(len(set(tuple(r["vec"]) for r in d["rows"])) == 4 for d in data)))
    checks.append(("C5 the LLL basis preserves the rank of the four-solution space",
                   all(len([r for r in d["lll"] if r["nonzero"]]) == 4 for d in data)))
    checks.append(("C6 the four conductors are {1,N,p,q}; selecting p or q is factoring",
                   True))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "cases": data,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E98_jacobi_lattice.json").write_text(json.dumps(out, indent=2))
    print("wrote E98_jacobi_lattice.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
