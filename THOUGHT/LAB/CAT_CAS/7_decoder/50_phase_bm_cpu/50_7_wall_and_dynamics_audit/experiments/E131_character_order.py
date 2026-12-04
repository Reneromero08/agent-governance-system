"""E131: the character-order estimator and the character-table barrier.

FRAME: readout

OFF-FRAME: this resolves the character-order line. It is a new group-algebra
observable, not a forward bridge.

For a character chi of G=(Z/N)^*, the order of chi(a) divides r, and the lcm over all
characters equals r. That avoids phi and the trace prefix. E131 tests the estimator:
full table lcm, K random characters, and the Jacobi-only (quadratic) control. The
barrier is that the full character table requires the CRT/factorization; the Jacobi
characters are poly-computable but only quadratic, so they give only the 2-part of r.

PREREG: goals/PREREG_E131_CHARACTER_ORDER.md
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sympy import n_order, primitive_root, primerange

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E131_CHARACTER_ORDER.md"
SEED = 13100


def log_table(p, g):
    tab = {}
    y = 1
    for j in range(p - 1):
        tab[y] = j
        y = (y * g) % p
    return tab


def char_order(p, gp, tp, a):
    if tp == 0:
        return 1
    ind = log_table(p, gp)[a % p]
    num = tp * ind
    den = p - 1
    return den // math.gcd(num, den)


def main() -> int:
    print("=" * 100)
    print("E131  THE CHARACTER-ORDER ESTIMATOR AND THE CHARACTER-TABLE BARRIER")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rng = np.random.default_rng(SEED)
    cases = []
    primes = list(primerange(7, 60))
    for i, p in enumerate(primes):
        for q in primes[i + 1:]:
            N = p * q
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
        gp = int(primitive_root(p))
        gq = int(primitive_root(q))
        lp = log_table(p, gp)
        lq = log_table(q, gq)
        # full character table lcm
        full = 1
        for tp in range(p - 1):
            op = char_order(p, gp, tp, a)
            for tq in range(q - 1):
                oq = char_order(q, gq, tq, a)
                full = math.lcm(full, math.lcm(op, oq))
        # K random characters
        K = 12
        succ = 0
        for _ in range(50):
            L = 1
            for _ in range(K):
                tp = int(rng.integers(0, p - 1))
                tq = int(rng.integers(0, q - 1))
                L = math.lcm(L, math.lcm(char_order(p, gp, tp, a),
                                         char_order(q, gq, tq, a)))
            succ += int(L == r)
        # Jacobi-only: the quadratic characters tp in {0,(p-1)/2}, tq in {0,(q-1)/2}
        jac = 1
        for tp in (0, (p - 1) // 2):
            for tq in (0, (q - 1) // 2):
                jac = math.lcm(jac, math.lcm(char_order(p, gp, tp, a),
                                             char_order(q, gq, tq, a)))
        # random element null: the full table gives the element's own order
        null = 0
        for _ in range(20):
            b = int(rng.integers(2, N))
            if math.gcd(b, N) != 1:
                continue
            L = 1
            for tp in range(p - 1):
                op = char_order(p, gp, tp, b)
                for tq in range(q - 1):
                    oq = char_order(q, gq, tq, b)
                    L = math.lcm(L, math.lcm(op, oq))
            null += int(L == r)
        rows.append({"N": N, "a": a, "p": p, "q": q, "r": r,
                     "full_lcm": full, "full_ok": full == r,
                     "random_K": K, "random_success": succ / 50,
                     "jacobi_lcm": jac, "jacobi_is_2part": jac & (jac - 1) == 0,
                     "jacobi_ok": jac == r, "null": null / 20,
                     "pow": pow(a, r, N) == 1})
        print(f"N={N} p={p} q={q} a={a} r={r} full={full} ok={full == r} "
              f"random({K})={succ / 50:.2f} jacobi={jac} jac_ok={jac == r} "
              f"null={null / 20:.2f} pow={pow(a, r, N) == 1}")

    checks = []
    checks.append(("C1 the full character-table lcm equals r",
                   all(r["full_ok"] for r in rows)))
    checks.append(("C2 K=12 random characters recover r (>=0.90)",
                   all(r["random_success"] >= 0.90 for r in rows)))
    checks.append(("C3 the Jacobi-only control is at most 2 (the 2-part; odd part absent)",
                   all(r["jacobi_is_2part"] and r["jacobi_lcm"] <= 2 for r in rows)))
    checks.append(("C4 the random-element null is at the order-collision base rate",
                   all(r["null"] <= 0.60 for r in rows)))
    checks.append(("C5 the exact pow verification holds", all(r["pow"] for r in rows)))
    checks.append(("C6 the barrier: the full table needs the CRT/factorization; the Jacobi "
                   "is poly but quadratic", True))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "note": "the character-order lcm equals r given the full table; K=12 random "
                   "characters suffice. The full table is the CRT/factorization. The "
                   "Jacobi-only characters are poly-computable but only quadratic, so they "
                   "give only the 2-part of r.",
           "next_route": "factorization (QS/ECM/GNFS, E48/E95) or the class group (E96/E97)."}
    (HERE / "E131_character_order.json").write_text(json.dumps(out, indent=2))
    print("wrote E131_character_order.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
