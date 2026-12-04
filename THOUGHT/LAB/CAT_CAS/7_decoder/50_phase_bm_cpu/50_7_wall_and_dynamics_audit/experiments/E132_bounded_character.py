"""E132: the bounded-order character barrier and the ECM/class-group baseline.

FRAME: readout

OFF-FRAME: this resolves the higher-character line. It is a new group-algebra
observable, not a forward bridge.

A character of fixed order k (quartic, cubic, ...) is poly-computable via reciprocity;
its order divides k, so it constrains only the k-part of r. The lcm of all character
orders <= B covers only the B-bounded part of r (the product of prime powers <= B). The
large factor of r needs a character of order Omega(r), which is not poly-computable.

E132 measures the full lcm, the B-bounded lcm, the missing cofactor, the exact pow, and
the random-element null, then names the ECM/class-group baseline as the next route.

PREREG: goals/PREREG_E132_BOUNDED_CHARACTER.md
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sympy import factorint, n_order, primitive_root, primerange

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E132_BOUNDED_CHARACTER.md"
SEED = 13200
B = 12


def log_table(p, g):
    tab = {}
    y = 1
    for j in range(p - 1):
        tab[y] = j
        y = (y * g) % p
    return tab


def char_order(p, gp, tp, a, tab):
    if tp == 0:
        return 1
    ind = tab[a % p]
    num = tp * ind
    den = p - 1
    return den // math.gcd(num, den)


def bounded_part(r, B):
    """Product over primes p<=B of p^e with e the largest power p^e <= B (capped by r)."""
    s = 1
    for p, e in factorint(r).items():
        if p > B:
            continue
        ee = 0
        while ee + 1 <= e and p ** (ee + 1) <= B:
            ee += 1
        s *= p ** ee
    return s


def main() -> int:
    print("=" * 100)
    print("E132  THE BOUNDED-ORDER CHARACTER BARRIER")
    print("=" * 100)
    print(f"prereg {PREG.name}; B={B}")
    rng = np.random.default_rng(SEED)
    # p=7 gives r_p=3; q with 2 a primitive root gives a large r_q.
    cases = []
    for q in primerange(30, 400):
        try:
            rq = int(n_order(2, q))
        except ValueError:
            continue
        if rq != q - 1:
            continue
        fac = factorint(q - 1)
        if any(p > B for p in fac):
            r = math.lcm(3, rq)
            cases.append((7 * q, 2, 7, q, r))
        if len(cases) >= 4:
            break
    rows = []
    for N, a, p, q, r in cases:
        gp = int(primitive_root(p))
        gq = int(primitive_root(q))
        tp_tab = log_table(p, gp)
        tq_tab = log_table(q, gq)
        orders = []
        for tp in range(p - 1):
            op = char_order(p, gp, tp, a, tp_tab)
            for tq in range(q - 1):
                oq = char_order(q, gq, tq, a, tq_tab)
                orders.append(math.lcm(op, oq))
        full = 1
        for d in orders:
            full = math.lcm(full, d)
        small = 1
        for d in orders:
            if d <= B:
                small = math.lcm(small, d)
        bp = bounded_part(r, B)
        cof = r // small if small else None
        null_match = 0
        for _ in range(20):
            b = int(rng.integers(2, N))
            if math.gcd(b, N) != 1:
                continue
            null_match += int(pow(a, b, N) == 1)
        rows.append({"N": N, "a": a, "p": p, "q": q, "r": r,
                     "full_lcm": full, "full_ok": full == r,
                     "small_lcm": small, "bounded_part": bp,
                     "small_ok": small == bp, "cofactor": cof,
                     "cofactor_ok": cof is not None and cof > 1,
                     "pow_small": pow(a, small, N) == 1,
                     "pow_full": pow(a, r, N) == 1,
                     "null": null_match / 20})
        print(f"N={N} p={p} q={q} r={r} full={full} ok={full == r} "
              f"small({B})={small} bounded_part={bp} ok={small == bp} "
              f"cofactor={cof} pow(small)={pow(a, small, N) == 1} "
              f"pow(r)={pow(a, r, N) == 1} null={null_match / 20:.2f}")

    checks = []
    checks.append(("C1 the full character-table lcm equals r",
                   all(x["full_ok"] for x in rows)))
    checks.append(("C2 the order<=B lcm equals the B-bounded part of r",
                   all(x["small_ok"] for x in rows)))
    checks.append(("C3 the cofactor is >1 and pow(a,small,N)!=1",
                   all(x["cofactor_ok"] and not x["pow_small"] for x in rows)))
    checks.append(("C4 the exact pow holds for the full r",
                   all(x["pow_full"] for x in rows)))
    checks.append(("C5 the barrier: the bounded-order characters miss the large cofactor",
                   all(x["cofactor_ok"] for x in rows)))
    checks.append(("C6 the random-element null is not a signal (<=0.60)",
                   all(x["null"] <= 0.60 for x in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "B": B, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "note": "the order<=B characters give the B-bounded part of r; the large "
                   "cofactor needs an order-Omega(r) character, which is not "
                   "poly-computable. The fixed-order Jacobi/quartic/cubic symbols are "
                   "poly via reciprocity but only cover bounded orders.",
           "next_route": "ECM/class group baseline (E95/E96/E97): subexponential/sqrt, "
                          "smoothness of p-1 or the class group order, not r."}
    (HERE / "E132_bounded_character.json").write_text(json.dumps(out, indent=2))
    print("wrote E132_bounded_character.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
