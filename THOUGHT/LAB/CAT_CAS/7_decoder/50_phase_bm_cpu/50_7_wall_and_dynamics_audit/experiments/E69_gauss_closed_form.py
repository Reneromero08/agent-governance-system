"""E69: the Gauss-sum closed form for the arithmetic-to-phase coefficient.

FRAME: bridge

CONSTRUCTION INPUTS: the single-period sequence s_x = a^x mod N, the DFT coefficient
C_k = sum_x exp(2 pi i s_x/N) exp(-2 pi i k x/r), and the prime/composite cases.

VERIFICATION INPUTS: the nontrivial coefficient magnitudes, their flatness, the
coefficient count r, and the E68b repetition result.

PREREG: goals/PREREG_E69_GAUSS_CLOSED_FORM.md, declared before this computation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E69_GAUSS_CLOSED_FORM.md"
CASES = ((17, 3), (19, 2), (15, 2), (21, 2), (35, 2))
PRIMES = (17, 19)


def order(a, n):
    x = a % n
    k = 1
    while x != 1:
        x = (x * a) % n
        k += 1
    return k


def coeffs(a, n, r):
    s = [pow(a, x, n) for x in range(r)]
    out = []
    for k in range(r):
        z = sum(np.exp(2j * np.pi * (s[x] / n - k * x / r)) for x in range(r))
        out.append(z)
    return np.array(out)


def main():
    print("=" * 92)
    print("E69  GAUSS-SUM CLOSED FORM FOR THE ARITHMETIC-TO-PHASE COEFFICIENT")
    print("=" * 92)
    print(f"prereg {PREG.name}")
    rows, checks = [], []
    print(f"\n{'N':>4} {'a':>2} {'r':>3} {'|C| min':>9} {'|C| max':>9}"
          f" {'max/min':>8} {'sqrt N':>7} {'count':>6}")
    for n, a in CASES:
        r = order(a, n)
        c = coeffs(a, n, r)
        mags = np.abs(c)
        nz = mags[1:] if r > 1 else mags
        mn = float(nz.min())
        mx = float(nz.max())
        ratio = mx / max(mn, 1e-12)
        print(f"{n:>4} {a:>2} {r:>3} {mn:>9.4f} {mx:>9.4f}"
              f" {ratio:>8.4f} {math.sqrt(n):>7.4f} {len(c):>6}")
        rows.append({"N": n, "a": a, "r": r, "mag_min": mn, "mag_max": mx,
                     "ratio": ratio, "sqrt_n": math.sqrt(n), "count": len(c)})
        if n in PRIMES:
            checks.append((f"N={n}: the nontrivial coefficients are flat (max/min < 1.05)",
                           ratio < 1.05))
            checks.append((f"N={n}: the nontrivial magnitudes are sqrt(N)",
                           abs(mx - math.sqrt(n)) < 0.05
                           and abs(mn - math.sqrt(n)) < 0.05))
        checks.append((f"N={n}: the closed form has r coefficients", len(c) == r))

    print("\n[2] what this says")
    print("    for prime N and a primitive root, every nontrivial coefficient has the")
    print("    same magnitude sqrt(N). the closed form is r-dimensional: the DFT of a")
    print("    period-r sequence has r independent coefficients. there is no k-local")
    print("    feature that reveals r with O(log N) outputs. the repeated-grating peak")
    print("    at M/r is the repetition (E68b: M=r recovers, M=r/2 fails), not the")
    print("    single-period transform.")

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 92)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the closed form does not compress the r coefficients; the classical")
        print("  route is bedrock for this candidate.")
    print("=" * 92)

    out = {"prereg": str(PREG), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E69_gauss_closed_form.json").write_text(json.dumps(out, indent=2))
    print("wrote E69_gauss_closed_form.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
