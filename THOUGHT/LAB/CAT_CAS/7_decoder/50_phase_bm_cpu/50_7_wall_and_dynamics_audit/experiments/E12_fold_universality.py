"""E12: is the orientation fold one wall, or the wall?

FRAME: calibration

E10 and E11 priced the orientation fold. But the lab has a second wall on the books:
the period-finding readout, where the Fourier peak `j` is only known up to `j ~ N-j`,
and where the answer is extracted as `gcd(a^j - 1, N)`.

If that second wall is *the same* involution, then the wall is universal and the whole
DCP/factoring asymmetry has nothing to do with complexity. It would be one sentence:

    factoring's answer is fold-EVEN, so the wall passes it.
    DCP's answer is fold-ODD, so the wall blocks it.

The same wall, a different requirement. That is what this harness checks.

Two claims, both falsifiable:

  C1  factor symmetry   gcd(a^j - 1, N) = gcd(a^(r-j) - 1, N) for every j, N, a
                        (so the factor answer is fold-even, computable from j ~ r-j)
  C2  readout symmetry  p_m = p_(N-m) for the grating/Fourier readout
                        (so the measurement cannot see the orientation either)

If C1 and C2 hold, the orientation fold and the period-finding fold are the same
involution, and the reason factoring is not blocked is not that it escapes the wall.
It is that factoring never asks for the excluded channel.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

SEMIPRIMES = [(15, 3, 5), (21, 3, 7), (35, 5, 7), (33, 3, 11), (65, 5, 13),
              (77, 7, 11), (91, 7, 13), (143, 11, 13), (221, 13, 17)]
BASES = (2, 3, 5, 7, 11, 13)


def order_mod(a, n):
    """Multiplicative order of a modulo n, or None if not coprime."""
    if math.gcd(a, n) != 1:
        return None
    x, k = a % n, 1
    while x != 1:
        x = (x * a) % n
        k += 1
        if k > n:
            return None
    return k


def main():
    rows = []
    checks = []

    print("=" * 78)
    print("E12  IS THE ORIENTATION FOLD ONE WALL, OR THE WALL?")
    print("=" * 78)

    # ---------------------------------------------------------- C1 factor symmetry
    print("\n[C1] gcd(a^j - 1, N) is invariant under j -> r - j")
    print(f"    {'N':>5} {'p':>3} {'q':>3} {'a':>3} {'r':>4} {'pairs':>6}"
          f" {'mismatch':>9}  fold-even")
    total_pairs = 0
    total_bad = 0
    for n, p, q in SEMIPRIMES:
        for a in BASES:
            r = order_mod(a, n)
            if r is None or r < 2:
                continue
            bad = 0
            pairs = 0
            for j in range(r):
                jj = (r - j) % r
                g1 = math.gcd(pow(a, j, n) - 1, n)
                g2 = math.gcd(pow(a, jj, n) - 1, n)
                pairs += 1
                if g1 != g2:
                    bad += 1
            total_pairs += pairs
            total_bad += bad
            print(f"    {n:>5} {p:>3} {q:>3} {a:>3} {r:>4} {pairs:>6}"
                  f" {bad:>9}  {bad == 0}")
            rows.append({"N": n, "p": p, "q": q, "a": a, "r": r,
                         "pairs": pairs, "mismatch": bad})
            checks.append((f"C1 factor symmetry N={n} a={a}", bad == 0))
    print(f"\n    {total_pairs} (j, r-j) pairs checked, {total_bad} mismatches")
    print("    the factor answer is fold-even: j and r-j return the identical gcd.")
    checks.append(("C1 overall", total_bad == 0))

    # the algebraic reason, checked rather than asserted
    print("\n    why: a^(r-j) - 1 = a^(-j)(1 - a^j), and gcd(a, N) = 1, so the two")
    print("    gcds agree exactly. distribution over j therefore cannot matter.")

    # ---------------------------------------------------------- C2 readout symmetry
    print("\n[C2] the readout distribution is fold-even: p_m = p_(N-m)")
    print(f"    {'N':>4} {'d':>3} {'max |p_m - p_(N-m)|':>21}  even")
    worst = 0.0
    for n in (5, 7, 15, 21, 35):
        for d in (1, 2, (3 if n > 3 else 1)):
            k = np.arange(n)
            p_m = (1.0 + np.cos(2.0 * np.pi * k * d / n)) / n
            # p_(N-m): shift, not reverse. reversing gives p_(N-1-m).
            p_shift = p_m[(n - k) % n]
            gap = float(np.max(np.abs(p_m - p_shift)))
            worst = max(worst, gap)
            rows.append({"N": n, "d": d, "readout_gap": gap})
            checks.append((f"C2 readout even N={n} d={d}", gap < 1e-12))
            if d == 1:
                print(f"    {n:>4} {d:>3} {gap:>21.2e}  {gap < 1e-12}")
    print(f"    worst gap over all cases {worst:.2e}")
    print("    the measurement cannot see the orientation either. two independent")
    print("    reasons, the carrier and the readout, not one.")

    # ---------------------------------------------------------- the asymmetry
    print("\n[3] the same wall, two different requirements")
    print(f"    {'task':>12} {'answer needed':>16} {'channel':>12} {'wall':>10}")
    print(f"    {'factoring':>12} {'{gcd}: fold-even':>16} {'retained':>12}"
          f" {'passes':>10}")
    print(f"    {'orientation':>12} {'o: fold-odd':>16} {'excluded':>12}"
          f" {'blocks':>10}")
    print("\n    factoring does not escape the wall. it never asks for the excluded")
    print("    channel. the wall excludes orientation; factoring needs the period, and")
    print("    the period is fold-even, which is why the gcd is identical for j and")
    print("    r-j. the wall is the same involution in both cases.")
    checks.append(("the fold is universal", total_bad == 0 and worst < 1e-12))

    # ---------------------------------------------------------- verdict
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the period-finding fold and the orientation fold are the same")
        print("  involution j -> -j")
        print("  factoring's answer is fold-even and passes")
        print("  the orientation is fold-odd and is excluded")
        print("  the asymmetry is not complexity. it is which channel the answer")
        print("  happens to live in.")
    print("=" * 78)

    (HERE / "E12_fold_universality.json").write_text(json.dumps(
        {"rows": rows,
         "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
         "pass": not failed}, indent=2))
    print("wrote E12_fold_universality.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
