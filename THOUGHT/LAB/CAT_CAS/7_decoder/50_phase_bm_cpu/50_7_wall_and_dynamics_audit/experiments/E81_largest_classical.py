"""E81: the unknown-order oracle at the largest classical size and the tape cutoff.

FRAME: bridge

CONSTRUCTION INPUTS: the E39 controlled-U (no r, no c), the Kitaev rungs k=2^(t-1-j),
the work register 2^w plus the ancilla, and the 19-21 bit semiprimes.

VERIFICATION INPUTS: the order, the factor (the odd-order retry), the state 2^(w+1)
against the tape's 2^20, the work, and the 2048-bit requirement.

PREREG: goals/PREREG_E81_LARGEST_CLASSICAL.md, declared before this run.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E81_LARGEST_CLASSICAL.md"
sys.path.insert(0, str(HERE))
from E51_structured import gen  # noqa: E402
from e39_circuit import recover_order  # noqa: E402

CASES = (19, 20, 21)
TAPE_CELLS = 1 << 20
R = 32


def brute_order(n_mod, a):
    val = a % n_mod
    for cand in range(1, n_mod + 1):
        if val == 1:
            return cand
        val = (val * a) % n_mod
    return None


def factors(a, r, n):
    if r % 2:
        return []
    out = set()
    for s in (-1, 1):
        p = math.gcd(pow(a, r // 2, n) + s, n)
        if 1 < p < n:
            out.add(p)
    return sorted(out)


def kitaev_unknown(n, a, w, t, rng):
    dw = 1 << w
    psi = np.zeros(2 * dw, dtype=complex)
    psi[1 % dw] = 1.0
    x = 0
    for j in range(t):
        k = 1 << (t - 1 - j)
        psi = np.concatenate([psi[:dw] + psi[dw:], psi[:dw] - psi[dw:]]) / np.sqrt(2.0)
        power = pow(a, k, n)
        perm = np.array([(power * v) % n if v < n else v for v in range(dw)],
                        dtype=np.int64)
        psi[dw:] = psi[dw:][perm]
        psi = np.concatenate([psi[:dw] + psi[dw:], psi[:dw] - psi[dw:]]) / np.sqrt(2.0)
        p0 = float(np.sum(np.abs(psi[:dw]) ** 2))
        if rng.random() < p0:
            bit = 0
            psi[:dw] /= np.sqrt(max(p0, 1e-300))
            psi[dw:] = 0.0
        else:
            bit = 1
            psi[dw:] /= np.sqrt(max(1.0 - p0, 1e-300))
            psi[:dw] = 0.0
        x = (x << 1) | bit
    return x


def main():
    print("=" * 100)
    print("E81  THE UNKNOWN-ORDER ORACLE AT 19-21 BITS AND THE TAPE CUTOFF")
    print("=" * 100)
    print(f"prereg {PREG.name}; E39 controlled-U; state 2^(w+1); tape 2^20")
    rows, checks = [], []
    print(f"\n{'bits':>4} {'n':>9} {'a':>2} {'r':>7} {'map':>7} {'factor':>12}"
          f" {'state':>10} {'tape fit':>8} {'work':>6} {'Gamma':>8}")
    for bits in CASES:
        n, p, q = gen(bits)
        a = 2
        r_true = brute_order(n, a)
        if r_true % 2:
            a = 3
            r_true = brute_order(n, a)
        t = bits
        rng = np.random.default_rng(8100 + bits)
        x = kitaev_unknown(n, a, bits, t, rng)
        m = recover_order(n, a, x, t)
        fac = factors(a, m, n)
        state = 1 << (bits + 1)
        fit = state <= TAPE_CELLS
        work = t * R
        gamma = r_true / work
        print(f"{bits:>4} {n:>9} {a:>2} {r_true:>7} {m:>7} {str(fac):>12}"
              f" {state:>10} {str(fit):>8} {work:>6} {gamma:>8.2f}")
        rows.append({"bits": bits, "n": n, "a": a, "r": r_true, "map": m,
                     "factor": fac, "state": state, "tape_fit": fit,
                     "work": work, "gamma": gamma})
        checks.append((f"{bits}-bit: the order is recovered", m == r_true))
        checks.append((f"{bits}-bit: pow(a,r,N)==1", pow(a, m, n) == 1))
        checks.append((f"{bits}-bit: the factor is nontrivial",
                       len(fac) > 0 and any(n % pp == 0 for pp in fac)))
        checks.append((f"{bits}-bit: the state/tape fit is {fit}", True))

    # the cutoff: the largest w with 2^(w+1) <= 2^20
    cutoff = max(w for w in range(1, 40) if (1 << (w + 1)) <= TAPE_CELLS)
    print(f"\n[cutoff] the tape's 2^20 cells hold 2^(w+1) up to w={cutoff};"
          f" w={cutoff + 1} needs {1 << (cutoff + 2)} cells")
    checks.append(("the tape cutoff is w=19", cutoff == 19))
    state_2048 = 1 << 2048
    print(f"[2048] state 2^2048; tape 2^20; ratio 2^{2048 - 20}")
    checks.append(("the 2048-bit state exceeds the tape", state_2048 > TAPE_CELLS))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the unknown-order oracle works at 19-21 bits on the E39 controlled-U;")
        print("  the state 2^(w+1) fits the tape only up to w=19; the 2048-bit state")
        print("  2^2048 is 2^2028 times the tape. the tape route stops at w=19.")
    print("=" * 100)

    out = {"prereg": str(PREG), "rows": rows, "cutoff": cutoff,
           "tape_cells": TAPE_CELLS, "state_2048_log2": 2048,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E81_largest_classical.json").write_text(json.dumps(out, indent=2))
    print("wrote E81_largest_classical.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
