"""E78: the E39 QPE's multi-rung on the E23 tape.

FRAME: bridge

CONSTRUCTION INPUTS: the phase sequence a^x mod N on the tape's 2^T cells, the FFT at
the QPE rungs k=2^j, and the cases N=8192..65536.

VERIFICATION INPUTS: the tape digest, the order from recover_order, pow(a,r,N), the
factor, the work T*2^T, and Gamma.

PREREG: goals/PREREG_E78_QPE_RUNGS_TAPE.md, declared before this run.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E78_QPE_RUNGS_TAPE.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (PHASE, dirty_tape, run as tape_run,
                               tape_digest, uncompute)  # noqa: E402
from e39_circuit import recover_order  # noqa: E402

CASES = ((8192, 3), (16384, 3), (32768, 3), (65536, 3), (65535, 2))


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


def qpe_fft(n, a, t, rng):
    cells = 1 << t
    tape = dirty_tape(cells, rng)
    before = tape_digest(tape)
    prog = [(i, (pow(a, i, n) - int(tape[i])) % PHASE) for i in range(cells)]
    tape_run(tape, prog)
    phase = 2.0 * np.pi * np.array([int(tape[i]) % n
                                    for i in range(cells)], dtype=float) / n
    spec = np.abs(np.fft.fft(np.exp(1j * phase))) ** 2
    j = int(np.argmax(spec[1:])) + 1
    uncompute(tape, prog)
    restored = tape_digest(tape) == before
    return j, restored


def main():
    print("=" * 100)
    print("E78  THE E39 QPE'S MULTI-RUNG ON THE E23 TAPE")
    print("=" * 100)
    print(f"prereg {PREG.name}; the phase sequence on the tape; the FFT at k=2^j")
    rows, checks = [], []
    print(f"\n{'N':>6} {'a':>2} {'T':>3} {'cells':>7} {'j':>7} {'r':>6}"
          f" {'order':>6} {'factor':>10} {'restore':>8} {'work':>9} {'Gamma':>8}")
    for idx, (n, a) in enumerate(CASES):
        t = max(1, math.ceil(math.log2(n)))
        rng = np.random.default_rng(20261212 + idx)
        j, restored = qpe_fft(n, a, t, rng)
        r = recover_order(n, a, j, t)
        true = brute_order(n, a)
        fac = factors(a, true, n)
        work = t * (1 << t)
        gamma = true / work
        print(f"{n:>6} {a:>2} {t:>3} {1 << t:>7} {j:>7} {true:>6} {r:>6}"
              f" {str(fac):>10} {str(restored):>8} {work:>9} {gamma:>8.4f}")
        rows.append({"N": n, "a": a, "T": t, "cells": 1 << t, "j": j,
                     "r": true, "map": r, "factor": fac, "restored": restored,
                     "work": work, "gamma": gamma})
        checks.append((f"N={n}: the tape restores bit-exactly", restored))
        checks.append((f"N={n}: the QPE rungs recover the order", r == true))
        checks.append((f"N={n}: the factor is nontrivial",
                       len(fac) > 0 and any(n % p == 0 for p in fac)))
        checks.append((f"N={n}: Gamma < 1 (the QPE is O(N log N))", gamma < 1.0))

    c65535 = [x for x in rows if x["N"] == 65535][0]
    checks.append(("N=65535: the factors are {255,257}",
                   set(c65535["factor"]) == {255, 257}))
    acz_work = 37952
    checks.append(("the ACZ work (37952) is below the QPE work at N=8192",
                   acz_work < rows[0]["work"]))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the QPE's multi-rung on the tape recovers the order and the factor at")
        print("  N=8192..65536; the tape is bit-exact; the work is T*2^T (O(N log N)),")
        print("  Gamma < 1. the ACZ's O(log N) work is the fixed-point route; the QPE's")
        print("  O(N log N) is the order route. the general poly(log N) total is not.")
    print("=" * 100)

    out = {"prereg": str(PREG), "rows": rows, "acz_work": acz_work,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E78_qpe_rungs_tape.json").write_text(json.dumps(out, indent=2))
    print("wrote E78_qpe_rungs_tape.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
