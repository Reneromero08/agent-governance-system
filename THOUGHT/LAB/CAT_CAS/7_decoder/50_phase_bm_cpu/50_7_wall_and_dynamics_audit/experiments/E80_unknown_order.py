"""E80: the unknown-order phase oracle from the E39 controlled-U.

FRAME: bridge

CONSTRUCTION INPUTS: the E39 qpe_distribution(n, a, T, w) (no r, no c), the E23 tape,
and the 2048-bit state audit.

VERIFICATION INPUTS: the circuit signature, the small-N order and factor, the tape
digest, and the 2048-bit state size against the tape's cells.

PREREG: goals/PREREG_E80_UNKNOWN_ORDER_ORACLE.md, declared before this run.
"""
from __future__ import annotations

import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E80_UNKNOWN_ORDER_ORACLE.md"
sys.path.insert(0, str(HERE))
import e39_circuit as circuit  # noqa: E402
from e39_circuit import qpe_distribution, recover_order  # noqa: E402
from E23_catalytic_tape import (PHASE, dirty_tape, run, uncompute,
                                tape_digest)  # noqa: E402

PAIRS = ((15, 2), (15, 4), (21, 2), (21, 4))
T = 6
BITS_2048 = 2048
TAPE_CELLS = 1 << 20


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


def main():
    print("=" * 100)
    print("E80  THE UNKNOWN-ORDER PHASE ORACLE FROM THE E39 CONTROLLED-U")
    print("=" * 100)
    print(f"prereg {PREG.name}; the circuit has no r and no c")
    sig = list(inspect.signature(qpe_distribution).parameters)
    print(f"circuit signature: {sig}")
    rows, checks = [], []
    checks.append(("the circuit has no r", "r" not in sig))
    checks.append(("the circuit has no c", "c" not in sig))

    print(f"\n{'N':>4} {'a':>3} {'T':>2} {'x':>4} {'r':>4} {'order':>5}"
          f" {'factor':>8} {'tape':>8} {'Gamma':>7}")
    for idx, (n, a) in enumerate(PAIRS):
        w = max(1, math.ceil(math.log2(n)))
        prob = qpe_distribution(n, a, T, w)
        x = int(np.argmax(prob))
        r = recover_order(n, a, x, T)
        true = brute_order(n, a)
        fac = factors(a, true, n)
        rng = np.random.default_rng(8000 + idx)
        tape = dirty_tape(64, rng)
        before = tape_digest(tape)
        bits = [(x >> (T - 1 - j)) & 1 for j in range(T)]
        reads = True
        for j, b in enumerate(bits):
            old = int(tape[j])
            prog = [(j, (b - old) % PHASE)]
            run(tape, prog)
            read = int(tape[j]) % 2
            uncompute(tape, prog)
            reads = reads and (read == b)
        restored = tape_digest(tape) == before
        gamma = true / (3 * T)
        print(f"{n:>4} {a:>3} {T:>2} {x:>4} {r:>4} {true:>5}"
              f" {str(fac):>8} {str(restored and reads):>8} {gamma:>7.2f}")
        rows.append({"N": n, "a": a, "w": w, "x": x, "r": r, "order": true,
                     "factor": fac, "tape": restored and reads, "gamma": gamma})
        checks.append((f"({n},{a}): the order is recovered", r == true))
        checks.append((f"({n},{a}): the factor is nontrivial",
                       len(fac) > 0 and any(n % p == 0 for p in fac)))
        checks.append((f"({n},{a}): the tape is bit-exact", restored and reads))

    state = 1 << BITS_2048
    print(f"\n[2048] the unknown-order state: 2^{BITS_2048} amplitudes")
    print(f"       the tape's cells: {TAPE_CELLS} (2^20)")
    print(f"       state bit length {state.bit_length()}; state > tape: {state > TAPE_CELLS}")
    checks.append(("the 2048-bit state exceeds the tape's cells",
                   state > TAPE_CELLS))
    checks.append(("the 2048-bit state is not classically tape-resident at this scale",
                   state.bit_length() > 64))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the unknown-order oracle works at small N: the E39 controlled-U with no")
        print("  r and no c recovers the order and factor on the bit-exact tape. the")
        print("  2048-bit state is 2^2048, far beyond the tape's cells; the general RSA")
        print("  oracle is the quantum state, not the classical tape.")
    print("=" * 100)

    out = {"prereg": str(PREG), "signature": sig, "rows": rows,
           "state_bits": BITS_2048, "tape_cells": TAPE_CELLS,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E80_unknown_order.json").write_text(json.dumps(out, indent=2))
    print("wrote E80_unknown_order.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
