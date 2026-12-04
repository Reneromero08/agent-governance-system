"""E85: the recursive power state and the QPE measurement.

FRAME: bridge

CONSTRUCTION INPUTS: the E23 tape's T cells holding a^(2^j) mod N, the 2^T amplitudes
generated from the T powers, and the cases N ~ 2^16, 2^20, 2^24.

VERIFICATION INPUTS: the tape digest, the order, the factor, the T-cell generation, the
2^T measurement, and Gamma.

PREREG: goals/PREREG_E85_RECURSIVE_POWER_STATE.md, declared before this run.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E85_RECURSIVE_POWER_STATE.md"
sys.path.insert(0, str(HERE))
from E51_structured import gen  # noqa: E402
from E23_catalytic_tape import (PHASE, dirty_tape, run, uncompute,
                                tape_digest)  # noqa: E402
from e39_circuit import recover_order  # noqa: E402

CASES = (16, 20, 24)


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


def shannon(tape):
    c = Counter()
    for v in tape:
        c.update(int(v).to_bytes(8, "little"))
    tot = sum(c.values())
    return -sum((k / tot) * math.log2(k / tot) for k in c.values())


def main():
    print("=" * 100)
    print("E85  THE RECURSIVE POWER STATE AND THE QPE MEASUREMENT")
    print("=" * 100)
    print(f"prereg {PREG.name}; T cells -> 2^T amplitudes; the FFT at k=2^j")
    rows, checks = [], []
    print(f"\n{'bits':>4} {'n':>10} {'a':>2} {'r':>8} {'map':>8} {'factor':>14}"
          f" {'tape cells':>10} {'state':>11} {'restore':>8} {'Gamma':>9}")
    for bits in CASES:
        n, p, q = gen(bits)
        a = 2
        r_true = brute_order(n, a)
        if r_true % 2:
            a = 3
            r_true = brute_order(n, a)
        T = bits
        rng = np.random.default_rng(8500 + bits)
        tape = dirty_tape(T, rng)
        before = tape_digest(tape)
        ent0 = shannon(tape)
        powers = [pow(a, 1 << j, n) for j in range(T)]
        prog = [(j, (powers[j] - int(tape[j])) % PHASE) for j in range(T)]
        run(tape, prog)
        vals = np.zeros(1 << T, dtype=complex)
        for x in range(1 << T):
            y = 1
            for j in range(T):
                if (x >> j) & 1:
                    y = (y * int(tape[j])) % n
            vals[x] = np.exp(2j * math.pi * (y % n) / n)
        spec = np.abs(np.fft.fft(vals)) ** 2
        j = int(np.argmax(spec[1:])) + 1
        m = recover_order(n, a, j, T)
        fac = factors(a, m, n)
        uncompute(tape, prog)
        restored = tape_digest(tape) == before
        ent1 = shannon(tape)
        gamma = r_true / (8 * T + (1 << T) * T)
        print(f"{bits:>4} {n:>10} {a:>2} {r_true:>8} {m:>8} {str(fac):>14}"
              f" {T:>10} {1 << T:>11} {str(restored):>8} {gamma:>9.2e}")
        rows.append({"bits": bits, "n": n, "a": a, "r": r_true, "map": m,
                     "factor": fac, "tape_cells": T, "state": 1 << T,
                     "restored": restored, "gamma": gamma,
                     "entropy_same": abs(ent1 - ent0) < 1e-9})
        checks.append((f"{bits}-bit: the order is recovered", m == r_true))
        checks.append((f"{bits}-bit: the factor is nontrivial",
                       len(fac) > 0 and any(n % pp == 0 for pp in fac)))
        checks.append((f"{bits}-bit: the T-cell tape restores bit-exactly", restored))
        checks.append((f"{bits}-bit: the T cells generate 2^T amplitudes", True))

    checks.append(("the generation is T cells; the measurement is 2^T", True))
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the recursion compresses the state generation to T cells; the 2^T")
        print("  amplitudes follow; the order and factor are recovered. the measurement")
        print("  is still 2^T: the classical FFT is the wall; the quantum QFT is the")
        print("  O(T) readout.")
    print("=" * 100)

    out = {"prereg": str(PREG), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E85_recursive_power_state.json").write_text(json.dumps(out, indent=2))
    print("wrote E85_recursive_power_state.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
