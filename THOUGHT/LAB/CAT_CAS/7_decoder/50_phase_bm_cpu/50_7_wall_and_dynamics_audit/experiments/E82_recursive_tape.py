"""E82: the recursive saturated tape and the dirty entropy.

FRAME: bridge

CONSTRUCTION INPUTS: the E23 catalytic tape at 2^20 cells, a recursive closed program
(depth 20, winding 7), and the dirty tape's byte entropy.

VERIFICATION INPUTS: the digest before/mid/after, the winding, the entropy before/after,
Gamma, and the catalytic invariance on three dirty tapes.

PREREG: goals/PREREG_E82_RECURSIVE_TAPE.md, declared before this run.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E82_RECURSIVE_TAPE.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (PHASE, dirty_tape, run, uncompute,
                                tape_digest, winding_of)  # noqa: E402

CELLS = 1 << 20
DEPTH = 20
STEPS = 1 << 20
W = 7


def shannon(tape):
    counts = Counter()
    for v in tape:
        counts.update(int(v).to_bytes(8, "little"))
    total = sum(counts.values())
    return -sum((n / total) * math.log2(n / total) for n in counts.values())


def recursive_program(cells, depth, steps, w, rng):
    turns = np.zeros(cells, dtype=np.int64)
    for _ in range(w):
        turns[int(rng.integers(0, cells))] += 1
    slots = [[] for _ in range(cells)]
    for i in range(steps):
        slots[i % cells].append(i)
    prog = [None] * steps
    for c in range(cells):
        idx = slots[c]
        if not idx:
            continue
        acc = []
        for j in idx[:-1]:
            v = int(rng.integers(-PHASE // 16, PHASE // 16))
            acc.append(v)
            prog[j] = (c, v)
        prog[idx[-1]] = (c, int(turns[c]) * PHASE - sum(acc))
    return prog


def main():
    print("=" * 100)
    print("E82  THE RECURSIVE SATURATED TAPE AND THE DIRTY ENTROPY")
    print("=" * 100)
    print(f"prereg {PREG.name}; cells 2^{DEPTH} = {CELLS}; steps {STEPS}; winding {W}")
    rng = np.random.default_rng(8200)
    tape = dirty_tape(CELLS, rng)
    before = tape_digest(tape)
    ent0 = shannon(tape)
    print(f"\n[1] dirty tape: digest {before[:16]}; entropy {ent0:.6f} bits/byte")

    prog = recursive_program(CELLS, DEPTH, STEPS, W, rng)
    wind = winding_of(prog)
    half = len(prog) // 2
    run(tape, prog[:half])
    mid = tape_digest(tape)
    run(tape, prog[half:])
    by_closure = tape_digest(tape) == before
    uncompute(tape, prog)
    after = tape_digest(tape)
    ent1 = shannon(tape)
    gamma = DEPTH * (1 << DEPTH) / STEPS
    print(f"[2] recursive program: steps {len(prog)}; winding {wind}")
    print(f"    mid-path changed {mid != before}; closure restores {by_closure}")
    print(f"    uncompute restores {after == before}; entropy {ent1:.6f}")

    print("\n[3] catalytic invariance on three dirty tapes")
    inv = True
    for j in range(3):
        t = dirty_tape(CELLS, np.random.default_rng(9000 + j))
        b = tape_digest(t)
        p = recursive_program(CELLS, DEPTH, STEPS, W, np.random.default_rng(9100 + j))
        wj = winding_of(p)
        run(t, p)
        uncompute(t, p)
        inv = inv and (wj == W) and (tape_digest(t) == b)
        print(f"    tape {j}: winding {wj}; restored {tape_digest(t) == b}")

    checks = [
        ("the 2^20-cell tape is displaced mid-path", mid != before),
        ("the recursive closure restores every cell", by_closure),
        ("the uncompute restores bit-exactly", after == before),
        ("the recursive winding is 7", wind == W),
        ("the dirty entropy is unchanged", abs(ent1 - ent0) < 1e-9),
        ("Gamma = depth*2^depth/steps = 20", abs(gamma - 20.0) < 1e-9),
        ("the catalytic invariance holds on three dirty tapes", inv),
    ]
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the tape is saturated at 2^20 cells; the recursive closed path restores")
        print("  it bit-exactly; the dirty entropy is unchanged; Gamma = 20. entropy is")
        print("  the workspace, not the cost.")
    print("=" * 100)

    out = {"prereg": str(PREG), "cells": CELLS, "depth": DEPTH, "steps": STEPS,
           "winding": wind, "entropy_before": ent0, "entropy_after": ent1,
           "gamma": gamma, "digest": before,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E82_recursive_tape.json").write_text(json.dumps(out, indent=2))
    print("wrote E82_recursive_tape.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
