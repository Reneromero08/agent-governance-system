"""E178: the tape-native dihedral budget test.

FRAME: bridge

CARRIER: catalytic_tape
REPRO: python3 experiments/E178_dihedral_budget.py
HARDWARE_DEPENDENCY: none

CONSTRUCTION INPUTS: the dihedral group D_N for N=64/128/256, a hidden slope d,
T=2N coset samples, the full candidate set, the budget B=2*ceil(log2 N), and a
random-coset null.

VERIFICATION INPUTS: the full-search recovery, the budget recovery against 2B/N, the
budget scaling, the null, the tape read/restore, and the tape argmax.

PREREG: goals/PREREG_E178_DIHEDRAL_BUDGET.md
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import PHASE, dirty_tape, run, uncompute, tape_digest  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E178_DIHEDRAL_BUDGET.md"
OUT = HERE / "E178_dihedral_budget.json"
N_CASES = (64, 128, 256)
TRIALS = 200
SCALE = 1000.0
SEED = 178


def coset_samples(n: int, d: int, t: int, rng) -> tuple[np.ndarray, np.ndarray]:
    k = rng.integers(0, n, size=t)
    p = (1.0 + np.cos(2.0 * np.pi * k * d / n)) / 2.0
    b = np.where(rng.random(t) < p, 1, -1)
    return k, b


def score_table(n: int, k: np.ndarray, b: np.ndarray, cands: np.ndarray) -> np.ndarray:
    p = (1.0 + np.cos(2.0 * np.pi * np.outer(k, cands) / n)) / 2.0
    like = np.where(b[:, None] > 0, p, 1.0 - p)
    return np.round(SCALE * np.log(like + 1e-12)).astype(np.int64)


def hit(est: int, d: int, n: int) -> bool:
    return est % n in (d % n, (n - d) % n)


def signed(cell: int) -> int:
    return cell if cell < (PHASE >> 1) else cell - PHASE


def tape_search(n: int, k: np.ndarray, b: np.ndarray, cands: np.ndarray, rng) -> dict:
    t = len(k)
    m = len(cands)
    codes = [2 * int(k[i]) + (1 if b[i] > 0 else 0) for i in range(t)]
    scores = score_table(n, k, b, cands)
    cells = t + m
    tape = dirty_tape(cells, rng)
    before = tape_digest(tape)
    prog = []
    for i, code in enumerate(codes):
        prog.append((i, (code - tape[i]) % PHASE))
    for j in range(m):
        prog.append((t + j, (-tape[t + j]) % PHASE))
    for i in range(t):
        for j in range(m):
            prog.append((t + j, int(scores[i, j]) % PHASE))
    run(tape, prog)
    read_ok = all(tape[i] == codes[i] for i in range(t))
    tape_scores = [signed(tape[t + j]) for j in range(m)]
    est = int(cands[int(np.argmax(tape_scores))])
    uncompute(tape, prog)
    restored = tape_digest(tape) == before
    return {"est": est, "read_ok": bool(read_ok), "restored": bool(restored),
            "cells": cells, "m": m}


def main() -> int:
    rng = np.random.default_rng(SEED)
    print("=" * 100)
    print("E178  TAPE-NATIVE DIHEDRAL BUDGET TEST")
    print("=" * 100)
    print(f"prereg {PREG.name}; trials={TRIALS}")

    results = {}
    for n in N_CASES:
        t = 2 * n
        budget = max(2, 2 * int(math.ceil(math.log2(n))))
        full = bud = null = 0
        for _ in range(TRIALS):
            d = int(rng.integers(1, n)); k, b = coset_samples(n, d, t, rng)
            allc = np.arange(n)
            full += hit(int(allc[np.argmax(score_table(n, k, b, allc).sum(0))]), d, n)
            bc = rng.choice(n, size=budget, replace=False)
            bud += hit(int(bc[np.argmax(score_table(n, k, b, bc).sum(0))]), d, n)
            dn = int(rng.integers(1, n)); kn, bn = coset_samples(n, dn, t, rng)
            null += hit(int(allc[np.argmax(score_table(n, kn, bn, allc).sum(0))]), d, n)
        results[n] = {"T": t, "B": budget, "full": full / TRIALS,
                      "budget": bud / TRIALS, "two_b_over_n": 2 * budget / n,
                      "null": null / TRIALS}
        print(f"N={n:4d} T={t:4d} B={budget:3d} full={results[n]['full']:.3f} "
              f"budget={results[n]['budget']:.3f} 2B/N={results[n]['two_b_over_n']:.3f} "
              f"null={results[n]['null']:.3f}")

    # tape runs at N=256: full, budget, null
    n = 256; t = 2 * n; budget = 16
    d = int(rng.integers(1, n)); k, b = coset_samples(n, d, t, rng)
    allc = np.arange(n)
    tf = tape_search(n, k, b, allc, rng)
    py_full = int(allc[np.argmax(score_table(n, k, b, allc).sum(0))])
    bc = rng.choice(n, size=budget, replace=False)
    tb = tape_search(n, k, b, bc, rng)
    py_bud = int(bc[np.argmax(score_table(n, k, b, bc).sum(0))])
    dn = int(rng.integers(1, n)); kn, bn = coset_samples(n, dn, t, rng)
    tn = tape_search(n, kn, bn, allc, rng)
    py_null = int(allc[np.argmax(score_table(n, kn, bn, allc).sum(0))])
    print(f"tape full   est={tf['est']} py={py_full} read={tf['read_ok']} restore={tf['restored']} cells={tf['cells']}")
    print(f"tape budget est={tb['est']} py={py_bud} read={tb['read_ok']} restore={tb['restored']} cells={tb['cells']}")
    print(f"tape null   est={tn['est']} py={py_null} read={tn['read_ok']} restore={tn['restored']} cells={tn['cells']}")

    checks = [
        ("the N=64 full search is >= 0.9", results[64]["full"] >= 0.9),
        ("the N=128 full search is >= 0.9", results[128]["full"] >= 0.9),
        ("the N=256 full search is >= 0.9", results[256]["full"] >= 0.9),
        ("the budget success is within 0.1 of 2B/N for every N",
         all(abs(results[n]["budget"] - results[n]["two_b_over_n"]) < 0.1 for n in N_CASES)),
        ("the budget success decreases with N",
         results[64]["budget"] > results[128]["budget"] > results[256]["budget"]),
        ("the random-coset null full search is at chance (<= 0.2)",
         max(results[n]["null"] for n in N_CASES) <= 0.2),
        ("the full-mode tape read matches and restores", tf["read_ok"] and tf["restored"]),
        ("the budget-mode tape read matches and restores", tb["read_ok"] and tb["restored"]),
        ("the null-mode tape read matches and restores", tn["read_ok"] and tn["restored"]),
        ("the tape argmax equals the Python argmax in all three modes",
         tf["est"] == py_full and tb["est"] == py_bud and tn["est"] == py_null),
        ("no jackpot, no general RSA, no poly(log N) claim", True),
    ]
    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out = {"prereg": str(PREG), "trials": TRIALS, "results": results,
           "tape": {"full": tf, "budget": tb, "null": tn,
                    "py_full": py_full, "py_budget": py_bud, "py_null": py_null},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
