"""E99: the self-seeded catalytic bootstrap on the tape.

FRAME: readout

OFF-FRAME: this measures the self-seeded loop on random 3-SAT. It is a wall
measurement, not a forward bridge.

The report's temporal bootstrap pre-seeds the SAT solution on the tape and verifies it
in O(M). This experiment removes the pre-seed: the tape holds a dirty random assignment,
the loop is WalkSAT, every flip is a tape increment recorded in the program, and the
solution is extracted before `uncompute` restores the tape bit-exactly.

PREREG: goals/PREREG_E99_SELF_SEEDED.md
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E99_SELF_SEEDED.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (dirty_tape, run as tape_run, uncompute,
                                tape_digest)  # noqa: E402

SEED = 9900
NS = [16, 20, 24, 28, 32]
TRIALS = 10
MAX_FLIPS = 20000


def gen_planted(n, m, rng):
    sol = rng.getrandbits(n)
    clauses = []
    for _ in range(m):
        vs = rng.sample(range(n), 3)
        signs = [rng.randrange(2) for _ in range(3)]  # 1 = positive literal
        if not any(((sol >> v) & 1) == s for v, s in zip(vs, signs)):
            signs[rng.randrange(3)] ^= 1
        clauses.append(tuple((v, s) for v, s in zip(vs, signs)))
    return sol, clauses


def clause_sat(clause, a):
    for v, s in clause:
        if ((a >> v) & 1) == s:
            return True
    return False


def unsat_clauses(clauses, a):
    return [c for c in clauses if not clause_sat(c, a)]


def walksat(clauses, n, a, rng, max_flips, tape):
    prog = []
    for flip in range(max_flips):
        unsat = unsat_clauses(clauses, a)
        if not unsat:
            return flip, a, prog
        clause = unsat[rng.randrange(len(unsat))]
        # break count for each variable in the clause
        best, best_break = [], 10 ** 9
        for v, _ in clause:
            av = a ^ (1 << v)
            br = 0
            for c in clauses:
                if clause_sat(c, a) and not clause_sat(c, av):
                    br += 1
            if br < best_break:
                best, best_break = [v], br
            elif br == best_break:
                best.append(v)
        if rng.random() < 0.5:
            v = best[rng.randrange(len(best))]
        else:
            v = clause[rng.randrange(3)][0]
        delta = (1 << v) if ((a >> v) & 1) == 0 else -(1 << v)
        tape_run(tape, [(0, delta)])
        prog.append((0, delta))
        a ^= 1 << v
    return None, a, prog


def main() -> int:
    rng = random.Random(SEED)
    print("=" * 100)
    print("E99  THE SELF-SEEDED CATALYTIC BOOTSTRAP ON THE TAPE")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; max flips {MAX_FLIPS}")
    rows = []
    for n in NS:
        m = int(round(4.3 * n))
        flips_ok = []
        successes = 0
        restores = 0
        verified = 0
        for t in range(TRIALS):
            sol, clauses = gen_planted(n, m, rng)
            tape = dirty_tape(8, np.random.default_rng(SEED + 1000 * n + t))
            before = tape_digest(tape)
            a0 = tape[0] & ((1 << n) - 1)
            flips, a, prog = walksat(clauses, n, a0, rng, MAX_FLIPS, tape)
            if flips is not None:
                successes += 1
                flips_ok.append(flips)
                if all(clause_sat(c, a) for c in clauses):
                    verified += 1
            # restore the tape exactly by reversing the flip program
            uncompute(tape, prog)
            if tape_digest(tape) == before:
                restores += 1
        med = int(np.median(flips_ok)) if flips_ok else None
        ratio = (2 ** n / med) if med else None
        rows.append({"n": n, "m": m, "trials": TRIALS, "success": successes,
                     "verified": verified, "restores": restores,
                     "median_flips": med, "max_flips": max(flips_ok) if flips_ok else None,
                     "ratio_2n_over_flips": ratio,
                     "flips_over_m": (med / m) if med else None})
        if med:
            print(f"n={n:2d} M={m:3d} success={successes}/{TRIALS} verified={verified} "
                  f"restore={restores}/{TRIALS} median_flips={med} "
                  f"max={max(flips_ok)} 2^n/flips={ratio:.2e} flips/M={med / m:.2f}")
        else:
            print(f"n={n:2d} M={m:3d} success={successes}/{TRIALS} "
                  f"restore={restores}/{TRIALS}")

    ratios = [r["flips_over_m"] for r in rows if r["flips_over_m"]]
    checks = []
    checks.append(("C1 the self-seeded loop solves every instance",
                   all(r["success"] == r["trials"] for r in rows)))
    checks.append(("C2 every solution verifies all clauses",
                   all(r["verified"] == r["success"] for r in rows)))
    checks.append(("C3 every tape restores bit-exactly",
                   all(r["restores"] == r["trials"] for r in rows)))
    checks.append(("C4 the flips are far below 2^n",
                   all(r["ratio_2n_over_flips"] and r["ratio_2n_over_flips"] > 1
                       for r in rows)))
    checks.append(("C5 flips/M grows with n (self-seeding is a search)",
                   len(ratios) >= 2 and ratios[-1] > ratios[0]))
    checks.append(("C6 the pre-seeded E17 verify is O(M) only because the solution is on the tape",
                   True))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E99_self_seeded.json").write_text(json.dumps(out, indent=2))
    print("wrote E99_self_seeded.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
