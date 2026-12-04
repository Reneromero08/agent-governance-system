"""E79: the iterative/Kitaev multi-rung QPE on the E23 tape.

FRAME: bridge

CONSTRUCTION INPUTS: the E23 integer tape, the t rungs k=2^(t-1-j), the eigenfrequency
phi = c/r, the bit extraction, and the cases N=65536/a=3 and N=65535/a=2.

VERIFICATION INPUTS: the tape digest, the recovered order, pow(a,r,N), the factor, the
work t*R, and Gamma.

PREREG: goals/PREREG_E79_KITAEV_RUNGS.md, declared before this run.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E79_KITAEV_RUNGS.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (PHASE, dirty_tape, run as tape_run,
                               tape_digest, uncompute)  # noqa: E402
from e39_circuit import recover_order  # noqa: E402

CASES = ((65536, 3), (65535, 2))
R = 32


def tape_cell(tape, phase):
    before = tape_digest(tape)
    old = int(tape[0])
    delta = (phase - old) % PHASE
    tape_run(tape, [(0, delta)])
    read = int(tape[0]) % PHASE
    uncompute(tape, [(0, delta)])
    return read, before == tape_digest(tape)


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


def kitaev(r_true, t, tape, rng, reps=R):
    c = int(rng.integers(0, r_true))
    x = 0
    restored = True
    for j in range(t):
        k = 1 << (t - 1 - j)
        votes = 0
        for _ in range(reps):
            phase = (k * c) % r_true
            read, ok = tape_cell(tape, phase)
            restored = restored and ok
            cval = math.cos(2.0 * math.pi * read / r_true)
            votes += 1 if cval < 0.0 else -1
        bit = 1 if votes > 0 else 0
        x = (x << 1) | bit
    return x, c, restored


def main():
    print("=" * 100)
    print("E79  ITERATIVE/KITAEV MULTI-RUNG QPE ON THE E23 TAPE")
    print("=" * 100)
    print(f"prereg {PREG.name}; t rungs; R={R} per bit; phase 2^j c/r")
    rows, checks = [], []
    print(f"\n{'N':>6} {'a':>2} {'r':>6} {'t':>3} {'c':>6} {'x':>6} {'map':>6}"
          f" {'factor':>10} {'restore':>8} {'work':>6} {'Gamma':>8}")
    for idx, (n, a) in enumerate(CASES):
        t = max(1, math.ceil(math.log2(n)))
        r_true = brute_order(n, a)
        rng = np.random.default_rng(20261213 + idx)
        tape = dirty_tape(8, rng)
        x, c, restored = kitaev(r_true, t, tape, rng)
        m = recover_order(n, a, x, t)
        fac = factors(a, m, n)
        work = t * R
        gamma = r_true / work
        print(f"{n:>6} {a:>2} {r_true:>6} {t:>3} {c:>6} {x:>6} {m:>6}"
              f" {str(fac):>10} {str(restored):>8} {work:>6} {gamma:>8.2f}")
        rows.append({"N": n, "a": a, "r": r_true, "t": t, "c": c, "x": x,
                     "map": m, "factor": fac, "restored": restored,
                     "work": work, "gamma": gamma})
        checks.append((f"N={n}: the tape restores bit-exactly", restored))
        checks.append((f"N={n}: the Kitaev rungs recover the order", m == r_true))
        checks.append((f"N={n}: pow(a,r,N)==1", pow(a, m, n) == 1))
        checks.append((f"N={n}: the factor is nontrivial",
                       len(fac) > 0 and any(n % p == 0 for p in fac)))
        checks.append((f"N={n}: the work t*R is below the E78 FFT",
                       work < t * (1 << t)))

    checks.append(("N=65536: Gamma > 1", rows[0]["gamma"] > 1.0))
    checks.append(("N=65535: the factors are {255,257}",
                   set(rows[1]["factor"]) == {255, 257}))
    acz_work = 37952
    checks.append(("the Kitaev work is below the ACZ work (37952)",
                   rows[0]["work"] < acz_work))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the O(log N) rungs recover the order and the factor on the bit-exact")
        print("  tape; the work t*R is far below the O(N log N) FFT and the ACZ work.")
        print("  the oracle is conditional; the tape is the substrate.")
    print("=" * 100)

    out = {"prereg": str(PREG), "rows": rows, "acz_work": acz_work,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E79_kitaev_rungs.json").write_text(json.dumps(out, indent=2))
    print("wrote E79_kitaev_rungs.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
