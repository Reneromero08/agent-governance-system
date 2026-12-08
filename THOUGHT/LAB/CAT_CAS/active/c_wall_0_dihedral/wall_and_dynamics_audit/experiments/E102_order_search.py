"""E102: the tape-native order search on a^r = 1 mod N.

FRAME: readout

OFF-FRAME: this measures the self-seeded order search on the tape. It is a wall
measurement, not a forward bridge.

The order r of a mod N is the smallest r with a^r = 1 mod N. The search keeps an
R-bit candidate on the E23 tape (one cell per bit), draws a fresh candidate each try,
applies the XOR difference as recorded tape flips, and checks a^cand mod N. When a
multiple of the order is found, gcd(a^(cand/2) +/- 1, N) may factor N. After the
result, `uncompute` restores the exact initial tape. No order or factor is planted.

PREREG: goals/PREREG_E102_ORDER_SEARCH.md
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E102_ORDER_SEARCH.md"
sys.path.insert(0, str(HERE))
from E23_catalytic_tape import (dirty_tape, run as tape_run, uncompute,
                                tape_digest)  # noqa: E402

SEED = 10200
TRIALS = 5
MAX_TRIES = 60000
CASES = [(15, 2), (21, 2), (33, 5), (35, 2), (143, 2), (323, 2),
         (667, 2), (899, 2), (1763, 2), (3599, 2), (10403, 2)]


def true_order(a, N, cap):
    v = a % N
    for r in range(1, cap + 1):
        if v == 1:
            return r
        v = (v * a) % N
    return None


def factor_from_multiple(a, m, N):
    if m % 2:
        return None
    h = pow(a, m // 2, N)
    for s in (-1, 1):
        g = math.gcd(h + s, N)
        if 1 < g < N:
            return int(g)
    return None


def run_search(N, a, R, seed):
    mask = (1 << R) - 1
    tape = dirty_tape(R, np.random.default_rng(seed))
    before = tape_digest(tape)
    cur = sum(((int(tape[v]) & 1) << v) for v in range(R))
    prog = []
    tries = 0
    found_mult = None
    factor = None
    rng = random.Random(seed)
    t0 = time.time()
    while tries < MAX_TRIES:
        tries += 1
        cand = rng.getrandbits(R) & mask
        if cand == 0:
            continue
        diff = cand ^ cur
        for v in range(R):
            if (diff >> v) & 1:
                bit = (cur >> v) & 1
                delta = 1 if bit == 0 else -1
                tape_run(tape, [(v, delta)])
                prog.append((v, delta))
        cur = cand
        if pow(a, cand, N) == 1:
            if found_mult is None:
                found_mult = cand
            f = factor_from_multiple(a, cand, N)
            if f:
                factor = f
                break
    dt = time.time() - t0
    uncompute(tape, prog)
    restored = tape_digest(tape) == before
    return tries, found_mult, factor, restored, dt


def main() -> int:
    print("=" * 100)
    print("E102  THE TAPE-NATIVE ORDER SEARCH ON a^r = 1 mod N")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; trials {TRIALS}; max tries {MAX_TRIES}")
    rows = []
    for N, a in CASES:
        r_true = true_order(a, N, N + 1)
        R = max(2, N.bit_length())
        trials = []
        for t in range(TRIALS):
            tries, mult, factor, restored, dt = run_search(N, a, R, SEED + 1000 * N + t)
            trials.append({"tries": tries, "found_mult": mult, "factor": factor,
                           "restored": restored, "time_s": dt})
        med = int(np.median([x["tries"] for x in trials]))
        rows.append({"N": N, "a": a, "R": R, "r_true": r_true,
                     "median_tries": med, "tries_over_r": med / r_true,
                     "factor_ok": all(x["factor"] is not None for x in trials),
                     "found_ok": all(x["found_mult"] is not None for x in trials),
                     "restored_ok": all(x["restored"] for x in trials),
                     "trials": trials})
        print(f"N={N:5d} a={a} R={R:2d} r={r_true:5d} median_tries={med:6d} "
              f"tries/r={med / r_true:6.2f} factor={rows[-1]['factor_ok']} "
              f"restore={rows[-1]['restored_ok']}")

    ns = [r["N"] for r in rows]
    ts = [r["median_tries"] for r in rows]
    slope = float(np.polyfit(np.log(ns), np.log(ts), 1)[0])
    ratios = [r["tries_over_r"] for r in rows]
    checks = []
    checks.append(("C1 the search finds a multiple of the order for every N",
                   all(r["found_ok"] for r in rows)))
    checks.append(("C2 a nontrivial factor follows for every N",
                   all(r["factor_ok"] for r in rows)))
    checks.append(("C3 every tape restores bit-exactly",
                   all(r["restored_ok"] for r in rows)))
    checks.append(("C4 the median tries scale as N (log-log slope 0.8..1.2)",
                   0.8 <= slope <= 1.2))
    checks.append(("C5 median tries/r is O(1) (0.1..10)",
                   all(0.1 <= x <= 10 for x in ratios)))
    checks.append(("C6 the order search is O(N), not poly(log N)",
                   slope >= 0.8))

    failed = [name for name, ok in checks if not ok]
    print()
    print(f"log-log slope median tries vs N = {slope:.4f}; tries/r = "
          f"{[round(x, 2) for x in ratios]}")
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows, "slope": slope,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E102_order_search.json").write_text(json.dumps(out, indent=2))
    print("wrote E102_order_search.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
