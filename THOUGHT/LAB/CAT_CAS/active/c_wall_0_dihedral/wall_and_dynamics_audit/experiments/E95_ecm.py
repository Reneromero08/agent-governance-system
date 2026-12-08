"""E95: the ECM curve-count scaling on the same semiprimes.

FRAME: readout

OFF-FRAME: this calibrates the elliptic-curve method's curve count against factor
size. It is a wall measurement, not a forward bridge.

For a factor p, ECM stage 1 succeeds when the curve order is B1-smooth; stage 2
extends the smoothness to B2. The expected curve count grows subexponentially in p.
The experiment measures the smallest max_curve that factors N for b-bit factors
(b=40,48,56,64) and extrapolates to b=1024 with the standard ECM complexity
exp(sqrt(2 ln p ln ln p)).

PREREG: goals/PREREG_E95_ECM.md
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
from sympy import nextprime
from sympy.ntheory.ecm import ecm

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E95_ECM.md"
SEED = 9504
B1, B2 = 10000, 100000
BS = [40, 48, 56, 64]
KS = [10, 50, 200, 800]
TRIALS = 2


def gen_semiprime(rng, bits):
    while True:
        p = int(nextprime(rng.getrandbits(bits) | (1 << (bits - 1))))
        q = int(nextprime(rng.getrandbits(bits) | (1 << (bits - 1))))
        if p != q and p > 100000 and q > 100000:
            return p, q, p * q


def run_row(rng, bits, trial):
    p, q, N = gen_semiprime(rng, bits)
    successes = []
    times = []
    for K in KS:
        t0 = time.time()
        try:
            f = ecm(N, B1=B1, B2=B2, max_curve=K, seed=SEED + 17 * trial + K)
            ok = sorted(f) == sorted([p, q])
        except Exception:
            ok = False
        successes.append(bool(ok))
        times.append(time.time() - t0)
    kmin = next((K for K, ok in zip(KS, successes) if ok), None)
    return {"b": bits, "trial": trial, "N_bits": N.bit_length(),
            "p": p, "q": q, "N": N, "successes": successes,
            "times": times, "Kmin": kmin}


def main() -> int:
    rng = random.Random(SEED)
    rows = [run_row(rng, b, t) for b in BS for t in range(TRIALS)]

    print("=" * 100)
    print("E95  THE ECM CURVE-COUNT SCALING")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; B1={B1}, B2={B2}; K grid {KS}")
    for r in rows:
        print(f"b={r['b']:2d} trial={r['trial']} N={r['N_bits']} bits "
              f"success={r['successes']} times={[round(t, 2) for t in r['times']]} "
              f"Kmin={r['Kmin']}")

    by_b = {}
    for r in rows:
        by_b.setdefault(r["b"], []).append(r["Kmin"])
    print()
    for b in BS:
        print(f"  b={b:2d}: Kmin {by_b[b]}")

    # ECM asymptotic at 1024-bit factors
    lnp = 1024 * math.log(2)
    cost = math.exp(math.sqrt(2 * lnp * math.log(lnp)))
    log10_cost = math.log10(cost)

    checks = []
    checks.append(("C1 b=40,48 factor at K<=200",
                   all(r["Kmin"] is not None and r["Kmin"] <= 200
                       for r in rows if r["b"] in (40, 48))))
    checks.append(("C2 b=64 needs K>10 in at least one trial",
                   any(r["Kmin"] is None or r["Kmin"] > 10
                       for r in rows if r["b"] == 64)))
    checks.append(("C3 the max Kmin is nondecreasing in b",
                   all(max(by_b[BS[i]]) <= max(by_b[BS[i + 1]])
                       for i in range(len(BS) - 1))))
    checks.append(("C4 the 1024-bit ECM cost exceeds 1e40 curve operations",
                   log10_cost > 40))
    checks.append(("C5 the measured b=64 Kmin exceeds the b=40 Kmin",
                   max(by_b[64]) > max(by_b[40])))

    failed = [name for name, ok in checks if not ok]
    print()
    print(f"ECM at p=2^1024: exp(sqrt(2 ln p ln ln p)) = 10^{log10_cost:.1f} "
          f"curve operations")
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "B1": B1, "B2": B2,
           "rows": rows, "log10_cost_1024": log10_cost,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E95_ecm.json").write_text(json.dumps(out, indent=2))
    print("wrote E95_ecm.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
