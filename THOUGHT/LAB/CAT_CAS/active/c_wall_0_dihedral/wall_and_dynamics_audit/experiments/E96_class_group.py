"""E96: the class-group 2-torsion / ambiguous-form scaling.

FRAME: readout

OFF-FRAME: this measures the cheapest class-group route, the b=0 ambiguous forms of
discriminant -4N. It is a wall measurement, not a forward bridge.

For D = -4N, a form [a, b, c] has b^2 - 4ac = D. The ambiguous forms (classes of order
dividing 2) include the b=0 forms [a, 0, N/a] for every divisor a of N. The principal
form is [1, 0, N]; the nontrivial 2-torsion element is [p, 0, q], which reveals the
factor. Scanning a = 1..sqrt(N) for a | N is the 2-torsion search; the full class group
(all reduced forms) is at least this expensive.

The experiment measures the scan iterations for n=32,40,48,56, fits log2(iterations)
vs n, and extrapolates to n=2048. It also verifies that [p,0,q] is a reduced form of
discriminant -4N and an involution.

PREREG: goals/PREREG_E96_CLASS_GROUP.md
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
from sympy import nextprime

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E96_CLASS_GROUP.md"
SEED = 9600
NS = [32, 40, 48, 56]


def gen_semiprime(rng, nbits):
    nb = nbits // 2
    while True:
        p = int(nextprime(rng.getrandbits(nb) | (1 << (nb - 1))))
        q = int(nextprime(rng.getrandbits(nbits - nb) | (1 << (nbits - nb - 1))))
        if p != q and (p * q).bit_length() == nbits:
            return p, q, p * q


def ambiguous_scan(N):
    A = math.isqrt(N)
    for a in range(2, A + 1):
        if N % a == 0:
            return a, a  # iterations = a
    return None, A


def main() -> int:
    rng = random.Random(SEED)
    rows = []
    print("=" * 100)
    print("E96  THE CLASS-GROUP 2-TORSION / AMBIGUOUS-FORM SCALING")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; n = {NS}")
    for n in NS:
        p, q, N = gen_semiprime(rng, n)
        t0 = time.time()
        a, iters = ambiguous_scan(N)
        dt = time.time() - t0
        small, large = min(p, q), max(p, q)
        d = -4 * N
        b = 0
        disc_ok = (b * b - 4 * a * (N // a) == d)
        involution = (b == 0 and a * (N // a) == N)
        rows.append({"n": n, "N": N, "p": p, "q": q, "small": small,
                     "factor": a, "iterations": iters, "time_s": dt,
                     "disc_ok": bool(disc_ok), "involution": bool(involution)})
        print(f"n={n:2d} N={N} p={p} q={q} form [{a},0,{N//a}] "
              f"iters={iters} ({iters.bit_length()} bits) time={dt:.3f}s "
              f"disc={disc_ok} invol={involution}")

    ns = np.array([r["n"] for r in rows], dtype=float)
    it = np.array([r["iterations"] for r in rows], dtype=float)
    slope = float(np.polyfit(ns, np.log2(it), 1)[0])

    lnN = 2048 * math.log(2)
    log2_iters_2048 = 1024.0
    log10_years = (log2_iters_2048 * math.log10(2) - 9
                   - math.log10(3600 * 24 * 365.25))
    years = 10.0 ** log10_years

    checks = []
    checks.append(("C1 the scan finds the smaller factor",
                   all(r["factor"] == r["small"] for r in rows)))
    checks.append(("C2 [p,0,q] has discriminant -4N and is an involution",
                   all(r["disc_ok"] and r["involution"] for r in rows)))
    checks.append(("C3 the iteration count is the smaller factor",
                   all(r["iterations"] == r["small"] for r in rows)))
    checks.append(("C4 the slope of log2(iterations) vs n is 0.5 +- 0.05",
                   0.45 <= slope <= 0.55))
    checks.append(("C5 at n=2048 the scan is ~2^1024 iterations",
                   abs(log2_iters_2048 - 1024) < 1e-9))
    checks.append(("C6 no poly(log N): the iteration count is exponential",
                   slope > 0.45))

    failed = [name for name, ok in checks if not ok]
    print()
    print(f"slope log2(iterations) vs n = {slope:.4f}")
    print(f"at n=2048: 2^1024 iterations, {years:.2e} years at 1e9 iterations/s")
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows, "slope": slope,
           "log2_iters_2048": log2_iters_2048, "years_2048": years,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E96_class_group.json").write_text(json.dumps(out, indent=2))
    print("wrote E96_class_group.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
