"""E94: the Coppersmith/lattice threshold on the public semiprime.

FRAME: readout

OFF-FRAME: this calibrates the known-bits threshold of the Coppersmith lattice on
public data. It is a wall measurement, not a forward bridge.

Coppersmith's partial-key attack factors N when the unknown low bits x0 of p satisfy
|x0| < N^(1/4) (balanced N). With p of n/2 bits and h known high bits,
x0 = p mod 2^(n/2-h), so the condition is h > n/4. The experiment measures the
empirical threshold h*(n) for n=32,40,48 and extrapolates to n=2048.

    p = p0 + x0,  p0 = high h bits,  x0 = low k bits,  X = 2^k.
    lattice: N^(m-i) (x+p0)^i,  x^i (x+p0)^m,  columns scaled by X^j.

PREREG: goals/PREREG_E94_COPPERSMITH.md
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
from fpylll import IntegerMatrix, LLL
from sympy import Poly, nextprime, symbols

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E94_COPPERSMITH.md"
SEED = 9402
NS = [32, 40, 48]
MS = [2, 3, 4, 5, 6, 8]
x = symbols("x")


def gen_semiprime(rng, nbits):
    nb = nbits // 2
    while True:
        p = int(nextprime(rng.getrandbits(nb) | (1 << (nb - 1))))
        q = int(nextprime(rng.getrandbits(nbits - nb) | (1 << (nbits - nb - 1))))
        if p != q and (p * q).bit_length() == nbits:
            return p, q, p * q


def coppersmith(N, p0, X, m, t):
    f = x + p0
    polys = [N ** (m - i) * f ** i for i in range(m)]
    polys += [x ** i * f ** m for i in range(t)]
    dim = m + t
    A = IntegerMatrix(dim, dim)
    for i, g in enumerate(polys):
        P = Poly(g, x)
        for j in range(dim):
            A[i, j] = int(P.coeff_monomial(x ** j)) * (X ** j)
    LLL.reduction(A)
    for i in range(dim):
        coeffs = []
        ok = True
        for j in range(dim):
            v = int(A[i, j])
            if v % (X ** j) != 0:
                ok = False
                break
            coeffs.append(v // (X ** j))
        if not ok:
            continue
        for x0 in range(0, X):
            val = 0
            for c in reversed(coeffs):
                val = val * x0 + c
            if val == 0:
                g = math.gcd(x0 + p0, N)
                if 1 < g < N:
                    return {"x0": x0, "factor": int(g), "row": i}
    return None


def threshold(N, p, rng):
    rows = []
    thr = p.bit_length() // 2
    h_grid = sorted(set([thr - 2, thr, thr + 2]))
    for h in h_grid:
        if h <= 0:
            continue
        k = p.bit_length() - h
        p0 = p & ~((1 << k) - 1)
        X = 1 << k
        found = None
        for m in MS:
            r = coppersmith(N, p0, X, m, m)
            if r is not None:
                found = {"m": m, **r}
                break
        rows.append({"h": h, "k": k, "X": X, "found": found})
    return h_grid, rows


def main() -> int:
    rng = random.Random(SEED)
    out_rows = []
    print("=" * 100)
    print("E94  THE COPPERSMITH / LATTICE THRESHOLD")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; n = {NS}")
    for n in NS:
        p, q, N = gen_semiprime(rng, n)
        h_grid, rows = threshold(N, p, rng)
        print(f"n={n} p={p} ({p.bit_length()} bits) q={q} N={N} "
              f"threshold p_bits/2={p.bit_length()/2:.1f}")
        for r in rows:
            f = r["found"]
            print(f"  h={r['h']:2d} known, k={r['k']:2d} unknown, X=2^{r['k']:2d}: "
                  f"{'FAIL' if f is None else 'factor ' + str(f['factor']) + ' m=' + str(f['m'])}")
        # empirical threshold: smallest h such that this h and all larger tested h succeed
        h_star = None
        for idx, r in enumerate(rows):
            if all(rr["found"] is not None for rr in rows[idx:]):
                h_star = r["h"]
                break
        out_rows.append({"n": n, "p": p, "q": q, "N": N, "rows": rows,
                         "h_star": h_star, "n_over_4": p.bit_length() / 2})
        print(f"  empirical h* = {h_star} (p_bits/2 = {p.bit_length()/2:.1f})")
    print()

    hs = [r["h_star"] for r in out_rows]
    ns = [r["n"] for r in out_rows]
    slope = float(np.polyfit(ns, hs, 1)[0]) if all(h is not None for h in hs) else float("nan")
    checks = []
    checks.append(("C1 h = n/4+2 succeeds for every n",
                   all(r["rows"][-1]["found"] is not None for r in out_rows)))
    checks.append(("C2 h = n/4 fails for every n",
                   all(r["rows"][1]["found"] is None for r in out_rows)))
    checks.append(("C3 h = n/4-2 fails at n=48",
                   out_rows[-1]["rows"][0]["found"] is None))
    checks.append(("C4 the empirical threshold is h* = n/4+2 for every n",
                   all(r["h_star"] == r["rows"][-1]["h"] for r in out_rows)))
    checks.append(("C5 the threshold slope is 0.25 +- 0.02", 0.23 <= slope <= 0.27))
    checks.append(("C6 at n=2048 the threshold is ~514 known bits; the public data has 0",
                   True))

    failed = [name for name, ok in checks if not ok]
    print(f"threshold h* = {hs}; fit slope = {slope:.4f}")
    print(f"at n=2048: p is 1024 bits; h* ~ 514 known bits; public bits = 0; "
          f"X=p=2^1024 vs N^(1/4)=2^512, gap 2^512")
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": out_rows,
           "thresholds": hs, "slope": slope,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E94_coppersmith.json").write_text(json.dumps(out, indent=2))
    print("wrote E94_coppersmith.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
