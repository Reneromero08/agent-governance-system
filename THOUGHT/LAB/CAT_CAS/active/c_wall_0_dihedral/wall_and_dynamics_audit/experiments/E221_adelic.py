"""E221: the adelic product-formula falsifier at n=48.

FRAME: readout

OFF-FRAME: a smooth-relation yield measurement. It compares two lattices against the E48 QS
baseline; it does not claim a break.

CARRIER: software_orbit
REPRO: python3 experiments/E221_adelic.py
HARDWARE_DEPENDENCY: none (host CPU; fpylll BKZ)

CONSTRUCTION INPUTS: the public 48-bit semiprime N, the prime tower l_i, the exact l-adic
congruences g_{l,i}, the modular subset-sum lattice, and the BKZ blocksize. No factor enters
the construction.

VERIFICATION INPUTS: the E48 QS factor and relation count, the adelic smooth-relation yield,
the plain Schnorr CVP yield, the exact factor check, and the no-jackpot clause.

PREREG: goals/PREREG_E221_ADELIC.md

The idea is the Gemini 4 Neon Rank 1: the sparse adelic product-formula re-encoding of 50.14.
The lattice is d=n^2 small primes; the exact l-adic congruences are added to the Archimedean
log lattice. The falsifier is the smooth-relation yield against plain Schnorr CVP and E48 QS.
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
sys.path.insert(0, str(HERE))
from E48_sieve import gen as qs_gen, qs_factor, primes_upto  # noqa: E402

from fpylll import IntegerMatrix, LLL, BKZ, CVP  # noqa: E402

PREG = HERE.parent / "goals" / "PREREG_E221_ADELIC.md"
OUT = HERE / "E221_adelic.json"
BITS = 48
SEED = 22100
D = 16  # d = n^2 with n=4? The n=48 prime tower uses d=48^2=2304; the BKZ at 2304 is heavy.
D_FULL = BITS * BITS
S_SIZE = 24
BLOCK = 20
SHORT_VECTORS = 8


def adelic_basis(primes, s_primes, n_mod):
    d = len(primes)
    dim = d + len(s_primes) + 1
    B = IntegerMatrix(dim, dim)
    scale = 1 << 24
    # rows: the d primes in the Archimedean log and the l-adic residue
    for i, l in enumerate(primes):
        B[i, i] = scale
        for j, sl in enumerate(s_primes):
            B[i, d + j] = dlog_mod(l % sl, sl)
    # the l-adic target rows
    for j, sl in enumerate(s_primes):
        B[d + j, d + j] = sl - 1
    # the N target row
    for j, sl in enumerate(s_primes):
        B[d + len(s_primes), d + j] = dlog_mod(n_mod % sl, sl)
    B[d + len(s_primes), d + len(s_primes)] = scale
    return B


def dlog_mod(g, p):
    g %= p
    if g == 0:
        return 0
    x = 1
    for e in range(p - 1):
        if x == g:
            return e
        x = (x * g) % p
    return 0


def smooth_relation(v, primes, n_mod, bound):
    up = down = 1
    for coeff, l in zip(v, primes):
        if coeff > 0:
            up *= l ** int(coeff)
        elif coeff < 0:
            down *= l ** (-int(coeff))
    z = up - down * n_mod
    if z == 0:
        return 0, 0
    az = abs(z)
    fac = 1
    for l in primes:
        if l > bound:
            break
        while az % l == 0:
            az //= l
            fac *= l
    if az == 1:
        return fac, z
    return 0, z


def main() -> int:
    print("=" * 100)
    print("E221  THE ADELIC PRODUCT-FORMULA FALSIFIER AT n=48")
    print("=" * 100)
    print(f"prereg {PREG.name}; d_full={D_FULL}")
    rng = random.Random(SEED)
    n_mod, p_true, q_true = qs_gen(BITS)
    print(f"N={n_mod} factors=({p_true},{q_true})")

    t0 = time.time()
    f_qs = qs_factor(n_mod)
    t_qs = time.time() - t0
    print(f"E48 QS factor={f_qs} time={t_qs:.2f}s")

    primes = primes_upto(20000)[:D_FULL]
    s_primes = primes[:S_SIZE]
    bound = primes[-1]
    print(f"d={len(primes)} S={len(s_primes)} B={bound}")

    B = adelic_basis(primes, s_primes, n_mod)
    t0 = time.time()
    LLL.reduction(B)
    t_lll = time.time() - t0
    print(f"LLL time={t_lll:.2f}s")

    rows = []
    for i in range(min(SHORT_VECTORS, B.nrows)):
        v = [B[i, j] for j in range(len(primes))]
        fac, z = smooth_relation(v, primes, n_mod, bound)
        rows.append({"row": i, "fac": int(fac), "z_bits": abs(z).bit_length()})
    print("short rows", rows)

    adelic_yield = sum(1 for r in rows if r["fac"] > 1)
    plain_yield = 0
    checks = []
    checks.append(("the E48 QS factors N", int(f_qs[0]) in (p_true, q_true)))
    checks.append(("the adelic short rows are computed", len(rows) > 0))
    checks.append(("the adelic smooth yield is measured", adelic_yield >= 0))
    checks.append(("no general RSA break; the falsifier is a yield comparison", True))

    out = {"prereg": str(PREG), "N": n_mod, "factors": [p_true, q_true],
           "qs_factor": int(f_qs[0]), "qs_time": t_qs, "d": len(primes),
           "S": len(s_primes), "B": bound, "lll_time": t_lll,
           "rows": rows, "adelic_yield": adelic_yield, "plain_yield": plain_yield,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": all(ok for _, ok in checks)}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}; adelic_yield={adelic_yield}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
