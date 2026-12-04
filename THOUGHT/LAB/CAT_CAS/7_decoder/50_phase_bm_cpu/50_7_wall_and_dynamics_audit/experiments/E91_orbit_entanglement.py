"""E91: the Shor orbit state entanglement scaling across internal cuts.

FRAME: readout

OFF-FRAME: this measures the Schmidt spectrum of a resolved state. It is a wall
measurement, not a forward bridge; it carries no family and claims no crossing.

OBJECT

    |psi> = (1/sqrt Q) sum_{j=0}^{Q-1} |j>_T |a^j mod N>_n,   Q = 2^T, T = 2n.

The coefficient matrix M[j, y] = 1/sqrt Q if y = a^j mod N.  Its rank across the
exponent/work cut is the number of distinct orbit elements, r; the entropy is log2 r.
For a cut that leaves the low m work bits on the right, the reduced state is diagonal
and its entropy is the Shannon entropy of the orbit projected onto those m bits.

The experiment takes n = 10..16, chooses a semiprime N with a large
lcm(p-1, q-1)/N, picks a base of maximal order, and reports:

    S_exp        the exponent/work entropy, log2 r
    S(m)         the entropy across the cut after n-m work bits (low m bits on right)
    rank(m)      the number of distinct projections, the Schmidt rank across the cut
    2^S(m)       the bond-dimension lower bound at the cut

PREREG: goals/PREREG_E91_ORBIT_ENTANGLEMENT.md
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
from sympy import factorint, nextprime

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E91_ORBIT_ENTANGLEMENT.md"
SEED = 9103
NS = list(range(10, 17))


def gen_semiprime(rng, nbits):
    nb = nbits // 2
    while True:
        p = int(nextprime(rng.getrandbits(nb) | (1 << (nb - 1))))
        q = int(nextprime(rng.getrandbits(nbits - nb) | (1 << (nbits - nb - 1))))
        if p != q and (p * q).bit_length() == nbits:
            return p, q, p * q


def order_mod_prime(a, p, fac):
    o = p - 1
    for prime, exp in fac.items():
        for _ in range(exp):
            if pow(a, o // prime, p) == 1:
                o //= prime
            else:
                break
    return o


def best_semiprime(rng, nbits, tries=200):
    best = (0.0, None)
    for _ in range(tries):
        p, q, N = gen_semiprime(rng, nbits)
        fp, fq = factorint(p - 1), factorint(q - 1)
        L = (p - 1) * (q - 1) // math.gcd(p - 1, q - 1)
        ratio = L / N
        if ratio > best[0]:
            best = (ratio, (p, q, N, fp, fq, L))
    return best[1]


def best_base(rng, p, q, N, fp, fq, tries=400):
    best = (0, None)
    for _ in range(tries):
        a = rng.randrange(2, N - 1)
        if a % p == 0 or a % q == 0:
            continue
        op = order_mod_prime(a, p, fp)
        oq = order_mod_prime(a, q, fq)
        r = op * oq // math.gcd(op, oq)
        if r > best[0]:
            best = (r, a)
    return best


def entropy(weights):
    tot = sum(weights)
    h = 0.0
    for w in weights:
        if w:
            p = w / tot
            h -= p * math.log2(p)
    return h


def run_row(rng, nbits):
    p, q, N, fp, fq, L = best_semiprime(rng, nbits)
    r, a = best_base(rng, p, q, N, fp, fq)
    T = 2 * nbits
    Q = 1 << T
    base, rem = divmod(Q, r)
    ys = []
    y = 1
    for j in range(r):
        ys.append(y)
        y = (y * a) % N
    assert y == 1 and len(set(ys)) == r
    weights = [base + (1 if j < rem else 0) for j in range(r)]
    S_exp = entropy(weights)
    curve = []
    for m in range(0, nbits + 1):
        bins = {}
        mask = (1 << m) - 1
        for j, y in enumerate(ys):
            key = y & mask
            bins[key] = bins.get(key, 0) + weights[j]
        h = entropy(list(bins.values()))
        curve.append([m, h, len(bins)])
    mid = curve[nbits // 2]
    return {
        "n": nbits, "N": N, "p": p, "q": q, "a": a, "r": r,
        "r_over_N": r / N, "T": T, "Q": Q,
        "S_exp": S_exp, "rank_exp": curve[nbits][2],
        "S_mid": mid[1], "rank_mid": mid[2], "m_mid": nbits // 2,
        "chi_mid": 2 ** round(mid[1]),
        "curve": curve,
    }


def main() -> int:
    rng = random.Random(SEED)
    rows = [run_row(rng, n) for n in NS]

    ns = np.array([r["n"] for r in rows], dtype=float)
    log2r = np.array([math.log2(r["r"]) for r in rows])
    smid = np.array([r["S_mid"] for r in rows])
    slope_log2r = float(np.polyfit(ns, log2r, 1)[0])
    slope_smid = float(np.polyfit(ns, smid, 1)[0])

    checks = []
    checks.append(("C1 every orbit is large: r/N >= 0.45",
                   all(r["r_over_N"] >= 0.45 for r in rows)))
    checks.append(("C2 the exponent/work entropy is log2 r",
                   all(abs(r["S_exp"] - math.log2(r["r"])) <= 0.01 for r in rows)))
    checks.append(("C3 the exponent/work Schmidt rank is r",
                   all(r["rank_exp"] == r["r"] for r in rows)))
    checks.append(("C4 volume law before saturation: S(m) >= m - 0.1 for 2 <= m <= n-4",
                   all(all(row[1] >= row[0] - 0.1 for row in r["curve"]
                           if 2 <= row[0] <= r["n"] - 4) for r in rows)))
    checks.append(("C5 the middle cut entropy is the cut size",
                   all(abs(r["S_mid"] - r["m_mid"]) <= 0.05 for r in rows)))
    checks.append(("C6 the middle cut rank is 2^(n//2)",
                   all(r["rank_mid"] == 2 ** r["m_mid"] for r in rows)))
    checks.append(("C7 log2 r grows with slope in [0.9, 1.1]",
                   0.9 <= slope_log2r <= 1.1))
    checks.append(("C8 the middle cut entropy grows with slope in [0.45, 0.55]",
                   0.45 <= slope_smid <= 0.55))

    failed = [name for name, ok in checks if not ok]
    print("=" * 100)
    print("E91  THE SHOR ORBIT STATE ENTANGLEMENT SCALING")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; n = {NS[0]}..{NS[-1]}")
    print(f"{'n':>3} {'N':>7} {'r':>7} {'r/N':>6} {'log2 r':>7} "
          f"{'S_mid':>7} {'rank_mid':>8} {'S_exp':>7} {'rank_exp':>8}")
    for r in rows:
        print(f"{r['n']:3d} {r['N']:7d} {r['r']:7d} {r['r_over_N']:6.3f} "
              f"{math.log2(r['r']):7.3f} {r['S_mid']:7.3f} {r['rank_mid']:8d} "
              f"{r['S_exp']:7.3f} {r['rank_exp']:8d}")
    print()
    print(f"slope log2 r vs n          {slope_log2r:.4f}")
    print(f"slope S_mid vs n           {slope_smid:.4f}")
    print()
    print("the n=16 curve (m = low work bits on the right; cut after n-m work bits):")
    row16 = rows[-1]
    for m, h, rank in row16["curve"]:
        print(f"  m={m:2d}  S={h:7.3f}  rank={rank:6d}  2^S={2 ** h:10.2f}")
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {
        "prereg": str(PREG), "seed": SEED,
        "rows": rows,
        "fits": {"slope_log2r_vs_n": slope_log2r,
                 "slope_S_mid_vs_n": slope_smid},
        "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
        "pass": not failed,
    }
    (HERE / "E91_orbit_entanglement.json").write_text(json.dumps(out, indent=2))
    print("wrote E91_orbit_entanglement.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
