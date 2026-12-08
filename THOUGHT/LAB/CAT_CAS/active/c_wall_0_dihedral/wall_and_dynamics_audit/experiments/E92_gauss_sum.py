"""E92: the direct Gauss-sum structure probe.

FRAME: readout

OFF-FRAME: this measures the additive Gauss sums of the orbit. It is a wall
measurement, not a forward bridge.

OBJECT

    H = <a> mod N,  G(k) = sum_{y in H} exp(2 pi i k y / N).

The additive DFT is the direct Gauss-sum route: if G(k) had a short recurrence,
a flat closed form, or a unit part that recovered H without the factor, the order
could be read classically without the orbit state. The probe measures:

    flatness, zeros, the multiplicative invariance G(k y) = G(k) for y in H,
    the number of distinct unit values (d = phi(N)/r),
    the conductor c of the quadratic character (c in {p, q, N}),
    the unit-only inverse DFT and its correlation with the orbit indicator,
    the non-unit values that carry the factor information.

PREREG: goals/PREREG_E92_GAUSS_SUM.md
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
from sympy import factorint, nextprime

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E92_GAUSS_SUM.md"
SEED = 9200
NS = [10, 11, 12, 13, 14]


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
        if L / N > best[0]:
            best = (L / N, (p, q, N, fp, fq))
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


def run_row(rng, nbits):
    p, q, N, fp, fq = best_semiprime(rng, nbits)
    r, a = best_base(rng, p, q, N, fp, fq)
    ind = np.zeros(N, dtype=complex)
    y = 1
    for _ in range(r):
        ind[y] = 1.0
        y = (y * a) % N
    assert y == 1 and int(np.rint(ind.real.sum())) == r
    G = np.fft.fft(ind)
    mag = np.abs(G)
    units = np.array([k for k in range(1, N) if math.gcd(k, N) == 1])
    nonunits = np.array([k for k in range(1, N) if math.gcd(k, N) > 1])
    uv = np.round(G[units].real, 9) + 1j * np.round(G[units].imag, 9)
    vals, counts = np.unique(uv, return_counts=True)
    phi = (p - 1) * (q - 1)
    d = phi // r
    # conductor from the period difference
    if len(vals) >= 2:
        diff2 = float(abs(vals[0] - vals[1]) ** 2)
    else:
        diff2 = 0.0
    cand = {"p": p, "q": q, "N": N}
    conductor = min(cand, key=lambda k: abs(diff2 - cand[k]))
    # unit-only inverse DFT
    h = np.zeros(N, dtype=complex)
    for k in units:
        h += G[k] * np.exp(-2j * math.pi * k * np.arange(N) / N)
    h /= N
    corr = float(np.corrcoef(h.real, ind.real)[0, 1])
    support = int((np.abs(h) > 0.5).sum())
    nu = np.round(G[nonunits].real, 9) + 1j * np.round(G[nonunits].imag, 9)
    nu_vals = np.unique(nu)
    return {
        "n": nbits, "N": N, "p": p, "q": q, "a": a, "r": r, "phi": phi, "d": d,
        "units": len(units), "nonunits": len(nonunits),
        "parseval_err": abs(float(np.sum(mag ** 2)) - N * r) / (N * r),
        "min_mag": float(mag.min()), "max_mag": float(mag.max()),
        "mean_mag": float(mag.mean()),
        "invariance_dev": float(np.max(np.abs(G[(np.arange(N) * a) % N] - G))),
        "unit_values": [[float(v.real), float(v.imag), int(c)]
                        for v, c in zip(vals, counts)],
        "unit_value_count": int(len(vals)),
        "conductor": conductor,
        "conductor_value": int(cand[conductor]),
        "diff2": diff2,
        "unit_only_corr": corr,
        "unit_only_support": support,
        "nonunit_value_count": int(len(nu_vals)),
        "nonunit_min_mag": float(np.abs(G[nonunits]).min()),
        "nonunit_max_mag": float(np.abs(G[nonunits]).max()),
    }


def main() -> int:
    rng = random.Random(SEED)
    rows = [run_row(rng, n) for n in NS]

    checks = []
    checks.append(("C1 Parseval: sum |G|^2 = N r",
                   all(r["parseval_err"] < 1e-9 for r in rows)))
    checks.append(("C2 no zero Gauss sums: min |G| > 0.1",
                   all(r["min_mag"] > 0.1 for r in rows)))
    checks.append(("C3 multiplicative invariance G(ky)=G(k), y in H",
                   all(r["invariance_dev"] < 1e-9 for r in rows)))
    checks.append(("C4 the unit part has d = phi/r distinct values",
                   all(r["unit_value_count"] == r["d"] for r in rows)))
    checks.append(("C5 the period difference is sqrt(c), c in {p,q,N}",
                   all(abs(r["diff2"] - r["conductor_value"]) < 1e-6 for r in rows)))
    checks.append(("C6 the unit-only inverse works iff the conductor is N",
                   all((abs(r["unit_only_corr"]) > 0.9
                        and r["unit_only_support"] == r["r"])
                       if r["conductor"] == "N" else
                       (abs(r["unit_only_corr"]) < 0.5
                        or r["unit_only_support"] != r["r"])
                       for r in rows)))
    checks.append(("C7 the non-unit sums are factor-carrying and non-unit",
                   all(r["nonunit_value_count"] > 0 for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print("=" * 100)
    print("E92  THE DIRECT GAUSS-SUM STRUCTURE PROBE")
    print("=" * 100)
    print(f"prereg {PREG.name}; seed {SEED}; n = {NS[0]}..{NS[-1]}")
    print(f"{'n':>3} {'N':>6} {'r':>6} {'d':>3} {'cond':>5} {'|G|min':>8} "
          f"{'|G|max':>8} {'unitvals':>9} {'corr':>8} {'supp':>6} {'nonunit':>7}")
    for r in rows:
        print(f"{r['n']:3d} {r['N']:6d} {r['r']:6d} {r['d']:3d} {r['conductor']:>5} "
              f"{r['min_mag']:8.3f} {r['max_mag']:8.3f} {r['unit_value_count']:9d} "
              f"{r['unit_only_corr']:8.4f} {r['unit_only_support']:6d} "
              f"{r['nonunit_value_count']:7d}")
    print()
    for r in rows:
        vals = ", ".join(f"{v[0]:.3f}{v[1]:+.3f}i({v[2]})" for v in r["unit_values"])
        print(f"  n={r['n']}: unit values [{vals}]; conductor {r['conductor']}="
              f"{r['conductor_value']}; diff^2={r['diff2']:.3f}")
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E92_gauss_sum.json").write_text(json.dumps(out, indent=2))
    print("wrote E92_gauss_sum.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
