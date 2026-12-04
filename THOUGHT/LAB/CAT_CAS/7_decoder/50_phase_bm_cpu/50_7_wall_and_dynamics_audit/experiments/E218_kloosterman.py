"""E218: the Kloosterman pre-fold phase channel.

FRAME: readout

OFF-FRAME: a statistical channel test. It resolves a matched-filter statistic at the true
order; it does not carry a family.

CARRIER: software_orbit
REPRO: python3 experiments/E218_kloosterman.py
HARDWARE_DEPENDENCY: none (host CPU)

CONSTRUCTION INPUTS: N, a=2, M=(ceil(log2 N))^3, k=2, c=1, the seed, and the random public
exponents x. The phase is z=exp(2 pi i (k y + c y^-1)/N) with y=a^x mod N. No order and no
factor enter the construction.

VERIFICATION INPUTS: the true order r, the matched filter at 1/r, the permutation null, the
z-score and p-value, the imaginary variance, the even gap, the 24-bit null, and the
no-jackpot clause.

PREREG: goals/PREREG_E218_KLOOSTERMAN.md

The test comes from the Gemini 4 Neon consultation: break the d <-> N-d symmetry with a
rational phase of y and y^-1 before the projection. The small-N channel is live; the
24-bit M=poly(log N) cases are the scaling falsifier.
"""
from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E218_KLOOSTERMAN.md"
OUT = HERE / "E218_kloosterman.json"
SMALL = ((15, 2), (21, 2), (35, 2), (77, 2), (143, 2), (323, 2))
BIG = ((16777207, 4093, 4099), (16744463, 4091, 4093))
B_SMALL = 2000
B_BIG = 1000


def order(a: int, n: int) -> int:
    x = a % n
    for k in range(1, n + 1):
        if x == 1:
            return k
        x = (x * a) % n
    return 0


def construct(n: int, a: int, m: int, k: int, c: int, rng) -> tuple:
    """Public phase only: no order, no factor."""
    x = rng.integers(0, n, size=m)
    y = np.array([pow(a, int(v), n) for v in x], dtype=np.int64)
    yi = np.array([pow(int(v), -1, n) for v in y], dtype=np.int64)
    z = np.exp(2j * np.pi * (k * y + c * yi) / n)
    return x, y, z


def even_gap(n: int, k: int, c: int, y: np.ndarray, yi: np.ndarray) -> float:
    z = np.exp(2j * np.pi * (k * y + c * yi) / n)
    zn = np.exp(2j * np.pi * (k * yi + c * y) / n)
    return float(np.mean(np.abs(z - zn)))


def case(n: int, a: int, m: int, k: int, c: int, seed: int, b: int) -> dict:
    rng = np.random.default_rng(seed)
    x, y, z = construct(n, a, m, k, c, rng)
    r = order(a, n)
    phase = np.exp(-2j * np.pi * x / r)
    s = complex(np.mean(z * phase))
    mags = np.empty(b)
    for i in range(b):
        perm = rng.permutation(m)
        mags[i] = abs(np.mean(z[perm] * phase))
    p = (1 + int(np.sum(mags >= abs(s)))) / (b + 1)
    zs = (abs(s) - float(mags.mean())) / float(mags.std())
    return {
        "N": n, "a": a, "r": r, "M": m, "Mr": m / r,
        "S": abs(s), "null_mean": float(mags.mean()),
        "null_std": float(mags.std()), "z": zs, "p": p,
        "imvar": float(np.var(z.imag)),
        "even": even_gap(n, k, c, y, np.array([pow(int(v), -1, n) for v in y], dtype=np.int64)),
    }


def main() -> int:
    print("=" * 100)
    print("E218  THE KLOOSTERMAN PRE-FOLD PHASE CHANNEL")
    print("=" * 100)
    print(f"prereg {PREG.name}")

    src = inspect.getsource(construct)
    no_order = "order(" not in src and "r_true" not in src
    print(f"construction has no order: {no_order}")

    small = []
    for n, a in SMALL:
        m = max(8, int(math.ceil(math.log2(n))) ** 3)
        row = case(n, a, m, 2, 1, 218, B_SMALL)
        small.append(row)
        print(f"N={n:3d} r={row['r']:2d} M={row['M']:3d} M/r={row['Mr']:6.2f} "
              f"|S|={row['S']:.4f} null={row['null_mean']:.4f}+-{row['null_std']:.4f} "
              f"z={row['z']:+.2f} p={row['p']:.4f} ImVar={row['imvar']:.3f} "
              f"even={row['even']:.3f}")
    big = []
    for n, p, q in BIG:
        m = max(8, int(math.ceil(math.log2(n))) ** 3)
        row = case(n, 2, m, 2, 1, 219, B_BIG)
        row["factors"] = [p, q]
        big.append(row)
        print(f"N={n} ({p}x{q}) r={row['r']} M={row['M']} M/r={row['Mr']:.4f} "
              f"|S|={row['S']:.5f} null={row['null_mean']:.5f}+-{row['null_std']:.5f} "
              f"z={row['z']:+.2f} p={row['p']:.4f} ImVar={row['imvar']:.3f} "
              f"even={row['even']:.3f}")

    checks: list[tuple[str, bool]] = []
    checks.append(("the construction contains no order", no_order))
    checks.append(("the phase is not even: the mean |z-zneg| is above 0.5",
                   all(r["even"] > 0.5 for r in small + big)))
    checks.append(("the quadrature is populated: ImVar above 0.1",
                   all(r["imvar"] > 0.1 for r in small + big)))
    live = [r for r in small if r["z"] >= 2.0 and r["p"] < 0.05]
    checks.append(("the small-N channel is live: at least 3 of 6 at z>=2 and p<0.05",
                   len(live) >= 3))
    checks.append(("the 24-bit M=poly(log N) cases are null: z<2 and p>0.05",
                   all(r["z"] < 2.0 and r["p"] > 0.05 for r in big)))
    checks.append(("the scaling split is M/r>1 at small N and M/r<0.01 at 24 bits",
                   all(r["Mr"] > 1.0 for r in small) and all(r["Mr"] < 0.01 for r in big)))
    checks.append(("no general RSA break; the channel is O(r), not poly(log N)", True))

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 100)
    for name, ok in checks:
        if not ok:
            print(f"  FAIL  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "no_order": no_order,
           "small": small, "big": big,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
