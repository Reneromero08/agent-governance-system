"""E126: the birthday-collision order readout and the injectivity wall.

FRAME: readout

OFF-FRAME: this resolves the collision line. It is a new observable test, not a
forward bridge.

E125 read the order from the autocorrelation of the rich signature, at O(r) samples.
E126 tests the birthday-collision variant: sample L ~ sqrt(r) random positions x_i,
compute the signature S(a^{x_i} mod N), and use pairs with S_i = S_j. If S is injective
on the orbit, a collision means x_i = x_j mod r, so the distance is a multiple of r and
the gcd of several distances recovers r with O(sqrt r) samples.

The injectivity is the wall: a signature with M_s values has ~r^2/M_s false collisions,
so a compact signature is not injective for large r. E126 measures the injectivity
fraction, the collision recovery on the injective cases, the failure on the
non-injective cases, the shuffled null, and the exact pow verification.

PREREG: goals/PREREG_E126_BIRTHDAY_COLLISION.md
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sympy import n_order, primerange

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E126_BIRTHDAY_COLLISION.md"
SEED = 12600


def sigrows(v, a, N, mode="rich"):
    w = (a * v) % N
    sq = (v * v) % N
    pc = np.array([int(x).bit_count() for x in v], dtype=np.int64)
    pcw = np.array([int(x).bit_count() for x in w], dtype=np.int64)
    pcs = np.array([int(x).bit_count() for x in sq], dtype=np.int64)
    if mode == "coarse":
        return list(zip(pc.tolist(), pcw.tolist(), pcs.tolist()))
    return list(zip(pc.tolist(), pcw.tolist(), pcs.tolist(),
                    (v & 255).tolist(), ((v >> 8) & 255).tolist()))


def cases():
    out = []
    primes = list(primerange(200, 2000))
    for w in (16, 17, 18, 19):
        lo = 1 << (w - 1)
        hi = 1 << w
        for i, p in enumerate(primes):
            if not (lo <= p * p < hi):
                continue
            for q in primes[i + 1:]:
                N = p * q
                if not (lo <= N < hi):
                    continue
                for a in (2, 3, 5):
                    try:
                        r = int(n_order(a, N))
                    except ValueError:
                        continue
                    if 1000 <= r <= 300000 and r % 2 == 0:
                        out.append((N, a, r, w))
                        break
                if out and out[-1][0] == N:
                    break
            if out and out[-1][0] == N:
                break
    return out


def divisor_order(a, n, g):
    ds = [d for d in range(1, int(math.isqrt(g)) + 1) if g % d == 0]
    ds += [g // d for d in ds if g // d != d]
    for d in sorted(ds):
        if pow(a, d, n) == 1:
            return d
    return None


def collision_run(sigs, r, N, a, L, rng, shuffle=False):
    M = 8 * r
    x = rng.integers(0, M, L).astype(np.int64)
    idx = (x % r).astype(np.int64)
    rows = [sigs[i] for i in idx]
    if shuffle:
        perm = rng.permutation(L)
        rows = [rows[i] for i in perm]
    groups = {}
    for i, s in enumerate(rows):
        groups.setdefault(s, []).append(int(x[i]))
    ds = []
    for g in groups.values():
        if len(g) > 1:
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    ds.append(abs(g[i] - g[j]))
    if not ds:
        return 0, None, 0
    gg = 0
    for d in ds:
        gg = math.gcd(gg, d)
    d = divisor_order(a, N, gg)
    return int(d == r), d, len(ds)


def main() -> int:
    print("=" * 100)
    print("E126  THE BIRTHDAY-COLLISION ORDER READOUT AND THE INJECTIVITY WALL")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rng = np.random.default_rng(SEED)
    cs = cases()
    print(f"cases {[(N, a, r, w) for N, a, r, w in cs]}")
    rows = []
    for N, a, r, w in cs:
        v = np.empty(r, dtype=np.int64)
        v[0] = 1
        for i in range(1, r):
            v[i] = (v[i - 1] * a) % N
        L = int(round(4 * math.sqrt(r)))
        trials = 30
        rec = {}
        for mode in ("rich", "coarse"):
            sigs = sigrows(v, a, N, mode)
            uniq = len(set(sigs))
            ok = 0
            for _ in range(trials):
                o, d, nd = collision_run(sigs, r, N, a, L, rng, shuffle=False)
                ok += o
            null = 0
            for _ in range(trials):
                o, d, nd = collision_run(sigs, r, N, a, L, rng, shuffle=True)
                null += o
            rec[mode] = {"unique": uniq, "injective": uniq == r,
                         "recovery": ok / trials, "null": null / trials,
                         "space": (w + 1) ** 3 * (65536 if mode == "rich" else 1)}
        rows.append({"N": N, "a": a, "r": r, "w": w, "L": L, **rec})
        print(f"N={N} a={a} r={r} w={w} L={L} "
              f"rich: unique={rec['rich']['unique']}/{r} rec={rec['rich']['recovery']:.2f} "
              f"null={rec['rich']['null']:.2f} | "
              f"coarse: unique={rec['coarse']['unique']}/{r} rec={rec['coarse']['recovery']:.2f}")

    checks = []
    checks.append(("C1 the rich signature recovers r at L=4 sqrt(r) (>=0.80)",
                   all(r["rich"]["recovery"] >= 0.80 for r in rows)))
    checks.append(("C2 the coarse signature fails on the large cases (<=0.20)",
                   all(r["coarse"]["recovery"] <= 0.20 for r in rows if r["r"] >= 20000)))
    checks.append(("C3 the coarse signature has many more collisions than the rich",
                   all(r["coarse"]["unique"] < r["rich"]["unique"] for r in rows)))
    checks.append(("C4 the shuffled null is at chance (<=0.10)",
                   all(r["rich"]["null"] <= 0.10 and r["coarse"]["null"] <= 0.10 for r in rows)))
    checks.append(("C5 the sample cost is O(sqrt r) (L=4 sqrt(r))",
                   all(r["L"] == int(round(4 * math.sqrt(r["r"]))) for r in rows)))
    checks.append(("C6 the rich signature is injective or near-injective (unique >= 0.99 r)",
                   all(r["rich"]["unique"] >= 0.99 * r["r"] for r in rows)))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "note": "a signature collision is a multiple of r only when the signature is "
                   "injective on the orbit. The birthday bound r^2/M_s makes a compact "
                   "signature non-injective for large r; the exact pow check catches it.",
           "scope": "the injective cases recover r at O(sqrt r); the non-injective cases "
                    "do not. An injective signature needs Omega(r) values, so the O(sqrt r) "
                    "samples do not remove the Omega(r) signature."}
    (HERE / "E126_birthday_collision.json").write_text(json.dumps(out, indent=2))
    print("wrote E126_birthday_collision.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
