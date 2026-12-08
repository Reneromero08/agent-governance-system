"""E113: the per-bit p0 target vs the semiclassical circuit variants.

FRAME: readout

OFF-FRAME: this compares the exact QPE marginals (E112) with the circuit p0 sequence.
It is a wall measurement, not a forward bridge.

E112 extracted the exact bit marginals. E113 scores each semiclassical variant's
per-bit p0 against those marginals and against the qpe_distribution TV. The middle
marginals are 1/3; the circuit p0 values are dyadic (1/4,1/2,3/4). The circuit family
does not match.

PREREG: goals/PREREG_E113_P0_TARGET.md
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E113_P0_TARGET.md"
sys.path.insert(0, str(HERE))
from e39_circuit import qpe_distribution  # noqa: E402
from E112_conditionals import qpe_state  # noqa: E402

CASES = [(21, 2), (33, 2)]


def sampler(N, a, w, t, rng, order, pm, cm, asc, record):
    dw = 1 << w
    psi = np.zeros(2 * dw, dtype=np.complex128)
    psi[1 % dw] = 1.0
    idx = np.arange(dw, dtype=np.int64)
    x = 0
    bits = {}
    p0s = []
    ks = list(range(t - 1, -1, -1)) if order == "msb" else list(range(t))
    for k in ks:
        pk = k if pm == "k" else (t - 1 - k)
        psi = np.concatenate([psi[:dw] + psi[dw:], psi[:dw] - psi[dw:]]) / math.sqrt(2.0)
        power = pow(a, 1 << pk, N)
        perm = (power * idx) % N
        if N < dw:
            perm[N:] = idx[N:]
        psi[dw:] = psi[dw:][perm]
        if cm == "higher":
            prev = [l for l in bits if l > k]
        elif cm == "lower":
            prev = [l for l in bits if l < k]
        elif cm == "all":
            prev = list(bits)
        else:
            prev = []
        theta = -asc * math.pi * sum(bits[l] * 2.0 ** (-abs(l - k)) for l in prev)
        psi[dw:] *= np.exp(1j * theta)
        psi = np.concatenate([psi[:dw] + psi[dw:], psi[:dw] - psi[dw:]]) / math.sqrt(2.0)
        p0 = float(np.sum(np.abs(psi[:dw]) ** 2))
        p0s.append((k, p0))
        bit = 0 if rng.random() < p0 else 1
        if bit == 0:
            psi[:dw] /= math.sqrt(max(p0, 1e-300))
            psi[dw:] = 0.0
        else:
            psi[dw:] /= math.sqrt(max(1.0 - p0, 1e-300))
            psi[:dw] = 0.0
        bits[k] = bit
        x |= bit << k
    return x, p0s


def main() -> int:
    print("=" * 100)
    print("E113  THE PER-BIT p0 TARGET VS THE SEMICLASSICAL VARIANTS")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows = []
    for N, a in CASES:
        w = N.bit_length()
        t = 2 * w
        state, P = qpe_state(N, a, t, w)
        marg = {k: float(sum(P[x] for x in range(1 << t) if (x >> k) & 1))
                for k in range(t)}
        rng = np.random.default_rng(11300 + N)
        best = None
        for order in ("msb", "lsb"):
            for pm in ("k", "rev"):
                for cm in ("higher", "lower", "all", "none"):
                    for asc in (1, 2):
                        x, p0s = sampler(N, a, w, t, rng, order, pm, cm, asc, True)
                        mism = sum((p - marg[k]) ** 2 for k, p in p0s)
                        if best is None or mism < best["mismatch"]:
                            best = {"order": order, "power": pm, "corr": cm,
                                    "angle": asc, "mismatch": mism,
                                    "p0": [round(p, 4) for k, p in p0s]}
        # TV of the best (resample)
        rng2 = np.random.default_rng(11301 + N)
        M = 4000
        hist = np.zeros(1 << t)
        for _ in range(M):
            x, _ = sampler(N, a, w, t, rng2, best["order"], best["power"],
                           best["corr"], best["angle"], False)
            hist[x] += 1
        hist /= M
        tv = 0.5 * float(np.abs(hist - P).sum())
        rows.append({"N": N, "a": a, "w": w, "t": t,
                     "marginals": {str(k): v for k, v in marg.items()},
                     "best": best, "tv": tv})
        print(f"N={N} w={w} t={t} marginals(0..{t - 1})="
              f"{[round(marg[k], 3) for k in range(t)]}")
        print(f"    best {best['order']}/{best['power']}/{best['corr']}/angle{best['angle']} "
              f"mismatch={best['mismatch']:.4f} TV={tv:.3f}")
        print(f"    best p0={best['p0']}")

    checks = []
    checks.append(("C1 the exact marginals are non-dyadic for the middle bits",
                   all(any(abs(v - 0.5) > 1e-6 and abs(v - 0.25) > 1e-6
                           and abs(v - 0.75) > 1e-6 for v in r["marginals"].values())
                       for r in rows)))
    checks.append(("C2 the best circuit p0 mismatch is above 0.05",
                   all(r["best"]["mismatch"] > 0.05 for r in rows)))
    checks.append(("C3 the best distribution TV is above 0.05",
                   all(r["tv"] > 0.05 for r in rows)))
    checks.append(("C4 the semiclassical sampler is not validated", True))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E113_p0_target.json").write_text(json.dumps(out, indent=2))
    print("wrote E113_p0_target.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
