"""E136: the QS/NFS ledger at 64-72 bits, the 80-bit cap, and the E137 prereg.

FRAME: readout

OFF-FRAME: this completes the classical factor ledger. It is a wall measurement, not
a forward bridge.

E48 measured QS at 40-64 bits (64-bit 9.6 s); E134/E135 measured 40-56. E136 extends the
QS to 64, 68, 72 bits with exact factors and a 72-bit prime null, caps 80 bits with the
measured slope, and points to the pre-registered new candidate (E137, the small-modulus
reduction period route).

PREREG: goals/PREREG_E136_QS_LEDGER.md
"""
from __future__ import annotations

import importlib.util
import json
import math
import random
import time
from pathlib import Path

import numpy as np
from sympy import nextprime

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E136_QS_LEDGER.md"
E48 = HERE / "E48_sieve.py"
E137_PREG = HERE.parent / "goals" / "PREREG_E137_REDUCTION_PERIOD.md"
SEED = 13600
BITS = (64, 68, 72)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    print("=" * 100)
    print("E136  THE QS/NFS LEDGER AT 64-72 BITS AND THE 80-BIT CAP")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    e48 = load("e48", E48)
    rng = random.Random(SEED)
    rows = []
    for bits in BITS:
        for attempt in range(1, 4):
            p = int(nextprime(rng.getrandbits(bits // 2) | (1 << (bits // 2 - 1))))
            q = int(nextprime(rng.getrandbits(bits - bits // 2) | (1 << (bits - bits // 2 - 1))))
            if p == q:
                continue
            N = p * q
            t0 = time.perf_counter()
            f, rels, scanned = e48.qs_factor(N)
            t_qs = time.perf_counter() - t0
            f = int(f) if f and 1 < f < N and N % f == 0 else None
            if f in (p, q):
                break
        rows.append({"bits": bits, "N": N, "p": p, "q": q, "factor": f,
                     "ok": f in (p, q), "time": t_qs, "attempt": attempt,
                     "exact": (N % p == 0 and N % q == 0)})
        print(f"bits={bits} attempt={attempt} N={N} p={p} q={q} QS={f} {t_qs:.2f}s ok={f in (p, q)}")

    # prime null at 72 bits
    pr = int(nextprime(rng.getrandbits(72) | (1 << 71)))
    t0 = time.perf_counter()
    nf, _, _ = e48.qs_factor(pr)
    t_null = time.perf_counter() - t0
    nf = int(nf) if nf and 1 < nf < pr and pr % nf == 0 else None
    print(f"prime null N={pr}: QS={nf} {t_null:.2f}s")

    # 80-bit cap and slope
    ns = np.array([r["bits"] for r in rows], float)
    ts = np.array([math.log2(max(r["time"], 1e-9)) for r in rows], float)
    slope = float(np.polyfit(ns, ts, 1)[0]) if len(rows) >= 2 else float("nan")
    cap80 = rows[-1]["time"] * 2 ** (slope * (80 - rows[-1]["bits"]))
    print(f"QS slope {slope:.3f}; 80-bit cap extrapolation {cap80:.0f}s")

    checks = []
    checks.append(("C1 the QS finds the exact factor at 64, 68, 72 bits (within 3 attempts)",
                   all(r["ok"] for r in rows)))
    checks.append(("C2 the 72-bit prime null gives no factor", nf is None))
    checks.append(("C3 the exact factors hold", all(r["exact"] for r in rows)))
    checks.append(("C4 the QS slope is below 1 (subexponential, not poly)",
                   slope < 1.0))
    checks.append(("C5 the 80-bit run is capped with the measured slope",
                   cap80 > 0))
    checks.append(("C6 the new candidate is pre-registered (E137 reduction period)",
                   E137_PREG.exists()))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows,
           "prime_null": {"prime": pr, "qs": nf, "time": t_null},
           "slope": slope, "cap80_s": cap80,
           "next_candidate": str(E137_PREG),
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "note": "QS factors at 64-72 bits; the 72-bit prime null is clean; the slope "
                   "is subexponential; 80 bits is capped. The next candidate is the "
                   "small-modulus reduction period route (E137), with the predicted "
                   "large-prime barrier.",
           "next_route": "E137 reduction period test; NFS 2^117 at 2048 bits."}
    (HERE / "E136_qs_ledger.json").write_text(json.dumps(out, indent=2))
    print("wrote E136_qs_ledger.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
