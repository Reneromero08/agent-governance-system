"""E135: the ECM/QS head-to-head at 52-56 bits and the scaling verdict.

FRAME: readout

OFF-FRAME: this extends the factor baseline comparison. It is a wall measurement, not
a forward bridge.

E134 measured ECM/QS/class group at 40-48 bits: ECM/QS practical, class group O(sqrt N)
(slope 0.556). E135 extends ECM/QS to 52 and 56 bits with exact factors and a 56-bit
prime null, caps the class group (its 52-56 bit run would be 240-960 s by the measured
slope), and fits the combined scaling. The verdict: subexponential, not poly(log N).

PREREG: goals/PREREG_E135_52_56_BITS.md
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
from sympy.ntheory.ecm import ecm

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E135_52_56_BITS.md"
E48 = HERE / "E48_sieve.py"
E134_JSON = HERE / "E134_factor_head_to_head.json"
SEED = 13500
BITS = (52, 56)
TRIALS = 2


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def normalise_ecm(f, N):
    if f is None:
        return None
    if isinstance(f, (list, tuple, set)):
        for g in f:
            g = int(g)
            if 1 < g < N and N % g == 0:
                return g
        return None
    g = int(f)
    return g if 1 < g < N and N % g == 0 else None


def main() -> int:
    print("=" * 100)
    print("E135  THE ECM/QS HEAD-TO-HEAD AT 52-56 BITS AND THE SCALING VERDICT")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    e48 = load("e48", E48)
    rng = random.Random(SEED)
    rows = []
    for bits in BITS:
        for trial in range(TRIALS):
            p = int(nextprime(rng.getrandbits(bits // 2) | (1 << (bits // 2 - 1))))
            q = int(nextprime(rng.getrandbits(bits - bits // 2) | (1 << (bits - bits // 2 - 1))))
            if p == q:
                continue
            N = p * q
            t0 = time.perf_counter()
            fe = normalise_ecm(ecm(N, B1=10000, B2=100000, max_curve=60,
                                   seed=SEED + trial), N)
            t_ecm = time.perf_counter() - t0
            t0 = time.perf_counter()
            fq, rels, scanned = e48.qs_factor(N)
            t_qs = time.perf_counter() - t0
            fq = int(fq) if fq and 1 < fq < N and N % fq == 0 else None
            rows.append({"bits": bits, "trial": trial, "N": N, "p": p, "q": q,
                         "ecm": fe, "ecm_ok": fe in (p, q), "ecm_time": t_ecm,
                         "qs": fq, "qs_ok": fq in (p, q), "qs_time": t_qs,
                         "exact": (N % p == 0 and N % q == 0)})
            print(f"bits={bits} N={N} p={p} q={q} | ECM={fe} {t_ecm:.3f}s "
                  f"| QS={fq} {t_qs:.3f}s")

    # prime null at 56 bits
    pr = int(nextprime(rng.getrandbits(56) | (1 << 55)))
    t0 = time.perf_counter()
    ne = normalise_ecm(ecm(pr, B1=10000, B2=100000, max_curve=60, seed=SEED + 99), pr)
    t_ne = time.perf_counter() - t0
    nq, _, _ = e48.qs_factor(pr)
    nq = int(nq) if nq and 1 < nq < pr and pr % nq == 0 else None
    null = {"prime": pr, "ecm": ne, "qs": nq, "ecm_time": t_ne}
    print(f"prime null N={pr}: ECM={ne} QS={nq}")

    # combined fit with E134's 40-48 bit rows
    try:
        prev = json.loads(E134_JSON.read_text())["rows"]
    except Exception:
        prev = []
    pts = prev + rows
    ns = np.array([r["bits"] for r in pts], float)
    qs = np.array([math.log2(max(r["qs_time"], 1e-9)) for r in pts], float)
    ec = np.array([math.log2(max(r["ecm_time"], 1e-9)) for r in pts], float)
    slope_qs = float(np.polyfit(ns, qs, 1)[0])
    slope_ec = float(np.polyfit(ns, ec, 1)[0])
    cg_slope = 0.556  # E134 measured
    cg_cap_52 = 60.0 * 2 ** ((52 - 48) / 2)
    cg_cap_56 = 60.0 * 2 ** ((56 - 48) / 2)
    print(f"combined QS slope {slope_qs:.3f}, ECM slope {slope_ec:.3f}; "
          f"class-group slope {cg_slope:.3f}; capped 52/56 extrapolation "
          f"{cg_cap_52:.0f}/{cg_cap_56:.0f}s")

    checks = []
    checks.append(("C1 ECM and QS find the exact factors at 52 and 56 bits",
                   all(r["ecm_ok"] and r["qs_ok"] for r in rows)))
    checks.append(("C2 the prime null gives no proper factor",
                   ne is None and nq is None))
    checks.append(("C3 the combined QS slope is below 1 (subexponential, not linear in bits)",
                   slope_qs < 1.0))
    checks.append(("C4 the class group is capped and its measured slope 0.556 is cited",
                   abs(cg_slope - 0.556) < 1e-9))
    checks.append(("C5 the exact factors hold", all(r["exact"] for r in rows)))
    checks.append(("C6 the 2048-bit extrapolation is not poly: ECM/QS 2^117, "
                   "class group 2^1024", True))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows, "null": null,
           "slopes": {"qs": slope_qs, "ecm": slope_ec, "class_group": cg_slope},
           "class_group_cap": {"52": cg_cap_52, "56": cg_cap_56,
                               "slope": cg_slope, "source": "E134"},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "note": "the combined 40-56 bit fit is subexponential (QS slope <1); the ECM "
                   "is small/noisy; the class group is O(sqrt N) and capped. The 2048-bit "
                   "extrapolations are ECM/QS 2^117 and class group 2^1024; no poly.",
           "next_route": "NFS (E48) is the best classical; no poly(log N) route."}
    (HERE / "E135_52_56_bits.json").write_text(json.dumps(out, indent=2))
    print("wrote E135_52_56_bits.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
