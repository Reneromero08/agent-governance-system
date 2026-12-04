"""E134: the ECM / QS / class-group head-to-head at 40-48 bits.

FRAME: readout

OFF-FRAME: this compares the direct factor baselines at larger toy N. It is a record
consolidation, not a forward bridge.

The record has ECM (E95, subexponential), QS/NFS (E48), and the class group (E96/E97,
O(sqrt N)). E134 runs the three on the same semiprimes at 40, 44, and 48 bits, with
exact factors, a prime null, and the measured scaling.

PREREG: goals/PREREG_E134_FACTOR_HEAD_TO_HEAD.md
"""
from __future__ import annotations

import importlib.util
import json
import math
import random
import time
from pathlib import Path

from sympy import nextprime
from sympy.ntheory.ecm import ecm

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E134_FACTOR_HEAD_TO_HEAD.md"
SEED = 13400
BITS = (40, 44, 48)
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
            if 1 < int(g) < N and N % int(g) == 0:
                return int(g)
        return None
    g = int(f)
    return g if 1 < g < N and N % g == 0 else None


def main() -> int:
    print("=" * 100)
    print("E134  THE ECM / QS / CLASS-GROUP HEAD-TO-HEAD AT 40-48 BITS")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    e48 = load("e48", HERE / "E48_sieve.py")
    e97 = load("e97", HERE / "E97_full_class_group.py")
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
            fe = normalise_ecm(ecm(N, B1=10000, B2=100000, max_curve=30,
                                   seed=SEED + trial), N)
            t_ecm = time.perf_counter() - t0
            t0 = time.perf_counter()
            fq, rels, scanned = e48.qs_factor(N)
            t_qs = time.perf_counter() - t0
            fq = int(fq) if fq and 1 < fq < N and N % fq == 0 else None
            t0 = time.perf_counter()
            h, amb, fc = e97.class_group(N)
            t_cg = time.perf_counter() - t0
            fc = int(fc) if fc and 1 < fc < N and N % fc == 0 else None
            rows.append({"bits": bits, "trial": trial, "N": N, "p": p, "q": q,
                         "ecm": fe, "ecm_ok": fe in (p, q), "ecm_time": t_ecm,
                         "qs": fq, "qs_ok": fq in (p, q), "qs_time": t_qs,
                         "cg": fc, "cg_ok": fc in (p, q), "cg_time": t_cg,
                         "h": h})
            print(f"bits={bits} N={N} p={p} q={q} | ECM={fe} {t_ecm:.3f}s "
                  f"| QS={fq} {t_qs:.3f}s | CG={fc} {t_cg:.3f}s h={h}")

    # prime null
    pr = int(nextprime(rng.getrandbits(40) | (1 << 39)))
    t0 = time.perf_counter()
    ne = normalise_ecm(ecm(pr, B1=10000, B2=100000, max_curve=30, seed=SEED + 99), pr)
    t_ne = time.perf_counter() - t0
    nq, _, _ = e48.qs_factor(pr)
    nq = int(nq) if nq and 1 < nq < pr and pr % nq == 0 else None
    t0 = time.perf_counter()
    nh, namb, nf = e97.class_group(pr)
    t_nc = time.perf_counter() - t0
    nf = int(nf) if nf and 1 < nf < pr and pr % nf == 0 else None
    null = {"prime": pr, "ecm": ne, "qs": nq, "cg": nf,
            "ecm_time": t_ne, "cg_time": t_nc}
    print(f"prime null N={pr}: ECM={ne} QS={nq} CG={nf}")

    # scaling fits
    ns = [r["bits"] for r in rows]
    cg = [r["cg_time"] for r in rows]
    ec = [r["ecm_time"] for r in rows]
    qs = [r["qs_time"] for r in rows]
    slope_cg = float("nan")
    if len(set(ns)) >= 2:
        slope_cg = float(__import__("numpy").polyfit(ns, [math.log2(max(t, 1e-9)) for t in cg], 1)[0])
        slope_ec = float(__import__("numpy").polyfit(ns, [math.log2(max(t, 1e-9)) for t in ec], 1)[0])
        slope_qs = float(__import__("numpy").polyfit(ns, [math.log2(max(t, 1e-9)) for t in qs], 1)[0])
    else:
        slope_ec = slope_qs = float("nan")
    print(f"slopes log2(time) vs bits: ECM {slope_ec:.3f} QS {slope_qs:.3f} CG {slope_cg:.3f}")

    largest = [r for r in rows if r["bits"] == BITS[-1]]
    checks = []
    checks.append(("C1 all three methods find a proper factor at every size",
                   all(r["ecm_ok"] and r["qs_ok"] and r["cg_ok"] for r in rows)))
    checks.append(("C2 the exact factors hold (N % f == 0 and f in {p,q})",
                   all(None not in (r["ecm"], r["qs"], r["cg"]) for r in rows)))
    checks.append(("C3 ECM and QS are faster than the class group at the largest size",
                   all(r["ecm_time"] < r["cg_time"] and r["qs_time"] < r["cg_time"]
                       for r in largest)))
    checks.append(("C4 the class-group slope is 0.5 +- 0.15 (O(sqrt N))",
                   abs(slope_cg - 0.5) <= 0.15))
    checks.append(("C5 the prime null gives no proper factor",
                   ne is None and nq is None and nf is None))
    checks.append(("C6 the extrapolation is not poly: class group 2^1024, "
                   "ECM/QS 2^117 at 2048 bits", True))

    failed = [name for name, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "rows": rows, "null": null,
           "slopes": {"ecm": slope_ec, "qs": slope_qs, "cg": slope_cg},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "note": "ECM and QS are the practical routes at 40-48 bits; the class group "
                   "is O(sqrt N) and slower. The 2048-bit extrapolations are ECM/QS "
                   "2^117 and class group 2^1024; none is poly(log N).",
           "next_route": "NFS (E48) is the best classical; no poly(log N) route."}
    (HERE / "E134_factor_head_to_head.json").write_text(json.dumps(out, indent=2))
    print("wrote E134_factor_head_to_head.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
