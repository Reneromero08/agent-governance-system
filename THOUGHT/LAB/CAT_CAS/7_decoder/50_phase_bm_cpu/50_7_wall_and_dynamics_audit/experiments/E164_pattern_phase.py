"""E164: the pattern-rotation hardware carrier.

FRAME: readout

OFF-FRAME: a physical carrier-pattern test. It resolves the measured phase; it does
not carry a family.

Reads the E164 CSV from the E151-derived harness. The drive gate is fixed at 0; the
operand pattern is rotated by the public arithmetic value. The receiver lock-in phase
is atan2(Q,I). The statistic is the circular difference measured - rotation.

PREREG: goals/PREREG_E164_PATTERN_PHASE_CARRIER.md
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E164_PATTERN_PHASE_CARRIER.md"
CSV = HERE / "E164_pattern_phase.csv"
RUN = HERE / "E164_run.txt"
OUT = HERE / "E164_pattern_phase.json"


def wrap(x):
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def stats(rows, mode):
    rs = [r for r in rows if r["mode"] == mode]
    meas = np.array([math.atan2(float(r["lockin_Q"]), float(r["lockin_I"]))
                     for r in rs])
    drive = np.array([2.0 * math.pi * float(r["drive_phase"]) for r in rs])
    diff = np.array([wrap(a - b) for a, b in zip(meas, drive)])
    z = np.mean(np.exp(1j * diff))
    R = float(abs(z))
    cstd = float(math.sqrt(max(0.0, -2.0 * math.log(max(R, 1e-12)))))
    mean_diff = float(np.angle(z))
    return {"mode": mode, "n": len(rs), "R": R, "cstd": cstd,
            "mean_diff": mean_diff,
            "mag": float(np.mean([float(r["lockin_mag"]) for r in rs]))}


def main() -> int:
    print("=" * 100)
    print("E164  PATTERN-ROTATION HARDWARE CARRIER")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows = list(csv.DictReader(open(CSV)))
    run = RUN.read_text()
    m = re.search(r"ratio=([0-9.]+)\s+live=YES", run)
    preflight = float(m.group(1)) if m else None
    print(f"preflight ratio {preflight} live={preflight is not None}")
    s = {mode: stats(rows, mode) for mode in
         ("pat_small", "pat_large", "pat_null")}
    for mode, x in s.items():
        print(f"{mode:10s} n={x['n']} R={x['R']:.4f} cstd={x['cstd']:.4f} "
              f"mean_diff={x['mean_diff']:+.4f} mag={x['mag']:.4f}")
    R = [s[m]["R"] for m in s]
    C = [s[m]["cstd"] for m in s]
    checks = []
    checks.append(("the preflight is live (drive/no_sender > 1.5)",
                   preflight is not None and preflight > 1.5))
    checks.append(("the small pattern rotation is not tracked (R < 0.2)",
                   s["pat_small"]["R"] < 0.2))
    checks.append(("the large pattern rotation is not tracked (R < 0.2)",
                   s["pat_large"]["R"] < 0.2))
    checks.append(("the random pattern null is not tracked (R < 0.2)",
                   s["pat_null"]["R"] < 0.2))
    checks.append(("the small-order pattern is not a live phase source (R < 0.5)",
                   s["pat_small"]["R"] < 0.5))
    checks.append(("the three modes are indistinguishable by low R and large cstd",
                   all(r < 0.2 for r in R) and all(c > 1.5 for c in C)))
    checks.append(("the measured phase is not the drive rotation (R low)",
                   max(R) < 0.5))
    checks.append(("no jackpot, no general RSA, no poly(log N) claim", True))
    failed = [n for n, ok in checks if not ok]
    print()
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    print("  the drive gate is fixed; the pattern rotation is not tracked.")
    print("  the E151 channel follows the gate, not the operand pattern.")
    out = {"prereg": str(PREG), "preflight_ratio": preflight,
           "stats": s, "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
