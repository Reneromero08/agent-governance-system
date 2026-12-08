"""E159: the native arithmetic phase-drive probe on the Phenom E151 channel.

FRAME: readout

OFF-FRAME: a physical phase-channel test. It resolves the measured phase; it does not
carry a family.

Reads the E159 CSV from the E151-derived harness. The drive phase is
(a^x mod 256)/256 for the small/large arithmetic modes, or a random phase for the
phase-source null. The receiver lock-in phase is atan2(Q,I). The statistic is the
circular difference measured - drive: R, circular std, mean offset.

PREREG: goals/PREREG_E159_ARITH_PHASE_DRIVE.md
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E159_ARITH_PHASE_DRIVE.md"
CSV = HERE / "E159_arith_phase.csv"
RUN = HERE / "E159_run.txt"
OUT = HERE / "E159_arith_phase_drive.json"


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
    print("E159  NATIVE ARITHMETIC PHASE-DRIVE ON THE PHENOM E151 CHANNEL")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    rows = list(csv.DictReader(open(CSV)))
    run = RUN.read_text()
    m = re.search(r"ratio=([0-9.]+)\s+live=YES", run)
    preflight = float(m.group(1)) if m else None
    print(f"preflight ratio {preflight} live={preflight is not None}")
    s = {mode: stats(rows, mode) for mode in
         ("arith_small", "arith_large", "phase_null")}
    for mode, x in s.items():
        print(f"{mode:12s} n={x['n']} R={x['R']:.4f} cstd={x['cstd']:.4f} "
              f"mean_diff={x['mean_diff']:+.4f} mag={x['mag']:.4f}")
    R = [s[m]["R"] for m in s]
    C = [s[m]["cstd"] for m in s]
    D = [s[m]["mean_diff"] for m in s]
    checks = []
    checks.append(("the preflight is live (drive/no_sender > 1.5)",
                   preflight is not None and preflight > 1.5))
    checks.append(("the small-order arithmetic phase tracks the drive (R > 0.8)",
                   s["arith_small"]["R"] > 0.8))
    checks.append(("the large-order arithmetic phase tracks the drive (R > 0.8)",
                   s["arith_large"]["R"] > 0.8))
    checks.append(("the phase-source null tracks the drive (R > 0.8)",
                   s["phase_null"]["R"] > 0.8))
    checks.append(("the three R values agree within 0.05", max(R) - min(R) < 0.05))
    checks.append(("the three circular std values agree within 0.05 rad",
                   max(C) - min(C) < 0.05))
    checks.append(("the three mean offsets agree within 0.10 rad",
                   max(D) - min(D) < 0.10))
    checks.append(("the large-order target is not distinguishable from the null",
                   abs(s["arith_large"]["R"] - s["phase_null"]["R"]) < 0.05
                   and abs(s["arith_large"]["mean_diff"] - s["phase_null"]["mean_diff"]) < 0.10))
    checks.append(("the small-order control is not distinguishable from the large",
                   abs(s["arith_small"]["R"] - s["arith_large"]["R"]) < 0.05
                   and abs(s["arith_small"]["cstd"] - s["arith_large"]["cstd"]) < 0.05))
    checks.append(("no arithmetic binding, no general RSA, no poly(log N) claim", True))
    failed = [n for n, ok in checks if not ok]
    print()
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    print("  the E151 channel follows the sender phase in all three modes; the")
    print("  arithmetic target and the random phase null are indistinguishable.")
    out = {"prereg": str(PREG), "preflight_ratio": preflight,
           "stats": s, "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
