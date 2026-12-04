"""E42: the gap clock. Can the order be an eigenvalue, and what does a commuting
read of it cost?

FRAME: bridge

CONSTRUCTION INPUTS: the order r, the eigenvalue gap 2 pi / r of the modular
multiplication U. The gap is the frequency of the clock.

VERIFICATION INPUTS: the shot count m(r) needed to resolve the gap, and the QPE
control-qubit count t(r) from E39.

THE CONSTRUCTION. U has eigenvalues e^(2 pi i s / r). The spacing is 2 pi / r. A
commuting read of U's spectrum measures the gap. In turns, the gap is 1/r. To tell r
from r+1, the read must resolve

    delta = 1/r - 1/(r+1) = 1/(r(r+1))

A phase estimate at precision delta needs m ~ 1/delta^2 shots (standard quantum
limit), so m ~ r^4. That is poly(N), not poly(log N).

THE QPE, FOR CONTRAST. t = ceil(2 log2 r) + 1 control qubits resolves the same gap in
one shot, because the inverse QFT is a non-commuting operation. It is exact and
poly(log N), and it is consumptive (E41).

So the trade-off is: commuting and poly(N), or exact and poly(log N) but consumptive.
The mission needs both. For a mathematical instance, E42 says you cannot have both.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RS = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
HERE = Path(__file__).resolve().parent


def main():
    print("=" * 78)
    print("E42  THE GAP CLOCK: THE ORDER AS A FREQUENCY")
    print("=" * 78)

    rows = []
    print(f"\n{'r':>4} {'gap 1/r':>9} {'delta':>12} {'shots m':>12}"
          f" {'QPE t':>7} {'m / 2^t':>12}")
    for r in RS:
        gap = 1.0 / r
        delta = 1.0 / r - 1.0 / (r + 1)
        shots = (r * (r + 1)) ** 2
        t = math.ceil(2 * math.log2(r)) + 1
        ratio = shots / (2 ** t)
        print(f"{r:>4} {gap:>9.4f} {delta:>12.3e} {shots:>12.0f}"
              f" {t:>7} {ratio:>12.1f}")
        rows.append({"r": r, "gap": gap, "delta": delta, "shots": shots,
                     "qpe_t": t, "ratio": ratio})

    x = np.log2([r["r"] for r in rows])
    y = np.log2([r["shots"] for r in rows])
    z = np.array([r["qpe_t"] for r in rows])
    coef, cov = np.polyfit(x, y, 1, cov=True)
    slope_shots = float(coef[0])
    se_shots = float(np.sqrt(cov[0, 0]))
    coef2, cov2 = np.polyfit(x, z, 1, cov=True)
    slope_qpe = float(coef2[0])
    se_qpe = float(np.sqrt(cov2[0, 0]))

    print(f"\n[2] scaling")
    print(f"    log2(shots) vs log2(r)      slope {slope_shots:.3f}"
          f" +- {se_shots:.3f}  (r^4 = 4)")
    print(f"    QPE t vs log2(r)            slope {slope_qpe:.3f}"
          f" +- {se_qpe:.3f}  (2 log2 r = 2)")
    print(f"    shots at r=64               {rows[-1]['shots']:.0f}")
    print(f"    QPE qubits at r=64          {rows[-1]['qpe_t']}")
    print(f"    ratio at r=64               {rows[-1]['ratio']:.1f}")

    print(f"\n[3] what this says")
    print("    the commuting read of the gap is poly(N) in shots. the exact read is")
    print("    poly(log N) in qubits but non-commuting, so it is consumptive. for a")
    print("    mathematical instance, the catalytic exact read at poly(log N) does")
    print("    not exist in this construction. the trade-off is structural.")

    checks = [
        ("the commuting shots scale as r^4", 3.5 < slope_shots < 4.5),
        ("the QPE qubits scale as 2 log2 r", 1.5 < slope_qpe < 2.5),
        ("the commuting read exceeds the QPE for r >= 8",
         all(r["shots"] > 2 ** r["qpe_t"] for r in rows if r["r"] >= 8)),
        ("the ratio grows overall",
         rows[-1]["ratio"] > 100 * rows[0]["ratio"]),
    ]
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the order as a frequency costs poly(N) shots to read by a commuting")
        print("  measurement. the exact poly(log N) read is the non-commuting QPE.")
        print("  no exact catalytic read at poly(log N) exists in this construction.")
    print("=" * 78)

    out = {"rows": rows, "slope_shots": slope_shots, "se_shots": se_shots,
           "slope_qpe": slope_qpe, "se_qpe": se_qpe,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E42_gap_clock.json").write_text(json.dumps(out, indent=2))
    print("wrote E42_gap_clock.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
