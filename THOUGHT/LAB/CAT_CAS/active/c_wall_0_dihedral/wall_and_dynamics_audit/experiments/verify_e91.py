"""Independent replay of E91: the Shor orbit state entanglement scaling.

FRAME: readout

OFF-FRAME: a replay of a recorded wall measurement, not a forward bridge.

CONSTRUCTION INPUTS: the rows in E91_orbit_entanglement.json (N, a, r, T, curve).

VERIFICATION INPUTS: the orbit closure, the exponent/work entropy and rank, the full
suffix curve, the middle-cut rank, and the two scaling slopes.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN = HERE / "E91_orbit_entanglement.json"


def entropy(weights):
    w = np.array(weights, dtype=float)
    p = w / w.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def main() -> int:
    d = json.loads(RUN.read_text())
    rows = d["rows"]
    checks = []
    orbit_ok = True
    exp_ok = True
    curve_ok = True
    mid_ok = True
    exp_growth_ok = True
    for row in rows:
        N, a, r, T = row["N"], row["a"], row["r"], row["T"]
        ys = []
        y = 1
        for _ in range(r):
            ys.append(y)
            y = (y * a) % N
        if not (y == 1 and len(set(ys)) == r):
            orbit_ok = False
        Q = 1 << T
        base, rem = divmod(Q, r)
        weights = [base + (1 if j < rem else 0) for j in range(r)]
        S_exp = entropy(weights)
        if abs(S_exp - row["S_exp"]) > 1e-9:
            exp_ok = False
        if abs(S_exp - math.log2(r)) > 0.01:
            exp_ok = False
        for m, S, rank in row["curve"]:
            bins = {}
            mask = (1 << m) - 1
            for j, y in enumerate(ys):
                key = y & mask
                bins[key] = bins.get(key, 0) + weights[j]
            h = entropy(list(bins.values()))
            if abs(h - S) > 1e-9 or len(bins) != rank:
                curve_ok = False
        mid = row["curve"][row["n"] // 2]
        if mid[1] != row["S_mid"] or mid[2] != row["rank_mid"]:
            mid_ok = False
        if mid[2] != 2 ** (row["n"] // 2):
            mid_ok = False
        if math.log2(r) < row["n"] - 2.2:
            exp_growth_ok = False

    ns = np.array([r["n"] for r in rows], dtype=float)
    log2r = np.array([math.log2(r["r"]) for r in rows])
    smid = np.array([r["S_mid"] for r in rows])
    slope_log2r = float(np.polyfit(ns, log2r, 1)[0])
    slope_smid = float(np.polyfit(ns, smid, 1)[0])

    checks.append(("V1 every orbit closes with r distinct elements", orbit_ok))
    checks.append(("V2 S_exp is log2 r and matches the stored value", exp_ok))
    checks.append(("V3 the full suffix curve and ranks replay exactly", curve_ok))
    checks.append(("V4 the middle cut is 2^(n//2)", mid_ok))
    checks.append(("V5 log2 r >= n - 2.2 (exponential orbit)", exp_growth_ok))
    checks.append(("V6 slope log2 r matches the stored fit",
                   abs(slope_log2r - d["fits"]["slope_log2r_vs_n"]) < 1e-9))
    checks.append(("V7 slope S_mid matches the stored fit",
                   abs(slope_smid - d["fits"]["slope_S_mid_vs_n"]) < 1e-9))
    checks.append(("V8 slope log2 r is in [0.9, 1.1]", 0.9 <= slope_log2r <= 1.1))
    checks.append(("V9 slope S_mid is in [0.45, 0.55]", 0.45 <= slope_smid <= 0.55))
    checks.append(("V10 the exponent/work rank grows: chi(16)/chi(10) > 50",
                   rows[-1]["rank_exp"] / rows[0]["rank_exp"] > 50))

    failed = [n for n, ok in checks if not ok]
    print("E91 independent replay")
    print(f"  rows {len(rows)}; n {rows[0]['n']}..{rows[-1]['n']}")
    print(f"  slope log2 r {slope_log2r:.4f}; slope S_mid {slope_smid:.4f}")
    print(f"  chi(exp) {rows[0]['rank_exp']} -> {rows[-1]['rank_exp']} "
          f"(x{rows[-1]['rank_exp'] / rows[0]['rank_exp']:.1f})")
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {
        "run": RUN.name,
        "rows": len(rows),
        "slope_log2r": slope_log2r,
        "slope_smid": slope_smid,
        "chi_exp_growth": rows[-1]["rank_exp"] / rows[0]["rank_exp"],
        "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
        "pass": not failed,
    }
    (HERE / "E91_verify.json").write_text(json.dumps(out, indent=2))
    print("wrote E91_verify.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
