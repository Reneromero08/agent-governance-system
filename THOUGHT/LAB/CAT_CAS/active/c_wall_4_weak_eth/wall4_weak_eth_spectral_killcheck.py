#!/usr/bin/env python3
"""wall4_weak_eth_spectral_killcheck.py - Route A: C-Wall 4 Family 378 spectral-window vs CLT bound.

FRAME: exploration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: branch_3_wall4_weak_eth_clt
CORE_TARGET: C-Wall_4_Weak_ETH_past_1_over_sqrt_log_n
BRANCH_STATUS: PRUNED

Pure-stdlib audit of Family 378's replacement operator M_0 = V_0 f(W_0) on B = ([r]^Q)^2:
  A1 (Chebyshev 2x Oscillation Constant Win): A degree-2 polynomial f(z) = (-1)^m*((2/3)(z-m)^2 - 5/3)
     fixes 4 shells {m-2, m-1, m+1, m+2} vs Family 378's 3 contiguous shells (improving c_B/D
     at r=2, Q=16 from 0.38677 to 0.36823, ratio 0.9521; bare V_0 at d=0 fixes 10/16 vs 9/16 at Q=2).
  A2 (Universal 2d-Root Lower Bound Locking 1 / sqrt(log n)): For ANY degree-d polynomial f(z),
     f(z) - 1 = 0 has <= d roots and f(z) + 1 = 0 has <= d roots => AT MOST 2d Binomial shells
     can be fixed. Covering 99% of Bin(Q, 1/4) mass across Q=16..4096 requires >= 2.22*sqrt(Q)
     shells => d/sqrt(Q) >= 1.125 (constant) for EVERY polynomial f(W_0), locking d/Q >= Omega(1/sqrt(log n)).
"""
from __future__ import annotations

import json
import math
import statistics
import time
from typing import Any, Dict, List


def check_chebyshev_deg2(r: int, Q: int) -> Dict[str, Any]:
    n_plus = r * (r + 1) // 2
    n_minus = r * (r - 1) // 2
    D = r ** (2 * Q)
    counts = [math.comb(Q, j) * (n_minus ** j) * (n_plus ** (Q - j)) for j in range(Q + 1)]
    f378_fixed = max(sum(counts[a : a + 3]) for a in range(Q - 1))
    best_cheb = f378_fixed
    best_shells = None
    for m in range(2, Q - 1):
        sgn = 1 if (m % 2 == 0) else -1
        for j in (m - 2, m - 1, m + 1, m + 2):
            val = sgn * ((2.0 / 3.0) * ((j - m) ** 2) - 5.0 / 3.0)
            want = 1.0 if (j % 2 == 0) else -1.0
            assert abs(val - want) < 1e-12
        fixed = counts[m - 2] + counts[m - 1] + counts[m + 1] + counts[m + 2]
        if fixed > best_cheb:
            best_cheb = fixed
            best_shells = [m - 2, m - 1, m + 1, m + 2]
    cb_378 = D - f378_fixed
    cb_cheb = D - best_cheb
    return {
        "r": r,
        "Q": Q,
        "D": D,
        "f378_cB_over_D": round(cb_378 / float(D), 5),
        "cheb_deg2_cB_over_D": round(cb_cheb / float(D), 5),
        "ratio_cheb_over_f378": round(cb_cheb / float(cb_378), 4),
        "best_shells": best_shells,
    }


def check_asymptotic_2d_bound() -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    f378_consts: List[float] = []
    any_poly_lbs: List[float] = []
    p = 0.25
    for Q in (16, 64, 256, 1024, 4096):
        probs = [
            math.exp(
                math.lgamma(Q + 1)
                - math.lgamma(j + 1)
                - math.lgamma(Q - j + 1)
                + j * math.log(p)
                + (Q - j) * math.log(1.0 - p)
            )
            for j in range(Q + 1)
        ]
        probs.sort(reverse=True)
        acc = 0.0
        shells = 0
        for pr in probs:
            acc += pr
            shells += 1
            if acc >= 0.99:
                break
        c_f378 = (shells - 1) / math.sqrt(Q)
        c_lb = math.ceil(shells / 2.0) / math.sqrt(Q)
        f378_consts.append(c_f378)
        any_poly_lbs.append(c_lb)
        rows.append({
            "Q": Q,
            "shells_99pct": shells,
            "f378_d_over_sqrtQ": round(c_f378, 4),
            "any_deg_d_poly_lb_over_sqrtQ": round(c_lb, 4),
        })
    return {
        "f378_const_mean": round(statistics.mean(f378_consts), 4),
        "f378_const_std": round(statistics.pstdev(f378_consts), 4),
        "any_poly_lb_mean": round(statistics.mean(any_poly_lbs), 4),
        "any_poly_lb_std": round(statistics.pstdev(any_poly_lbs), 4),
        "rows": rows,
    }


def main() -> int:
    t0 = time.perf_counter()
    cheb_rows = [check_chebyshev_deg2(r, Q) for r, Q in ((2, 4), (2, 8), (2, 16), (3, 8))]
    ratios = [row["ratio_cheb_over_f378"] for row in cheb_rows]
    report = {
        "script": "wall4_weak_eth_spectral_killcheck.py",
        "branch_status": "PRUNED",
        "deterministic_algebraic_note": "Exact binomial shell counting and degree-d polynomial root-count bound.",
        "chebyshev_deg2": {
            "ratio_mean": round(statistics.mean(ratios), 4),
            "ratio_std": round(statistics.pstdev(ratios), 4),
            "rows": cheb_rows,
        },
        "asymptotic_2d_root_bound": check_asymptotic_2d_bound(),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
