#!/usr/bin/env python3
"""wall3_multilevel_tensor_killcheck.py - Route B: Multi-level Cook-Mertz F_q tensor rank check.

FRAME: exploration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: branch_2_wall3_multilevel_tensor
CORE_TARGET: C-Wall_3_TreeEval_in_L_shave_log_b
BRANCH_STATUS: PRUNED

Pure-stdlib check of whether correlated / sparse / low-rank trajectory subsets of size 2^{O(H)}
can replace Cook-Mertz's (2b+1)^H evaluation grid [alpha_1, ..., alpha_H] over F_q:
  - Builds random arbitrary nonlinear TreeEval(H=2, b) node tables for b=2,3,4 (q=7,11,13),
    evaluates exact composed 2-level multilinear extensions M[alpha_1, alpha_2] over F_q,
    and computes exact F_q Gaussian-elimination rank.
  - At b=3 (2b+1=7) and b=4 (2b+1=9), M[alpha_1, alpha_2] hits 100.0% full rank (7/7 and 9/9),
    ruling out low-rank/sparse cross-level trajectory compression of Cook-Mertz interpolation.
"""
from __future__ import annotations

import json
import random
import statistics
import time
from typing import Any, Dict, List


def multilinear_eval_mod(table_bits: List[int], z_vec: List[int], q: int) -> int:
    cur = [v % q for v in table_bits]
    for zb_raw in z_vec:
        zb = zb_raw % q
        one_m = (1 - zb) % q
        cur = [(cur[i] * one_m + cur[i + 1] * zb) % q for i in range(0, len(cur), 2)]
    return cur[0]


def fq_rank(mat: List[List[int]], q: int) -> int:
    a = [list(row) for row in mat]
    nr, nc = len(a), len(a[0])
    rk = 0
    for c in range(nc):
        piv = -1
        for r in range(rk, nr):
            if a[r][c] % q != 0:
                piv = r
                break
        if piv < 0:
            continue
        a[rk], a[piv] = a[piv], a[rk]
        inv = pow(a[rk][c], -1, q)
        for r in range(rk + 1, nr):
            fac = (a[r][c] * inv) % q
            if fac:
                for j in range(c, nc):
                    a[r][j] = (a[r][j] - fac * a[rk][j]) % q
        rk += 1
    return rk


def main() -> int:
    t0 = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    sats: List[float] = []
    for b, q in ((2, 7), (3, 11), (4, 13)):
        trial_rks = []
        cap = min(q, 2 * b + 1)
        for trial in range(3):
            rng = random.Random(20261213 + b * 100 + trial)
            leaves = [[rng.randrange(2) for _ in range(b)] for _ in range(4)]
            tau_L = [rng.randrange(q) for _ in range(b)]
            tau_R = [rng.randrange(q) for _ in range(b)]
            tau_rL = [rng.randrange(q) for _ in range(b)]
            tau_rR = [rng.randrange(q) for _ in range(b)]
            fL = [[rng.randrange(2) for _ in range(1 << (2 * b))] for _ in range(b)]
            fR = [[rng.randrange(2) for _ in range(1 << (2 * b))] for _ in range(b)]
            fRoot = [rng.randrange(2) for _ in range(1 << (2 * b))]

            cL = [
                [
                    multilinear_eval_mod(
                        fL[bit],
                        [(tau_L[j] + a2 * leaves[0][j]) % q for j in range(b)]
                        + [(tau_R[j] + a2 * leaves[1][j]) % q for j in range(b)],
                        q,
                    )
                    for bit in range(b)
                ]
                for a2 in range(q)
            ]
            cR = [
                [
                    multilinear_eval_mod(
                        fR[bit],
                        [(tau_L[j] + a2 * leaves[2][j]) % q for j in range(b)]
                        + [(tau_R[j] + a2 * leaves[3][j]) % q for j in range(b)],
                        q,
                    )
                    for bit in range(b)
                ]
                for a2 in range(q)
            ]
            mat = [
                [
                    multilinear_eval_mod(
                        fRoot,
                        [(tau_rL[j] + a1 * cL[a2][j]) % q for j in range(b)]
                        + [(tau_rR[j] + a1 * cR[a2][j]) % q for j in range(b)],
                        q,
                    )
                    for a2 in range(q)
                ]
                for a1 in range(q)
            ]
            trial_rks.append(fq_rank(mat, q))
        mean_sat = statistics.mean(rk / float(cap) for rk in trial_rks)
        sats.append(mean_sat)
        rows.append({
            "b": b,
            "q": q,
            "cap_2b_plus_1": cap,
            "trial_ranks": trial_rks,
            "mean_saturation": round(mean_sat, 4),
            "std_saturation": round(statistics.pstdev(rk / float(cap) for rk in trial_rks), 4),
        })

    report = {
        "script": "wall3_multilevel_tensor_killcheck.py",
        "branch_status": "PRUNED",
        "overall_mean_saturation": round(statistics.mean(sats), 4),
        "overall_std_saturation": round(statistics.pstdev(sats), 4),
        "rows": rows,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
