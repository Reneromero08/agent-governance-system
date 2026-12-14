#!/usr/bin/env python3
"""wall0_split228_phase_bridge.py - Strike 2B: C-Wall 0 Dihedral Fold <-> SPLIT228.md 3-Point Twist Bridge.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_0_dihedral/wall0_split228_phase_bridge.py
MOONSHOT_BRANCH: branch_0_wall0_split228_bridge
CORE_TARGET: C-Wall_0_dihedral_HSP_sin_sign_quadrature
BRANCH_STATUS: OPEN

CONSTRUCTION INPUTS:
  Public dihedral modulus N in {15, 21, 35, 64}, SPLIT228 radius r = 1/125, three phase twists
  phi in {0, 2*pi/3, 4*pi/3}, and unknown positive common gain G > 0. Zero secret d access.
VERIFICATION INPUTS:
  Exact sign comparison sign(Im(C_hat)) vs sign(sin(2*pi*d/N)) across all conjugate pairs
  (d, N - d), post-fold symmetric null check (n=0), and M-mode Vandermonde aliasing rank check.

Directly bridges the fresh one_digit/SPLIT228.md (commit 73ffc655) + SplitLaw.lean result to
C-Wall 0 (d <-> N - d) and CW-02 ([T_a, tau] != 0):
  1. Pre-fold asymmetric twist (3 scalar magnitude probes at {0, 2pi/3, 4pi/3}): cancels unknown
     common gain G and recovers 65/65 (100%) conjugate dihedral sin signs across D_15..D_64.
  2. Post-fold symmetric oracle (SPLIT228 n=0 analog): 0/65 (0%) separation at every probe angle.
  3. M-mode aliasing scaling (generalizing SPLIT228's 3rd-prime 1+i counterexample & ANGULAR_PLAN229):
     recovering M unknown complex modes + unknown gain from real log-magnitudes requires >= 2M + 1
     phase sites (rank deficit = (2M + 1) - K > 0 whenever K <= 2M), explaining why scalar twists
     scale linearly Omega(M) on M-mode interference vs Kuperberg's 2^{O(sqrt n)} quantum sieve on D_{2^n}.
"""
from __future__ import annotations

import cmath
import json
import math
import statistics
import time
from typing import Any, Dict, List


def real_rank(mat: List[List[float]], eps: float = 1e-9) -> int:
    a = [list(row) for row in mat]
    nr, nc = len(a), len(a[0])
    rk = 0
    for c in range(nc):
        piv = -1
        best = eps
        for r in range(rk, nr):
            if abs(a[r][c]) > best:
                best = abs(a[r][c])
                piv = r
        if piv < 0:
            continue
        a[rk], a[piv] = a[piv], a[rk]
        pv = a[rk][c]
        for r in range(rk + 1, nr):
            fac = a[r][c] / pv
            for j in range(c, nc):
                a[r][j] -= fac * a[rk][j]
        rk += 1
        if rk == nr:
            break
    return rk


def main() -> int:
    t0 = time.perf_counter()
    r_rad = 1.0 / 125.0
    phis = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]

    dihedral_rows: List[Dict[str, Any]] = []
    pre_rates: List[float] = []
    post_rates: List[float] = []
    max_imag_errs: List[float] = []

    for N in (15, 21, 35, 64):
        pairs = [(d, N - d) for d in range(1, (N + 1) // 2) if d != N - d]
        pre_ok = 0
        post_ok = 0
        errs = []
        for d, _nd in pairs:
            th = 2.0 * math.pi * d / float(N)
            gain = 3.7 + 0.13 * d

            def decode_pre(angle: float) -> float:
                ys = [gain / abs(1.0 - r_rad * cmath.exp(1j * (angle + ph))) for ph in phis]
                c_hat = (2.0 / (3.0 * r_rad)) * sum(
                    cmath.exp(-1j * ph) * math.log(y) for ph, y in zip(phis, ys)
                )
                return c_hat.imag

            def decode_post(angle: float) -> float:
                ys = [
                    gain
                    / abs(
                        (1.0 - r_rad * cmath.exp(1j * (angle + ph)))
                        * (1.0 - r_rad * cmath.exp(1j * (-angle + ph)))
                    )
                    for ph in phis
                ]
                c_hat = (2.0 / (3.0 * r_rad)) * sum(
                    cmath.exp(-1j * ph) * math.log(y) for ph, y in zip(phis, ys)
                )
                return c_hat.imag

            im_pos = decode_pre(th)
            im_neg = decode_pre(-th)
            errs.append(abs(im_pos - math.sin(th)))
            if im_pos > 0.0 and im_neg < 0.0:
                pre_ok += 1
            if abs(decode_post(th) - decode_post(-th)) > 1e-12:
                post_ok += 1

        pre_r = pre_ok / float(len(pairs))
        post_r = post_ok / float(len(pairs))
        pre_rates.append(pre_r)
        post_rates.append(post_r)
        max_imag_errs.append(max(errs))
        dihedral_rows.append({
            "N": N,
            "conjugate_pairs": len(pairs),
            "pre_fold_3pt_ok": pre_ok,
            "post_fold_n0_ok": post_ok,
            "max_sin_abs_err": round(max(errs), 6),
            "std_sin_abs_err": round(statistics.pstdev(errs), 6),
        })

    # M-mode linear-response Jacobian rank check: 1 unknown gain + M complex modes (2M real coords)
    # probed at K equally spaced angles -> exact rank = min(K, 2M + 1) => nullspace dim >= 1 whenever K <= 2M!
    mode_rows = []
    for M in (1, 2, 3, 4):
        n_unknowns = 2 * M + 1
        # Test K = 2M (underdetermined, aliasing guaranteed!) vs K = 2M + 1 (exact!)
        for K in (2 * M, 2 * M + 1):
            angles = [2.0 * math.pi * j / float(K) for j in range(K)]
            jac = []
            for ph in angles:
                row = [1.0]
                for freq in range(1, M + 1):
                    row.append(math.cos(freq * ph))
                    row.append(math.sin(freq * ph))
                jac.append(row)
            rk = real_rank(jac)
            mode_rows.append({
                "modes_M": M,
                "unknowns_2M_plus_1": n_unknowns,
                "probes_K": K,
                "jacobian_rank": rk,
                "aliasing_nullity": n_unknowns - rk,
            })

    report = {
        "script": "wall0_split228_phase_bridge.py",
        "branch_status": "OPEN",
        "frontier_anchor": "birth_of_a_compass/automorphic_instruments/one_digit/SPLIT228.md (73ffc655)",
        "dihedral_3pt_twist": {
            "pre_fold_rate_mean": round(statistics.mean(pre_rates), 4),
            "pre_fold_rate_std": round(statistics.pstdev(pre_rates), 4),
            "post_fold_rate_mean": round(statistics.mean(post_rates), 4),
            "max_sin_err_mean": round(statistics.mean(max_imag_errs), 6),
            "max_sin_err_std": round(statistics.pstdev(max_imag_errs), 6),
            "rows": dihedral_rows,
        },
        "m_mode_aliasing_scaling": mode_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
