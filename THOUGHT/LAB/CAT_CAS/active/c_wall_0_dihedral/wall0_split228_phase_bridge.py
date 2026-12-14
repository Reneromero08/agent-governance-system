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

Directly bridges the fresh one_digit/SPLIT228.md (commit 73ffc655) + SplitLaw.lean AND
asking_for_one_sign/REPORT.md + OneSign.lean (commit 065c08ee) results to
C-Wall 0 (d <-> N - d) and CW-02 ([T_a, tau] != 0):
  1. Pre-fold asymmetric twist:
     - 3 scalar magnitude probes at {0, 2pi/3, 4pi/3}: cancels unknown gain G, recovers
       all 3 parameters and 65/65 (100%) conjugate dihedral sin signs across D_15..D_64.
     - 2-probe exact sign selector at {+pi/2, -pi/2} (065c08ee OneSign.compare):
       sign(Y_- - Y_+) == sign(sin(theta)) exactly with zero log/small-r approximation,
       recovering 65/65 (100%) conjugate pairs with 1 fewer reading when only orientation is needed.
  2. Post-fold symmetric oracle (SPLIT228 n=0 / OneSign.folded analog): 0/65 (0%) separation at every probe angle.
  3. M-mode aliasing scaling (combining 107d0f3b full recovery and 065c08ee single-sign Toeplitz bound):
     - Full recovery of M complex modes + unknown gain requires >= 2M + 1 probes (Jacobian rank).
     - Recovering ONLY the first sine orientation sign(b_1) halves the exact worst-case (including
       deterministic adaptive readers) to 2 * ceil(M / 2) via q = M + 2 skipping {0, pi} and the
       skew-tridiagonal Toeplitz rank T_{ab} = L(e^{i(a-b)x}) (OneSign.aliases & OneSign.kernel).
     - Because 2 * ceil(M / 2) = Theta(M) remains linear in M, pre-fold classical scalar probes
       still cannot beat Kuperberg's 2^{O(sqrt n)} quantum sieve on 2^n-mode D_{2^n}.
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
        pre_2pt_ok = 0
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

            def decode_pre_2pt_diff(angle: float) -> float:
                # 065c08ee OneSign.compare: Y_- - Y_+ has the exact sign of sin(angle)
                y_plus = gain / abs(1.0 - r_rad * cmath.exp(1j * (angle + math.pi / 2.0)))
                y_minus = gain / abs(1.0 - r_rad * cmath.exp(1j * (angle - math.pi / 2.0)))
                return y_minus - y_plus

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
            if decode_pre_2pt_diff(th) > 0.0 and decode_pre_2pt_diff(-th) < 0.0:
                pre_2pt_ok += 1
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
            "pre_fold_2pt_onesign_ok": pre_2pt_ok,
            "post_fold_n0_ok": post_ok,
            "max_sin_abs_err": round(max(errs), 6),
            "std_sin_abs_err": round(statistics.pstdev(errs), 6),
        })

    # M-mode linear-response Jacobian rank check (full recovery = 2M + 1) PLUS
    # 065c08ee OneSign single-sign exact threshold 2 * ceil(M / 2) via q = M + 2 skipping {0, pi}
    # and skew-tridiagonal Toeplitz matrix T_{ab} = L(e^{i(a-b)x}) (rank = 2 * ceil(M / 2)).
    mode_rows = []
    onesign_rows = []
    onesign_errs: List[float] = []
    for M in (1, 2, 3, 4, 5, 6):
        n_unknowns = 2 * M + 1
        if M <= 4:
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

        # Verify 065c08ee single-sign construction: q = M + 2, x_j = 2*pi*j/q skipping sin(x_j) == 0
        q = M + 2
        active_xs = [
            2.0 * math.pi * j / float(q)
            for j in range(1, q)
            if abs(math.sin(2.0 * math.pi * j / float(q))) > 1e-12
        ]
        exact_cost = 2 * ((M + 1) // 2)
        assert len(active_xs) == exact_cost

        # Verify exact recovery of b_1 across arbitrary nuisance harmonics a_0..a_M, b_2..b_M
        a0 = 1.73
        a_cos = [(-1) ** k * (0.41 * k + 0.19) for k in range(1, M + 1)]
        b_sin = [0.63] + [(-1) ** (k + 1) * (0.77 * k - 0.11) for k in range(2, M + 1)]
        b1_hat = (2.0 / float(q)) * sum(
            math.sin(x)
            * (
                a0
                + sum(
                    a_cos[k - 1] * math.cos(k * x) + b_sin[k - 1] * math.sin(k * x)
                    for k in range(1, M + 1)
                )
            )
            for x in active_xs
        )
        err_b1 = abs(b1_hat - b_sin[0])
        onesign_errs.append(err_b1)

        # Verify real skew-tridiagonal Toeplitz rank of -i * T_{ab} on 0..M (off-diagonals +1 / -1)
        t_mat = [[0.0] * (M + 1) for _ in range(M + 1)]
        for a in range(M + 1):
            if a + 1 <= M:
                t_mat[a][a + 1] = -1.0
                t_mat[a + 1][a] = 1.0
        t_rk = real_rank(t_mat)
        assert t_rk == exact_cost
        onesign_rows.append({
            "modes_M": M,
            "full_recovery_2M_plus_1": n_unknowns,
            "one_sign_probes_2_ceil_M_div_2": exact_cost,
            "toeplitz_rank": t_rk,
            "b1_abs_err": round(err_b1, 14),
        })

    report = {
        "script": "wall0_split228_phase_bridge.py",
        "branch_status": "OPEN",
        "frontier_anchors": [
            "birth_of_a_compass/automorphic_instruments/one_digit/SPLIT228.md (73ffc655)",
            "birth_of_a_compass/self_expanding_compass/asking_for_one_sign/REPORT.md (065c08ee)",
        ],
        "dihedral_pre_vs_post_fold": {
            "pre_fold_3pt_rate_mean": round(statistics.mean(pre_rates), 4),
            "pre_fold_3pt_rate_std": round(statistics.pstdev(pre_rates), 4),
            "pre_fold_2pt_onesign_total": f"{sum(r['pre_fold_2pt_onesign_ok'] for r in dihedral_rows)}/{sum(r['conjugate_pairs'] for r in dihedral_rows)}",
            "post_fold_rate_mean": round(statistics.mean(post_rates), 4),
            "max_sin_err_mean": round(statistics.mean(max_imag_errs), 6),
            "max_sin_err_std": round(statistics.pstdev(max_imag_errs), 6),
            "rows": dihedral_rows,
        },
        "m_mode_full_recovery_aliasing": mode_rows,
        "m_mode_one_sign_065c08ee_bound": {
            "b1_err_max": round(max(onesign_errs), 14),
            "b1_err_std": round(statistics.pstdev(onesign_errs), 14),
            "rows": onesign_rows,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
