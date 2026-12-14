#!/usr/bin/env python3
"""wall4_nonproduct_code_bound.py - Strike 2A: Exact upper-triangular rank lower bound on non-product codes.

FRAME: exploration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: branch_3_wall4_nonproduct_codes
CORE_TARGET: C-Wall_4_Weak_ETH_beyond_iid_CLT
BRANCH_STATUS: PRUNED

Pure-stdlib verification of a field-independent algebraic obstruction against replacing
Family 378's i.i.d. product space B = ([r]^Q)^2 with a non-product code space B_A = A x A:
  Theorem (Upper-Triangular Submatrix Bound):
    For ANY subset A subset {0,1}^Q of size N = |A| (D = N^2) with minimum Hamming distance
    d_min > R_max, order A as 0 < 1 < ... < N-1 and let S = {(a, d) in A x A : a < d}
    (|S| = N(N-1)/2). For EVERY matrix M_0 supported on d_H(d_u, a_y) <= R_max, the
    |S| x |S| submatrix (I - M_0)[S, S] has all 1s on the diagonal and is nonzero off-diagonal
    ONLY when a < d = a' < d' (strictly upper triangular in lexicographic order).
    Hence rank(I - M_0) >= N(N-1)/2 = (1/2 - 1/(2N)) * D over EVERY field (C, R, Q, F_p, Z_{(2)}).
  Furthermore, whenever d_min <= R_max (even-parity, Johnson slice, Hamming [7,4,3]), the
  off-diagonal pairwise distance spread dist_std remains >= full-cube spread (Theta(sqrt(Q))).
"""
from __future__ import annotations

import json
import statistics
import time
from typing import Any, Dict, List


def hamming_dist(x: int, y: int) -> int:
    return (x ^ y).bit_count()


def verify_upper_triangular_submatrix(code: List[int], r_max: int) -> Tuple_Check:
    """Explicitly verify (I - M_0)[S, S] has all 1s on diagonal and 0 on all lower-triangular entries."""
    n = len(code)
    s_pairs = [(a, d) for a in range(n) for d in range(a + 1, n)]
    diag_fixed_ones = 0
    lower_fixed_zeros = 0
    lower_total = 0
    for idx_i, (a, d) in enumerate(s_pairs):
        # Diagonal entry ((a, d), (a, d)): free iff d_H(code[d], code[a]) <= r_max
        assert hamming_dist(code[d], code[a]) > r_max
        diag_fixed_ones += 1
        for idx_j in range(idx_i):
            ap, _dp = s_pairs[idx_j]
            lower_total += 1
            # Free iff d_H(code[d], code[ap]) <= r_max
            assert hamming_dist(code[d], code[ap]) > r_max
            lower_fixed_zeros += 1
    assert diag_fixed_ones == len(s_pairs) and lower_fixed_zeros == lower_total
    return {
        "submatrix_dim": len(s_pairs),
        "diag_fixed_ones": diag_fixed_ones,
        "lower_fixed_zeros": lower_fixed_zeros,
        "exact_rank_lb_over_D": round(len(s_pairs) / float(n * n), 4),
    }


Tuple_Check = Dict[str, Any]


def analyze_code(name: str, code: List[int], Q: int, r_list: List[int]) -> List[Dict[str, Any]]:
    n = len(code)
    D = n * n
    dists = [[hamming_dist(x, y) for y in code] for x in code]
    d_min = min(dists[i][j] for i in range(n) for j in range(n) if i != j)
    nz = [dists[i][j] for i in range(n) for j in range(n) if i != j]
    mean_d = statistics.mean(nz)
    std_d = statistics.pstdev(nz)
    out = []
    for r_max in r_list:
        balls = [sum(1 for j in range(n) if dists[i][j] <= r_max) for i in range(n)]
        row: Dict[str, Any] = {
            "code": name,
            "Q": Q,
            "N": n,
            "D": D,
            "d_min": d_min,
            "r_max": r_max,
            "mean_ball_frac": round(statistics.mean(balls) / float(n), 4),
            "dist_mean": round(mean_d, 4),
            "dist_std": round(std_d, 4),
        }
        if d_min > r_max:
            row["triangular_lb"] = verify_upper_triangular_submatrix(code, r_max)
        else:
            row["triangular_lb"] = None
        out.append(row)
    return out


def main() -> int:
    t0 = time.perf_counter()
    g_ham = [0b1000110, 0b0100101, 0b0010011, 0b0001111]
    ham74 = []
    for m in range(16):
        cw = 0
        for i in range(4):
            if (m >> i) & 1:
                cw ^= g_ham[i]
        ham74.append(cw)

    rows: List[Dict[str, Any]] = []
    rows.extend(analyze_code("full_cube_Q4", list(range(16)), 4, [0, 1, 2]))
    rows.extend(analyze_code("even_parity_Q5", [x for x in range(32) if x.bit_count() % 2 == 0], 5, [0, 1, 2]))
    rows.extend(analyze_code("johnson_wt3_Q6", [x for x in range(64) if x.bit_count() == 3], 6, [0, 1, 2]))
    rows.extend(analyze_code("hamming_7_4_3", ham74, 7, [0, 1, 2, 3]))

    lb_vals = [r["triangular_lb"]["exact_rank_lb_over_D"] for r in rows if r["triangular_lb"] is not None]
    stds = sorted({(r["code"], r["dist_std"]) for r in rows})
    report = {
        "script": "wall4_nonproduct_code_bound.py",
        "branch_status": "PRUNED",
        "deterministic_algebraic_note": "Exact field-independent upper-triangular rank lower bound verified on all d_min > r_max cases.",
        "proved_triangular_cases": len(lb_vals),
        "rank_lb_mean": round(statistics.mean(lb_vals), 4),
        "rank_lb_std": round(statistics.pstdev(lb_vals), 4),
        "code_dist_stds": [{"code": c, "dist_std": s} for c, s in stds],
        "rows": rows,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
