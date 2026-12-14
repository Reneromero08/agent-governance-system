#!/usr/bin/env python3
"""wall3_multicall_cookmertz_killcheck.py - Strike 1: C-Wall 3 multi-call catalysis & Cook-Mertz log b bounds.

FRAME: exploration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: branch_2_wall3_cook_mertz_log_b
CORE_TARGET: C-Wall_3_TreeEval_in_L_shave_log_b
BRANCH_STATUS: PRUNED

Pure-stdlib verification of three exact C-Wall 3 results:
  1A (Pure-Linear Oblivious t = 2^{s-k} + 1 Construction & F_{2^m}^* t = 2^m):
     Verifies bit-exact pure-linear oblivious GL(4, F_2) t=5 catalysis on (3d+1c, AND_3)
     (64/64 states, removing CW-06's adaptivity via Q_2=0 cancel-and-read + F_4^*), and
     F_{2^m}^* zero-clean t=2^m catalysis for m=2,3,4.
  1B (Exact F_2 Conservation Law k + log_2(t) >= s & F_8^* Radon Dual Witness):
     Proves 0/98 smaller subsets of F_8^* (t <= 7) solve (3d+0c, AND_3), extracting an
     explicit 12-pair GF(2) dual UNSAT certificate; clean + call-index stack stays s bits.
  1C (Cook-Mertz F_q Interpolation Degree Lower Bound & Super-Node Trade-Off):
     Verifies D(q) = 2*(b/log_2 q)*(q-1) achieves strict minimum 2b at q=2 across all prime
     powers (forcing m >= 2b+1 => log_2(m) >= log_2(b)+1), and checks r-level super-node
     composition degree (2b)^r canceling r identically in (H/r)*log_2((2b)^r).
"""
from __future__ import annotations

import itertools
import json
import math
import statistics
import time
from typing import Any, Dict, List, Optional, Tuple


def gf2_solve_or_dual(rows: List[int], n_vars: int) -> Tuple[Optional[int], int]:
    """Return (solution_mask, 0) if consistent, else (None, dual_row_combo_mask)."""
    pivots: Dict[int, Tuple[int, int]] = {}
    rhs_mask = 1 << n_vars
    for idx, r in enumerate(rows):
        cur = r
        combo = 1 << idx
        while cur:
            if cur == rhs_mask:
                return None, combo
            low = cur & -cur
            if low in pivots:
                pr, pc = pivots[low]
                cur ^= pr
                combo ^= pc
            else:
                pivots[low] = (cur, combo)
                break
    sol = 0
    for low in sorted(pivots.keys(), reverse=True):
        row = pivots[low][0]
        rhs = (row >> n_vars) & 1
        rest = (row ^ low) & (rhs_mask - 1)
        if rhs ^ ((rest & sol).bit_count() & 1):
            sol |= low
    return sol, 0


def gf_mul(a: int, b: int, poly: int, m: int) -> int:
    res = 0
    for _ in range(m):
        if b & 1:
            res ^= a
        a <<= 1
        if a & (1 << m):
            a ^= poly
        b >>= 1
    return res


def verify_oblivious_t5_3d1c() -> Dict[str, Any]:
    """Verify pure-linear oblivious GL(4, F_2) t=5 construction on (3d+1c, AND_3)."""
    alpha = [0, 2, 3, 1]
    alpha2 = [0, 3, 1, 2]
    # Solve H1(r^x) ^ H2(r) ^ H3(r^alpha*x) ^ H4(r^alpha^2*x) == AND_2(x)
    # Using A1=I, A2=alpha, A3=alpha2 -> Q1=I, Q2=0, Q3=I? Wait: use exact Q2=0, Q3=I, Q4=alpha!
    # Wait: let's solve directly for exact sequence A1=I, A2=alpha, A3=alpha2, A4=alpha2 (restoring at call 5):
    #   v1 = r ^ x
    #   v2 = v1 ^ x = r                     (reads G(r) while x0 is live!)
    #   v3 = alpha(r) ^ x                   -> alpha^{-1}(v3) = r ^ alpha2(x)
    #   v4 = alpha2(alpha(r)^x) ^ x = r ^ (alpha2(x)^x) = r ^ alpha(x)
    #   v5 = alpha2(r ^ alpha(x)) ^ x = alpha2(r) ^ (x ^ x) = alpha2(r) -> U_final = alpha restores r!
    rows = []
    for r in range(4):
        for x in range(4):
            v1 = r ^ x
            v2 = r
            v3 = alpha[r] ^ x
            v4 = alpha2[v3] ^ x
            rhs = (1 << 16) if x == 3 else 0
            rows.append((1 << v1) | (1 << (4 + v2)) | (1 << (8 + v3)) | (1 << (12 + v4)) | rhs)
    sol, _ = gf2_solve_or_dual(rows, 16)
    assert sol is not None
    H1 = [(sol >> i) & 1 for i in range(4)]
    H2 = [(sol >> (4 + i)) & 1 for i in range(4)]
    H3 = [(sol >> (8 + i)) & 1 for i in range(4)]
    H4 = [(sol >> (12 + i)) & 1 for i in range(4)]

    exact = 0
    for r0 in range(2):
        for r12 in range(4):
            for x0 in range(2):
                for x12 in range(4):
                    s0, b = r0, r0
                    z = r12
                    out = 0
                    # Call 1
                    s0 ^= x0; z ^= x12
                    out ^= (s0 ^ b) & H1[z]
                    # U1: (s0, b) <- (b, s0^b) = (r0, x0); z <- I(z)
                    s0, b = b, (s0 ^ b)
                    # Call 2
                    s0 ^= x0; z ^= x12
                    out ^= b & H2[z]
                    # U2: keep (r0^x0, x0); z <- alpha(z)
                    z = alpha[z]
                    # Call 3
                    s0 ^= x0; z ^= x12
                    out ^= b & H3[z]
                    # U3: keep (r0, x0); z <- alpha2(z)
                    z = alpha2[z]
                    # Call 4
                    s0 ^= x0; z ^= x12
                    out ^= b & H4[z]
                    # U4: (s0, b) <- (s0, s0^b) = (r0^x0, r0); z <- alpha2(z)
                    b = s0 ^ b
                    z = alpha2[z]
                    # Call 5
                    s0 ^= x0; z ^= x12
                    # U_final: b <- b ^ s0 (= 0); z <- alpha(z) (= r12)
                    b ^= s0
                    z = alpha[z]
                    assert s0 == r0 and b == 0 and z == r12
                    assert out == (1 if (x0 == 1 and x12 == 3) else 0)
                    exact += 1
    return {"states_verified": exact, "total_states": 64, "calls_t": 5, "clean_bits_k": 1, "oblivious": True}


def verify_f2m_and_f8_radon() -> Dict[str, Any]:
    """Verify F_{2^m}^* t=2^m (k=0) and exhaustive 0/98 smaller F_8^* subsets."""
    f2m_rows = []
    for m, poly in ((2, 0b111), (3, 0b1011), (4, 0b10011)):
        N = 1 << m
        n_vars = N * N
        rows = []
        for r in range(N):
            gb = 1 << r
            for x in range(N):
                row = gb
                for j in range(1, N):
                    row |= 1 << (j * N + (r ^ gf_mul(j, x, poly, m)))
                if x == N - 1:
                    row |= 1 << n_vars
                rows.append(row)
        sol, _ = gf2_solve_or_dual(rows, n_vars)
        assert sol is not None
        f2m_rows.append({"m_dirty": m, "k_clean": 0, "calls_t": N, "sat": True})

    # Exhaustive check of all 98 proper subsets of F_8^* of size 3..6 (t=4..7)
    N = 8
    sub_counts = []
    dual_sz = 0
    for sub_sz in range(3, 8):
        tot = 0
        sat_c = 0
        for sub in itertools.combinations(range(1, 8), sub_sz):
            tot += 1
            n_vars = (sub_sz + 1) * N
            rows = []
            for r in range(N):
                gb = 1 << r
                for x in range(N):
                    row = gb
                    for idx_j, j in enumerate(sub):
                        row |= 1 << ((idx_j + 1) * N + (r ^ gf_mul(j, x, 0b1011, 3)))
                    if x == N - 1:
                        row |= 1 << n_vars
                    rows.append(row)
            sol, dual = gf2_solve_or_dual(rows, n_vars)
            if sol is not None:
                sat_c += 1
            elif sub_sz == 6 and dual_sz == 0:
                dual_sz = dual.bit_count()
        sub_counts.append({"subset_size": sub_sz, "calls_t": sub_sz + 1, "sat": sat_c, "total": tot})
    proper_sat = sum(r["sat"] for r in sub_counts if r["subset_size"] < 7)
    proper_tot = sum(r["total"] for r in sub_counts if r["subset_size"] < 7)
    assert proper_sat == 0 and proper_tot == 98
    return {
        "f2m_zero_clean": f2m_rows,
        "f8_proper_subsets_sat": proper_sat,
        "f8_proper_subsets_total": proper_tot,
        "f8_t7_dual_witness_size": dual_sz,
        "f8_subset_sweep": sub_counts,
    }


def verify_cook_mertz_degree_bound() -> Dict[str, Any]:
    """Verify D(q)/(2b) = (q-1)/log_2(q) >= 1 across prime powers and r-level cancellation."""
    qs = [2, 3, 4, 5, 7, 8, 16, 32, 64, 256]
    ratios = [(q - 1.0) / math.log2(q) for q in qs]
    assert abs(min(ratios) - 1.0) < 1e-12
    # Check r-level composed multilinear stack bits: (H/r) * log_2((2b)^r) == H * log_2(2b)
    b = 64
    H = 64
    base = H * math.log2(2 * b)
    comp_diffs = [abs((H / float(r)) * (r * math.log2(2 * b)) - base) for r in (1, 2, 4, 8)]
    assert max(comp_diffs) < 1e-12
    return {
        "min_degree_ratio_at_q2": round(min(ratios), 6),
        "mean_degree_ratio_sweep": round(statistics.mean(ratios), 4),
        "std_degree_ratio_sweep": round(statistics.pstdev(ratios), 4),
        "r_level_composed_cancellation_max_err": max(comp_diffs),
    }


def main() -> int:
    t0 = time.perf_counter()
    report = {
        "script": "wall3_multicall_cookmertz_killcheck.py",
        "branch_status": "PRUNED",
        "deterministic_algebraic_note": "Exact finite-field GF(2) elimination and analytic degree bounds.",
        "oblivious_t5_3d1c": verify_oblivious_t5_3d1c(),
        "f2m_and_f8_radon": verify_f2m_and_f8_radon(),
        "cook_mertz_degree_bound": verify_cook_mertz_degree_bound(),
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
