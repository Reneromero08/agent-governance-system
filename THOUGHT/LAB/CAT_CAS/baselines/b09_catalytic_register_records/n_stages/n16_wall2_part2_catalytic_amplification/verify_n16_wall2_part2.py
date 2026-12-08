#!/usr/bin/env python3
"""
Exact verification suite for Stage N16 (Wall 2 Part 2: Catalytic Product Amplification,
Part 1 M_adv TC^0 Collapse, Part 2 M_adv*(c) A_5 Butterfly Sponge, Cube-Balance Audit,
and Automated ASCII/Lean Hygiene).

Pure Python 3 stdlib, deterministic, 100% 7-bit ASCII.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from collections import deque
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


ROOT = Path(__file__).resolve().parent


# =============================================================================
# 1. PART 1 M_adv SEQUENTIAL VS TC^0 PARALLEL-PREFIX EQUIVALENCE
# =============================================================================

def rev_bits(x: int, w: int) -> int:
    out = 0
    for i in range(w):
        if (x >> i) & 1:
            out |= 1 << (w - 1 - i)
    return out


def part1_m_adv_sequential(w: int, s0: int, xs: List[int], sweeps: int) -> Tuple[int, List[int]]:
    mask = (1 << w) - 1
    s = s0 & mask
    arr = [x & mask for x in xs]
    m = len(arr)
    for _ in range(sweeps):
        s_trace = [0] * m
        # Pass 1 (L -> R): S_{t+1} = (S_t + X_t) mod 2^W
        for t in range(m):
            s = (s + arr[t]) & mask
            s_trace[t] = s
        # Pass 2 (R -> L): X'_t = rev((rev(X_t) + rev(S_{t+1})) mod 2^W)
        for t in range(m - 1, -1, -1):
            arr[t] = rev_bits((rev_bits(arr[t], w) + rev_bits(s_trace[t], w)) & mask, w)
    return s, arr


def part1_m_adv_tc0_parallel(w: int, s0: int, xs: List[int], sweeps: int) -> Tuple[int, List[int]]:
    mask = (1 << w) - 1
    s = s0 & mask
    arr = [x & mask for x in xs]
    m = len(arr)
    for _ in range(sweeps):
        # O(1)-depth TC^0 parallel prefix sums: S_{t+1} = (S_0 + sum_{j<=t} X_j) mod 2^W
        s_trace = [(s + sum(arr[: t + 1])) & mask for t in range(m)]
        s = s_trace[-1] if m > 0 else s
        # O(1)-depth parallel Pass 2 (zero cross-t dependency)
        arr = [
            rev_bits((rev_bits(arr[t], w) + rev_bits(s_trace[t], w)) & mask, w)
            for t in range(m)
        ]
    return s, arr


def verify_part1_tc0_collapse() -> Dict[str, object]:
    # Benchmark W=8, M_k=16, 4 sweeps
    w_bench, m_bench, sweeps_bench = 8, 16, 4
    s0_bench = 0x5A
    xs_bench = [(37 * t + 13) & 0xFF for t in range(m_bench)]
    s_seq, arr_seq = part1_m_adv_sequential(w_bench, s0_bench, xs_bench, sweeps_bench)
    s_par, arr_par = part1_m_adv_tc0_parallel(w_bench, s0_bench, xs_bench, sweeps_bench)
    bench_match = (s_seq == s_par) and (arr_seq == arr_par)

    # Randomized multi-scale tests
    rng = random.Random(20261205)
    cases_tested = 0
    all_match = bench_match
    for w in [4, 8, 12, 16, 32]:
        mask = (1 << w) - 1
        for m in [1, 4, 8, 16, 32]:
            for _ in range(5):
                s0 = rng.randint(0, mask)
                xs = [rng.randint(0, mask) for _ in range(m)]
                sweeps = rng.randint(1, 5)
                a = part1_m_adv_sequential(w, s0, xs, sweeps)
                b = part1_m_adv_tc0_parallel(w, s0, xs, sweeps)
                cases_tested += 1
                if a != b:
                    all_match = False

    return {
        "benchmark_W8_M16_4sweeps": {
            "W": w_bench,
            "M_k": m_bench,
            "sweeps": sweeps_bench,
            "S_final_seq": s_seq,
            "S_final_parallel": s_par,
            "exact_match": bench_match,
        },
        "randomized_multiscale_cases": cases_tested,
        "all_exact_match": all_match,
    }


# =============================================================================
# 2. PART 2 M_adv*(c): A_5 GENERATION, 30/30 pi BALANCE, PHI_S5, RANK, GF(2^W)
# =============================================================================

Perm = Tuple[int, int, int, int, int]
ID5: Perm = (0, 1, 2, 3, 4)
G0: Perm = (1, 2, 3, 4, 0)  # (0 1 2 3 4), order 5
G1: Perm = (1, 2, 0, 3, 4)  # (0 1 2), order 3
TAU: Perm = (1, 0, 4, 3, 2)  # (2 4)(0 1), even involution


def perm_mul(p: Perm, q: Perm) -> Perm:
    return (p[q[0]], p[q[1]], p[q[2]], p[q[3]], p[q[4]])


def perm_order(p: Perm) -> int:
    cur = p
    k = 1
    while cur != ID5:
        cur = perm_mul(cur, p)
        k += 1
    return k


def perm_inversions(p: Perm) -> int:
    cnt = 0
    for i in range(5):
        for j in range(i + 1, 5):
            if p[i] > p[j]:
                cnt += 1
    return cnt


def pi_pred(p: Perm) -> int:
    return 1 if p[2] > p[4] else 0


def generate_a5() -> Dict[Perm, List[int]]:
    seen: Dict[Perm, List[int]] = {ID5: []}
    q = deque([ID5])
    while q:
        cur = q.popleft()
        for b, g in ((0, G0), (1, G1)):
            nxt = perm_mul(cur, g)
            if nxt not in seen:
                seen[nxt] = seen[cur] + [b]
                q.append(nxt)
    return seen


def phi_s5_bits(bits: Sequence[int]) -> List[int]:
    # Pass 1 (L -> R)
    acc = G0
    u: List[int] = []
    for z in bits:
        uj = z ^ pi_pred(acc)
        u.append(uj)
        acc = perm_mul(acc, G1 if uj else G0)
    # Pass 2 (R -> L)
    acc2 = G1
    v = [0] * len(bits)
    for j in range(len(bits) - 1, -1, -1):
        vj = u[j] ^ pi_pred(acc2)
        v[j] = vj
        acc2 = perm_mul(acc2, G0 if vj else G1)
    return v


def phi_s5_inv_bits(bits: Sequence[int]) -> List[int]:
    # Inverse of Pass 2 (R -> L)
    acc2 = G1
    u = [0] * len(bits)
    for j in range(len(bits) - 1, -1, -1):
        vj = bits[j]
        u[j] = vj ^ pi_pred(acc2)
        acc2 = perm_mul(acc2, G0 if vj else G1)
    # Inverse of Pass 1 (L -> R)
    acc = G0
    z: List[int] = []
    for uj in u:
        z.append(uj ^ pi_pred(acc))
        acc = perm_mul(acc, G1 if uj else G0)
    return z


def int_to_bits(x: int, w: int) -> List[int]:
    return [(x >> j) & 1 for j in range(w)]


def bits_to_int(bits: Sequence[int]) -> int:
    out = 0
    for j, b in enumerate(bits):
        if b:
            out |= 1 << j
    return out


def rotl_bits(bits: Sequence[int], k: int) -> List[int]:
    w = len(bits)
    if w == 0:
        return []
    r = k % w
    return list(bits[r:]) + list(bits[:r])


def rotr_bits(bits: Sequence[int], k: int) -> List[int]:
    w = len(bits)
    if w == 0:
        return []
    r = k % w
    return list(bits[w - r:]) + list(bits[: w - r])


def coupled_step_bits(s: Sequence[int], x: Sequence[int], k: int) -> Tuple[List[int], List[int]]:
    sx = [a ^ b for a, b in zip(s, x)]
    s_new = rotl_bits(phi_s5_bits(sx), k)
    xs_new = [a ^ b for a, b in zip(x, s_new)]
    x_new = phi_s5_bits(xs_new)
    return s_new, x_new


def coupled_step_inv_bits(s_new: Sequence[int], x_new: Sequence[int], k: int) -> Tuple[List[int], List[int]]:
    x = [a ^ b for a, b in zip(phi_s5_inv_bits(x_new), s_new)]
    s = [a ^ b for a, b in zip(phi_s5_inv_bits(rotr_bits(s_new, k)), x)]
    return s, x


def gf2_rank(rows: List[int]) -> int:
    basis: List[int] = []
    for row in rows:
        cur = row
        for b in basis:
            # pivot is highest set bit of b
            if cur & (1 << (b.bit_length() - 1)):
                cur ^= b
        if cur:
            basis.append(cur)
            basis.sort(reverse=True)
    return len(basis)


# Primitive irreducible polynomials over GF(2) for W = 3, 4, 5
GF_PRIM_POLY = {
    3: 0b1011,    # x^3 + x + 1
    4: 0b10011,   # x^4 + x + 1
    5: 0b100101,  # x^5 + x^2 + 1
}


def gf_mul(a: int, b: int, w: int) -> int:
    poly = GF_PRIM_POLY[w]
    res = 0
    while b:
        if b & 1:
            res ^= a
        b >>= 1
        a <<= 1
        if a & (1 << w):
            a ^= poly
    return res


def gf_pow(a: int, e: int, w: int) -> int:
    res = 1
    base = a
    while e > 0:
        if e & 1:
            res = gf_mul(res, base, w)
        base = gf_mul(base, base, w)
        e >>= 1
    return res


def mattson_solomon_coeffs(table: List[int], w: int) -> List[int]:
    """
    Exact univariate polynomial coefficients c_0, ..., c_{2^W - 1} over GF(2^W)
    such that P(x) = sum_{d=0}^{2^W - 1} c_d x^d equals table[x] for all x in GF(2^W).
    Uses primitive element alpha = 2 (x).
    """
    n = 1 << w
    order = n - 1
    alpha_pows = [1] * order
    for i in range(1, order):
        alpha_pows[i] = gf_mul(alpha_pows[i - 1], 2, w)
    # Verify alpha=2 is genuinely primitive
    assert len(set(alpha_pows)) == order, f"alpha=2 not primitive for W={w}"

    coeffs = [0] * n
    coeffs[0] = table[0]
    # c_d = sum_{i=0}^{order-1} f(alpha^i) * alpha^{(-i * d) mod order} for 1 <= d <= order-1
    for d in range(1, order):
        acc = 0
        for i in range(order):
            x = alpha_pows[i]
            inv_pow = alpha_pows[(-i * d) % order]
            acc ^= gf_mul(table[x], inv_pow, w)
        coeffs[d] = acc
    # c_{n-1} = sum_{x in GF(2^W)} f(x)
    top = 0
    for val in table:
        top ^= val
    coeffs[order] = top

    # Exact interpolation verification on all 2^W elements
    for x in range(n):
        val = 0
        xp = 1
        for d in range(n):
            if coeffs[d]:
                val ^= gf_mul(coeffs[d], xp, w)
            xp = gf_mul(xp, x, w)
        assert val == table[x], f"MS interpolation mismatch at W={w}, x={x}"
    return coeffs


def verify_part2_a5_sponge() -> Dict[str, object]:
    a5_words = generate_a5()
    a5_elems = list(a5_words.keys())

    # Verify A_5 properties
    g0_ord = perm_order(G0)
    g1_ord = perm_order(G1)
    g0_even = (perm_inversions(G0) % 2 == 0)
    g1_even = (perm_inversions(G1) % 2 == 0)
    tau_even = (perm_inversions(TAU) % 2 == 0)
    all_even = all(perm_inversions(p) % 2 == 0 for p in a5_elems)
    no_adj_cancel = (
        perm_mul(G0, G0) != ID5
        and perm_mul(G1, G1) != ID5
        and perm_mul(G0, G1) != ID5
        and perm_mul(G1, G0) != ID5
    )

    # Verify 30/30 pi balance and involution p -> p * TAU
    ones = sum(pi_pred(p) for p in a5_elems)
    zeros = len(a5_elems) - ones
    a5_set = set(a5_elems)
    inv_ok = all(
        (perm_mul(p, TAU) in a5_set)
        and (perm_mul(p, TAU) != p)
        and (perm_mul(perm_mul(p, TAU), TAU) == p)
        and (pi_pred(perm_mul(p, TAU)) == 1 - pi_pred(p))
        for p in a5_elems
    )

    # Exhaustive bijection W = 1..6 + coupled (S, X) bijection W = 1..5
    exhaustive_bijection: Dict[str, object] = {}
    for w in range(1, 7):
        n = 1 << w
        imgs = set()
        roundtrip_ok = True
        for z in range(n):
            zb = int_to_bits(z, w)
            vb = phi_s5_bits(zb)
            zb2 = phi_s5_inv_bits(vb)
            if zb2 != zb or phi_s5_bits(phi_s5_inv_bits(zb)) != zb:
                roundtrip_ok = False
            imgs.add(bits_to_int(vb))
        coupled_ok = None
        if w <= 5:
            coupled_ok = True
            k_shift = 1 % w
            seen_pairs = set()
            for s in range(n):
                sb = int_to_bits(s, w)
                for x in range(n):
                    xb = int_to_bits(x, w)
                    sn, xn = coupled_step_bits(sb, xb, k_shift)
                    sb2, xb2 = coupled_step_inv_bits(sn, xn, k_shift)
                    if sb2 != sb or xb2 != xb:
                        coupled_ok = False
                    seen_pairs.add((bits_to_int(sn), bits_to_int(xn)))
            if len(seen_pairs) != n * n:
                coupled_ok = False
        exhaustive_bijection[f"W={w}"] = {
            "domain_size": n,
            "image_size": len(imgs),
            "roundtrip_ok": roundtrip_ok,
            "is_bijection": roundtrip_ok and len(imgs) == n,
            "coupled_SX_exhaustive_bijection": coupled_ok,
        }

    # Randomized stress tests W = 16, 64
    rng = random.Random(20261206)
    stress_results: Dict[str, object] = {}
    for w in [16, 64]:
        trials = 2000
        phi_ok = True
        coupled_ok = True
        for t in range(trials):
            zb = [rng.randint(0, 1) for _ in range(w)]
            sb = [rng.randint(0, 1) for _ in range(w)]
            xb = [rng.randint(0, 1) for _ in range(w)]
            k = 1 << (t % int(math.log2(w)))
            if phi_s5_inv_bits(phi_s5_bits(zb)) != zb or phi_s5_bits(phi_s5_inv_bits(zb)) != zb:
                phi_ok = False
            sn, xn = coupled_step_bits(sb, xb, k)
            sb2, xb2 = coupled_step_inv_bits(sn, xn, k)
            if sb2 != sb or xb2 != xb:
                coupled_ok = False
        stress_results[f"W={w}"] = {
            "trials": trials,
            "phi_s5_bijection_ok": phi_ok,
            "coupled_SX_bijection_ok": coupled_ok,
        }

    # Exact F_2-rank of Latin-square indicator matrix M[S, X] = 1[phi_s5(S ^ X) == target]
    f2_rank_results: Dict[str, object] = {}
    for w in [3, 4, 5, 6]:
        n = 1 << w
        table = [bits_to_int(phi_s5_bits(int_to_bits(z, w))) for z in range(n)]
        # Build indicator matrix for target = 0 and target = n - 1
        ranks = {}
        for target in [0, n - 1]:
            rows = []
            for s in range(n):
                row_bits = 0
                for x in range(n):
                    if table[s ^ x] == target:
                        row_bits |= 1 << x
                rows.append(row_bits)
            ranks[f"target_{target}"] = gf2_rank(rows)
        f2_rank_results[f"W={w}"] = {
            "matrix_dim": n,
            "rank_target_0": ranks["target_0"],
            "rank_target_max": ranks[f"target_{n - 1}"],
            "full_rank": ranks["target_0"] == n and ranks[f"target_{n - 1}"] == n,
        }

    # Exact GF(2^W) Mattson-Solomon univariate degree check at W = 3, 4, 5
    # Check both phi_s5(z) directly (X=0) and across ALL fixed X in GF(2^W)
    ms_results: Dict[str, object] = {}
    uniform_2w_minus_2 = True
    for w in [3, 4, 5]:
        n = 1 << w
        max_possible_bij_deg = n - 2
        # Bit orderings: LSB-first (j=0 is bit 0) and MSB-first (j=0 is bit W-1)
        table_lsb = [bits_to_int(phi_s5_bits(int_to_bits(z, w))) for z in range(n)]
        coeffs_lsb = mattson_solomon_coeffs(table_lsb, w)
        deg_lsb = max((d for d, c in enumerate(coeffs_lsb) if c != 0), default=-1)
        nnz_lsb = sum(1 for c in coeffs_lsb if c != 0)

        # Sweep all fixed X in [0, 2^W - 1] for f_X(S) = phi_s5(S ^ X)
        degs_over_X: Dict[int, int] = {}
        nnz_min, nnz_max = n, 0
        for x in range(n):
            tbl_x = [table_lsb[s ^ x] for s in range(n)]
            cf_x = mattson_solomon_coeffs(tbl_x, w)
            dg = max((d for d, c in enumerate(cf_x) if c != 0), default=-1)
            nz = sum(1 for c in cf_x if c != 0)
            degs_over_X[dg] = degs_over_X.get(dg, 0) + 1
            nnz_min = min(nnz_min, nz)
            nnz_max = max(nnz_max, nz)

        all_hit_max = (list(degs_over_X.keys()) == [max_possible_bij_deg])
        if deg_lsb != max_possible_bij_deg or not all_hit_max:
            uniform_2w_minus_2 = False

        ms_results[f"W={w}"] = {
            "primitive_poly_bin": bin(GF_PRIM_POLY[w]),
            "max_possible_bijection_deg": max_possible_bij_deg,
            "phi_s5_X0_degree": deg_lsb,
            "phi_s5_X0_nonzero_terms": nnz_lsb,
            "phi_s5_X0_top_coeff_zero": coeffs_lsb[n - 1] == 0,
            "degree_histogram_over_all_X": {str(k): v for k, v in sorted(degs_over_X.items())},
            "nonzero_terms_range_over_all_X": [nnz_min, nnz_max],
            "all_X_attain_2W_minus_2": all_hit_max,
        }

    return {
        "a5_group": {
            "order": len(a5_elems),
            "g0_order": g0_ord,
            "g1_order": g1_ord,
            "g0_even": g0_even,
            "g1_even": g1_even,
            "tau_even": tau_even,
            "all_generated_even": all_even,
            "no_adjacent_inverse_cancellation": no_adj_cancel,
            "max_bfs_word_len": max(len(w) for w in a5_words.values()),
            "pi_ones": ones,
            "pi_zeros": zeros,
            "pi_30_30_balanced": ones == 30 and zeros == 30,
            "involution_fixed_point_free_flips_pi_in_A5": inv_ok,
        },
        "exhaustive_bijection_W1_to_W6": exhaustive_bijection,
        "randomized_stress_W16_W64": stress_results,
        "f2_rank_W3_to_W6": f2_rank_results,
        "gf2w_mattson_solomon_W3_to_W5": {
            "uniform_2W_minus_2_across_W3_W4_W5_all_X": uniform_2w_minus_2,
            "per_width": ms_results,
        },
    }


# =============================================================================
# 3. EVALUATOR LANDSCAPE SWEEP: LINE 139 COLLAPSE VS CUBE-BALANCE OPTIMUM
# =============================================================================

def eval_costs(r: float, m: float, w: float) -> Dict[str, float]:
    s1 = m * w
    s2 = r * w
    s3 = r * m * math.log2(max(w, 2.0))
    return {
        "r": r,
        "M": m,
        "W": w,
        "S1_MW": s1,
        "S2_rW": s2,
        "S3_rM_logW": s3,
        "S3_bare_rM": r * m,
        "min_S1_S2_S3": min(s1, s2, s3),
        "min_bare_MW_rW_rM": min(s1, s2, r * m),
    }


def verify_cube_balance_landscape() -> Dict[str, object]:
    T = 1 << 40
    num_phases = 2 * 40  # 2 * log2(T) = 80
    T_ph = T / num_phases
    sqrt_T = math.sqrt(T)
    sqrt_T_ph = math.sqrt(T_ph)
    williams_baseline = 3.73e7  # From doc Table 4.1 at T=2^40
    t_ph_two_thirds = T_ph ** (2.0 / 3.0)

    # 1. Line 139 primary allocation: r = log2(T) = 40, sweeping W = 2^k
    r_primary = 40.0
    primary_sweep = []
    primary_max_min_bare = 0.0
    primary_max_min_full = 0.0
    for k in range(4, 31):
        w = float(1 << k)
        m = T_ph / (r_primary * w)
        if m < 1.0:
            continue
        c = eval_costs(r_primary, m, w)
        primary_max_min_bare = max(primary_max_min_bare, c["min_bare_MW_rW_rM"])
        primary_max_min_full = max(primary_max_min_full, c["min_S1_S2_S3"])
        if k in (8, 12, 14, 16, 20, 24):
            primary_sweep.append({"log2_W": k, **c})

    # Verify theoretical bound min(r*W, r*M) <= sqrt(r * T_ph)
    primary_bound_sqrt_rTph = math.sqrt(r_primary * T_ph)

    # 2. Line 139 balanced fallback: W = sqrt(T_ph), r = M = T_ph^{1/4}
    w_bal = math.sqrt(T_ph)
    r_bal = T_ph ** 0.25
    m_bal = T_ph ** 0.25
    balanced_fallback = eval_costs(r_bal, m_bal, w_bal)

    # 3. Cube-Balance optimum: r = M = W = T_ph^{1/3}
    cube_side = T_ph ** (1.0 / 3.0)
    cube_opt = eval_costs(cube_side, cube_side, cube_side)

    # 4. 2D grid sweep over (log2 r, log2 W) with r * M * W = T_ph
    best_bare = {"val": -1.0, "r": 0.0, "M": 0.0, "W": 0.0}
    best_full = {"val": -1.0, "r": 0.0, "M": 0.0, "W": 0.0}
    all_satisfy_cube_bound = True
    log_tph = math.log2(T_ph)
    grid_points = 0
    steps = 120
    for i in range(1, steps):
        lr = (log_tph * i) / steps
        for j in range(1, steps - i):
            lw = (log_tph * j) / steps
            lm = log_tph - lr - lw
            if lm <= 0:
                continue
            r = 2.0 ** lr
            w = 2.0 ** lw
            m = 2.0 ** lm
            c = eval_costs(r, m, w)
            grid_points += 1
            if c["min_bare_MW_rW_rM"] > t_ph_two_thirds * (1.0 + 1e-9):
                all_satisfy_cube_bound = False
            if c["min_bare_MW_rW_rM"] > best_bare["val"]:
                best_bare = {"val": c["min_bare_MW_rW_rM"], "r": r, "M": m, "W": w}
            if c["min_S1_S2_S3"] > best_full["val"]:
                best_full = {"val": c["min_S1_S2_S3"], "r": r, "M": m, "W": w}

    return {
        "parameters": {
            "T": T,
            "num_phases": num_phases,
            "T_ph": T_ph,
            "sqrt_T": sqrt_T,
            "sqrt_T_ph": sqrt_T_ph,
            "T_ph_two_thirds": t_ph_two_thirds,
            "williams_baseline_bits": williams_baseline,
        },
        "line139_primary_r_eq_logT": {
            "r": r_primary,
            "theoretical_bound_sqrt_rTph": primary_bound_sqrt_rTph,
            "max_min_bare_across_all_W": primary_max_min_bare,
            "max_min_S1_S2_S3_across_all_W": primary_max_min_full,
            "collapses_to_Otilde_sqrt_T": primary_max_min_bare <= primary_bound_sqrt_rTph * (1.0 + 1e-9),
            "samples": primary_sweep,
        },
        "line139_balanced_fallback_W_eq_sqrtTph": {
            **balanced_fallback,
            "S1_S2_beat_williams": balanced_fallback["S1_MW"] > williams_baseline,
            "S3_bare_equals_sqrt_Tph": abs(balanced_fallback["S3_bare_rM"] - sqrt_T_ph) / sqrt_T_ph < 1e-9,
            "S3_collapses_below_williams": balanced_fallback["S3_rM_logW"] < williams_baseline,
        },
        "cube_balance_r_eq_M_eq_W": {
            **cube_opt,
            "all_three_exceed_sqrt_T": cube_opt["min_S1_S2_S3"] > sqrt_T,
            "all_three_exceed_williams": cube_opt["min_S1_S2_S3"] > williams_baseline,
            "ratio_min_to_sqrt_T": cube_opt["min_S1_S2_S3"] / sqrt_T,
        },
        "grid_sweep_verification": {
            "grid_points_tested": grid_points,
            "all_points_respect_Tph_two_thirds_bound": all_satisfy_cube_bound,
            "grid_max_bare": best_bare,
            "grid_max_full_with_logW": best_full,
        },
    }


# =============================================================================
# 4. CATALYTIC PRODUCT AMPLIFICATION SHARED-CATALYST RECURSIVE DAG SIMULATOR
# =============================================================================

def verify_catalytic_amplification_simulator() -> Dict[str, object]:
    # Toy depth-3 DAG matching Lean witnessDAG (6 nodes) + depth-5 DAG (20 nodes)
    # Every internal node mutates the single shared catalyst BEFORE calling children,
    # threads the mutated catalyst down, and uncomputes back to bit-exact tau.
    mutation_events = 0

    # Depth-3 Lean witness DAG:
    # 0: true, 1: false, 2: xor(0,1), 3: and(0,1), 4: or(2,3), 5: xor(4,3)
    def eval_witness_dag(node: int, tau: Tuple[int, int]) -> Tuple[int, Tuple[int, int]]:
        nonlocal mutation_events
        c, m = tau
        if node == 0:
            return 1, (c ^ 1 ^ 1, (m + 3) - 3)
        if node == 1:
            return 0, (c ^ 1 ^ 1, (m + 3) - 3)
        children = {
            2: (0, 1, lambda a, b: a ^ b),
            3: (0, 1, lambda a, b: a & b),
            4: (2, 3, lambda a, b: a | b),
            5: (4, 3, lambda a, b: a ^ b),
        }
        u1, u2, op = children[node]
        tau1 = (c ^ 1, m + 5)
        if tau1 != tau:
            mutation_events += 1
        b1, tau1_ret = eval_witness_dag(u1, tau1)
        tau2 = (tau1_ret[0] ^ b1, tau1_ret[1] + 11)
        if tau2 != tau:
            mutation_events += 1
        b2, tau2_ret = eval_witness_dag(u2, tau2)
        tau_restored = ((tau2_ret[0] ^ 1) ^ b1, tau2_ret[1] - 16)
        return op(b1, b2), tau_restored

    truth_depth3 = {0: 1, 1: 0, 2: 1, 3: 0, 4: 1, 5: 1}
    d3_ok = True
    d3_trials = 0
    for c in (0, 1):
        for m in range(64):
            tau_in = (c, m)
            out, tau_out = eval_witness_dag(5, tau_in)
            d3_trials += 1
            if out != truth_depth3[5] or tau_out != tau_in:
                d3_ok = False

    # Depth-5 DAG with 20 nodes and 64-bit XOR-keyed dirty catalyst tape
    rng = random.Random(20261207)
    levels = [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4 + [4] * 3 + [5]
    leaf_vals = [1, 0, 1, 1]
    dag_spec: Dict[int, Tuple[int, int, str, int, int]] = {}
    ops = {
        "xor": lambda a, b: a ^ b,
        "and": lambda a, b: a & b,
        "or": lambda a, b: a | b,
        "nand": lambda a, b: 1 - (a & b),
    }
    op_names = list(ops.keys())
    for v in range(4, 20):
        prev_level = [u for u in range(v) if levels[u] == levels[v] - 1]
        u1 = prev_level[(v * 3 + 1) % len(prev_level)]
        u2 = prev_level[(v * 5 + 2) % len(prev_level)]
        op_name = op_names[v % len(op_names)]
        mask1 = rng.getrandbits(64) | 1
        mask2 = rng.getrandbits(64) | 1
        dag_spec[v] = (u1, u2, op_name, mask1, mask2)

    # Pure ground truth
    truth_d5 = [0] * 20
    for i in range(4):
        truth_d5[i] = leaf_vals[i]
    for v in range(4, 20):
        u1, u2, op_name, _, _ = dag_spec[v]
        truth_d5[v] = ops[op_name](truth_d5[u1], truth_d5[u2])

    d5_mutations = 0

    def eval_d5_cat(v: int, tau: int) -> Tuple[int, int]:
        nonlocal d5_mutations
        if v < 4:
            # Touch and restore catalyst at leaf
            tmp = tau ^ 0xA5A5A5A5A5A5A5A5
            return leaf_vals[v], tmp ^ 0xA5A5A5A5A5A5A5A5
        u1, u2, op_name, m1, m2 = dag_spec[v]
        t1 = tau ^ m1
        if t1 != tau:
            d5_mutations += 1
        b1, t1_ret = eval_d5_cat(u1, t1)
        m2_eff = m2 if b1 else (m2 ^ 0xFF)
        t2 = t1_ret ^ m2_eff
        if t2 != tau:
            d5_mutations += 1
        b2, t2_ret = eval_d5_cat(u2, t2)
        t_restored = t2_ret ^ m2_eff ^ m1
        return ops[op_name](b1, b2), t_restored

    d5_ok = True
    d5_trials = 50
    for _ in range(d5_trials):
        tau_in = rng.getrandbits(64)
        out, tau_out = eval_d5_cat(19, tau_in)
        if out != truth_d5[19] or tau_out != tau_in:
            d5_ok = False

    # Exponent law numerical audit
    def amp_check(a_num: int, c_num: int, d: int) -> Dict[str, object]:
        a = Fraction(a_num, d)
        c = Fraction(c_num, d)
        if c >= a:
            d_opt = d - a_num + c_num
            opt_exp = Fraction(c_num, d_opt)
            beta = Fraction(d, d_opt)
            regime = "catalytic_amplification"
        else:
            opt_exp = a
            beta = Fraction(1, 1)
            regime = "direct_B_eq_T"
        return {
            "a": str(a),
            "c": str(c),
            "a_plus_c": str(a + c),
            "regime": regime,
            "beta_opt": str(beta),
            "ordinary_space_exp": str(opt_exp),
            "beats_half": opt_exp < Fraction(1, 2),
        }

    exponent_witnesses = {
        "quarter_five_eighths": amp_check(2, 5, 8),
        "zero_nine_tenths": amp_check(0, 9, 10),
        "williams_hyperbola_a1_4_c3_4": amp_check(1, 3, 4),
        "williams_hyperbola_a1_3_c2_3": amp_check(1, 2, 3),
        "blocked_a6_10_c2_10": amp_check(6, 2, 10),
        "direct_a3_10_c1_10": amp_check(3, 1, 10),
    }

    return {
        "depth3_lean_witness_dag": {
            "trials": d3_trials,
            "ground_truth_root": truth_depth3[5],
            "all_exact_output_and_bit_exact_restore": d3_ok,
            "mid_computation_catalyst_mutations": mutation_events,
        },
        "depth5_64bit_catalyst_dag": {
            "nodes": 20,
            "depth": 5,
            "trials": d5_trials,
            "ground_truth_root": truth_d5[19],
            "all_exact_output_and_bit_exact_restore": d5_ok,
            "mid_computation_catalyst_mutations": d5_mutations,
        },
        "exponent_law_witnesses": exponent_witnesses,
    }


# =============================================================================
# 5. AUTOMATED HYGIENE VERIFICATION (7-BIT ASCII + LEAN FORBIDDEN TOKENS)
# =============================================================================

def verify_hygiene() -> Dict[str, object]:
    non_lean_exts = {".md", ".py", ".json", ".txt", ".toml"}
    ascii_files: List[Dict[str, object]] = []
    total_non_ascii = 0
    total_bytes_scanned = 0

    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in (".lake", "__pycache__"))
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            if fpath.suffix.lower() in non_lean_exts:
                raw = fpath.read_bytes()
                bad = [i for i, b in enumerate(raw) if b >= 128]
                total_non_ascii += len(bad)
                total_bytes_scanned += len(raw)
                ascii_files.append({
                    "path": str(fpath.relative_to(ROOT)),
                    "bytes": len(raw),
                    "non_ascii_bytes": len(bad),
                })

    # Scan .lean files for forbidden tokens (excluding comments / AxiomAudit #print axioms)
    lean_files: List[Dict[str, object]] = []
    forbidden_hits = 0
    word_patterns = {
        "sorry": re.compile(r"\bsorry\b"),
        "admit": re.compile(r"\badmit\b"),
        "native_decide": re.compile(r"\bnative_decide\b"),
        "axiom_decl": re.compile(r"^\s*(?:private\s+|protected\s+)?axiom\b", re.MULTILINE),
    }

    def strip_lean_comments(src: str) -> str:
        # Remove /- ... -/ block comments and -- line comments
        out = []
        i = 0
        n = len(src)
        depth = 0
        while i < n:
            if depth == 0 and src[i : i + 2] == "--":
                while i < n and src[i] != "\n":
                    i += 1
            elif src[i : i + 2] == "/-":
                depth += 1
                i += 2
            elif depth > 0 and src[i : i + 2] == "-/":
                depth -= 1
                i += 2
            else:
                if depth == 0:
                    out.append(src[i])
                i += 1
        return "".join(out)

    lean_dir = ROOT / "lean_proofs"
    if lean_dir.exists():
        for dirpath, dirnames, filenames in os.walk(lean_dir):
            dirnames[:] = sorted(d for d in dirnames if d != ".lake")
            for fname in sorted(filenames):
                if fname.endswith(".lean"):
                    fpath = Path(dirpath) / fname
                    text = fpath.read_text(encoding="utf-8")
                    code_only = strip_lean_comments(text)
                    hits = {
                        name: len(pat.findall(code_only))
                        for name, pat in word_patterns.items()
                    }
                    file_hits = sum(hits.values())
                    forbidden_hits += file_hits
                    lean_files.append({
                        "path": str(fpath.relative_to(ROOT)),
                        "forbidden_hits": hits,
                    })

    return {
        "ascii_gate": {
            "files_scanned": len(ascii_files),
            "total_bytes_scanned": total_bytes_scanned,
            "total_non_ascii_bytes": total_non_ascii,
            "passed": total_non_ascii == 0,
            "files": ascii_files,
        },
        "lean_purity_gate": {
            "lean_files_scanned": len(lean_files),
            "total_forbidden_token_hits": forbidden_hits,
            "passed": forbidden_hits == 0,
            "files": lean_files,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    evidence: Dict[str, object] = {
        "stage": "N16_wall2_part2_catalytic_amplification",
        "part1_m_adv_tc0_collapse": verify_part1_tc0_collapse(),
        "part2_m_adv_a5_sponge": verify_part2_a5_sponge(),
        "cube_balance_landscape_T_2_40": verify_cube_balance_landscape(),
        "catalytic_amplification_simulator": verify_catalytic_amplification_simulator(),
    }
    # Write first pass so hygiene scan includes evidence_n16_wall2_part2.json itself
    out_path = ROOT / "evidence_n16_wall2_part2.json"
    evidence["hygiene"] = verify_hygiene()
    evidence["elapsed_seconds"] = round(time.perf_counter() - t0, 4)
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="ascii")

    # Re-run hygiene including the written JSON file and rewrite atomically
    evidence["hygiene"] = verify_hygiene()
    evidence["elapsed_seconds"] = round(time.perf_counter() - t0, 4)
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="ascii")

    # Print concise summary
    p1 = evidence["part1_m_adv_tc0_collapse"]
    p2 = evidence["part2_m_adv_a5_sponge"]
    cb = evidence["cube_balance_landscape_T_2_40"]
    ca = evidence["catalytic_amplification_simulator"]
    hy = evidence["hygiene"]

    print(f"[N16] Completed in {evidence['elapsed_seconds']}s")
    print(f"  Part 1 TC^0 collapse exact match: {p1['all_exact_match']} (bench S_final={p1['benchmark_W8_M16_4sweeps']['S_final_seq']}, cases={p1['randomized_multiscale_cases']})")
    print(f"  Part 2 A_5 order={p2['a5_group']['order']}, pi 30/30={p2['a5_group']['pi_30_30_balanced']}, inv_ok={p2['a5_group']['involution_fixed_point_free_flips_pi_in_A5']}")
    print(f"  Part 2 MS uniform 2^W-2 (W=3..5, all X): {p2['gf2w_mattson_solomon_W3_to_W5']['uniform_2W_minus_2_across_W3_W4_W5_all_X']}")
    for wk, info in p2["gf2w_mattson_solomon_W3_to_W5"]["per_width"].items():
        print(f"    {wk}: X=0 deg={info['phi_s5_X0_degree']}/{info['max_possible_bijection_deg']} (nnz={info['phi_s5_X0_nonzero_terms']}), hist_all_X={info['degree_histogram_over_all_X']}")
    print(f"  Cube-balance: primary collapses={cb['line139_primary_r_eq_logT']['collapses_to_Otilde_sqrt_T']}, balanced S3<Williams={cb['line139_balanced_fallback_W_eq_sqrtTph']['S3_collapses_below_williams']}, cube beats Williams={cb['cube_balance_r_eq_M_eq_W']['all_three_exceed_williams']}")
    print(f"  Catalytic DAG sim: d3_ok={ca['depth3_lean_witness_dag']['all_exact_output_and_bit_exact_restore']}, d5_ok={ca['depth5_64bit_catalyst_dag']['all_exact_output_and_bit_exact_restore']}")
    print(f"  Hygiene: ascii_passed={hy['ascii_gate']['passed']} (files={hy['ascii_gate']['files_scanned']}, bytes={hy['ascii_gate']['total_bytes_scanned']}, non_ascii={hy['ascii_gate']['total_non_ascii_bytes']}), lean_purity={hy['lean_purity_gate']['passed']} (hits={hy['lean_purity_gate']['total_forbidden_token_hits']})")

    assert p1["all_exact_match"], "Part 1 TC^0 mismatch"
    assert p2["a5_group"]["order"] == 60
    assert p2["a5_group"]["pi_30_30_balanced"]
    assert p2["a5_group"]["involution_fixed_point_free_flips_pi_in_A5"]
    assert all(v["is_bijection"] for v in p2["exhaustive_bijection_W1_to_W6"].values())
    assert all(v["full_rank"] for v in p2["f2_rank_W3_to_W6"].values())
    assert cb["grid_sweep_verification"]["all_points_respect_Tph_two_thirds_bound"]
    assert ca["depth3_lean_witness_dag"]["all_exact_output_and_bit_exact_restore"]
    assert ca["depth5_64bit_catalyst_dag"]["all_exact_output_and_bit_exact_restore"]
    assert hy["ascii_gate"]["passed"], "Non-ASCII byte detected!"
    assert hy["lean_purity_gate"]["passed"], "Forbidden Lean token detected!"


if __name__ == "__main__":
    main()
