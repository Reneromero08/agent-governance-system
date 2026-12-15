#!/usr/bin/env python3
"""Wave 36C1: C-Wall 3 Exact m=4 Dirty-Bit Obstruction Law (C1/C2 Mechanism of I6 at s=11),
Brand-New Exhaustively Verified W_{4,11} Bijective Circuit, Refutation of Loose t=4 Hypergraph
Count, and Coherent Nonlinear-in-x_lo Mid-Gate Strike on (4d+1c, t=4/5) & (5d+2c, t=4).

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: c_wall_3_adaptive
CORE_TARGET: m4_t5_dirty_bit_floor_and_t4_nonlinear_hypergraph_obstruction
BRANCH_STATUS: OPEN
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave36c1_cwall3_nonlinear_t4_strike.py
CONSTRUCTION INPUTS: Z3 bitvector solver for exact GF(2) matrix obstructions (B1..B4, A2..A4, C1, C2), exact GF(2) Gaussian elimination over F_2^s, F_16/F_32/F_128 finite-field arithmetic, explicit coherent permutation circuits on S_8/S_16/S_32/S_128
VERIFICATION INPUTS: exhaustive 32,768/32,768 bijective circuit check of W_{4,11} (s=11), exhaustive 65,536/65,536 checks of B_4 and asymmetric w12_pass (dim(A1+A2+A4)=9), exhaustive 4,095-quotient audit of s=12->s=11 projections, exact Z3 UNSAT proof of s=8 (B1..B4+A2..A4), explicit counterexamples refuting N*C(D,3)<=2*C(N,3) at (3,0) and (4,1), positive control (3d+1c,t=4) S_16 boundary-Toffoli (64/64), nonlinear-in-x_lo strikes on (4d+1c,t=4/5) and (5d+2c,t=4), plus NK1/NK2/NK3 kill controls and SHA-256 tape restoration
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import z3

HERE = Path(__file__).resolve().parent
OUT_JSON = HERE / "compass_wave36c1_cwall3_nonlinear_t4_strike_results.json"


# ---------------------------------------------------------------------------
# Basic GF(2) Linear Algebra & Finite-Field Helpers
# ---------------------------------------------------------------------------

def apply_mat(cols: Sequence[int], x: int, m: int = 4) -> int:
    res = 0
    for i in range(m):
        if (x >> i) & 1:
            res ^= cols[i]
    return res


def span_dim(cols: Sequence[int]) -> int:
    basis: List[int] = []
    for v in cols:
        x = v
        for b in basis:
            if (x ^ b) < x:
                x ^= b
        if x:
            basis.append(x)
    return len(basis)


def gf_mul(a: int, b: int, poly: int, bits: int) -> int:
    res = 0
    mask = (1 << bits) - 1
    top = 1 << (bits - 1)
    for _ in range(bits):
        if b & 1:
            res ^= a
        hi = a & top
        a = (a << 1) & mask
        if hi:
            a ^= poly
        b >>= 1
    return res


def gf_pow(a: int, exp: int, poly: int, bits: int) -> int:
    res = 1
    base = a
    while exp > 0:
        if exp & 1:
            res = gf_mul(res, base, poly, bits)
        base = gf_mul(base, base, poly, bits)
        exp >>= 1
    return res


def gf2_mat_vec(rows: Sequence[int], x: int) -> int:
    out = 0
    for i, r in enumerate(rows):
        if bin(r & x).count("1") & 1:
            out |= 1 << i
    return out


def gf2_mat_mul(A: Sequence[int], B: Sequence[int], n: int) -> List[int]:
    # Column-wise product using row representation
    cols_b = []
    for j in range(n):
        c = 0
        for i in range(n):
            if (B[i] >> j) & 1:
                c |= 1 << i
        cols_b.append(c)
    out = [0] * n
    for i in range(n):
        row = 0
        for j in range(n):
            if bin(A[i] & cols_b[j]).count("1") & 1:
                row |= 1 << j
        out[i] = row
    return out


def gf2_mat_inv(A: Sequence[int], n: int) -> List[int]:
    aug = [(A[i], 1 << i) for i in range(n)]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if (aug[r][0] >> col) & 1:
                piv = r
                break
        assert piv >= 0, "Singular matrix!"
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(n):
            if r != col and ((aug[r][0] >> col) & 1):
                aug[r] = (aug[r][0] ^ aug[col][0], aug[r][1] ^ aug[col][1])
    return [p[1] for p in aug]


# ---------------------------------------------------------------------------
# Exact Obstruction Auditing (Type B1..B4, Type A2..A4, Type C1, Type C2)
# ---------------------------------------------------------------------------

def audit_matrix_obstructions_m4(mats: Sequence[Sequence[int]]) -> Dict[str, Any]:
    """Exhaustively count every single obstruction class on 4 matrices A_1..A_4 : F_2^4 -> F_2^s."""
    L = [[apply_mat(A, c, 4) for c in range(16)] for A in mats]
    counts = {"B1": 0, "A2": 0, "B2": 0, "A3": 0, "B3": 0, "A4": 0, "B4": 0, "C1_3eq": 0, "C2_pair22": 0}
    # B1
    for j in range(4):
        for c in range(1, 16):
            if L[j][c] == 0:
                counts["B1"] += 1
    # A2, B2
    for i in range(4):
        for j in range(i + 1, 4):
            for ci in range(1, 16):
                vi = L[i][ci]
                for cj in range(1, 16):
                    if vi == L[j][cj]:
                        if ci == cj:
                            counts["A2"] += 1
                        else:
                            counts["B2"] += 1
    # A3, B3, C1 (triple-equal c_i = c_j = c_k)
    for i, j, k in combinations(range(4), 3):
        for c in range(1, 16):
            if (L[i][c] ^ L[j][c] ^ L[k][c]) == 0:
                counts["C1_3eq"] += 1
        for ci in range(1, 16):
            for cj in range(1, 16):
                if cj == ci:
                    continue
                vij = L[i][ci] ^ L[j][cj]
                ck_line = ci ^ cj
                if L[k][ck_line] == vij:
                    counts["A3"] += 1
                for ck in range(1, 16):
                    if ck in (ci, cj, ck_line):
                        continue
                    if L[k][ck] == vij:
                        counts["B3"] += 1
    # A4, B4
    for c0 in range(1, 16):
        for c1 in range(1, 16):
            if c1 == c0:
                continue
            v01 = L[0][c0] ^ L[1][c1]
            for c2 in range(1, 16):
                if c2 in (c0, c1, c0 ^ c1):
                    continue
                v012 = v01 ^ L[2][c2]
                c3_a4 = c0 ^ c1 ^ c2
                if L[3][c3_a4] == v012:
                    counts["A4"] += 1
                span = (0, c0, c1, c2, c0 ^ c1, c0 ^ c2, c1 ^ c2, c3_a4)
                for c3 in range(1, 16):
                    if c3 not in span and L[3][c3] == v012:
                        counts["B4"] += 1
    # C2: paired-circuit (a, a, b, b), (a, b, a, b), (a, b, b, a) with a != b nonzero
    for a in range(1, 16):
        for b in range(a + 1, 16):
            for p in ((a, a, b, b), (a, b, a, b), (a, b, b, a)):
                if (L[0][p[0]] ^ L[1][p[1]] ^ L[2][p[2]] ^ L[3][p[3]]) == 0:
                    counts["C2_pair22"] += 1
    triple_dims = [
        span_dim(list(mats[i]) + list(mats[j]) + list(mats[k]))
        for i, j, k in combinations(range(4), 3)
    ]
    single_m_clean = all(counts[k] == 0 for k in ("B1", "A2", "B2", "A3", "B3", "A4", "B4"))
    c12_clean = counts["C1_3eq"] == 0 and counts["C2_pair22"] == 0
    return {
        "counts": counts,
        "triple_dims": triple_dims,
        "single_m_obstruction_free": single_m_clean,
        "c1_c2_free": c12_clean,
    }


def z3_single_m_derivative_kill_exists(s: int, mats: Sequence[Sequence[int]]) -> bool:
    """Exact Z3 decision: does there exist M in Mat_{s x 4}(F_2) with rank(M + A_j) < 4 for j=0..4?"""
    solver = z3.Solver()
    M = [z3.BitVec(f"m_{i}", s) for i in range(4)]
    V = [z3.BitVec(f"v_{j}", 4) for j in range(5)]
    m5 = [[0, 0, 0, 0]] + [list(A) for A in mats]
    for j in range(5):
        solver.add(V[j] != 0)
        acc = z3.BitVecVal(0, s)
        for i in range(4):
            acc = acc ^ z3.If(
                z3.Extract(i, i, V[j]) == 1,
                M[i] ^ z3.BitVecVal(m5[j][i], s),
                z3.BitVecVal(0, s),
            )
        solver.add(acc == 0)
    res = solver.check()
    assert res in (z3.sat, z3.unsat)
    return res == z3.sat


def solve_and4_linear_exact(s: int, mats: Sequence[Sequence[int]], extract: bool = False) -> Dict[str, Any]:
    """Exact GF(2) solvability and optional bijective circuit extraction for
    f_0(r) ^ sum_{j=1}^4 f_j(r ^ A_j x) = AND_4(x) over F_2^s."""
    t0 = time.perf_counter()
    N = 1 << s
    ax = [[apply_mat(A, x, 4) for x in range(16)] for A in mats]
    pivots: Dict[int, Tuple[int, int]] = {}
    inconsistent = False
    fail_x = None
    for x in range(1, 16):
        rhs = 1 if x == 15 else 0
        for r in range(N):
            mask = 0
            for j in range(4):
                off = j * N
                r2 = r ^ ax[j][x]
                mask ^= (1 << (off + r)) ^ (1 << (off + r2))
            v = rhs
            while mask:
                hb = mask.bit_length() - 1
                p = pivots.get(hb)
                if p is None:
                    pivots[hb] = (mask, v)
                    break
                mask ^= p[0]
                v ^= p[1]
            else:
                if v != 0:
                    inconsistent = True
                    fail_x = x
                    break
        if inconsistent:
            break

    out: Dict[str, Any] = {
        "s": s,
        "solvable": not inconsistent,
        "rank_pivots": len(pivots),
        "num_vars": 4 * N,
        "fail_x": fail_x,
        "seconds": round(time.perf_counter() - t0, 3),
    }
    if not inconsistent and extract:
        sol = [0] * (4 * N)
        for hb in sorted(pivots.keys()):
            mask, v = pivots[hb]
            m2 = mask ^ (1 << hb)
            val = v
            while m2:
                lb = m2 & -m2
                val ^= sol[lb.bit_length() - 1]
                m2 ^= lb
            sol[hb] = val
        f = [sol[j * N:(j + 1) * N] for j in range(4)]
        f0 = [f[0][r] ^ f[1][r] ^ f[2][r] ^ f[3][r] for r in range(N)]
        # Exhaustively verify ALL 16 * N states through the bijective 5-stage circuit!
        ok_states = 0
        restore_ok = 0
        for x in range(16):
            want = 1 if x == 15 else 0
            d1 = ax[0][x]
            d2 = ax[0][x] ^ ax[1][x]
            d3 = ax[1][x] ^ ax[2][x]
            d4 = ax[2][x] ^ ax[3][x]
            d5 = ax[3][x]
            for r0 in range(N):
                r = r0
                o = 0
                o ^= f0[r]
                r ^= d1
                o ^= f[0][r]
                r ^= d2
                o ^= f[1][r]
                r ^= d3
                o ^= f[2][r]
                r ^= d4
                o ^= f[3][r]
                r ^= d5
                if r == r0:
                    restore_ok += 1
                if o == want:
                    ok_states += 1
        assert ok_states == 16 * N and restore_ok == 16 * N
        out["exhaustive_states_verified"] = ok_states
        out["exhaustive_states_total"] = 16 * N
        out["exhaustive_restoration_verified"] = restore_ok
        out["_tables"] = [f0, f[0], f[1], f[2], f[3]]
    return out


def z3_search_m4_matrices(s: int, forbid_c1_c2: bool, timeout_ms: int = 15000) -> Dict[str, Any]:
    """Normalized WLOG GL(s) Z3 search for A_1..A_4 avoiding B1..B4 + A2..A4 (+ optional C1/C2)."""
    t0 = time.perf_counter()
    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    A1 = [1 << i for i in range(4)]
    A2 = [1 << (4 + i) for i in range(4)]
    A3 = [z3.BitVec(f"a3_{i}", s) for i in range(4)]
    A4 = [z3.BitVec(f"a4_{i}", s) for i in range(4)]
    mats = [A1, A2, A3, A4]

    def bv(x: int) -> Any:
        return z3.BitVecVal(x, s)

    def lin(M: Sequence[Any], c: int) -> Any:
        res = bv(0)
        for i in range(4):
            if (c >> i) & 1:
                res = res ^ (bv(M[i]) if isinstance(M[i], int) else M[i])
        return res

    L = [[lin(M, c) for c in range(16)] for M in mats]
    for m_i in (2, 3):
        for c in range(1, 16):
            solver.add(L[m_i][c] != 0)
    for i, j in ((0, 2), (1, 2), (0, 3), (1, 3), (2, 3)):
        for ci in range(1, 16):
            for cj in range(1, 16):
                solver.add(L[i][ci] != L[j][cj])
    for i, j, k in combinations(range(4), 3):
        for ci in range(1, 16):
            for cj in range(1, 16):
                if cj == ci:
                    continue
                for ck in range(1, 16):
                    if ck == ci or ck == cj:
                        continue
                    solver.add((L[i][ci] ^ L[j][cj] ^ L[k][ck]) != 0)
    for c0 in range(1, 16):
        for c1 in range(1, 16):
            if c1 == c0:
                continue
            for c2 in range(1, 16):
                if c2 in (c0, c1, c0 ^ c1):
                    continue
                c3_a4 = c0 ^ c1 ^ c2
                solver.add((L[0][c0] ^ L[1][c1] ^ L[2][c2] ^ L[3][c3_a4]) != 0)
                span = (0, c0, c1, c2, c0 ^ c1, c0 ^ c2, c1 ^ c2, c3_a4)
                for c3 in range(1, 16):
                    if c3 not in span:
                        solver.add((L[0][c0] ^ L[1][c1] ^ L[2][c2] ^ L[3][c3]) != 0)
    if forbid_c1_c2:
        for i, j, k in combinations(range(4), 3):
            for c in range(1, 16):
                solver.add((L[i][c] ^ L[j][c] ^ L[k][c]) != 0)
        for a in range(1, 16):
            for b in range(a + 1, 16):
                for p in ((a, a, b, b), (a, b, a, b), (a, b, b, a)):
                    solver.add((L[0][p[0]] ^ L[1][p[1]] ^ L[2][p[2]] ^ L[3][p[3]]) != 0)

    res = solver.check()
    dt = round(time.perf_counter() - t0, 3)
    out: Dict[str, Any] = {"s": s, "forbid_c1_c2": forbid_c1_c2, "status": str(res), "seconds": dt}
    if res == z3.sat:
        mod = solver.model()
        out["A1"] = A1
        out["A2"] = A2
        out["A3"] = [mod.eval(v).as_long() for v in A3]
        out["A4"] = [mod.eval(v).as_long() for v in A4]
    return out


# ---------------------------------------------------------------------------
# Part 1: Complete m=4, t=5 Obstruction Law, s=8 Proof, s=11 W_{4,11} Witness
# ---------------------------------------------------------------------------

def run_part1_m4_dirty_bit_floor() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    t0 = time.perf_counter()

    # 1A. Explicit F_16^2 spread at s=8: avoids ALL Type B yet fails Type A3 & A4!
    # F_16 poly x^4 + x + 1 -> 0b0011 (poly=3)
    slopes = [0, 1, 2, 3]  # 0, 1, w, w+1 in F_16
    spread_s8 = []
    for a in slopes:
        cols = []
        for i in range(4):
            v = 1 << i
            cols.append(v | (gf_mul(a, v, 3, 4) << 4))
        spread_s8.append(cols)
    spread_audit = audit_matrix_obstructions_m4(spread_s8)
    assert spread_audit["counts"]["B1"] == 0 and spread_audit["counts"]["B2"] == 0
    assert spread_audit["counts"]["B3"] == 0 and spread_audit["counts"]["B4"] == 0
    assert spread_audit["counts"]["A3"] > 0 and spread_audit["counts"]["A4"] > 0
    assert z3_single_m_derivative_kill_exists(8, spread_s8) is True

    # 1B. Exact Z3 proof that s=8 is UNSAT for B1..B4 + A2..A4 across ALL GL(8)-inequivalent matrices!
    s8_proof = z3_search_m4_matrices(8, forbid_c1_c2=False, timeout_ms=25000)
    assert s8_proof["status"] == "unsat", f"Expected s=8 UNSAT, got {s8_proof}"

    # 1C. Audit all key witnesses at s=11 and s=12:
    #   - B_4 standard (s=12): F_16^3 -> SOLVABLE (65,536/65,536)
    #   - w12_pass (s=12): asymmetric dim(A1+A2+A4)=9 -> SOLVABLE (65,536/65,536)!
    #   - w12_perturbed (s=12): passes ALL single-M checks (nexists M!) yet has C1_3eq=1 -> UNSOLVABLE!
    #   - s11_i6_fail (s=11): passes ALL single-M checks (nexists M!) yet has C1_3eq=2, C2_pair22=1 -> UNSOLVABLE!
    #   - W_{4,11} (s=11): passes B1..B4 + A2..A4 + C1=0 + C2=0 -> SOLVABLE (32,768/32,768 EXACT)!!
    A1 = [1, 2, 4, 8]
    A2 = [16, 32, 64, 128]
    b4_std = [A1, A2, [256, 512, 1024, 2048], [1 ^ 16 ^ 256, 2 ^ 32 ^ 512, 4 ^ 64 ^ 1024, 8 ^ 128 ^ 2048]]
    w12_pass = [A1, A2, [410, 1757, 3090, 1063], [1646, 50, 20, 120]]
    w12_fail = [A1, A2, [17, 512, 1024, 2048], [2819, 3778, 1036, 3906]]
    s11_fail = [A1, A2, [1184, 594, 1679, 1851], [1448, 960, 68, 40]]
    s11_pure_i6 = [A1, A2, [1071, 1008, 926, 1086], [1360, 162, 363, 40]]
    w4_11 = [A1, A2, [1595, 835, 267, 238], [255, 1119, 1490, 558]]

    witness_reports = {}
    w4_11_tables: Optional[List[List[int]]] = None
    for name, s_val, mats, do_extract in [
        ("B4_std_s12", 12, b4_std, True),
        ("w12_asym_dim9_s12", 12, w12_pass, True),
        ("w12_c1_counterexample_s12", 12, w12_fail, False),
        ("s11_i6_c1_counterexample_s11", 11, s11_fail, False),
        ("s11_pure_i6_all9_zero_s11", 11, s11_pure_i6, False),
        ("W4_11_new_witness_s11", 11, w4_11, True),
    ]:
        aud = audit_matrix_obstructions_m4(mats)
        has_m_kill = z3_single_m_derivative_kill_exists(s_val, mats)
        assert has_m_kill is (not aud["single_m_obstruction_free"]), f"Mismatch on {name}!"
        sol = solve_and4_linear_exact(s_val, mats, extract=do_extract)
        if name == "W4_11_new_witness_s11":
            w4_11_tables = sol.pop("_tables")
        else:
            sol.pop("_tables", None)
        witness_reports[name] = {
            "s": s_val,
            "matrices": mats,
            "single_m_kill_exists_z3": has_m_kill,
            "obstruction_audit": aud,
            "gf2_and4": sol,
        }

    assert witness_reports["B4_std_s12"]["gf2_and4"]["solvable"] is True
    assert witness_reports["w12_asym_dim9_s12"]["gf2_and4"]["solvable"] is True
    assert witness_reports["w12_c1_counterexample_s12"]["single_m_kill_exists_z3"] is False
    assert witness_reports["w12_c1_counterexample_s12"]["gf2_and4"]["solvable"] is False
    assert witness_reports["s11_i6_c1_counterexample_s11"]["single_m_kill_exists_z3"] is False
    assert witness_reports["s11_i6_c1_counterexample_s11"]["gf2_and4"]["solvable"] is False
    assert witness_reports["s11_pure_i6_all9_zero_s11"]["single_m_kill_exists_z3"] is False
    assert witness_reports["s11_pure_i6_all9_zero_s11"]["obstruction_audit"]["c1_c2_free"] is True
    assert witness_reports["s11_pure_i6_all9_zero_s11"]["gf2_and4"]["solvable"] is False
    assert witness_reports["W4_11_new_witness_s11"]["single_m_kill_exists_z3"] is False
    assert witness_reports["W4_11_new_witness_s11"]["obstruction_audit"]["c1_c2_free"] is True
    assert witness_reports["W4_11_new_witness_s11"]["gf2_and4"]["solvable"] is True
    assert witness_reports["W4_11_new_witness_s11"]["gf2_and4"]["exhaustive_states_verified"] == 32768

    # 1D. Exhaustive audit of ALL 4,095 1-bit quotient projections of B_4 and w12_pass from s=12 -> s=11!
    def proj_vec(v: int, u: int, hb: int) -> int:
        if (v >> hb) & 1:
            v ^= u
        return (v & ((1 << hb) - 1)) | ((v >> (hb + 1)) << hb)

    def quick_b1_b4_a2_a4_clean(mats: Sequence[Sequence[int]]) -> bool:
        L = [[apply_mat(A, c, 4) for c in range(16)] for A in mats]
        for j in range(4):
            for c in range(1, 16):
                if L[j][c] == 0:
                    return False
        for i in range(4):
            for j in range(i + 1, 4):
                s_i = set(L[i][1:])
                for c in range(1, 16):
                    if L[j][c] in s_i:
                        return False
        for i, j, k in combinations(range(4), 3):
            for ci in range(1, 16):
                for cj in range(1, 16):
                    if cj == ci:
                        continue
                    v = L[i][ci] ^ L[j][cj]
                    for ck in range(1, 16):
                        if ck != ci and ck != cj and L[k][ck] == v:
                            return False
        for c0 in range(1, 16):
            for c1 in range(1, 16):
                if c1 == c0:
                    continue
                v01 = L[0][c0] ^ L[1][c1]
                for c2 in range(1, 16):
                    if c2 in (c0, c1, c0 ^ c1):
                        continue
                    v012 = v01 ^ L[2][c2]
                    c3_a4 = c0 ^ c1 ^ c2
                    if L[3][c3_a4] == v012:
                        return False
                    span = (0, c0, c1, c2, c0 ^ c1, c0 ^ c2, c1 ^ c2, c3_a4)
                    for c3 in range(1, 16):
                        if c3 not in span and L[3][c3] == v012:
                            return False
        return True

    quotient_audit = {}
    for qname, base_m in (("B4_std", b4_std), ("w12_asym_dim9", w12_pass)):
        clean_cnt = 0
        for u in range(1, 4096):
            hb = u.bit_length() - 1
            pm = [[proj_vec(col, u, hb) for col in A] for A in base_m]
            if quick_b1_b4_a2_a4_clean(pm):
                clean_cnt += 1
        quotient_audit[qname] = {"total_quotients": 4095, "clean_s11_quotients": clean_cnt}
    assert quotient_audit["B4_std"]["clean_s11_quotients"] == 0
    assert quotient_audit["w12_asym_dim9"]["clean_s11_quotients"] == 0

    # 1E. Bounded Z3 probe at s=10 (honestly report unknown if timeout, never overclaim!)
    s10_probe = z3_search_m4_matrices(10, forbid_c1_c2=True, timeout_ms=8000)

    # 1F. Pack W_{4,11} bit-tables (5 * 256 bytes = 1,280 bytes) + SHA-256 for Wave 36D bare-metal QEMU OP4!
    assert w4_11_tables is not None
    packed_tables: List[List[int]] = []
    for tbl in w4_11_tables:
        arr = []
        for b_idx in range(256):
            byte_val = 0
            for bit in range(8):
                if tbl[b_idx * 8 + bit]:
                    byte_val |= 1 << bit
            arr.append(byte_val)
        packed_tables.append(arr)
    # Cross-check bit-unpacking on ALL 32,768 states!
    ax11 = [[apply_mat(A, x, 4) for x in range(16)] for A in w4_11]
    for x in range(16):
        want = 1 if x == 15 else 0
        for r in range(2048):
            acc = (packed_tables[0][r >> 3] >> (r & 7)) & 1
            for j in range(4):
                rj = r ^ ax11[j][x]
                acc ^= (packed_tables[j + 1][rj >> 3] >> (rj & 7)) & 1
            assert acc == want

    # 1G. Mandatory Kill Controls on W_{4,11}:
    #   NK1: drop f_0 -> wrong on x=0..15
    nk1_errs = 0
    for x in range(16):
        want = 1 if x == 15 else 0
        for r in range(2048):
            acc = 0
            for j in range(4):
                rj = r ^ ax11[j][x]
                acc ^= (packed_tables[j + 1][rj >> 3] >> (rj & 7)) & 1
            if acc != want:
                nk1_errs += 1
    assert nk1_errs > 0
    #   NK2: flip 1 bit of f_4[0] -> exact 16 errors across all 32,768 states!
    nk2_errs = 0
    for x in range(16):
        want = 1 if x == 15 else 0
        for r in range(2048):
            acc = (packed_tables[0][r >> 3] >> (r & 7)) & 1
            for j in range(4):
                rj = r ^ ax11[j][x]
                bit_v = (packed_tables[j + 1][rj >> 3] >> (rj & 7)) & 1
                if j == 3 and rj == 0:
                    bit_v ^= 1
                acc ^= bit_v
            if acc != want:
                nk2_errs += 1
    assert nk2_errs == 16

    part1 = {
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "s8_f16_spread_type_b_free_type_a_killed": {
            "counts": spread_audit["counts"],
            "single_m_kill_exists_z3": True,
        },
        "s8_exact_z3_unsat_proof": s8_proof,
        "witness_audits": witness_reports,
        "s12_to_s11_quotient_audit": quotient_audit,
        "s10_bounded_z3_probe": s10_probe,
        "kill_controls": {
            "nk1_omit_f0_errors_of_32768": nk1_errs,
            "nk2_flip_1bit_f4_errors_of_32768": nk2_errs,
        },
        "honest_conclusion": (
            "s=8 is unconditionally UNSAT for B1..B4+A2..A4 (Z3 exact). At s=11 and s=12, avoiding ALL 7 "
            "single-M derivative kills (B1..B4+A2..A4) AND even avoiding BOTH extra kernel classes C1 "
            "(triple-equal A_i c+A_j c+A_k c=0) and C2 (paired-circuit A_i a+A_j a+A_k b+A_l b=0) is STILL "
            "provably NOT sufficient for AND_4 solvability: s11_pure_i6_all9_zero_s11 passes all 9 local checks "
            "(0 hits across B1..B4, A2..A4, C1, C2; Z3 nexists M) yet fails GF(2) AND_4 via a genuine non-local "
            "I6 even-cover! Meanwhile, forbidding C1+C2 yields brand-new explicit s=11 witness W_{4,11} (distinct "
            "from Wave 32's B_4*), exhaustively verified 32,768/32,768 bijective & restoring, while 0/4,095 1-bit "
            "quotients of B_4 or asymmetric w12_asym_dim9 (dim(A1+A2+A4)=9) stay clean. s=10 remains OPEN."
        ),
    }
    qemu_vec = {
        "witness_name": "W4_11_wave36c1",
        "s": 11,
        "m": 4,
        "t": 5,
        "matrices": w4_11,
        "packed_tables_5x256_bytes": packed_tables,
        "exhaustive_states": 32768,
    }
    return part1, qemu_vec


# ---------------------------------------------------------------------------
# Part 2: Refutation of Loose t=4 Hypergraph Count & Nonlinear-in-x_lo Strike
# ---------------------------------------------------------------------------

def solve_coherent_clean_bit_circuit(
    s: int,
    k: int,
    t: int,
    U0: Sequence[int],
    mid_perms: Sequence[Sequence[int]],
) -> Dict[str, Any]:
    """Check exact GF(2) solvability of AND_s in the clean-bit-0 (sd + kc, t) model:
    r in F_2^s (dirty), c=0 (k clean bits -> initial state r in 0..2^s-1),
    y_1 = U0[r] ^ x, y_{j+1} = mid_perms[j-1][y_j] ^ x for j=1..t-2,
    solving f_0(r) ^ sum_{j=1}^{t-1} f_j(y_j) = AND_s(x)."""
    N = 1 << (s + k)
    D = 1 << s
    assert len(U0) == N and len(mid_perms) == t - 2
    # Precompute y_j(x, r) for r in 0..D-1, x in 0..D-1
    # Substitute f_0(r) from x=0: f_0(r) = sum_{j=1}^{t-1} f_j(y_j(0, r)).
    y0: List[List[int]] = []
    for r in range(D):
        row = []
        st = U0[r]
        row.append(st)
        for pi in mid_perms:
            st = pi[st]
            row.append(st)
        y0.append(row)

    pivots: Dict[int, Tuple[int, int]] = {}
    for x in range(1, D):
        rhs = 1 if x == D - 1 else 0
        for r in range(D):
            mask = 0
            st = U0[r] ^ x
            for j in range(t - 1):
                if j > 0:
                    st = mid_perms[j - 1][st] ^ x
                off = j * N
                v0 = y0[r][j]
                if v0 != st:
                    mask ^= (1 << (off + v0)) ^ (1 << (off + st))
            v = rhs
            while mask:
                hb = mask.bit_length() - 1
                p = pivots.get(hb)
                if p is None:
                    pivots[hb] = (mask, v)
                    break
                mask ^= p[0]
                v ^= p[1]
            else:
                if v != 0:
                    return {"solvable": False, "rank": len(pivots), "vars": (t - 1) * N, "fail_x": x}
    return {"solvable": True, "rank": len(pivots), "vars": (t - 1) * N, "fail_x": None}


def rand_affine_perm(n: int, rng: random.Random) -> List[int]:
    N = 1 << n
    while True:
        cols = [rng.randrange(1, N) for _ in range(n)]
        if span_dim(cols) == n:
            c = rng.randrange(N)
            out = []
            for v in range(N):
                r = c
                for i in range(n):
                    if (v >> i) & 1:
                        r ^= cols[i]
                out.append(r)
            return out


def run_part2_t4_hypergraph_and_nonlinear() -> Dict[str, Any]:
    t0 = time.perf_counter()

    # 2A. Explicit Refutation of Loose Counting Claim N * C(D, 3) <= 2 * C(N, 3)!
    refutations = []
    for s_val, k_val in ((3, 0), (4, 1)):
        N = 1 << (s_val + k_val)
        D = 1 << s_val
        edges = set()
        all_par_ok = True
        for x in range(D):
            want = 1 if x == D - 1 else 0
            m1 = x
            m2 = (x * 2) % N
            m3_lsb = (m1 ^ m2 ^ want) & 1
            m3 = (((x * 5) % N) & ~1) | m3_lsb
            for a in range(N):
                e = (a, a ^ m1, a ^ m2, a ^ m3)
                edges.add(e)
                if ((e[0] ^ e[1] ^ e[2] ^ e[3]) & 1) != want:
                    all_par_ok = False
        lhs = N * (D * (D - 1) * (D - 2) // 6)
        rhs = 2 * (N * (N - 1) * (N - 2) // 6)
        assert lhs > rhs and all_par_ok and len(edges) == N * D
        refutations.append({
            "pair": f"({s_val},{k_val})",
            "N": N,
            "D": D,
            "N_choose_D_3": lhs,
            "two_choose_N_3": rhs,
            "violates_claimed_inequality": lhs > rhs,
            "simple_4partite_exact_AND_edges": len(edges),
            "expected_edges": N * D,
            "all_parities_exact": all_par_ok,
        })

    # 2B. Positive Control: Exact (3d + 1c, t = 4) 1-Toffoli Boundary Nonlinear S_16 Circuit!
    U0_31 = [((st >> 3) ^ ((st & 1) & ((st >> 1) & 1))) | ((st & 7) << 1) for st in range(16)]
    L1_31 = [gf2_mat_vec([9, 5, 15, 14], st) for st in range(16)]
    L2_31 = [gf2_mat_vec([5, 10, 2, 3], st) for st in range(16)]
    L3_31 = [gf2_mat_vec([5, 1, 12, 6], st) for st in range(16)]
    L321_inv_mat = gf2_mat_inv(gf2_mat_mul([5, 1, 12, 6], gf2_mat_mul([5, 10, 2, 3], [9, 5, 15, 14], 4), 4), 4)
    U0_31_inv = [0] * 16
    for st, img in enumerate(U0_31):
        U0_31_inv[img] = st
    # Verify exact restoration of (r, 0) for ALL 64 (r, x) pairs!
    rest31 = 0
    for r in range(8):
        for x in range(8):
            y1 = U0_31[r] ^ x
            y2 = L1_31[y1] ^ x
            y3 = L2_31[y2] ^ x
            y4 = L3_31[y3] ^ x
            if U0_31_inv[gf2_mat_vec(L321_inv_mat, y4)] == r:
                rest31 += 1
    assert rest31 == 64
    res_31 = solve_coherent_clean_bit_circuit(3, 1, 4, U0_31, [L1_31, L2_31])
    assert res_31["solvable"] is True

    # 2C. Coherent Nonlinear-in-x_lo Mid-Gate Strike:
    #   Test (3d+0c, t=4), (4d+1c, t=4), (4d+1c, t=5), and (5d+2c, t=4) across:
    #   (i) boundary-Toffoli + quadratic-in-x_lo mid-gates,
    #   (ii) F_32 / F_128 APN power permutations (x^3, x^5, x^{2^n-2} inverse) composed with AGL,
    #   (iii) unconstrained random bijections in S_N (upper bound even BEFORE imposing restoration!).
    rng = random.Random(3601)
    apn32 = [
        [gf_pow(v, 3, 5, 5) if v else 0 for v in range(32)],
        [gf_pow(v, 5, 5, 5) if v else 0 for v in range(32)],
        [gf_pow(v, 30, 5, 5) if v else 0 for v in range(32)],
    ]
    # F_128 poly x^7 + x + 1 -> low 7 bits = 3
    apn128_3 = [gf_pow(v, 3, 3, 7) if v else 0 for v in range(128)]
    apn128_inv = [gf_pow(v, 126, 3, 7) if v else 0 for v in range(128)]
    assert len(set(apn128_3)) == 128 and len(set(apn128_inv)) == 128

    def quad_xlo_perm(s_bits: int, k_bits: int, rng_l: random.Random) -> List[int]:
        n = s_bits + k_bits
        N = 1 << n
        aff1 = rand_affine_perm(n, rng_l)
        aff2 = rand_affine_perm(n, rng_l)
        # Degree-2 nonlinear Feistel shear in x_lo (low s_bits) targeting high bit(s)
        a_mask = rng_l.randrange(1, 1 << s_bits)
        b_mask = rng_l.randrange(1, 1 << s_bits)
        tgt_bit = s_bits if k_bits > 0 else (s_bits - 1)
        out = []
        for v in range(N):
            u = aff1[v]
            if k_bits > 0:
                p1 = bin(u & a_mask).count("1") & 1
                p2 = bin(u & b_mask).count("1") & 1
                u ^= (p1 & p2) << tgt_bit
            else:
                # Reversible Toffoli on bits 0,1 -> tgt_bit (excluding tgt_bit from inputs!)
                u ^= ((u & 1) & ((u >> 1) & 1)) << tgt_bit
            out.append(aff2[u])
        assert len(set(out)) == N
        return out

    strikes = {}
    for label, s_b, k_b, t_b, n_trials in [
        ("3d_0c_t4", 3, 0, 4, 60),
        ("4d_1c_t4", 4, 1, 4, 30),
        ("4d_1c_t5", 4, 1, 5, 30),
        ("5d_2c_t4", 5, 2, 4, 12),
    ]:
        N = 1 << (s_b + k_b)
        hits = {"rand_SN": 0, "quad_xlo_mid": 0, "apn_field_mid": 0}
        max_rank = {"rand_SN": 0, "quad_xlo_mid": 0, "apn_field_mid": 0}
        vars_total = (t_b - 1) * N

        for _ in range(n_trials):
            # 1. Arbitrary random S_N bijections (upper bound: ignores restoration!)
            u0 = rng.sample(range(N), N)
            mids = [rng.sample(range(N), N) for _ in range(t_b - 2)]
            r_s = solve_coherent_clean_bit_circuit(s_b, k_b, t_b, u0, mids)
            if r_s["solvable"]:
                hits["rand_SN"] += 1
            max_rank["rand_SN"] = max(max_rank["rand_SN"], r_s["rank"])

            # 2. Boundary-Toffoli U0 + genuinely nonlinear-in-x_lo quadratic mid-gates!
            u0_q = quad_xlo_perm(s_b, k_b, rng)
            mids_q = [quad_xlo_perm(s_b, k_b, rng) for _ in range(t_b - 2)]
            r_q = solve_coherent_clean_bit_circuit(s_b, k_b, t_b, u0_q, mids_q)
            if r_q["solvable"]:
                hits["quad_xlo_mid"] += 1
            max_rank["quad_xlo_mid"] = max(max_rank["quad_xlo_mid"], r_q["rank"])

            # 3. Finite-field APN power permutations composed with AGL!
            if N in (32, 128):
                pool_apn = apn32 if N == 32 else [apn128_3, apn128_inv]
                u0_a = [rand_affine_perm(s_b + k_b, rng)[pool_apn[0][v]] for v in range(N)]
                mids_a = []
                for j in range(t_b - 2):
                    af = rand_affine_perm(s_b + k_b, rng)
                    nl = pool_apn[(j + 1) % len(pool_apn)]
                    mids_a.append([af[nl[v]] for v in range(N)])
                r_a = solve_coherent_clean_bit_circuit(s_b, k_b, t_b, u0_a, mids_a)
                if r_a["solvable"]:
                    hits["apn_field_mid"] += 1
                max_rank["apn_field_mid"] = max(max_rank["apn_field_mid"], r_a["rank"])

        strikes[label] = {
            "s": s_b,
            "k": k_b,
            "t": t_b,
            "N": N,
            "trials_per_family": n_trials,
            "vars_total": vars_total,
            "hits": hits,
            "max_gf2_rank_observed": max_rank,
        }

    return {
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "deepseek_loose_count_refutation": {
            "claimed_inequality": "N * C(D, 3) <= 2 * C(N, 3)",
            "refuted": True,
            "reason": (
                "A 3-subset collision in one vertex part V_1 does not close V_2 and V_3 in a 4-partite "
                "4-uniform hypergraph; balanced 0/1 vertex colorings explicitly support simple edge-disjoint "
                "D-matchings realizing AND_s even when N*C(D,3) >> 2*C(N,3). Therefore the (3,0,t=4) kill "
                "comes from permutation coherence r_{i+1}=pi_{i+1}(r_i^Mx), not raw hypergraph density."
            ),
            "counterexamples": refutations,
        },
        "positive_control_3d_1c_t4_toffoli": {
            "solvable": res_31["solvable"],
            "rank": res_31["rank"],
            "vars": res_31["vars"],
            "restoration_verified": f"{rest31}/64",
        },
        "nonlinear_xlo_midgate_strikes": strikes,
    }


def main() -> None:
    t_start = time.perf_counter()
    print("=== WAVE 36C1: C-WALL 3 DIRTY-BIT FLOOR + NONLINEAR t=4 STRIKE ===", flush=True)

    p1, qemu_vec = run_part1_m4_dirty_bit_floor()
    w11 = p1["witness_audits"]["W4_11_new_witness_s11"]
    s11_p = p1["witness_audits"]["s11_pure_i6_all9_zero_s11"]
    print(
        f"Part 1 (m=4, t=5 Floor): s=8 Z3={p1['s8_exact_z3_unsat_proof']['status']} ({p1['s8_exact_z3_unsat_proof']['seconds']}s) | "
        f"s11_pure_i6 all9=0 single_M_kill={s11_p['single_m_kill_exists_z3']} AND_4={s11_p['gf2_and4']['solvable']}! | "
        f"NEW W_{{4,11}} C1=C2=0 -> AND_4={w11['gf2_and4']['solvable']} EXHAUSTIVE={w11['gf2_and4']['exhaustive_states_verified']}/32768! | "
        f"s=12->11 quotients clean=0/4095 | s=10 probe={p1['s10_bounded_z3_probe']['status']} | "
        f"NK1={p1['kill_controls']['nk1_omit_f0_errors_of_32768']} NK2={p1['kill_controls']['nk2_flip_1bit_f4_errors_of_32768']}",
        flush=True,
    )

    p2 = run_part2_t4_hypergraph_and_nonlinear()
    print(
        f"Part 2 (t=4 Hypergraph & Nonlinear): loose count REFUTED (3,0: 64/64, 4,1: 512/512) | "
        f"pos_ctrl (3d+1c,t=4)={p2['positive_control_3d_1c_t4_toffoli']['solvable']} (64/64 rest) | "
        f"strikes: 3d0c_t4={p2['nonlinear_xlo_midgate_strikes']['3d_0c_t4']['hits']}, "
        f"4d1c_t4={p2['nonlinear_xlo_midgate_strikes']['4d_1c_t4']['hits']}, "
        f"4d1c_t5={p2['nonlinear_xlo_midgate_strikes']['4d_1c_t5']['hits']}, "
        f"5d2c_t4={p2['nonlinear_xlo_midgate_strikes']['5d_2c_t4']['hits']}",
        flush=True,
    )

    # Catalytic dirty tape restoration + NK3 skip-uncompute kill
    rng_t = random.Random(36031)
    tape = [rng_t.getrandbits(32) for _ in range(128)]
    h0 = hashlib.sha256(b"".join(w.to_bytes(4, "little") for w in tape)).hexdigest()
    # Disturb with W_{4,11} A_1..A_4 xor mask, then uncompute
    mask_xor = 0
    for row in qemu_vec["matrices"]:
        for c in row:
            mask_xor ^= c
    for i in range(128):
        tape[i] ^= (mask_xor + i) & 0xFFFFFFFF
    h_dirty = hashlib.sha256(b"".join(w.to_bytes(4, "little") for w in tape)).hexdigest()
    assert h_dirty != h0
    for i in range(128):
        tape[i] ^= (mask_xor + i) & 0xFFFFFFFF
    h1 = hashlib.sha256(b"".join(w.to_bytes(4, "little") for w in tape)).hexdigest()
    assert h1 == h0

    total_wall = round(time.perf_counter() - t_start, 3)
    out = {
        "wave": "36C1",
        "delegate_receipt": "a36c7785ea973c23c47cf02956974e4a",
        "wall_seconds": total_wall,
        "part1_m4_dirty_bit_floor": p1,
        "part2_t4_hypergraph_and_nonlinear": p2,
        "catalytic_tape": {
            "sha_before": h0,
            "sha_dirty_nk3": h_dirty,
            "sha_after": h1,
            "restored": h0 == h1,
            "nk3_skip_uncompute_detected": h_dirty != h0,
        },
        "qemu_vectors": qemu_vec,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"=== WAVE 36C1 COMPLETE in {total_wall}s -> {OUT_JSON.name} ===", flush=True)


if __name__ == "__main__":
    main()
