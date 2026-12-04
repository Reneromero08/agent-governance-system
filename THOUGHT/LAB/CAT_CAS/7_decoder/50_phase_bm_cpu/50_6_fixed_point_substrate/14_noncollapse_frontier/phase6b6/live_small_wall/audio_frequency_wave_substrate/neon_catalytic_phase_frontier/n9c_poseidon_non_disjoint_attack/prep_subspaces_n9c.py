#!/usr/bin/env python3
"""Prepare & verify mathematical building blocks for Stage N9-C C solver:
  1. Exact Grassi et al. Sparse Partial-Round Matrix Decomposition (bit-exact vs PoseidonReference!)
  2. Exact Mode-B+ deflation multiplicity K(RP) for RF=6 Zero-Test (verifying on RP=2, 3)
  3. Tiny Macaulay / F4 + Multiplication-Matrix Eigenvalue Solver for:
       - RF=4 Zero-Test r_b=4 universal rays on |J1|=7, |J2|=7 (4 cubics in 4 vars, 715 cols)
       - RF=6 Zero-Test Mode-B+ offset a on |J0|=6 (degs 3,3,3,6 in 4 vars, 1820 cols)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

N8C_DIR = Path(__file__).resolve().parent.parent / "n8c_poseidon_algebraic_cryptanalysis"
sys.path.insert(0, str(N8C_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from algebraic_analysis_n9c import (
    G,
    P,
    cbrt,
    interp_2d_res_deg,
    interp_deg_1d,
    inv,
    mat_inv,
    mat_mul_vec,
    ntt_inplace,
    perm_from,
    poly_divmod,
    poly_gcd,
    poly_res_scalar,
    poly_roots_fp,
    poly_trim,
    rref_solve,
)
from poseidon_koalabear_ref import PoseidonParameters, PoseidonReference, cauchy_mds

M = cauchy_mds(16, P)
Minv = mat_inv(M)


# =========================================================================
# 1. Exact Sparse Partial-Round Matrix Decomposition (Poseidon Paper App. B)
# =========================================================================
def build_sparse_partial_rounds(eng: PoseidonReference):
    """Precompute exact equivalent sparse partial-round representation for Poseidon1!

    In Poseidon1, each partial round r (for r = half .. half + rp - 1) computes:
        st <- M * (S_0(st + rc[r]))
    where S_0 only cubes lane 0.
    Decompose M = M_hat * M'' where M_hat has block structure:
        M_hat = [[1, 0], [0, M_sub]]   (15x15 submatrix M_sub = M[1:, 1:])
        M''   = [[M[0,0], w^T], [v_hat, I_{15}]]
    Wait: check M = M'' * M_hat OR M = M_hat * M''!
    Let M = [[m00, w^T], [v, M_sub]].
    Compute M_hat^{-1} * M = [[1, 0], [0, M_sub^{-1}]] * [[m00, w^T], [v, M_sub]]
                           = [[m00, w^T], [M_sub^{-1} v, I_{15}]]!!
    Now propagate M_hat = diag(1, M_sub) across the partial-round S-box S_0!
    Since M_hat acts as IDENTITY on lane 0, M_hat COMMUTES with S_0!!
    Even better: we accumulate M_i = M_hat_accum from the LAST partial round backward to the FIRST!
    Let's write it cleanly backward:
      At the end of the RP partial rounds, the state enters Final FR0.
      Push M_sub backward through partial rounds r = rp-1, rp-2, ..., 0:
      Define M_cur initially = M (at the last partial round, or start with P_cur = I_16!):
        Actually, let's check the exact textbook Poseidon App. B recursion!
        Start at the LAST partial round i = rp - 1 with M_i = M:
        Factor M_i = M'_i * M''_i where:
          M'_i = [[1, 0], [0, M_sub_i]]    (commutes with S_0!)
          M''_i = [[m00_i, w_i^T], [v_i, I_{15}]]   (SPARSE: only 31 non-trivial muls!)
        Wait: M'_i * M''_i = [[m00_i, w_i^T], [M_sub_i * v_i, M_sub_i]]!
        So v_i = M_sub_i^{-1} * col0_tail(M_i), and M''_i has ONLY:
          row 0 = [m00_i, w_i^T]
          col 0 (rows 1..15) = v_i
          diag(1..15) = 1!
        Then M'_i commutes LEFT past S_0 (since it only touches lanes 1..15) and merges
        into the previous partial round's matrix: M_{i-1} = M * M'_i!!
        WAIT: check the order of multiplication!
        State flow is: s_{in} -> +c_0 -> S_0 -> M -> +c_1 -> S_0 -> M -> ... -> +c_{rp-1} -> S_0 -> M -> s_{out}.
        Wait: we want to push M'_i to the LEFT (earlier in time) past S_0!
        For an operator product (right-to-left application on column vector x):
          M * S_0(x + c_{rp-1})
        If we write M = M'' * M' (M' on the RIGHT!!):
          M'' * M' * S_0(x + c) = M'' * S_0(M' x + M' c)!!
        YES!! Check M'' * M' where M' = [[1, 0], [0, M_sub]] and M'' = [[m00, w_hat^T], [v, I_{15}]]:
          M'' * M' = [[m00, w_hat^T * M_sub], [v, M_sub]]!
        So to match M_i = [[m00, w^T], [v, M_sub]]:
          - M'_i = [[1, 0], [0, M_sub]]
          - M''_i = [[m00, w^T * M_sub^{-1}], [v, I_{15}]]!!
        Then:
          M_i * S_0(x) = M''_i * M'_i * S_0(x) = M''_i * S_0(M'_i * x)!!
        And M'_i moves LEFT (earlier!) across the round constants (multiplying them by M'_i)
        and into the previous partial round: M_{i-1} = M'_i * M!!
        At i = 0, M'_0 moves BEFORE partial round 0 — we just apply the dense 16x16 matrix M_first = M'_0 * M
        at the end of Initial FR_last (Round 2), AND fold the partial-round constants into lane 0 ONLY
        (putting all lanes 1..15 round constants into a SINGLE pre-PR0 constant vector!!)!
    """
    half = eng.parameters.full_rounds // 2
    rp = eng.parameters.partial_rounds
    if rp == 0:
        return None

    def mat_mul(A, B):
        n = len(A)
        return [[sum(A[r][k] * B[k][c] for k in range(n)) % P for c in range(n)] for r in range(n)]

    # Step A: Push all lanes 1..15 round constants BACKWARD? No, first do exact constant folding,
    # OR keep constants per round and fold them cleanly!
    # Actually: let's push constants AND matrices together in one ultra-clean backward pass!
    # State flow for partial rounds j = 0 .. rp-1:
    #   x_{j+1} = M * S_0(x_j + c_j)
    # Wait: if we absorb c_j[1..15] into the NEXT round:
    #   S_0(x + c) = S_0(x + [c[0], 0..0]) + [0, c[1..15]]!
    #   So M * S_0(x_j + c_j) = M * S_0(x_j + [c_j[0], 0..0]) + M * [0, c_j[1..15]]!
    #   Let's push c_j[1..15] FORWARD (to the right, into c_{j+1})!!
    c_mod = [list(eng.round_constants[half + j]) for j in range(rp)]
    c_after = [0] * 16  # extra additive constant pushed into Final FR0's rc[half + rp]!
    for j in range(rp):
        tail = [0] + c_mod[j][1:]
        pushed = mat_mul_vec(M, tail)
        c_mod[j] = [c_mod[j][0]] + [0] * 15  # ONLY lane 0 has a round constant now!!
        if j + 1 < rp:
            c_mod[j + 1] = [(c_mod[j + 1][k] + pushed[k]) % P for k in range(16)]
        else:
            c_after = pushed

    # Now EVERY partial round j = 0 .. rp-1 is:
    #   x_{j+1} = M * S_0(x_j + e_0 * c0_j)
    # (ONLY 1 scalar addition on lane 0, ZERO additions on lanes 1..15!!)
    # Wait: now apply M_j = M''_j * M'_j backward from j = rp-1 down to 0!
    # Since c_mod[j] is ONLY on lane 0, and M'_j has 1 at (0,0) and 0 on row 0 / col 0:
    #   M'_j * (e_0 * c0_j) == e_0 * c0_j  IDENTICALLY!!
    # So M'_j commutes past BOTH S_0 AND (+ e_0 * c0_j) WITHOUT CHANGING c0_j AT ALL!!
    # Let's double check that!
    #   M_j * S_0(x + e_0 c0) = M''_j * M'_j * S_0(x + e_0 c0) = M''_j * S_0(M'_j x + e_0 c0)!!
    c0_list = [c_mod[j][0] for j in range(rp)]
    M_cur = [list(row) for row in M]
    sparse_m00 = [0] * rp
    sparse_w = [None] * rp  # length 15: M''[0][1..15]
    sparse_v = [None] * rp  # length 15: M''[1..15][0]

    for j in range(rp - 1, -1, -1):
        M_sub = [[M_cur[r][c] for c in range(1, 16)] for r in range(1, 16)]
        M_sub_inv = mat_inv(M_sub)
        m00 = M_cur[0][0]
        w_row = M_cur[0][1:]
        v_col = [M_cur[r][0] for r in range(1, 16)]
        # w_hat^T = w_row^T * M_sub^{-1}
        w_hat = [sum(w_row[k] * M_sub_inv[k][c] for k in range(15)) % P for c in range(15)]
        sparse_m00[j] = m00
        sparse_w[j] = w_hat
        sparse_v[j] = v_col

        # Build M'_j = diag(1, M_sub) and update M_cur = M'_j * M (for j > 0) or store M_pre = M'_0!
        M_prime = [[1 if (r == 0 and c == 0) else (M_sub[r - 1][c - 1] if (r > 0 and c > 0) else 0) for c in range(16)] for r in range(16)]
        if j > 0:
            M_cur = mat_mul(M_prime, M)
        else:
            M_pre = M_prime  # Applied right BEFORE partial round 0 (i.e. fused with Round half-1 MDS: M_fused = M_pre * M!)

    M_fused_fr_last = mat_mul(M_pre, M)
    rc_after_pr = [(eng.round_constants[half + rp][k] + c_after[k]) % P for k in range(16)]
    return M_fused_fr_last, c0_list, sparse_m00, sparse_w, sparse_v, rc_after_pr


def test_sparse_pr_bitexact():
    print("=== CHECK 1: Bit-Exact Verification of Sparse Partial-Round Equivalence ===")
    for rf, rp in [(2, 20), (4, 10), (6, 5), (6, 9), (6, 13)]:
        eng = PoseidonReference(PoseidonParameters(P, 3, 16, rf, rp))
        half = rf // 2
        M_fused, c0_list, m00_list, w_list, v_list, rc_after = build_sparse_partial_rounds(eng)
        for trial in range(5):
            st0 = [(trial * 999983 + i * 123457 + 7) % P for i in range(16)]
            ref_out = eng.permutation(st0)

            # Execute with sparse partial rounds!
            st = list(st0)
            for r in range(half - 1):
                st = eng._full_round(st, eng.round_constants[r])
            # Last initial full round uses M_fused!
            tmp = [pow((st[i] + eng.round_constants[half - 1][i]) % P, 3, P) for i in range(16)]
            st = mat_mul_vec(M_fused, tmp)
            # RP sparse partial rounds: ONLY 31 muls each!
            for j in range(rp):
                x0 = pow((st[0] + c0_list[j]) % P, 3, P)
                new0 = (m00_list[j] * x0 + sum(w_list[j][k] * st[k + 1] for k in range(15))) % P
                new_tail = [(st[k + 1] + v_list[j][k] * x0) % P for k in range(15)]
                st = [new0] + new_tail
            # First final full round uses rc_after!
            tmp = [pow((st[i] + rc_after[i]) % P, 3, P) for i in range(16)]
            st = mat_mul_vec(M, tmp)
            for r in range(half + rp + 1, rf + rp):
                st = eng._full_round(st, eng.round_constants[r])
            assert st == ref_out, f"MISMATCH at RF={rf}, RP={rp}!"
        print(f"  [RF={rf}, RP={rp:2d}] Sparse PR decomposition (31 muls/PR vs 256): 5/5 BIT-EXACT PASS!")


# =========================================================================
# 2. Verify Exact Mode-B+ Deflation Multiplicity K(RP) for RF=6 Zero-Test
# =========================================================================
def check_modeb_plus_K_formula():
    print("\n=== CHECK 2: Exact Mode-B+ Deflation Multiplicity K(RP, n_final_fr) ===")
    v1 = [i + 2 for i in range(16)]
    s = sum(M[0][i] * pow(v1[i], 3, P) for i in range(1, 16)) % P
    v1[0] = cbrt((-s * inv(M[0][0])) % P)
    v2_base = [0, 0, 0] + [(i * 7 + 3) % P for i in range(3, 16)]
    w21 = [(M[0][i] * v1[i] * v1[i]) % P for i in range(16)]
    c21 = sum(w21[i] * v2_base[i] for i in range(3, 16)) % P
    iw2 = inv(w21[2])

    def eval_v2(x, y):
        v2 = list(v2_base); v2[0] = x; v2[1] = y
        v2[2] = (-(c21 + w21[0] * x + w21[1] * y) * iw2) % P
        return (
            sum(M[0][i] * v1[i] * v2[i] * v2[i] for i in range(16)) % P,
            sum(M[0][i] * pow(v2[i], 3, P) for i in range(16)) % P,
        )
    _, _, Rp = interp_2d_res_deg(eval_v2, 8, 16)
    v2 = None
    for xr in poly_roots_fp(Rp):
        wy = pow(G, (P - 1) // 8, P)
        f0, f1 = [], []
        for iy in range(8):
            a, b_ = eval_v2(xr, pow(wy, iy, P)); f0.append(a); f1.append(b_)
        ntt_inplace(f0, True); ntt_inplace(f1, True)
        for yr in poly_roots_fp(poly_gcd(f0, f1)):
            if eval_v2(xr, yr) == (0, 0):
                v2 = list(v2_base); v2[0] = xr; v2[1] = yr
                v2[2] = (-(c21 + w21[0] * xr + w21[1] * yr) * iw2) % P
                break
        if v2:
            break

    rows_b = [
        [(M[0][i] * v1[i] * v1[i]) % P for i in range(16)],
        [(M[0][i] * v1[i] * v2[i]) % P for i in range(16)],
        [(M[0][i] * v2[i] * v2[i]) % P for i in range(16)],
    ]
    _, bas = rref_solve(rows_b, [0, 0, 0])
    mv2_3 = mat_mul_vec(M, [pow(x, 3, P) for x in v2])
    tgt = cbrt((-sum(M[0][k] * mv2_3[k] for k in range(1, 16)) * inv(M[0][0])) % P)
    b_sol = None
    for sh in range(1, 60):
        b0 = [sum(((k + sh) * (k + 2) + sh * 3) * bas[k][i] for k in range(1, len(bas))) % P for i in range(16)]
        b1 = bas[sh % len(bas)]
        _, pt = interp_deg_1d(lambda t: (3 * sum(M[0][i] * v2[i] * pow(b0[i] + t * b1[i], 2, P) for i in range(16)) - tgt) % P, 4)
        rt = poly_roots_fp(pt)
        if rt:
            b_sol = [(b0[i] + rt[0] * b1[i]) % P for i in range(16)]
            break

    # Test (rp_count, n_final_fr) = (2, 0), (2, 1), (3, 0), (3, 1), (4, 0)!!
    eng4 = PoseidonReference(PoseidonParameters(P, 3, 16, 6, 4))
    s2c = [(b_sol[i] - eng4.round_constants[2][i]) % P for i in range(16)]

    # Extract linear factor l(t1) = coeff of t2^2 in S^(4)_0(t1, t2)
    def get_s4_t2_2(t1):
        vals = []
        wy = pow(G, (P - 1) // 8, P)
        for iy in range(8):
            t2 = pow(wy, iy, P)
            st = [(s2c[i] + t1 * v1[i] + t2 * v2[i]) % P for i in range(16)]
            st = eng4._full_round(st, eng4.round_constants[2])
            st = eng4._partial_round(st, eng4.round_constants[3])
            vals.append(st[0])
        ntt_inplace(vals, True)
        return vals[2]
    _, lin_poly = interp_deg_1d(get_s4_t2_2, 4)

    for rp_sim, n_fr, Ny, Nx in [(2, 0, 16, 64), (3, 0, 32, 256), (4, 0, 128, 2048), (2, 1, 64, 512), (3, 1, 128, 2048)]:
        def eval_sim(t1, t2):
            st = [(s2c[i] + t1 * v1[i] + t2 * v2[i]) % P for i in range(16)]
            st = eng4._full_round(st, eng4.round_constants[2])
            for j in range(rp_sim):
                st = eng4._partial_round(st, eng4.round_constants[3 + j])
            for j in range(n_fr):
                st = eng4._full_round(st, eng4.round_constants[3 + rp_sim + j])
            return st[0], st[1]

        dy, dr, pR = interp_2d_res_deg(eval_sim, Ny, Nx)
        mult = 0
        cur = list(pR)
        while True:
            q, r = poly_divmod(cur, lin_poly)
            if not r:
                cur = q
                mult += 1
            else:
                break
        aff = len(cur) - 1
        print(
            f"  [RP={rp_sim}, final_FR={n_fr}] d_2={dy:3d}, raw_D_Res={dr:4d}, "
            f"K(l(t1))={mult:4d}, TRUE_AFFINE={aff:4d}"
        )
        # Verify DIRECT DEFLATED INTERPOLATION using ONLY Nx_small = next_pow2(aff + 4)!
        Nx_small = 1
        while Nx_small < aff + 4:
            Nx_small <<= 1
        wx = pow(G, (P - 1) // Nx_small, P)
        wy = pow(G, (P - 1) // Ny, P)
        R_def = []
        for ix in range(Nx_small):
            x = pow(wx, ix, P)
            f0, f1 = [], []
            for iy in range(Ny):
                u, w = eval_sim(x, pow(wy, iy, P))
                f0.append(u); f1.append(w)
            ntt_inplace(f0, True); ntt_inplace(f1, True)
            rv = poly_res_scalar(f0, f1)
            lv = (lin_poly[0] + lin_poly[1] * x) % P
            R_def.append((rv * inv(pow(lv, mult, P))) % P)
        ntt_inplace(R_def, True)
        R_def_p = poly_trim(R_def)
        assert R_def_p == cur, f"Deflated interpolation mismatch! len={len(R_def_p)} vs {len(cur)}"
        print(f"    -> DIRECT DEFLATED INTERPOLATION at Nx={Nx_small} (vs raw {Nx}): BIT-EXACT MATCH (deg={len(R_def_p)-1})!")


# =========================================================================
# 3. Tiny Macaulay + Multiplication-Matrix Solver (for 4-var systems!)
# =========================================================================
def check_macaulay_4var_demo():
    """Verify that a 4-var Macaulay solver solves RF=4 r_b=4 rays (degs 3,3,3,3)
    in < 1 second using exact sparse Gaussian elimination + FGLM/charpoly!"""
    print("\n=== CHECK 3: Exact 4-Var Macaulay Solver for RF=4 Zero-Test r_b=4 Universal Rays ===")
    t0 = time.perf_counter()
    # On J1 = [0..6] (size 7), nullspace of Minv[0..1] has dim 5 -> 4 affine vars (x0, x1, x2, x3) with x4 = 1!
    B_v = [[1] + [0] * 15]
    for _ in range(4):
        prev = B_v[-1]
        nxt_m = [sum(prev[r] * M[r][c] for r in range(16)) % P for c in range(16)]
        B_v.append([0] + nxt_m[1:])

    J1 = [0, 1, 2, 3, 4, 5, 6]
    A_c = [[Minv[r][j] for j in J1] for r in (0, 1)]
    _, bas5 = rref_solve(A_c, [0, 0])
    assert len(bas5) == 5

    # Build 4 cubic polynomials in (x0, x1, x2, x3) explicitly as dicts {monom_tuple: coeff}
    # d_j(x) = bas5[4][j] + sum_{k=0}^3 x_k bas5[k][j]
    # f_m(x) = sum_{r=0}^15 B_v[m][r] * sum_{c in J1} M[r][c] * d_c(x)^3 == 0 (m = 0,1,2,3)
    # Wait: simplify weight W[m][c] = sum_r B_v[m][r] * M[r][c] for c in J1!
    W = [[sum(B_v[m][r] * M[r][j] for r in range(16)) % P for j in J1] for m in range(4)]

    def expand_cube_4var(coeffs5):
        """Expand (c4 + c0 x0 + c1 x1 + c2 x2 + c3 x3)^3 into dict {(e0,e1,e2,e3): val}."""
        c = [coeffs5[0], coeffs5[1], coeffs5[2], coeffs5[3], coeffs5[4]]  # index 4 is const
        out = {}
        for i in range(5):
            if not c[i]:
                continue
            for j in range(5):
                if not c[j]:
                    continue
                cij = (c[i] * c[j]) % P
                for k in range(5):
                    if not c[k]:
                        continue
                    e = [0, 0, 0, 0]
                    if i < 4: e[i] += 1
                    if j < 4: e[j] += 1
                    if k < 4: e[k] += 1
                    key = tuple(e)
                    out[key] = (out.get(key, 0) + cij * c[k]) % P
        return {k: v for k, v in out.items() if v}

    polys = []
    for m in range(4):
        pm = {}
        for idx in range(7):
            c5 = [bas5[k][idx] for k in range(5)]
            cub = expand_cube_4var(c5)
            wm = W[m][idx]
            for mon, val in cub.items():
                pm[mon] = (pm.get(mon, 0) + wm * val) % P
        polys.append({k: v for k, v in pm.items() if v})

    # Generate all monomials of degree <= D = 9 in 4 vars (715 monomials!), ordered in grevlex!
    D = 9
    mons = []
    for deg in range(D + 1):
        for e0 in range(deg + 1):
            for e1 in range(deg - e0 + 1):
                for e2 in range(deg - e0 - e1 + 1):
                    e3 = deg - e0 - e1 - e2
                    mons.append((e0, e1, e2, e3))
    # Grevlex: larger total degree first; tie-break by SMALLEST last exponent (so highest grevlex first!)
    mons.sort(key=lambda e: (sum(e), -e[3], -e[2], -e[1], -e[0]), reverse=True)
    mon_idx = {m: i for i, m in enumerate(mons)}
    n_cols = len(mons)
    assert n_cols == 715

    # Build sparse Macaulay matrix: multiply each f_m (deg 3) by all monomials of deg <= D - 3 = 6!
    rows = []
    for deg in range(D - 3 + 1):
        for e0 in range(deg + 1):
            for e1 in range(deg - e0 + 1):
                for e2 in range(deg - e0 - e1 + 1):
                    e3 = deg - e0 - e1 - e2
                    for pm in polys:
                        row = {}
                        for (m0, m1, m2, m3), val in pm.items():
                            c = mon_idx[(m0 + e0, m1 + e1, m2 + e2, m3 + e3)]
                            row[c] = val
                        rows.append(row)
    print(f"  Built Macaulay matrix: {len(rows)} rows x {n_cols} cols (D={D}) in {time.perf_counter()-t0:.3f}s")

    # Sparse Gaussian elimination over F_p (exact!)
    pivots: dict[int, dict[int, int]] = {}
    for row in rows:
        while row:
            lead = min(row.keys())
            if lead in pivots:
                prow = pivots[lead]
                f = row[lead]
                for col, pval in prow.items():
                    nv = (row.get(col, 0) - f * pval) % P
                    if nv:
                        row[col] = nv
                    elif col in row:
                        del row[col]
            else:
                inv_l = inv(row[lead])
                pivots[lead] = {col: (val * inv_l) % P for col, val in row.items()}
                break

    # Back-substitute pivots so every pivot row expresses its leading monomial strictly in terms of non-pivot (standard) monomials!
    std_cols = [c for c in range(n_cols) if c not in pivots]
    print(f"  Exact rank = {len(pivots)} / {n_cols} -> quotient basis dim = {len(std_cols)} (expected Bézout = 3^4 = 81!) in {time.perf_counter()-t0:.3f}s")
    assert len(std_cols) == 81, f"Expected 81 standard monomials, got {len(std_cols)}"

    # Reduce every pivot row completely to std_cols (from largest pivot index down to 0)
    piv_keys_desc = sorted(pivots.keys(), reverse=True)
    red: dict[int, dict[int, int]] = {}
    for pk in piv_keys_desc:
        row = dict(pivots[pk])
        del row[pk]
        out = {}
        for col, val in row.items():
            if col in red:
                for sc, sval in red[col].items():
                    out[sc] = (out.get(sc, 0) - val * sval) % P
            else:
                out[col] = (out.get(col, 0) - val) % P
        red[pk] = {k: v for k, v in out.items() if v}

    # Build 81x81 multiplication matrix M_{x3} on the quotient basis!
    std_pos = {c: i for i, c in enumerate(std_cols)}
    B_dim = len(std_cols)
    Mx = [[0] * B_dim for _ in range(B_dim)]
    for j, col in enumerate(std_cols):
        e0, e1, e2, e3 = mons[col]
        tgt_mon = (e0, e1, e2, e3 + 1)
        tc = mon_idx[tgt_mon]
        if tc in std_pos:
            Mx[std_pos[tc]][j] = 1
        else:
            for sc, sval in red[tc].items():
                Mx[std_pos[sc]][j] = sval

    # Compute exact minimal/characteristic polynomial of Mx via Krylov / Wiedemann sequence on a random vector!
    # Or direct Krylov basis of a single vector v0 -> finds exact degree-81 polynomial in milliseconds!
    v = [1 if i == 0 else ((i * 37 + 13) % P) for i in range(B_dim)]
    # Compute v, Mx*v, Mx^2*v, ..., Mx^81*v and find linear dependence!
    seq = [v]
    for _ in range(B_dim):
        prev = seq[-1]
        nxt = [sum(Mx[r][c] * prev[c] for c in range(B_dim)) % P for r in range(B_dim)]
        seq.append(nxt)
    # Solve sum_{k=0}^{80} c_k seq[k] = -seq[81]
    A_k = [[seq[k][r] for k in range(B_dim)] for r in range(B_dim)]
    rhs_k = [(-seq[B_dim][r]) % P for r in range(B_dim)]
    sol_k = rref_solve(A_k, rhs_k)
    assert sol_k is not None
    charpoly = sol_k[0] + [1]
    x3_roots = poly_roots_fp(charpoly)
    print(f"  Multiplication-matrix charpoly deg={len(charpoly)-1} -> found {len(x3_roots)} F_p roots of x3 in {time.perf_counter()-t0:.3f}s!")
    # Recover eigenvectors for x3_roots to get exact (x0, x1, x2, x3)!
    # Note: the column vector [1, x0, x1, x2, x3, ...] is a LEFT eigenvector of Mx (since Mx^T * eval_vec = x3 * eval_vec)!
    idx_1 = std_pos[mon_idx[(0, 0, 0, 0)]]
    idx_x0 = std_pos[mon_idx[(1, 0, 0, 0)]]
    idx_x1 = std_pos[mon_idx[(0, 1, 0, 0)]]
    idx_x2 = std_pos[mon_idx[(0, 0, 1, 0)]]
    idx_x3 = std_pos[mon_idx[(0, 0, 0, 1)]]
    verified = 0
    for lam in x3_roots:
        # Solve (Mx^T - lam * I) * ev = 0!
        M_eig = [[(Mx[c][r] - (lam if r == c else 0)) % P for c in range(B_dim)] for r in range(B_dim)]
        _, ebas = rref_solve(M_eig, [0] * B_dim)
        if len(ebas) == 1 and ebas[0][idx_1] != 0:
            ev = ebas[0]
            sc = inv(ev[idx_1])
            x0 = (ev[idx_x0] * sc) % P
            x1 = (ev[idx_x1] * sc) % P
            x2 = (ev[idx_x2] * sc) % P
            x3 = (ev[idx_x3] * sc) % P
            assert x3 == lam
            # Reconstruct d and verify ALL 4 partial-round bypasses AND x0=x1=0!
            d = [0] * 16
            for k, j in enumerate(J1):
                d[j] = (bas5[4][k] + x0 * bas5[0][k] + x1 * bas5[1][k] + x2 * bas5[2][k] + x3 * bas5[3][k]) % P
            assert sum(Minv[0][i] * d[i] for i in range(16)) % P == 0
            assert sum(Minv[1][i] * d[i] for i in range(16)) % P == 0
            v_ray = mat_mul_vec(M, [pow(u, 3, P) for u in d])
            for m in range(4):
                assert sum(B_v[m][i] * v_ray[i] for i in range(16)) % P == 0
            verified += 1
    print(f"  EXACT VERIFIED r_b=4 RF=4 Zero-Test rays on J1=[0..6]: {verified} rays found & verified in {time.perf_counter()-t0:.3f}s!!")
    assert verified >= 1


if __name__ == "__main__":
    test_sparse_pr_bitexact()
    check_modeb_plus_K_formula()
    check_macaulay_4var_demo()
