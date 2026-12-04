#!/usr/bin/env python3
"""Verify exact degree formulas for:
  1. RF=6 CICO-1 Level-3.5 (D = 2 * 3^RP) and Chained-Deg1 Level-4 (D = 3^RP)
  2. RF=6 Zero-Test Mode-B vs Mode-B+B_{0,3}=0 (checking leading-coeff inflation & true affine roots!)
  3. RF=4 Zero-Test symmetric (4,4) and asymmetric (5,3) bypass degrees
  4. RF=4 CICO-1 r_b=7 (6 pairs + 3 unpaired) across splits
"""

from __future__ import annotations

import sys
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
    poly_gcd,
    poly_res_scalar,
    poly_roots_fp,
    poly_trim,
    pr_bypass_rows,
    rref_solve,
)
from poseidon_koalabear_ref import PoseidonParameters, PoseidonReference, cauchy_mds

M = cauchy_mds(16, P)
Minv = mat_inv(M)


def check_level35_and_level4_cico1():
    print("=== CHECK 1: RF=6 CICO-1 Level-3.5 (D = 2 * 3^RP) & Chained Level-4 (D = 3^RP) ===")
    B = pr_bypass_rows(M, 4)

    # Construct exact v satisfying B[0..2] * v^3 = 0 (unconstrained v first to verify exact degree law from S^(2)!)
    # Fix v[3..15], solve 3 cubics? Easier: use our ALREADY-VERIFIED universal Level-3 ray from 4 pairs!
    alpha = Minv[15]
    pairs = [(0, 2), (1, 3), (4, 6), (5, 7)]
    Vcols, rats = [], []
    for pi, qi in pairs:
        rat = (-alpha[pi] * inv(alpha[qi])) % P
        rats.append(rat)
        Vcols.append([(M[r][pi] + pow(rat, 3, P) * M[r][qi]) % P for r in range(16)])

    def eval_d(y0, y1, y2):
        v = [(y0 * Vcols[0][i] + y1 * Vcols[1][i] + y2 * Vcols[2][i] + Vcols[3][i]) % P for i in range(16)]
        v3 = [pow(x, 3, P) for x in v]
        return tuple(sum(B[k][i] * v3[i] for i in range(16)) % P for k in range(3))

    Ny, Nx, Nz = 8, 16, 128
    wz, wx, wy = pow(G, (P - 1) // Nz, P), pow(G, (P - 1) // Nx, P), pow(G, (P - 1) // Ny, P)
    U = []
    for iz in range(Nz):
        z = pow(wz, iz, P)
        r01, r02 = [], []
        for ix in range(Nx):
            x = pow(wx, ix, P)
            p0, p1, p2 = [], [], []
            for iy in range(Ny):
                a, b_, c = eval_d(x, pow(wy, iy, P), z)
                p0.append(a); p1.append(b_); p2.append(c)
            ntt_inplace(p0, True); ntt_inplace(p1, True); ntt_inplace(p2, True)
            r01.append(poly_res_scalar(p0, p1)); r02.append(poly_res_scalar(p0, p2))
        ntt_inplace(r01, True); ntt_inplace(r02, True)
        U.append(poly_res_scalar(r01, r02))
    ntt_inplace(U, True)
    z0 = poly_roots_fp(poly_trim(U))[0]
    sol = None
    r01, r02 = [], []
    for ix in range(Nx):
        x = pow(wx, ix, P)
        p0, p1, p2 = [], [], []
        for iy in range(Ny):
            a, b_, c = eval_d(x, pow(wy, iy, P), z0)
            p0.append(a); p1.append(b_); p2.append(c)
        ntt_inplace(p0, True); ntt_inplace(p1, True); ntt_inplace(p2, True)
        r01.append(poly_res_scalar(p0, p1)); r02.append(poly_res_scalar(p0, p2))
    ntt_inplace(r01, True); ntt_inplace(r02, True)
    for x0 in poly_roots_fp(poly_gcd(r01, r02)):
        p0, p1, p2 = [], [], []
        for iy in range(Ny):
            a, b_, c = eval_d(x0, pow(wy, iy, P), z0)
            p0.append(a); p1.append(b_); p2.append(c)
        ntt_inplace(p0, True); ntt_inplace(p1, True); ntt_inplace(p2, True)
        for y0 in poly_roots_fp(poly_gcd(poly_gcd(p0, p1), p2)):
            if eval_d(x0, y0, z0) == (0, 0, 0):
                sol = (x0, y0, z0)
                break
        if sol:
            break
    x0, y0, z0 = sol
    v = [(x0 * Vcols[0][i] + y0 * Vcols[1][i] + z0 * Vcols[2][i] + Vcols[3][i]) % P for i in range(16)]
    v3 = [pow(x, 3, P) for x in v]

    # Target for gamma_1 (coeff of tau in S^(5)_0) so that tau^3 coeff of S^(6)_0 vanishes:
    # M[0][0] * gamma_1^3 + B[3] * v^3 == 0!
    b3_v3 = sum(B[3][i] * v3[i] for i in range(16)) % P
    gamma1_tgt = cbrt((-b3_v3 * inv(M[0][0])) % P)
    # Remember gamma_1 = 3 * sum B[2][i] * v[i] * b[i]^2!
    w1_2_tgt = (gamma1_tgt * inv(3)) % P

    # Solve b in the 13D nullspace of W2[0..2] (linear eqs in b):
    W2 = [[(B[k][i] * v[i] * v[i]) % P for i in range(16)] for k in range(4)]
    W1 = [[(B[k][i] * v[i]) % P for i in range(16)] for k in range(3)]
    _, bas13 = rref_solve(W2[:3], [0, 0, 0])
    assert len(bas13) == 13

    # Fix a random base point in bas13[3..12] and solve 3 QUADRATICS in (x, y, z) for Level-3.5!
    b_fix = [sum((k + 7) * bas13[k][i] for k in range(3, 13)) % P for i in range(16)]

    def eval_l35(x, y, z):
        b = [(b_fix[i] + x * bas13[0][i] + y * bas13[1][i] + z * bas13[2][i]) % P for i in range(16)]
        b2 = [(u * u) % P for u in b]
        return (
            sum(W1[0][i] * b2[i] for i in range(16)) % P,
            sum(W1[1][i] * b2[i] for i in range(16)) % P,
            (sum(W1[2][i] * b2[i] for i in range(16)) - w1_2_tgt) % P,
        )

    # 3 quadratics: Ny=4, Nx=8, Nz=32!
    Ny, Nx, Nz = 4, 8, 32
    wz, wx, wy = pow(G, (P - 1) // Nz, P), pow(G, (P - 1) // Nx, P), pow(G, (P - 1) // Ny, P)
    sol_b = None
    for shift in range(1, 10):
        b_fix = [sum((k + 7 * shift) * bas13[k][i] for k in range(3, 13)) % P for i in range(16)]
        U = []
        for iz in range(Nz):
            z = pow(wz, iz, P)
            r01, r02 = [], []
            for ix in range(Nx):
                x = pow(wx, ix, P)
                p0, p1, p2 = [], [], []
                for iy in range(Ny):
                    a, b_, c = eval_l35(x, pow(wy, iy, P), z)
                    p0.append(a); p1.append(b_); p2.append(c)
                ntt_inplace(p0, True); ntt_inplace(p1, True); ntt_inplace(p2, True)
                r01.append(poly_res_scalar(p0, p1)); r02.append(poly_res_scalar(p0, p2))
            ntt_inplace(r01, True); ntt_inplace(r02, True)
            U.append(poly_res_scalar(r01, r02))
        ntt_inplace(U, True)
        Up = poly_trim(U)
        for zr in poly_roots_fp(Up):
            r01, r02 = [], []
            for ix in range(Nx):
                x = pow(wx, ix, P)
                p0, p1, p2 = [], [], []
                for iy in range(Ny):
                    a, b_, c = eval_l35(x, pow(wy, iy, P), zr)
                    p0.append(a); p1.append(b_); p2.append(c)
                ntt_inplace(p0, True); ntt_inplace(p1, True); ntt_inplace(p2, True)
                r01.append(poly_res_scalar(p0, p1)); r02.append(poly_res_scalar(p0, p2))
            ntt_inplace(r01, True); ntt_inplace(r02, True)
            for xr in poly_roots_fp(poly_gcd(r01, r02)):
                p0, p1, p2 = [], [], []
                for iy in range(Ny):
                    a, b_, c = eval_l35(xr, pow(wy, iy, P), zr)
                    p0.append(a); p1.append(b_); p2.append(c)
                ntt_inplace(p0, True); ntt_inplace(p1, True); ntt_inplace(p2, True)
                for yr in poly_roots_fp(poly_gcd(poly_gcd(p0, p1), p2)):
                    if eval_l35(xr, yr, zr) == (0, 0, 0):
                        sol_b = [(b_fix[i] + xr * bas13[0][i] + yr * bas13[1][i] + zr * bas13[2][i]) % P for i in range(16)]
                        break
                if sol_b:
                    break
            if sol_b:
                break
        if sol_b:
            print(f"  Solved 3-quadratic Level-3.5 b (deg(U)={len(Up)-1}, shift={shift})!")
            break
    assert sol_b is not None

    for rp in [4, 5]:
        eng = PoseidonReference(PoseidonParameters(P, 3, 16, 6, rp))
        s2c = [(sol_b[i] - eng.round_constants[2][i]) % P for i in range(16)]
        # Verify degrees of S^(3)_0, S^(4)_0, S^(5)_0, S^(6)_0!
        def trace_lanes(tau):
            st = [(s2c[i] + tau * v[i]) % P for i in range(16)]
            s3 = eng._full_round(st, eng.round_constants[2])
            s4 = eng._partial_round(s3, eng.round_constants[3])
            s5 = eng._partial_round(s4, eng.round_constants[4])
            s6 = eng._partial_round(s5, eng.round_constants[5])
            return s3[0], s4[0], s5[0], s6[0]

        ds = [interp_deg_1d(lambda t, idx=idx: trace_lanes(t)[idx], 16)[0] for idx in range(4)]
        N_check = 512 if rp == 4 else 1024
        deg_pi0, _ = interp_deg_1d(lambda t: perm_from(eng, 2, [(s2c[i] + t * v[i]) % P for i in range(16)])[0], N_check)
        print(
            f"  [RF=6, RP={rp}] Level-3.5 lane-0 degs (S3,S4,S5,S6)={ds} | "
            f"MEASURED deg(Pi_0) = {deg_pi0} (expected 2*3^RP = {2 * 3**rp}; Level-3={3**(rp+1)}, N8-C Level-2={3**(rp+2)})!"
        )
        assert deg_pi0 == 2 * (3 ** rp)


def check_modeb_infinity_roots():
    print("\n=== CHECK 2: RF=6 Zero-Test Mode-B vs Mode-B+B_{0,3}=0 Exact Analysis ===")
    eng2 = PoseidonReference(PoseidonParameters(P, 3, 16, 6, 2))
    # Build clean generic Mode-B (v1, v2)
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
            a, b_ = eval_v2(xr, pow(wy, iy, P))
            f0.append(a); f1.append(b_)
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

    # 1. Generic Mode-B b (check why earlier printed deg -1!)
    b_mb = [sum((k * k + 3 * k + 1) * bas[k][i] for k in range(len(bas))) % P for i in range(16)]
    s2c_mb = [(b_mb[i] - eng2.round_constants[2][i]) % P for i in range(16)]

    # 2. Mode-B + B_{0,3} = 0
    mv2_3 = mat_mul_vec(M, [pow(x, 3, P) for x in v2])
    tgt = cbrt((-sum(M[0][k] * mv2_3[k] for k in range(1, 16)) * inv(M[0][0])) % P)
    s2c_b03 = None
    for sh in range(1, 60):
        b0 = [sum(((k + sh) * (k + 2) + sh * 3) * bas[k][i] for k in range(1, len(bas))) % P for i in range(16)]
        b1 = bas[sh % len(bas)]
        _, pt = interp_deg_1d(lambda t: (3 * sum(M[0][i] * v2[i] * pow(b0[i] + t * b1[i], 2, P) for i in range(16)) - tgt) % P, 4)
        rt = poly_roots_fp(pt)
        if rt:
            b = [(b0[i] + rt[0] * b1[i]) % P for i in range(16)]
            s2c_b03 = [(b[i] - eng2.round_constants[2][i]) % P for i in range(16)]
            break
    assert s2c_b03 is not None

    for label, s2c in [("Mode-B generic", s2c_mb), ("Mode-B + B_{0,3}=0", s2c_b03)]:
        def eval_1fr(t1, t2):
            st = [(s2c[i] + t1 * v1[i] + t2 * v2[i]) % P for i in range(16)]
            st = eng2._full_round(st, eng2.round_constants[2])
            st = eng2._partial_round(st, eng2.round_constants[3])
            st = eng2._partial_round(st, eng2.round_constants[4])
            st = eng2._full_round(st, eng2.round_constants[5])
            return st[0], st[1]

        # Check degree of leading coeff lc_{t2}(f0)(t1) and lc_{t2}(f1)(t1)!
        Ny, Nx = 64, 512
        wx, wy = pow(G, (P - 1) // Nx, P), pow(G, (P - 1) // Ny, P)
        lc0_vals, lc1_vals, R_vals = [], [], []
        dy = 0
        for ix in range(Nx):
            x = pow(wx, ix, P)
            f0, f1 = [], []
            for iy in range(Ny):
                u, w = eval_1fr(x, pow(wy, iy, P))
                f0.append(u); f1.append(w)
            ntt_inplace(f0, True); ntt_inplace(f1, True)
            p0, p1 = poly_trim(f0), poly_trim(f1)
            if ix == 0:
                dy = len(p0) - 1
            lc0_vals.append(p0[dy] if len(p0) > dy else 0)
            lc1_vals.append(p1[dy] if len(p1) > dy else 0)
            R_vals.append(poly_res_scalar(p0, p1))
        ntt_inplace(lc0_vals, True); ntt_inplace(lc1_vals, True); ntt_inplace(R_vals, True)
        p_lc0, p_lc1, p_R = poly_trim(lc0_vals), poly_trim(lc1_vals), poly_trim(R_vals)
        g_lc = poly_gcd(p_lc0, p_lc1)
        g_R_lc = poly_gcd(p_R, p_lc0)
        print(
            f"  [{label:20s}] d_2={dy}, D_Res={len(p_R)-1} | "
            f"deg(lc0(t1))={len(p_lc0)-1}, deg(lc1(t1))={len(p_lc1)-1}, "
            f"deg(gcd(lc0,lc1))={len(g_lc)-1}, deg(gcd(Res, lc0))={len(g_R_lc)-1}"
        )


def check_rf4_zerotest_asymmetric():
    print("\n=== CHECK 3: RF=4 Zero-Test Asymmetric (5,3) vs Symmetric (4,4) Bypass ===")
    # Check exact (d_2, D_Res) on RF=4, RP=6 with:
    #   - N8-C baseline (3, 3): r_b1 = 3, r_b2 = 3
    #   - Asymmetric (5, 3): r_b1 = 5, r_b2 = 3
    #   - Symmetric (4, 4): r_b1 = 4, r_b2 = 4
    B_v = [[1] + [0] * 15]
    for _ in range(6):
        prev = B_v[-1]
        nxt_m = [sum(prev[r] * M[r][c] for r in range(16)) % P for c in range(16)]
        B_v.append([0] + nxt_m[1:])

    eng = PoseidonReference(PoseidonParameters(P, 3, 16, 4, 5))
    s2c = [i * 13 + 5 for i in range(16)]

    for rb1, rb2 in [(3, 3), (4, 3), (5, 3), (4, 4)]:
        _, bas1 = rref_solve(B_v[:rb1], [0] * rb1)
        _, bas2 = rref_solve(B_v[:rb2], [0] * rb2)
        v1 = [sum((k + 2) * bas1[k][i] for k in range(len(bas1))) % P for i in range(16)]
        v2 = [sum((k * 3 + 5) * bas2[k][i] for k in range(len(bas2))) % P for i in range(16)]

        def fn2(t1, t2):
            st = [(s2c[i] + t1 * v1[i] + t2 * v2[i]) % P for i in range(16)]
            out = perm_from(eng, 2, st)
            return out[0], out[1]

        dy, dr, _ = interp_2d_res_deg(fn2, 128, 1024)
        print(f"  [RF=4, RP=5] bypass=({rb1},{rb2}): d_2 = {dy}, D_Res = {dr}")


def check_rf4_cico1_rb7():
    print("\n=== CHECK 4: RF=4 CICO-1 r_b=7 (6 pairs + 3 unpaired) Permutation Search ===")
    alpha = Minv[15]
    B_v = [[1] + [0] * 15]
    for _ in range(8):
        prev = B_v[-1]
        nxt_m = [sum(prev[r] * M[r][c] for r in range(16)) % P for c in range(16)]
        B_v.append([0] + nxt_m[1:])

    for shift in range(15):
        perm = [(i + shift) % 15 for i in range(15)]
        pairs6 = [(perm[2 * k], perm[2 * k + 1]) for k in range(6)]
        unp = [perm[12], perm[13], perm[14]]
        V6 = []
        for pi, qi in pairs6:
            rat = (-alpha[pi] * inv(alpha[qi])) % P
            V6.append([(M[r][pi] + pow(rat, 3, P) * M[r][qi]) % P for r in range(16)])
        M6 = [[sum(B_v[k][i] * V6[c][i] for i in range(16)) % P for c in range(6)] for k in range(6)]
        M6inv = mat_inv(M6)

        def eval_r7(s):
            d0, d1 = 1, s
            d2 = (-(alpha[unp[0]] * d0 + alpha[unp[1]] * d1) * inv(alpha[unp[2]])) % P
            c0, c1, c2 = 1, pow(d1, 3, P), pow(d2, 3, P)
            vu = [(c0 * M[r][unp[0]] + c1 * M[r][unp[1]] + c2 * M[r][unp[2]]) % P for r in range(16)]
            rv = [(-sum(B_v[k][i] * vu[i] for i in range(16))) % P for k in range(6)]
            yv = mat_mul_vec(M6inv, rv)
            v = [(vu[i] + sum(yv[c] * V6[c][i] for c in range(6))) % P for i in range(16)]
            return sum(B_v[6][i] * v[i] for i in range(16)) % P

        _, ps = interp_deg_1d(eval_r7, 8)
        rs = poly_roots_fp(ps)
        if rs:
            s0 = rs[0]
            d0, d1 = 1, s0
            d2 = (-(alpha[unp[0]] * d0 + alpha[unp[1]] * d1) * inv(alpha[unp[2]])) % P
            c0, c1, c2 = 1, pow(d1, 3, P), pow(d2, 3, P)
            vu = [(c0 * M[r][unp[0]] + c1 * M[r][unp[1]] + c2 * M[r][unp[2]]) % P for r in range(16)]
            rv = [(-sum(B_v[k][i] * vu[i] for i in range(16))) % P for k in range(6)]
            yv = mat_mul_vec(M6inv, rv)
            v7 = [(vu[i] + sum(yv[c] * V6[c][i] for c in range(6))) % P for i in range(16)]
            eng = PoseidonReference(PoseidonParameters(P, 3, 16, 4, 10))
            u15 = pow(eng.round_constants[0][15], 3, P)
            rhs15 = (u15 + sum(alpha[i] * eng.round_constants[1][i] for i in range(16))) % P
            a7 = [0] * 16; a7[15] = (rhs15 * inv(alpha[15])) % P
            s2c = mat_mul_vec(M, [pow(x, 3, P) for x in a7])
            deg7, _ = interp_deg_1d(lambda t: perm_from(eng, 2, [(s2c[i] + t * v7[i]) % P for i in range(16)])[0], 512)
            print(f"  [RF=4, RP=10] r_b=7 FOUND at shift={shift}! MEASURED deg(Pi_0) = {deg7} (expected 3^(2+10-7) = 243; N8-C was 19683 — 81x drop!)")
            assert deg7 == 243
            return


if __name__ == "__main__":
    check_level35_and_level4_cico1()
    check_modeb_infinity_roots()
    check_rf4_zerotest_asymmetric()
    check_rf4_cico1_rb7()
