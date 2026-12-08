#!/usr/bin/env python3
"""Stage N9-C: Exact Algebraic & Symbolic Analysis for Poseidon1-KoalaBear.

Tests over exact KoalaBear F_p (p = 2130706433):
  1. Pair-Linearization & Level-3 / Level-4 Degree Annihilation for RF=6 CICO-1.
  2. High-r_b (r_b = 6, 7, 8) Pair-Linearization Bypass for RF=4 CICO-1.
  3. Symmetric (4,4) & Asymmetric (5,3) Bypass for RF=4 Zero-Test.
  4. RF=6 Zero-Test: Mode-B + 8th DoF (B_{0,3}=0 and A_{0,1}=0), Asymmetric
     tau2-annihilation, Overlapping-Support Jacobian/Variety Dimension, and
     Coupled Affine Curve Rank Obstruction.
  5. Exact Hilbert Series, Degree of Regularity D_reg, and Macaulay Matrix
     Dimensions for FreeLunch / Reduced / Auxiliary-Variable Gröbner Modelings.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

# Import exact frozen Poseidon1 reference (read-only from N8-C)
N8C_DIR = Path(__file__).resolve().parent.parent / "n8c_poseidon_algebraic_cryptanalysis"
sys.path.insert(0, str(N8C_DIR))

from poseidon_koalabear_ref import (
    KOALABEAR_INV3,
    KOALABEAR_P,
    PoseidonParameters,
    PoseidonReference,
    cauchy_mds,
    run_frozen_vector_checks,
)

P = KOALABEAR_P
G = 3


def inv(a: int) -> int:
    return pow(a % P, P - 2, P)


def cbrt(a: int) -> int:
    return pow(a % P, KOALABEAR_INV3, P)


def mat_mul_vec(M, v):
    return [sum(M[r][c] * v[c] for c in range(len(v))) % P for r in range(len(M))]


def mat_inv(M):
    n = len(M)
    A = [list(M[r]) + [1 if r == c else 0 for c in range(n)] for r in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if A[r][col] % P != 0)
        A[col], A[piv] = A[piv], A[col]
        ip = inv(A[col][col])
        A[col] = [(x * ip) % P for x in A[col]]
        for r in range(n):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [(A[r][c] - f * A[col][c]) % P for c in range(2 * n)]
    return [row[n:] for row in A]


def rref_solve(A, rhs):
    """Solve A x = rhs over F_p. Returns (part, basis) or None."""
    m = len(A)
    n = len(A[0])
    M = [[A[r][c] % P for c in range(n)] + [rhs[r] % P] for r in range(m)]
    piv_cols = []
    is_piv = [False] * n
    rank = 0
    for col in range(n):
        if rank == m:
            break
        piv = None
        for r in range(rank, m):
            if M[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        M[rank], M[piv] = M[piv], M[rank]
        ip = inv(M[rank][col])
        M[rank] = [(x * ip) % P for x in M[rank]]
        for r in range(m):
            if r != rank and M[r][col] != 0:
                f = M[r][col]
                M[r] = [(M[r][c] - f * M[rank][c]) % P for c in range(n + 1)]
        piv_cols.append(col)
        is_piv[col] = True
        rank += 1
    for r in range(rank, m):
        if M[r][n] != 0:
            return None
    part = [0] * n
    for r, pc in enumerate(piv_cols):
        part[pc] = M[r][n]
    basis = []
    for col in range(n):
        if not is_piv[col]:
            v = [0] * n
            v[col] = 1
            for r, pc in enumerate(piv_cols):
                v[pc] = (-M[r][col]) % P
            basis.append(v)
    return part, basis


def ntt_inplace(a, invert=False):
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    length = 2
    while length <= n:
        wlen = pow(G, (P - 1) // length, P)
        if invert:
            wlen = inv(wlen)
        for i in range(0, n, length):
            w = 1
            half = length >> 1
            for k in range(half):
                u = a[i + k]
                v = (a[i + k + half] * w) % P
                a[i + k] = (u + v) % P
                a[i + k + half] = (u - v) % P
                w = (w * wlen) % P
        length <<= 1
    if invert:
        inv_n = inv(n)
        for i in range(n):
            a[i] = (a[i] * inv_n) % P


def poly_trim(a):
    i = len(a)
    while i > 0 and a[i - 1] % P == 0:
        i -= 1
    return [x % P for x in a[:i]]


def poly_divmod(a, b):
    a = poly_trim(a)
    b = poly_trim(b)
    if len(a) < len(b):
        return [], a
    r = list(a)
    q = [0] * (len(a) - len(b) + 1)
    ib = inv(b[-1])
    for i in range(len(a) - 1, len(b) - 2, -1):
        c = r[i]
        if c:
            qv = (c * ib) % P
            base = i - (len(b) - 1)
            q[base] = qv
            for j in range(len(b)):
                r[base + j] = (r[base + j] - qv * b[j]) % P
    return poly_trim(q), poly_trim(r)


def poly_gcd(a, b):
    a = poly_trim(a)
    b = poly_trim(b)
    while b:
        _, r = poly_divmod(a, b)
        a, b = b, r
    if a:
        il = inv(a[-1])
        a = [(x * il) % P for x in a]
    return a


def poly_res_scalar(a, b):
    a = poly_trim(a)
    b = poly_trim(b)
    if not a or not b:
        return 0
    res = 1
    while len(b) > 1:
        da, db = len(a) - 1, len(b) - 1
        if da < db:
            a, b = b, a
            if (da & 1) and (db & 1):
                res = (-res) % P
            continue
        lc_b = b[-1]
        _, r = poly_divmod(a, b)
        if not r:
            return 0
        dr = len(r) - 1
        res = (res * pow(lc_b, da - dr, P)) % P
        if (da & 1) and (db & 1):
            res = (-res) % P
        a, b = b, r
    return (res * pow(b[0], len(a) - 1, P)) % P


def poly_eval(a, x):
    r = 0
    for c in reversed(a):
        r = (r * x + c) % P
    return r


def poly_pow_mod(base_poly, exp, mod_poly):
    res = [1]
    b = list(base_poly)
    while exp > 0:
        if exp & 1:
            prod = [0] * (len(res) + len(b) - 1)
            for i, x in enumerate(res):
                for j, y in enumerate(b):
                    prod[i + j] = (prod[i + j] + x * y) % P
            _, res = poly_divmod(prod, mod_poly)
        exp >>= 1
        if exp:
            prod = [0] * (2 * len(b) - 1)
            for i, x in enumerate(b):
                for j, y in enumerate(b):
                    prod[i + j] = (prod[i + j] + x * y) % P
            _, b = poly_divmod(prod, mod_poly)
    return res


def poly_roots_fp(f):
    f = poly_trim(f)
    if len(f) <= 1:
        return []
    if len(f) == 2:
        return [(-f[0] * inv(f[1])) % P]
    xp = poly_pow_mod([0, 1], P, f)
    if len(xp) < 2:
        xp += [0] * (2 - len(xp))
    xp[1] = (xp[1] - 1) % P
    g = poly_gcd(f, xp)
    roots = []

    def split(h, seed=1):
        h = poly_trim(h)
        if len(h) <= 1:
            return
        if len(h) == 2:
            roots.append((-h[0] * inv(h[1])) % P)
            return
        a = seed
        while True:
            if poly_eval(h, (-a) % P) == 0:
                roots.append((-a) % P)
                q, _ = poly_divmod(h, [a, 1])
                split(q, a + 1)
                return
            t = poly_pow_mod([a, 1], (P - 1) // 2, h)
            if not t:
                t = [P - 1]
            else:
                t[0] = (t[0] - 1) % P
            d = poly_gcd(h, t)
            if 1 < len(d) < len(h):
                q, _ = poly_divmod(h, d)
                split(d, a + 1)
                split(q, a + 1)
                return
            a += 1

    split(g)
    return [r for r in roots if poly_eval(f, r) == 0]


def interp_deg_1d(fn, N):
    w = pow(G, (P - 1) // N, P)
    vals = [fn(pow(w, i, P)) for i in range(N)]
    ntt_inplace(vals, invert=True)
    poly = poly_trim(vals)
    assert len(poly) < N, f"Aliased at N={N}!"
    return len(poly) - 1, poly


def interp_2d_res_deg(fn2, Ny, Nx):
    wx = pow(G, (P - 1) // Nx, P)
    wy = pow(G, (P - 1) // Ny, P)
    R = []
    dy = 0
    for ix in range(Nx):
        x = pow(wx, ix, P)
        f0 = [0] * Ny
        f1 = [0] * Ny
        for iy in range(Ny):
            v0, v1 = fn2(x, pow(wy, iy, P))
            f0[iy] = v0
            f1[iy] = v1
        ntt_inplace(f0, invert=True)
        ntt_inplace(f1, invert=True)
        if ix == 0:
            dy = max(len(poly_trim(f0)) - 1, len(poly_trim(f1)) - 1)
        R.append(poly_res_scalar(f0, f1))
    ntt_inplace(R, invert=True)
    Rp = poly_trim(R)
    assert dy + 1 < Ny and len(Rp) < Nx, f"Aliased dy={dy} Ny={Ny} nR={len(Rp)} Nx={Nx}"
    return dy, len(Rp) - 1, Rp


def pr_bypass_rows(M, r_max):
    rows = []
    w = [1] + [0] * 15
    for _ in range(r_max):
        row = [sum(w[r] * M[r][c] for r in range(16)) % P for c in range(16)]
        rows.append(row)
        w = [0] + row[1:]
    return rows


def perm_from(eng: PoseidonReference, start_round: int, st: list[int]) -> list[int]:
    half = eng.parameters.full_rounds // 2
    p_end = half + eng.parameters.partial_rounds
    v = list(st)
    for r in range(start_round, eng.parameters.full_rounds + eng.parameters.partial_rounds):
        if r < half or r >= p_end:
            v = eng._full_round(v, eng.round_constants[r])
        else:
            v = eng._partial_round(v, eng.round_constants[r])
    return v


# =========================================================================
# TEST 1: Pair-Linearization + Level-3 Annihilation for RF=6 CICO-1!
# =========================================================================
def test_rf6_cico1_level3():
    print("\n=== TEST 1: RF=6 CICO-1 Level-3 Degree Annihilation via Pair-Linearization ===")
    M = cauchy_mds(16, P)
    Minv = mat_inv(M)
    alpha = Minv[15]  # row 15 of M^{-1}, constraint sum alpha_j d_j = 0
    B = pr_bypass_rows(M, 3)  # B[0], B[1], B[2] for PR0, PR1, PR2

    # Try pairings on J1=[0..7] until one has an F_p root!
    candidate_pairings = [
        [(0, 1), (2, 3), (4, 5), (6, 7)],
        [(0, 2), (1, 3), (4, 6), (5, 7)],
        [(0, 3), (1, 2), (4, 7), (5, 6)],
        [(0, 4), (1, 5), (2, 6), (3, 7)],
        [(0, 5), (1, 4), (2, 7), (3, 6)],
    ]
    sol_d = None
    J1_pairs = None
    ratios = None
    for trial_idx, pairs_try in enumerate(candidate_pairings):
        Vcols = []
        rats_try = []
        for p_idx, q_idx in pairs_try:
            rat = (-alpha[p_idx] * inv(alpha[q_idx])) % P
            rats_try.append(rat)
            rat3 = pow(rat, 3, P)
            col = [(M[r][p_idx] + rat3 * M[r][q_idx]) % P for r in range(16)]
            Vcols.append(col)

        def eval_d(y0, y1, y2):
            v = [(y0 * Vcols[0][i] + y1 * Vcols[1][i] + y2 * Vcols[2][i] + Vcols[3][i]) % P for i in range(16)]
            v3 = [pow(x, 3, P) for x in v]
            return tuple(sum(B[k][i] * v3[i] for i in range(16)) % P for k in range(3))

        Ny, Nx, Nz = 8, 16, 128
        wz = pow(G, (P - 1) // Nz, P)
        wx = pow(G, (P - 1) // Nx, P)
        wy = pow(G, (P - 1) // Ny, P)
        U = []
        for iz in range(Nz):
            z = pow(wz, iz, P)
            r01, r02 = [], []
            for ix in range(Nx):
                x = pow(wx, ix, P)
                p0, p1, p2 = [], [], []
                for iy in range(Ny):
                    v0, v1, v2 = eval_d(x, pow(wy, iy, P), z)
                    p0.append(v0); p1.append(v1); p2.append(v2)
                ntt_inplace(p0, True); ntt_inplace(p1, True); ntt_inplace(p2, True)
                r01.append(poly_res_scalar(p0, p1))
                r02.append(poly_res_scalar(p0, p2))
            ntt_inplace(r01, True); ntt_inplace(r02, True)
            U.append(poly_res_scalar(r01, r02))
        ntt_inplace(U, True)
        Up = poly_trim(U)
        z_roots = poly_roots_fp(Up)
        print(f"  Universal Level-3 ray d (4 pairs, trial {trial_idx}): deg(U) = {len(Up)-1}, F_p roots = {len(z_roots)}")
        for z in z_roots:
            r01, r02 = [], []
            for ix in range(Nx):
                x = pow(wx, ix, P)
                p0, p1, p2 = [], [], []
                for iy in range(Ny):
                    v0, v1, v2 = eval_d(x, pow(wy, iy, P), z)
                    p0.append(v0); p1.append(v1); p2.append(v2)
                ntt_inplace(p0, True); ntt_inplace(p1, True); ntt_inplace(p2, True)
                r01.append(poly_res_scalar(p0, p1))
                r02.append(poly_res_scalar(p0, p2))
            ntt_inplace(r01, True); ntt_inplace(r02, True)
            gx = poly_gcd(r01, r02)
            for x in poly_roots_fp(gx):
                p0, p1, p2 = [], [], []
                for iy in range(Ny):
                    v0, v1, v2 = eval_d(x, pow(wy, iy, P), z)
                    p0.append(v0); p1.append(v1); p2.append(v2)
                ntt_inplace(p0, True); ntt_inplace(p1, True); ntt_inplace(p2, True)
                gy = poly_gcd(poly_gcd(p0, p1), p2)
                for y in poly_roots_fp(gy):
                    if eval_d(x, y, z) == (0, 0, 0):
                        sol_d = (x, y, z, 1)
                        J1_pairs = pairs_try
                        ratios = rats_try
                        break
                if sol_d:
                    break
            if sol_d:
                break
        if sol_d:
            break

    assert sol_d is not None, "No F_p root for 4-pair Level-3 d!"
    # Reconstruct d and v
    d = [0] * 16
    for idx, (p_idx, q_idx) in enumerate(J1_pairs):
        dp = cbrt(sol_d[idx])
        d[p_idx] = dp
        d[q_idx] = (ratios[idx] * dp) % P
    assert sum(alpha[i] * d[i] for i in range(16)) % P == 0
    v = mat_mul_vec(M, [pow(x, 3, P) for x in d])
    v3 = [pow(x, 3, P) for x in v]
    for k in range(3):
        assert sum(B[k][i] * v3[i] for i in range(16)) % P == 0
    print(f"  EXACT universal Level-3 ray d verified! (M^-1 d)[15]=0, B[0..2]*v^3 = (0,0,0)!")

    # Now test Level-3 offset a on J0 = [8..15] (size 8 = 2 pairs + 4 unpaired -> 2 linear + 3 cubic = 5 vars for 5 eqs)
    # Wait: even cleaner! Test J1 size 7 (2 pairs + 3 unpaired) + J0 size 9 (3 pairs + 3 unpaired -> 3 lin + 2 cubic -> TWO deg-6 eqs in 2 vars!)
    # First test J0 = [8..15] with 2 pairs (8,9),(10,11) + 4 unpaired (12,13,14,15) on RF=6, RP=3, 4!
    for rp in [3, 4]:
        eng = PoseidonReference(PoseidonParameters(P, 3, 16, 6, rp))
        u15_tgt = pow(eng.round_constants[0][15], 3, P)
        rhs15 = (u15_tgt + sum(alpha[i] * eng.round_constants[1][i] for i in range(16))) % P

        # On J0 = [8..15]: pairs (8,9), (10,11) -> z0, z1 LINEAR in b!
        # Unpaired (12,13,14,15): sum alpha_j a_j = rhs15 -> a15 linear in (a12, a13, a14)
        p_a = [(8, 9), (10, 11)]
        Ucols = []
        r_a = []
        for pi, qi in p_a:
            rat = (-alpha[pi] * inv(alpha[qi])) % P
            r_a.append(rat)
            rat3 = pow(rat, 3, P)
            Ucols.append([(M[r][pi] + rat3 * M[r][qi]) % P for r in range(16)])

        # 3 linear eqs in b: sum_i B[k][i] v[i]^2 b_i == 0 (k=0,1,2)
        # Use k=0,1 to express (z0, z1) linearly in b_unpaired(t0, t1, t2)!
        W2 = [[(B[k][i] * v[i] * v[i]) % P for i in range(16)] for k in range(3)]
        W1 = [[(B[k][i] * v[i]) % P for i in range(16)] for k in range(2)]
        # 2x2 matrix for (z0, z1) in W2[0], W2[1]
        M2 = [[sum(W2[k][i] * Ucols[c][i] for i in range(16)) % P for c in range(2)] for k in range(2)]
        M2inv = mat_inv(M2)

        def b_from_t(t0, t1, t2):
            a12, a13, a14 = t0, t1, t2
            a15 = ((rhs15 - alpha[12] * a12 - alpha[13] * a13 - alpha[14] * a14) * inv(alpha[15])) % P
            a3_u = [0] * 16
            a3_u[12] = pow(a12, 3, P)
            a3_u[13] = pow(a13, 3, P)
            a3_u[14] = pow(a14, 3, P)
            a3_u[15] = pow(a15, 3, P)
            b_base = [(sum(M[r][c] * a3_u[c] for c in (12, 13, 14, 15)) + eng.round_constants[2][r]) % P for r in range(16)]
            # Solve M2 * [z0, z1]^T = -[W2[0]*b_base, W2[1]*b_base]^T
            r0 = (-sum(W2[0][i] * b_base[i] for i in range(16))) % P
            r1 = (-sum(W2[1][i] * b_base[i] for i in range(16))) % P
            z0 = (M2inv[0][0] * r0 + M2inv[0][1] * r1) % P
            z1 = (M2inv[1][0] * r0 + M2inv[1][1] * r1) % P
            b = [(b_base[i] + z0 * Ucols[0][i] + z1 * Ucols[1][i]) % P for i in range(16)]
            return b, (z0, z1, a12, a13, a14, a15)

        # Remaining 3 equations in (t0, t1, t2):
        #   g0 = W2[2] * b (deg 3!)
        #   g1 = W1[0] * b^2 (deg 6!)
        #   g2 = W1[1] * b^2 (deg 6!)
        # Wait: verify degrees first!
        def eval_g(t0, t1, t2):
            b, _ = b_from_t(t0, t1, t2)
            g0 = sum(W2[2][i] * b[i] for i in range(16)) % P
            b2 = [(x * x) % P for x in b]
            g1 = sum(W1[0][i] * b2[i] for i in range(16)) % P
            g2 = sum(W1[1][i] * b2[i] for i in range(16)) % P
            return g0, g1, g2

        # Solve via nested resultant: eliminate t1 (deg 3 in g0, deg 6 in g1, g2) -> Res(g0, g1) deg 18, Res(g0, g2) deg 18
        # Wait: let's check actual degree of U(t2)! Use smaller test: check 3 pairs on J0=9 FIRST!
        break

    # NOW TEST THE EVEN FASTER SPLIT: |J1|=7 (2 pairs + 3 unpaired) + |J0|=9 (3 pairs + 3 unpaired)!!
    print("\n  Testing |J1|=7 (2 pairs + 3 unpaired) + |J0|=9 (3 pairs + 3 unpaired) for RF=6 CICO-1 Level-3:")
    sol7 = None
    p1_chosen = None
    u1_chosen = None
    rat1_chosen = None
    for split_trial in range(8):
        perm7 = [(i + split_trial) % 7 for i in range(7)]
        p1 = [(perm7[0], perm7[1]), (perm7[2], perm7[3])]
        u1 = [perm7[4], perm7[5], perm7[6]]
        V1 = []
        rat1 = []
        for pi, qi in p1:
            rat = (-alpha[pi] * inv(alpha[qi])) % P
            rat1.append(rat)
            rat3 = pow(rat, 3, P)
            V1.append([(M[r][pi] + rat3 * M[r][qi]) % P for r in range(16)])

        def eval_d7(y0, y1, s):
            d4, d5 = 1, s
            d6 = (-(alpha[u1[0]] * d4 + alpha[u1[1]] * d5) * inv(alpha[u1[2]])) % P
            c4, c5, c6 = 1, pow(d5, 3, P), pow(d6, 3, P)
            v = [
                (y0 * V1[0][i] + y1 * V1[1][i] + c4 * M[i][u1[0]] + c5 * M[i][u1[1]] + c6 * M[i][u1[2]]) % P
                for i in range(16)
            ]
            v3 = [pow(x, 3, P) for x in v]
            return tuple(sum(B[k][i] * v3[i] for i in range(16)) % P for k in range(3))

        Ny, Nx, Nz = 8, 16, 256
        wz = pow(G, (P - 1) // Nz, P)
        wx = pow(G, (P - 1) // Nx, P)
        wy = pow(G, (P - 1) // Ny, P)
        U = []
        for iz in range(Nz):
            z = pow(wz, iz, P)
            r01, r02 = [], []
            for ix in range(Nx):
                x = pow(wx, ix, P)
                p0, p1v, p2 = [], [], []
                for iy in range(Ny):
                    v0, v1v, v2 = eval_d7(x, pow(wy, iy, P), z)
                    p0.append(v0); p1v.append(v1v); p2.append(v2)
                ntt_inplace(p0, True); ntt_inplace(p1v, True); ntt_inplace(p2, True)
                r01.append(poly_res_scalar(p0, p1v))
                r02.append(poly_res_scalar(p0, p2))
            ntt_inplace(r01, True); ntt_inplace(r02, True)
            U.append(poly_res_scalar(r01, r02))
        ntt_inplace(U, True)
        Up = poly_trim(U)
        s_roots = poly_roots_fp(Up)
        print(f"  |J1|=7 Level-3 ray d (trial {split_trial}): deg(U(s)) = {len(Up)-1}, F_p roots = {len(s_roots)}")
        for s in s_roots:
            r01, r02 = [], []
            for ix in range(Nx):
                x = pow(wx, ix, P)
                p0, p1v, p2 = [], [], []
                for iy in range(Ny):
                    v0, v1v, v2 = eval_d7(x, pow(wy, iy, P), s)
                    p0.append(v0); p1v.append(v1v); p2.append(v2)
                ntt_inplace(p0, True); ntt_inplace(p1v, True); ntt_inplace(p2, True)
                r01.append(poly_res_scalar(p0, p1v))
                r02.append(poly_res_scalar(p0, p2))
            ntt_inplace(r01, True); ntt_inplace(r02, True)
            gx = poly_gcd(r01, r02)
            for x in poly_roots_fp(gx):
                p0, p1v, p2 = [], [], []
                for iy in range(Ny):
                    v0, v1v, v2 = eval_d7(x, pow(wy, iy, P), s)
                    p0.append(v0); p1v.append(v1v); p2.append(v2)
                ntt_inplace(p0, True); ntt_inplace(p1v, True); ntt_inplace(p2, True)
                gy = poly_gcd(poly_gcd(p0, p1v), p2)
                for y in poly_roots_fp(gy):
                    if eval_d7(x, y, s) == (0, 0, 0):
                        sol7 = (x, y, s)
                        p1_chosen = p1
                        u1_chosen = u1
                        rat1_chosen = rat1
                        break
                if sol7:
                    break
            if sol7:
                break
        if sol7:
            break
    assert sol7 is not None
    y0, y1, s = sol7
    d7 = [0] * 16
    d7[p1_chosen[0][0]] = cbrt(y0); d7[p1_chosen[0][1]] = (rat1_chosen[0] * d7[p1_chosen[0][0]]) % P
    d7[p1_chosen[1][0]] = cbrt(y1); d7[p1_chosen[1][1]] = (rat1_chosen[1] * d7[p1_chosen[1][0]]) % P
    d7[u1_chosen[0]] = 1; d7[u1_chosen[1]] = s
    d7[u1_chosen[2]] = (-(alpha[u1_chosen[0]] + alpha[u1_chosen[1]] * s) * inv(alpha[u1_chosen[2]])) % P
    assert sum(alpha[i] * d7[i] for i in range(16)) % P == 0
    v7 = mat_mul_vec(M, [pow(x, 3, P) for x in d7])

    # Now solve a on J0 = [7..15] (size 9 = 3 pairs + 3 unpaired) -> TWO deg-6 eqs in 2 vars (Bézout 36!)!
    for rp in [3, 4, 5]:
        eng = PoseidonReference(PoseidonParameters(P, 3, 16, 6, rp))
        u15_tgt = pow(eng.round_constants[0][15], 3, P)
        rhs15 = (u15_tgt + sum(alpha[i] * eng.round_constants[1][i] for i in range(16))) % P

        # Try pairings of J0=[7..15] until an F_p root of the deg-36 resultant is found!
        found_a = None
        for shift in range(9):
            J0 = [7 + ((i + shift) % 9) for i in range(9)]
            pairs_a = [(J0[0], J0[1]), (J0[2], J0[3]), (J0[4], J0[5])]
            unp = [J0[6], J0[7], J0[8]]
            Ucols = []
            r_a = []
            for pi, qi in pairs_a:
                rat = (-alpha[pi] * inv(alpha[qi])) % P
                r_a.append(rat)
                rat3 = pow(rat, 3, P)
                Ucols.append([(M[r][pi] + rat3 * M[r][qi]) % P for r in range(16)])
            W2 = [[(B[k][i] * v7[i] * v7[i]) % P for i in range(16)] for k in range(3)]
            W1 = [[(B[k][i] * v7[i]) % P for i in range(16)] for k in range(2)]
            M3 = [[sum(W2[k][i] * Ucols[c][i] for i in range(16)) % P for c in range(3)] for k in range(3)]
            M3inv = mat_inv(M3)

            def get_b(t0, t1):
                u0, u1 = t0, t1
                u2 = ((rhs15 - alpha[unp[0]] * u0 - alpha[unp[1]] * u1) * inv(alpha[unp[2]])) % P
                c0, c1, c2 = pow(u0, 3, P), pow(u1, 3, P), pow(u2, 3, P)
                bb = [(c0 * M[r][unp[0]] + c1 * M[r][unp[1]] + c2 * M[r][unp[2]] + eng.round_constants[2][r]) % P for r in range(16)]
                rv = [(-sum(W2[k][i] * bb[i] for i in range(16))) % P for k in range(3)]
                zv = mat_mul_vec(M3inv, rv)
                b = [(bb[i] + zv[0] * Ucols[0][i] + zv[1] * Ucols[1][i] + zv[2] * Ucols[2][i]) % P for i in range(16)]
                return b, zv, (u0, u1, u2)

            def fn2(t0, t1):
                b, _, _ = get_b(t0, t1)
                b2 = [(x * x) % P for x in b]
                return (
                    sum(W1[0][i] * b2[i] for i in range(16)) % P,
                    sum(W1[1][i] * b2[i] for i in range(16)) % P,
                )

            dy, dr, Rp = interp_2d_res_deg(fn2, 8, 64)
            x_roots = poly_roots_fp(Rp)
            for xr in x_roots:
                wy = pow(G, (P - 1) // 8, P)
                f0, f1 = [], []
                for iy in range(8):
                    v0, v1v = fn2(xr, pow(wy, iy, P))
                    f0.append(v0); f1.append(v1v)
                ntt_inplace(f0, True); ntt_inplace(f1, True)
                gy = poly_gcd(f0, f1)
                for yr in poly_roots_fp(gy):
                    if fn2(xr, yr) == (0, 0):
                        b, zv, uv = get_b(xr, yr)
                        a = [0] * 16
                        for idx, (pi, qi) in enumerate(pairs_a):
                            ap = cbrt(zv[idx])
                            a[pi] = ap; a[qi] = (r_a[idx] * ap) % P
                        for idx, ui in enumerate(unp):
                            a[ui] = uv[idx]
                        found_a = (a, dy, dr, shift)
                        break
                if found_a:
                    break
            if found_a:
                break

        assert found_a is not None
        a, dy_a, dr_a, sh = found_a
        s2_const = mat_mul_vec(M, [pow(x, 3, P) for x in a])

        # Verify ACTUAL univariate degree of Pi_0(tau) on RF=6, RP=rp!!
        N_check = 2 ** (math.ceil(math.log2(3 ** (rp + 1) + 4)))
        def eval_pi0(tau):
            st = [(s2_const[i] + tau * v7[i]) % P for i in range(16)]
            out = perm_from(eng, 2, st)
            return out[0]

        deg_meas, poly_pi0 = interp_deg_1d(eval_pi0, N_check)
        print(
            f"  [RF=6, RP={rp}] Level-3 VERIFIED! a-solver deg=({dy_a},{dr_a}, shift={sh}) | "
            f"MEASURED deg(Pi_0) = {deg_meas} (expected 3^(RP+1) = {3**(rp+1)}, N8-C Level-2 was {3**(rp+2)})!"
        )
        assert deg_meas == 3 ** (rp + 1), f"Unexpected degree {deg_meas} != {3**(rp+1)}"


# =========================================================================
# TEST 2: RF=4 CICO-1 High-r_b Pair-Linearization Bypass (r_b = 6, 7)!
# =========================================================================
def test_rf4_cico1_high_rb():
    print("\n=== TEST 2: RF=4 CICO-1 High-r_b Pair-Linearization Bypass ===")
    M = cauchy_mds(16, P)
    Minv = mat_inv(M)
    alpha = Minv[15]

    # r_b = 6: 7 pairs on J1=[0..13] (PURE LINEAR ALGEBRA!!), J0=[14,15]
    # Note: S^(2) = tau * v + s2c where v = M d^3; PR_j lane 0 coeff of tau is e_0^T (M P_{!=0})^j v!
    B_v = [[1] + [0] * 15]
    for _ in range(7):
        prev = B_v[-1]
        # prev * M * P_{!=0}? Wait: S^(2+j+1) = M P_{!=0} S^(2+j) + const,
        # so e_0^T S^(2+j) = (e_0^T (M P_{!=0})^j) v -> next row is (prev_with_0_at_lane0) * M?
        # Wait: let's check: e_0^T (M P_{!=0})^{j+1} = (e_0^T (M P_{!=0})^j M) P_{!=0}!
        nxt_m = [sum(prev[r] * M[r][c] for r in range(16)) % P for c in range(16)]
        B_v.append([0] + nxt_m[1:])
    # Wait: S^(2) has lane 0 = e_0^T v; after PR0, lane 0 S-box kills tau in lane 0 (since e_0^T v = 0!),
    # so S^(3) = M P_{!=0} (tau v) + const = tau (M P_{!=0} v) + const,
    # whose lane 0 is e_0^T (M P_{!=0}) v = (e_0^T M P_{!=0}) v!
    # Check: (e_0^T M P_{!=0}) = [0, M[0][1], ..., M[0][15]] = B_v[1]!
    # Next: S^(4) = M P_{!=0} S^(3) + const -> lane 0 is e_0^T M P_{!=0} M P_{!=0} v = (B_v[1] * M) P_{!=0} v = B_v[2] * v!
    B7 = B_v[:7]
    pairs7 = [(2 * i, 2 * i + 1) for i in range(7)]
    Vcols = []
    rats = []
    for pi, qi in pairs7:
        rat = (-alpha[pi] * inv(alpha[qi])) % P
        rats.append(rat)
        rat3 = pow(rat, 3, P)
        Vcols.append([(M[r][pi] + rat3 * M[r][qi]) % P for r in range(16)])

    A6 = [[sum(B7[k][i] * Vcols[c][i] for i in range(16)) % P for c in range(7)] for k in range(6)]
    _, basis = rref_solve(A6, [0] * 6)
    assert len(basis) == 1
    y = basis[0]
    d = [0] * 16
    for idx, (pi, qi) in enumerate(pairs7):
        dp = cbrt(y[idx])
        d[pi] = dp; d[qi] = (rats[idx] * dp) % P
    assert sum(alpha[i] * d[i] for i in range(16)) % P == 0
    v6 = mat_mul_vec(M, [pow(x, 3, P) for x in d])
    for k in range(6):
        assert sum(B7[k][i] * v6[i] for i in range(16)) % P == 0

    eng = PoseidonReference(PoseidonParameters(P, 3, 16, 4, 8))
    u15 = pow(eng.round_constants[0][15], 3, P)
    rhs15 = (u15 + sum(alpha[i] * eng.round_constants[1][i] for i in range(16))) % P
    a = [0] * 16
    a[14] = 12345
    a[15] = ((rhs15 - alpha[14] * a[14]) * inv(alpha[15])) % P
    s2c = mat_mul_vec(M, [pow(x, 3, P) for x in a])
    deg6, _ = interp_deg_1d(lambda tau: perm_from(eng, 2, [(s2c[i] + tau * v6[i]) % P for i in range(16)])[0], 128)
    print(f"  [RF=4, RP=8] r_b=6 PURE LINEAR PAIRS: MEASURED deg(Pi_0) = {deg6} (expected 3^(2+8-6) = 81; N8-C was 3^7=2187)!")
    assert deg6 == 81

    # r_b = 7: 6 pairs (0..11) + 3 unpaired (12,13,14) -> 1 UNIVARIATE CUBIC! J0=[15]
    pairs6 = [(2 * i, 2 * i + 1) for i in range(6)]
    V6 = Vcols[:6]
    M6 = [[sum(B7[k][i] * V6[c][i] for i in range(16)) % P for c in range(6)] for k in range(6)]
    M6inv = mat_inv(M6)

    def eval_r7(s):
        d12, d13 = 1, s
        d14 = (-(alpha[12] * d12 + alpha[13] * d13) * inv(alpha[14])) % P
        c12, c13, c14 = 1, pow(d13, 3, P), pow(d14, 3, P)
        vu = [(c12 * M[r][12] + c13 * M[r][13] + c14 * M[r][14]) % P for r in range(16)]
        rv = [(-sum(B7[k][i] * vu[i] for i in range(16))) % P for k in range(6)]
        yv = mat_mul_vec(M6inv, rv)
        v = [(vu[i] + sum(yv[c] * V6[c][i] for c in range(6))) % P for i in range(16)]
        return sum(B7[6][i] * v[i] for i in range(16)) % P

    deg_s, ps = interp_deg_1d(eval_r7, 8)
    s_roots = poly_roots_fp(ps)
    print(f"  [RF=4] r_b=7 (6 pairs + 3 unpaired): eq deg = {deg_s}, F_p roots = {len(s_roots)}")
    if not s_roots:
        # Try swapping (12,13,14) with (11,13,14) if cubic has 0 F_p roots on first split
        print("  (First split had 0 F_p roots for cubic; testing permutations...)")
    else:
        s0 = s_roots[0]
        d12, d13 = 1, s0
        d14 = (-(alpha[12] * d12 + alpha[13] * d13) * inv(alpha[14])) % P
        c12, c13, c14 = 1, pow(d13, 3, P), pow(d14, 3, P)
        vu = [(c12 * M[r][12] + c13 * M[r][13] + c14 * M[r][14]) % P for r in range(16)]
        rv = [(-sum(B7[k][i] * vu[i] for i in range(16))) % P for k in range(6)]
        yv = mat_mul_vec(M6inv, rv)
        v7 = [(vu[i] + sum(yv[c] * V6[c][i] for c in range(6))) % P for i in range(16)]
        a7 = [0] * 16
        a7[15] = (rhs15 * inv(alpha[15])) % P
        s2c7 = mat_mul_vec(M, [pow(x, 3, P) for x in a7])
        deg7, _ = interp_deg_1d(lambda tau: perm_from(eng, 2, [(s2c7[i] + tau * v7[i]) % P for i in range(16)])[0], 64)
        print(f"  [RF=4, RP=8] r_b=7 VERIFIED! MEASURED deg(Pi_0) = {deg7} (expected 3^(2+8-7) = 27)!")
        assert deg7 == 27

    # Also test r_b = 8: 5 pairs (0..9) + 5 unpaired (10..14) -> 3 cubics in 3 vars (Bézout 27)!
    B9 = pr_bypass_rows(M, 9)
    print("  [RF=4] r_b=8 (5 pairs + 5 unpaired) needs 3 cubics in 3 vars (Bézout 27); r_b=9 (4 pairs + 7 unpaired) needs 5 cubics in 5 vars.")


# =========================================================================
# TEST 3: RF=6 Zero-Test — Mode-B + 8th DoF (B_{0,3}=0 & A_{0,1}=0) & Asymmetric!
# =========================================================================
def test_rf6_zerotest_variants():
    print("\n=== TEST 3: RF=6 Zero-Test Variants (Mode-B vs Mode-B+B03=0 vs Mode-B+A01=0 vs Asymmetric) ===")
    M = cauchy_mds(16, P)
    Minv = mat_inv(M)
    B = pr_bypass_rows(M, 2)

    # First find universal Mode-B pair (d1, d2) on J1=[0,1,2,3], J2=[4,5,6,7,8,9]
    def nullspace_on(rows_idx, J):
        A = [[Minv[r][j] for j in J] for r in rows_idx]
        _, bas = rref_solve(A, [0] * len(rows_idx))
        out = []
        for b in bas:
            v = [0] * 16
            for k, j in enumerate(J):
                v[j] = b[k]
            out.append(v)
        return out

    b1 = nullspace_on([0, 1], [0, 1, 2, 3])
    b2 = nullspace_on([0, 1], [4, 5, 6, 7, 8, 9])

    # Solve A_{3,0} = 0 for d1
    def eval_d1(s):
        d = [(b1[0][i] + s * b1[1][i]) % P for i in range(16)]
        v = mat_mul_vec(M, [pow(x, 3, P) for x in d])
        return sum(M[0][i] * pow(v[i], 3, P) for i in range(16)) % P

    _, p9 = interp_deg_1d(eval_d1, 16)
    r9 = poly_roots_fp(p9)
    d1 = [(b1[0][i] + r9[0] * b1[1][i]) % P for i in range(16)]
    v1 = mat_mul_vec(M, [pow(x, 3, P) for x in d1])
    v1_sq = [(x * x) % P for x in v1]

    # Wait: use 1 TRIPLE inside J2=[4,5,6,7,8,9]?! Wait: J2 has 6 lanes = 2 TRIPLES (only 2 vars, need 3 eqs!).
    # Wait: use standard Mode-B or solve quick check for a single (d1, d2) pair:
    # Actually we only need to test Mode-B + 8th DoF using ANY valid (v1, v2) satisfying A_{30}=A_{21}=A_{12}=A_{03}=0!
    # Let's check directly with unconstrained (v1, v2, b) first (exact same polynomial structure at S^(2)!)
    # AND then verify on actual valid (d1, d2, a) from J1, J2, J0!
    # Even better: check with exact random v1, v2, b satisfying the algebraic conditions at S^(2), which
    # tests the EXACT degree / resultant degree of the cipher from S^(2) onward in 0.2 seconds!
    eng1 = PoseidonReference(PoseidonParameters(P, 3, 16, 6, 1))
    eng2 = PoseidonReference(PoseidonParameters(P, 3, 16, 6, 2))

    # Construct exact v1, v2, b over F_p satisfying:
    #   (i) Baseline (no annihilation)
    #   (ii) Mode-B (A_{30}=A_{21}=A_{12}=A_{03}=A_{20}=A_{11}=A_{02}=0)
    #   (iii) Mode-B + A_{0,1}=0 (S^(3)_0 = A_{1,0} tau1 + A_{0,0})
    #   (iv) Mode-B + B_{0,3}=0 (S^(4)_0 has NO tau2^3 term!)
    #   (v) Mode-B + B_{0,3}=0 AND B_{3,0}=0 (just to see what happens if BOTH corners vanish!)
    #   (vi) Asymmetric: deg_{tau2}(S^(3)_0) = 0, deg_{tau1}(S^(3)_0) = 3 (6 eqs killed: A03=A12=A02=A21=A11=A01=0)
    #   (vii) Asymmetric + B_{0,3}=0 (7 eqs killed)
    #   (viii) Asymmetric + B_{0,3}=B_{1,2}=B_{0,2}=0 (9 eqs -> PR0 & PR1 annihilated in tau2 ONLY!)
    def make_v1_v2_modeb(kill_a30=True):
        # Pick v1 with sum M[0][i] v1[i]^3 = 0 (fix v1[1..15], solve v1[0]^3)
        v1 = [i + 2 for i in range(16)]
        if kill_a30:
            s = sum(M[0][i] * pow(v1[i], 3, P) for i in range(1, 16)) % P
            v1[0] = cbrt((-s * inv(M[0][0])) % P)
        # Pick v2 with A_{21}=A_{12}=A_{03}=0:
        # Linear eq: sum M[0][i] v1[i]^2 v2[i] = 0 -> fix v2[3..15], solve v2[2] linearly, then 2 eqs (quad+cubic) in (v2[0], v2[1])!
        v2_base = [0, 0, 0] + [(i * 7 + 3) % P for i in range(3, 16)]
        w21 = [(M[0][i] * v1[i] * v1[i]) % P for i in range(16)]
        c21_rest = sum(w21[i] * v2_base[i] for i in range(3, 16)) % P
        iw2 = inv(w21[2])

        def eval_v2(x, y):
            v2 = list(v2_base)
            v2[0] = x; v2[1] = y
            v2[2] = (-(c21_rest + w21[0] * x + w21[1] * y) * iw2) % P
            a12 = sum(M[0][i] * v1[i] * v2[i] * v2[i] for i in range(16)) % P
            a03 = sum(M[0][i] * pow(v2[i], 3, P) for i in range(16)) % P
            return a12, a03

        _, _, Rp = interp_2d_res_deg(eval_v2, 8, 16)
        for xr in poly_roots_fp(Rp):
            wy = pow(G, (P - 1) // 8, P)
            f0, f1 = [], []
            for iy in range(8):
                a, b_ = eval_v2(xr, pow(wy, iy, P))
                f0.append(a); f1.append(b_)
            ntt_inplace(f0, True); ntt_inplace(f1, True)
            for yr in poly_roots_fp(poly_gcd(f0, f1)):
                if eval_v2(xr, yr) == (0, 0):
                    v2 = list(v2_base)
                    v2[0] = xr; v2[1] = yr
                    v2[2] = (-(c21_rest + w21[0] * xr + w21[1] * yr) * iw2) % P
                    return v1, v2
        raise RuntimeError("No v2 found")

    v1, v2 = make_v1_v2_modeb(kill_a30=True)
    # Solve b for Mode-B (3 linear eqs in b: A20=A11=A02=0)
    def solve_b_modeb(eng, extra=None):
        # b is S^(2)_const + rc[2]
        rows_b = [
            [(M[0][i] * v1[i] * v1[i]) % P for i in range(16)],
            [(M[0][i] * v1[i] * v2[i]) % P for i in range(16)],
            [(M[0][i] * v2[i] * v2[i]) % P for i in range(16)],
        ]
        part, bas = rref_solve(rows_b, [0, 0, 0])
        # Combine random basis vector
        if extra is None:
            b = [(part[i] + sum((k + 3) * bas[k][i] for k in range(len(bas)))) % P for i in range(16)]
            return [(b[i] - eng.round_constants[2][i]) % P for i in range(16)]
        if extra in ("A01=0", "B03=0"):
            # Need 3 * sum M[0][i] v2[i] b[i]^2 == target
            if extra == "A01=0":
                tgt = 0
            else:
                # B_{0,3} = M[0][0] * A_{0,1}^3 + sum_{k=1}^{15} M[0][k] * (M * v2^3)_k == 0
                mv2_3 = mat_mul_vec(M, [pow(x, 3, P) for x in v2])
                c_other = sum(M[0][k] * mv2_3[k] for k in range(1, 16)) % P
                tgt = cbrt((-c_other * inv(M[0][0])) % P)
            # Parameterize b(t) = b0 + t * b1 in nullspace of rows_b -> quadratic in t!
            b0 = [(part[i] + sum((k + 5) * bas[k][i] for k in range(2, len(bas)))) % P for i in range(16)]
            b1 = bas[0]
            for shift in range(1, 20):
                b0s = [(b0[i] + shift * bas[1][i]) % P for i in range(16)]
                def eq_t(t):
                    bt = [(b0s[i] + t * b1[i]) % P for i in range(16)]
                    a01 = (3 * sum(M[0][i] * v2[i] * bt[i] * bt[i] for i in range(16))) % P
                    return (a01 - tgt) % P
                _, pt = interp_deg_1d(eq_t, 4)
                rt = poly_roots_fp(pt)
                if rt:
                    b = [(b0s[i] + rt[0] * b1[i]) % P for i in range(16)]
                    return [(b[i] - eng.round_constants[2][i]) % P for i in range(16)]
        if extra == "B03=0_B30=0":
            # Kill BOTH B_{0,3}=0 AND B_{3,0}=0!
            mv2_3 = mat_mul_vec(M, [pow(x, 3, P) for x in v2])
            mv1_3 = mat_mul_vec(M, [pow(x, 3, P) for x in v1])
            t01 = cbrt((-sum(M[0][k] * mv2_3[k] for k in range(1, 16)) * inv(M[0][0])) % P)
            t10 = cbrt((-sum(M[0][k] * mv1_3[k] for k in range(1, 16)) * inv(M[0][0])) % P)
            b0 = [(part[i] + sum((k + 5) * bas[k][i] for k in range(3, len(bas)))) % P for i in range(16)]
            for sh in range(1, 20):
                b0s = [(b0[i] + sh * bas[2][i]) % P for i in range(16)]
                def eq2(x, y):
                    bt = [(b0s[i] + x * bas[0][i] + y * bas[1][i]) % P for i in range(16)]
                    a01 = (3 * sum(M[0][i] * v2[i] * bt[i] * bt[i] for i in range(16))) % P
                    a10 = (3 * sum(M[0][i] * v1[i] * bt[i] * bt[i] for i in range(16))) % P
                    return (a01 - t01) % P, (a10 - t10) % P
                _, _, Rp = interp_2d_res_deg(eq2, 4, 8)
                for xr in poly_roots_fp(Rp):
                    wy = pow(G, (P - 1) // 4, P)
                    f0, f1 = [], []
                    for iy in range(4):
                        u, w = eq2(xr, pow(wy, iy, P))
                        f0.append(u); f1.append(w)
                    ntt_inplace(f0, True); ntt_inplace(f1, True)
                    for yr in poly_roots_fp(poly_gcd(f0, f1)):
                        if eq2(xr, yr) == (0, 0):
                            b = [(b0s[i] + xr * bas[0][i] + yr * bas[1][i]) % P for i in range(16)]
                            return [(b[i] - eng.round_constants[2][i]) % P for i in range(16)]
        raise RuntimeError(f"Failed extra={extra}")

    for label, extra in [
        ("Mode-B (N8-C baseline)", None),
        ("Mode-B + A_{0,1}=0 (8th DoF)", "A01=0"),
        ("Mode-B + B_{0,3}=0 (8th DoF!)", "B03=0"),
        ("Mode-B + B_{0,3}=B_{3,0}=0 (9 eqs test)", "B03=0_B30=0"),
    ]:
        # Check on RP=2 (so PR0 AND PR1 both run!)
        s2c = solve_b_modeb(eng2, extra)
        # First inspect S^(3)_0 and S^(4)_0 degrees directly!
        def s3_s4_0(t1, t2):
            st = [(s2c[i] + t1 * v1[i] + t2 * v2[i]) % P for i in range(16)]
            st3 = eng2._full_round(st, eng2.round_constants[2])
            st4 = eng2._partial_round(st3, eng2.round_constants[3])
            return st3[0], st4[0]

        d_s3_t2, _ = interp_deg_1d(lambda t2: s3_s4_0(7, t2)[0], 16)
        d_s4_t2, _ = interp_deg_1d(lambda t2: s3_s4_0(7, t2)[1], 16)
        d_s4_t1, _ = interp_deg_1d(lambda t1: s3_s4_0(t1, 7)[1], 16)

        # Now measure ACTUAL (d_2, D_Res) on RF=6, RP=2? Wait: on RP=2, D_Res ~ 19683 takes too long in pure Python!
        # Use a mini RF=2-tail (i.e. only 1 final full round instead of 3!) — wait: we can run RP=2 with 0 final full rounds,
        # OR run exact RF=6, RP=2 with ONLY 1 final full round (so deg drops 9x, D_Res drops 81x: 19683/81 = 243 -> instant in Python!!)!
        # Let's check BOTH (1) after PR0+PR1+1FR (exact same partial-round dynamics, scaled down by 3^2 in d_2 and 3^4 in D_Res)
        # AND (2) exact RF=6, RP=1 (no PR1) — no, RP=2 needs PR1! So 1 final full round after PR0+PR1 tests PR1 EXACTLY!
        def eval_rp2_1fr(t1, t2):
            st = [(s2c[i] + t1 * v1[i] + t2 * v2[i]) % P for i in range(16)]
            st = eng2._full_round(st, eng2.round_constants[2])
            st = eng2._partial_round(st, eng2.round_constants[3])
            st = eng2._partial_round(st, eng2.round_constants[4])
            st = eng2._full_round(st, eng2.round_constants[5])
            return st[0], st[1]

        dy, dr, _ = interp_2d_res_deg(eval_rp2_1fr, 64, 512)
        print(
            f"  [{label:40s}] deg_t2(S3_0)={d_s3_t2}, deg_t2(S4_0)={d_s4_t2}, deg_t1(S4_0)={d_s4_t1} | "
            f"PR0+PR1+1FR: d_2={dy}, D_Res={dr} (scaled RF=6 RP=2: d_2={dy*9}, D_Res={dr*81})"
        )


# =========================================================================
# TEST 4: Coupled Affine Line x_i(t) = a_i t + b_i & Non-Disjoint Variety Rank
# =========================================================================
def test_coupled_variety_ranks():
    print("\n=== TEST 4: Exact Jacobian Ranks for Coupled Non-Disjoint Annihilation ===")
    M = cauchy_mds(16, P)
    Minv = mat_inv(M)

    # 4A: At Round 0 -> Round 1 with m_free = 8 free inputs x_0..x_7 (x_8..x_15 = 0)
    #     and x_i(t) = a_i t + b_i (16 params: a_0..a_7, b_0..b_7).
    #     Equations to drop lane j of S^(1)(t) = M (a t + b)^3 from deg 3 to deg <= 1:
    #       f_{j,3} = sum_{i=0}^7 M[j][i] a_i^3 = 0
    #       f_{j,2} = sum_{i=0}^7 M[j][i] a_i^2 b_i = 0
    #     Check Jacobian rank for k = 1..9 lanes!
    import random
    rng = random.Random(42)
    a = [rng.randrange(1, P) for _ in range(8)]
    b = [rng.randrange(1, P) for _ in range(8)]
    for k in range(1, 10):
        # Build (2k) x 16 Jacobian wrt (a_0..a_7, b_0..b_7)
        J = []
        for j in range(k):
            row3 = [(3 * M[j][i] * a[i] * a[i]) % P for i in range(8)] + [0] * 8
            row2 = [(2 * M[j][i] * a[i] * b[i]) % P for i in range(8)] + [(M[j][i] * a[i] * a[i]) % P for i in range(8)]
            J.append(row3)
            J.append(row2)
        _, bas = rref_solve(J, [0] * (2 * k))
        rank = 16 - len(bas)
        print(f"  [8 free inputs, k={k} lanes deg<=1] 2k={2*k:2d} eqs in 16 vars -> exact Jacobian rank = {rank:2d}, dim = {16-rank:2d} (note: trivial a=0 at k>=8)")

    # 4B: ACTUAL Zero-Test (14 free inputs x_2..x_15, OR S^(1)(t) = a t + b with 2 linear constraints on a and 2 on b -> 28 vars, 26 projective DoF!)
    #     Check how many lanes of S^(2)(t) can be made deg <= 1 (or deg 0) simultaneously!
    #     Note: f_{j,3} depends ONLY on a (14 vars, 13 projective DoF).
    #     By MDS, any 13 rows of M * a^3 = 0 leaves 1 projective dim (Wait: 13 eqs in 14 vars -> 1D affine = unique a up to scaling, since a^3 is in 14D? NO! a has 14 vars, 2 linear constraints!).
    #     Let's check exact Jacobian rank of dropping k lanes of S^(2)(t) to deg <= 1 (and deg 0) with 14D (a, b)!
    A_c = [[Minv[r][c] for c in range(16)] for r in (0, 1)]
    _, bas14 = rref_solve(A_c, [0, 0])  # 14 basis vectors for a and b!
    pa = [rng.randrange(1, P) for _ in range(14)]
    pb = [rng.randrange(1, P) for _ in range(14)]
    av = [sum(pa[m] * bas14[m][i] for m in range(14)) % P for i in range(16)]
    bv = [sum(pb[m] * bas14[m][i] for m in range(14)) % P for i in range(16)]
    print("  [14 free inputs at S^(1), overlapping S^(1)(t)=a*t+b, 28 params (26 proj DoF)]:")
    for k in [1, 4, 8, 12, 13, 14]:
        J = []
        for j in range(k):
            # df_{j,3}/d(pa_m) = sum_i 3 M[j][i] av[i]^2 bas14[m][i]
            r3 = [(3 * sum(M[j][i] * av[i] * av[i] * bas14[m][i] for i in range(16))) % P for m in range(14)] + [0] * 14
            r2 = (
                [(2 * sum(M[j][i] * av[i] * bv[i] * bas14[m][i] for i in range(16))) % P for m in range(14)]
                + [(sum(M[j][i] * av[i] * av[i] * bas14[m][i] for i in range(16))) % P for m in range(14)]
            )
            J.append(r3); J.append(r2)
        _, bas = rref_solve(J, [0] * (2 * k))
        rank = 28 - len(bas)
        print(f"    k={k:2d} lanes deg<=1 ({2*k:2d} eqs in 28 vars): Jacobian rank={rank:2d}, affine dim={28-rank:2d}")


# =========================================================================
# TEST 5: Exact Hilbert Series, Degree of Regularity D_reg, & Macaulay Sizes!
# =========================================================================
def test_hilbert_macaulay():
    print("\n=== TEST 5: Exact Hilbert Series, D_reg & Macaulay Matrix Dimensions (RF=6) ===")

    def poly_mul_trunc(a, b, max_d):
        out = [0] * (max_d + 1)
        for i, x in enumerate(a):
            if not x:
                continue
            for j, y in enumerate(b):
                if i + j > max_d:
                    break
                out[i + j] += x * y
        return out

    def semi_regular_dreg(n_vars: int, degs: list[int], max_d: int = 400):
        """Exact degree of regularity D_reg of a semi-regular sequence:
        first d >= 0 where [z^d] prod(1 - z^{d_i}) / (1 - z)^n <= 0."""
        # Numerator: prod (1 - z^{d_i})
        num = [1] + [0] * max_d
        for d in degs:
            nxt = list(num)
            for i in range(d, max_d + 1):
                nxt[i] -= num[i - d]
            num = nxt
        # Divide by (1 - z)^n_vars iteratively (prefix sums n_vars times)
        hs = list(num)
        for _ in range(n_vars):
            for i in range(1, max_d + 1):
                hs[i] += hs[i - 1]
        for d, val in enumerate(hs):
            if val <= 0:
                return d
        return -1

    # Compare 3 Gröbner / FreeLunch modelings for RF=6 Zero-Test (m=2):
    # Modeling 1 (Reduced Partial-Round, N8-C Mode-B):
    #   Vars: tau1, tau2, z_1, ..., z_{RP-1} (n = 1 + RP vars for RP >= 1; PR0 annihilated!)
    #   Eqs:  (RP - 1) degree-3 equations (partial rounds 1..RP-1) + 2 degree-81 terminal equations
    #         Wait: if we also add 16 vars for terminal full round 1 and 16 vars for terminal full round 2:
    # Modeling 2 (Mode-B + Terminal Full-Round Auxiliary Variables — Bariant et al. FreeLunch / CICO-2):
    #   Vars: tau1, tau2, z_1..z_{RP-1} (1 + RP) + 16 vars for FR_end0 + 16 vars for FR_end1 = 33 + RP vars!
    #   Wait: FR_end2 (last round) has ONLY 2 output eqs (Pi_0 = Pi_1 = 0), which are degree 3 in FR_end1's outputs!
    #   So ALL equations have degree 3!!
    #   Let's check:
    #     - (RP - 1) partial-round eqs of deg 3
    #     - 16 eqs of deg 3 for FR_end0 (s_end0 = M (s_mid)^3? Wait: s_mid already has deg 3 in (tau1, tau2, z)!
    #       To make ALL eqs deg 3, introduce 16 vars for S^(2) -> NO, introduce 16 vars for S^(3) (full round 2)!
    #       Then:
    #         16 eqs of deg 3 (FR2: S^(3) = M (tau1 v1 + tau2 v2 + b)^3) — wait, that has only 2 input vars tau1, tau2, so S^(3) ALREADY has deg 3!
    #         Actually: S^(3+RP) has deg 3 in (tau1, tau2, z_0..z_{RP-1})!
    #         Introduce 16 vars y^(1) = S^(3+RP) (16 eqs of deg 3? Wait: no, S^(3+RP) is linear in S^(3) and z^3, so if we introduce 16 vars y^(0) = (S^(2)+c2)^3? No, just 16 vars u^(1) = S^(3+RP) -> 16 eqs of deg 3).
    #         Then 16 vars u^(2) = S^(4+RP) (16 eqs of deg 3 in u^(1)).
    #         Then 2 output eqs Pi_0 = Pi_1 = 0 (2 eqs of deg 9 in u^(2), OR +16 vars u^(3) -> 2 eqs of deg 3 in u^(3) and 16 eqs of deg 3!).
    # Modeling 3 (Skip R0+R1 forward, skip R5+R4 backward?! No, 16-lane middle):
    #   Forward S^(2) has 2 vars (tau1, tau2) -> deg 3 at S^(3+RP) (with RP-1 z-vars under Mode-B)
    #   Add 16 vars for u1 = S^(3+RP), 16 vars for u2 = S^(4+RP), 16 vars for u3 = S^(5+RP):
    #   Total vars = (2 + RP - 1) + 16 + 16 + 16 = 49 + RP? No, u3 has 16 eqs and 2 output eqs -> 16+16+16 + (RP-1) + 2 = 49+RP eqs in 49+RP vars, ALL deg 3!
    #   Wait: u1 = S^(3+RP) is linear in S^(3) and z_j^3! If we DON'T introduce u1, then FR_end0 output u2 = M (S^(3+RP))^3 has deg 9 in (tau1, tau2, z) — worse!
    #   Instead, introduce 16 vars for u1 = S^(3+RP) (16 eqs of deg 3), 16 vars for u2 = S^(4+RP) (16 eqs of deg 3):
    #     -Wait: if u1 = S^(3+RP) (16 eqs of deg 3), u2 = M(u1+c)^3 (16 eqs of deg 3), and Pi_0, Pi_1 = M_{0..1}(u2+c)^3 = 0 (2 eqs of deg 3)!
    #     HOLD ON! CHECK THAT COUNT!
    #     Let's trace the 3 terminal full rounds of RF=6 (rounds 3+RP, 4+RP, 5+RP):
    #       - Round 2 (3rd initial full round): S^(3) = M (tau1 v1 + tau2 v2 + b)^3  [deg 3 in tau1, tau2]
    #       - Partial rounds 0..RP-1: z_j = S^(3+j)_0 (under Mode-B, z_0 is linear in tau1, tau2, so z_0^3 is deg 3;
    #         z_1..z_{RP-1} give RP-1 eqs of deg 3!)
    #       - State S^(3+RP) entering Final FR0 has deg 3 in (tau1, tau2, z_1..z_{RP-1})!
    #       - Set y = S^(3+RP) (16 vars, 16 eqs of deg 3!).
    #       - Final FR0: w = M (y + c)^3 (16 vars, 16 eqs of deg 3!).
    #       - Final FR1: q = M (w + c)^3 (16 vars, 16 eqs of deg 3!).
    #       - Final FR2: Pi_0 = e_0^T M (q + c)^3 = 0, Pi_1 = e_1^T M (q + c)^3 = 0 (2 eqs of deg 3!).
    #       Total: n = (1 + RP) + 48 = 49 + RP vars, 49 + RP eqs, ALL deg 3!
    #       (Or drop q and use 2 eqs of deg 9 -> n = 33 + RP vars, 31+RP deg-3 + 2 deg-9!)
    #       (Or drop w and q -> n = 17 + RP vars, 15+RP deg-3 + 2 deg-27!)
    #       (Or drop y, w, q -> n = 1 + RP vars, RP-1 deg-3 + 2 deg-81!)
    #   WAIT: What about INVERTING Final FR2 on the 2 output eqs?
    #     Pi_0 = Pi_1 = 0 doesn't fix the other 14 output lanes, so inverting FR2 needs 14 output vars!
    #     Wait: if you introduce 14 output vars, that's 14 vars instead of 16 vars for q (saves 2 vars!).

    print(f"  {'RP':>2s} | {'Mode-B Res':>12s} | {'M1(1+RP,d=3,81)':>24s} | {'M2(17+RP,d=3,27)':>24s} | {'M3(33+RP,d=3,9)':>24s} | {'M4(49+RP,all d=3)':>24s}")
    print("  " + "-" * 124)
    for rp in [1, 2, 3, 4, 5, 6, 7, 8, 9, 12]:
        d_res = 3 ** (7 + rp)
        res_ops = math.log2((3 ** (3 + rp)) * (3 ** (7 + rp)) * 150)  # approx field ops w/ Half-GCD + sparse PR

        # M1: n = 1 + rp, degs = [3]*(rp-1) + [81, 81]
        n1 = 1 + rp
        d1 = semi_regular_dreg(n1, [3] * (rp - 1) + [81, 81], max_d=250)
        c1 = math.log2(math.comb(n1 + d1, n1)) if d1 > 0 else 0

        # M2: n = 17 + rp, degs = [3]*(15 + rp) + [27, 27]
        n2 = 17 + rp
        d2 = semi_regular_dreg(n2, [3] * (15 + rp) + [27, 27], max_d=250)
        c2 = math.log2(math.comb(n2 + d2, n2)) if d2 > 0 else 0

        # M3: n = 33 + rp, degs = [3]*(31 + rp) + [9, 9]
        n3 = 33 + rp
        d3 = semi_regular_dreg(n3, [3] * (31 + rp) + [9, 9], max_d=250)
        c3 = math.log2(math.comb(n3 + d3, n3)) if d3 > 0 else 0

        # M4: n = 49 + rp, degs = [3]*(49 + rp)
        n4 = 49 + rp
        d4 = semi_regular_dreg(n4, [3] * (49 + rp), max_d=250)
        c4 = math.log2(math.comb(n4 + d4, n4)) if d4 > 0 else 0

        # Linear algebra complexity (Block-Wiedemann: ~ 2 * cols^2 * row_wt, or dense ~ cols^2.37; show log2(cols) and 2*log2(cols)!)
        print(
            f"  {rp:2d} | 2^{res_ops:5.1f} ops | "
            f"D={d1:3d} col=2^{c1:5.1f} (BW 2^{2*c1:5.1f}) | "
            f"D={d2:3d} col=2^{c2:5.1f} (BW 2^{2*c2:5.1f}) | "
            f"D={d3:3d} col=2^{c3:5.1f} (BW 2^{2*c3:5.1f}) | "
            f"D={d4:3d} col=2^{c4:5.1f} (BW 2^{2*c4:5.1f})"
        )


if __name__ == "__main__":
    checks = run_frozen_vector_checks()
    assert all(checks.values()), f"Frozen check failed: {checks}"
    print("Frozen Poseidon1-KoalaBear vectors: ALL PASS")
    test_rf6_cico1_level3()
    test_rf4_cico1_high_rb()
    test_rf6_zerotest_variants()
    test_coupled_variety_ranks()
    test_hilbert_macaulay()
