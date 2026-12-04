#!/usr/bin/env python3
"""
THE r = 5, t = 5 -> x^{13} (log_13 5 = 0.627494 < Vinciguerra log_9 4 = 0.630930) LAST-STAND AUDIT!
Tests:
  1. General (asymmetric) 5-step unipotent matrix loops E1 E2 E3 E4 E5 = I_5 (20 params, 10 eqs)
     — solved over F_p AND with E2 (or E2, E4) pure B-shifts!
  2. General (asymmetric) 5-step nested triangular loops with NON-MONOTONIC / REPEATED shifts
     (e.g. [0, 2, 1, 3, 2], [0, 1, 0, 2, 1], [0, 2, 1, 4, 3], [0, 1, -1, 1, 0], etc.)
     at weights (2, 3, 4), (2, 2, 3), (2, 3, 3), (2, 4, 4), (3, 3, 4)!
  3. Non-homogeneous 5x5 lower-triangular unipotent loops (allowing entries below subdiagonal!)
     at r = 5, t = 5!
  4. Also check r = 4, t = 5 -> x^{10} across the same generalized families!
"""
import math
import random
import numpy as np
import sympy as sp

P = 1_000_000_007

def modinv(a, mod=P):
    return pow(a % mod, mod - 2, mod)

def padd(a, b, s=1, mod=P):
    r = dict(a); s %= mod
    if s == 0: return r
    for k, v in b.items():
        nv = (r.get(k, 0) + s * v) % mod
        if nv: r[k] = nv
        else: r.pop(k, None)
    return r

def pmul(a, b, mod=P):
    r = {}
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            k = tuple(x + y for x, y in zip(k1, k2))
            r[k] = (r.get(k, 0) + v1 * v2) % mod
    return {k: v for k, v in r.items() if v}

def ppow(a, e, mod=P):
    dim = len(next(iter(a)))
    res = {(0,) * dim: 1}; b = a
    while e:
        if e & 1: res = pmul(res, b, mod)
        b = pmul(b, b, mod); e >>= 1
    return res

def rref_modp_fast(rows, mod=P):
    nr = len(rows)
    if nr == 0: return [], 0, None
    nc = len(rows[0])
    A = np.array(rows, dtype=np.int64) % mod
    pivs = []; row = 0
    for c in range(nc):
        nz = np.nonzero(A[row:, c])[0]
        if len(nz) == 0: continue
        piv = row + int(nz[0])
        if piv != row: A[[row, piv]] = A[[piv, row]]
        inv = pow(int(A[row, c]), mod - 2, mod)
        A[row, c:] = (A[row, c:] * inv) % mod
        factors = A[:, c].copy(); factors[row] = 0
        nz_r = np.nonzero(factors)[0]
        if len(nz_r) > 0:
            A[nz_r, c:] = (A[nz_r, c:] - factors[nz_r, None] * A[row, None, c:]) % mod
        pivs.append(c); row += 1
        if row == nr: break
    return pivs, row, A

def nullspace_modp_fast(rows, mod=P):
    nr, nc = len(rows), len(rows[0])
    pivs, _, A = rref_modp_fast(rows, mod)
    ps = set(pivs); res = []
    for fc in range(nc):
        if fc in ps: continue
        v = [0] * nc; v[fc] = 1
        for i, pc in enumerate(pivs): v[pc] = (-int(A[i, fc])) % mod
        res.append(v)
    return res

def mat_exp_subdiag(r, sub):
    C = [[0] * r for _ in range(r)]
    for i in range(r):
        C[i][i] = 1; prod = 1; fact = 1
        for d in range(1, i + 1):
            prod = (prod * sub[i - d]) % P; fact = (fact * d) % P
            C[i][i - d] = (prod * modinv(fact)) % P
    return C

def mat_mul(A, B, r):
    C = [[0] * r for _ in range(r)]
    for i in range(r):
        for j in range(i + 1):
            s = 0
            for k in range(j, i + 1): s = (s + A[i][k] * B[k][j]) % P
            C[i][j] = s
    return C

def mat_log_unipotent(A, r):
    """Exact log(A) = sum_{k=1}^{r-1} (-1)^{k-1}/k (A - I)^k for lower-triangular unipotent A."""
    N = [[(A[i][j] - (1 if i == j else 0)) % P for j in range(r)] for i in range(r)]
    res = [[0] * r for _ in range(r)]
    Nk = [[1 if i == j else 0 for j in range(r)] for i in range(r)]
    for k in range(1, r):
        Nk = mat_mul(Nk, N, r)
        sgn = 1 if (k % 2 == 1) else (P - 1)
        coeff = (sgn * modinv(k)) % P
        for i in range(r):
            for j in range(i):
                res[i][j] = (res[i][j] + coeff * Nk[i][j]) % P
    return res

def mat_exp_lower(M, r):
    """Exact exp(M) for strictly lower-triangular r x r matrix M."""
    res = [[1 if i == j else 0 for j in range(r)] for i in range(r)]
    Mk = [[1 if i == j else 0 for j in range(r)] for i in range(r)]
    fact = 1
    for k in range(1, r):
        Mk = mat_mul(Mk, M, r); fact = (fact * k) % P
        invf = modinv(fact)
        for i in range(r):
            for j in range(i):
                res[i][j] = (res[i][j] + invf * Mk[i][j]) % P
    return res

def test_matrix_loop(r, E_list, N_list, label=""):
    """Test ANY closed lower-triangular unipotent loop E_0..E_{t-1} (even non-subdiagonal!)."""
    t = len(E_list); dim = r
    S = [[1 if i == j else 0 for j in range(r)] for i in range(r)]
    states_mat = []
    for k in range(t):
        states_mat.append(S); S = mat_mul(S, E_list[k], r)
    for i in range(r):
        for j in range(r):
            assert S[i][j] == (1 if i == j else 0), f"{label}: not closed!"
    states = []
    for k in range(t):
        Sk = states_mat[k]; y_polys = []
        for i in range(1, r):
            poly = {}
            for j in range(i + 1):
                c = Sk[i][j]
                if c:
                    if j == 0: mon = (i,) + (0,)*(dim - 1)
                    else: mon = (i - j,) + tuple(1 if idx == j else 0 for idx in range(1, dim))
                    poly[mon] = c
            y_polys.append(poly)
        states.append(y_polys)
    maxN = max(N_list)
    yp = [[[ppow(states[k][j], e) for e in range(maxN // (j + 1) + 1)] for j in range(r - 1)] for k in range(t)]
    for N in N_list:
        ot = []
        def rec(j, rem, step, cur):
            if j == 0:
                ot.append(pmul(cur, yp[step][0][rem])); return
            w = j + 1
            for e in range(rem // w + 1):
                rec(j - 1, rem - w * e, step, cur if e == 0 else pmul(cur, yp[step][j][e]))
        for step in range(t):
            rec(r - 2, N, step, {(0,)*dim: 1})
        target = (N,) + (0,)*(dim - 1)
        mo = sorted({m for p in ot for m in p} | {target})
        rows = [[p.get(m, 0) for p in ot] + [1 if m == target else 0] for m in mo]
        piv, rk, _ = rref_modp_fast(rows)
        ok = (len(ot) not in piv)
        flag = " *** HIT!!! ***" if ok else ""
        print(f"  [{label}] r={r} t={t} N={N:2d}: ok={str(ok):5s} rk={rk:3d}/{len(mo):3d} cols={len(ot):3d} eps={math.log(t)/math.log(N):.6f}{flag}")

print("=== 1. TEST GENERAL NON-SUBDIAGONAL (ARBITRARY LOWER-TRIANGULAR LINEAR DERIVATION) 5-STEP LOOPS ===")
# WAIT A SECOND!! For ANY 4 strictly lower-triangular matrices M_1, M_2, M_3, M_4 (weighted-homog if we allow
# entries on ANY subdiagonal? Wait: non-subdiagonal entry M_{i,j} with i-j >= 2 has weight i-j >= 2,
# which means D(y_i) = ... + M_{i,j} x^{i-j-1} y_j — NO, D must be x-INDEPENDENT!
# If M_{i,j} is constant in x (not multiplied by x^{i-j-1}), then D is NON-HOMOGENEOUS!
# Let's test BOTH:
#   (a) Weighted-homogeneous subdiagonal M_1..M_5 (solved directly via E5 = (E1 E2 E3 E4)^{-1} when log is subdiagonal!)
#   (b) Non-homogeneous lower-triangular linear derivations D_k(y_i) = sum_{j<i} m_{i,j} y_j (x-independent!):
#       For 5 steps: choose M_1, M_2, M_3, M_4 arbitrary strictly lower-triangular with c_k != 0,
#       and set M_5 = -log(exp(M_1) exp(M_2) exp(M_3) exp(M_4))!
#       WAIT A SECOND!! In a non-homogeneous lower-triangular matrix M, exp(x M) has entry (i,j) a polynomial in x!
#       Does M_5 = -log(exp(x M_1)...exp(x M_4)) stay LINEAR in x?! NO, BCH has x^2, x^3, x^4 terms!
#       To make E_1(x)...E_5(x) == I_r IDENTICALLY IN x, ALL commutators in log must vanish!
#       Wait: in our weighted-homogeneous subdiagonal case, every entry (i,j) is AUTOMATICALLY homogeneous of degree x^{i-j},
#       so E_1(x)...E_5(x) == I_r identically in x IFF E_1(1)...E_5(1) == I_r!!
#       AND for M_5 to be subdiagonal (so D_5 is x-independent!), we ONLY need log(E_1 E_2 E_3 E_4) to be SUBDIAGONAL!
#       Wait: in 5x5, log(E_1 E_2 E_3 E_4) being subdiagonal is ONLY 6 equations (entries (2,0),(3,1),(4,2),(3,0),(4,1),(4,0) == 0)
#       in 16 parameters (M_1..M_4)!!

# Let's solve the 6 equations for M_1..M_4 with E_2 = B (pure shift) and E_4 = B (or general) using Newton/algebra!
# Wait: EVEN BETTER — look at M_1..M_4 where M_2 = B = [-4, -3, -2, -1], M_4 = B = [-4, -3, -2, -1] (or a_k = b_k = d_k = ...):
# First let's solve GENERAL subdiagonal E_1 E_2 E_3 E_4 E_5 = I_5 over Q/F_p by fixing M_1, M_2, M_3
# and solving for M_4, M_5 (8 unknowns vs 10 eqs — wait: fix 10 params, solve 10 eqs, or use SymPy on a 1D slice)!
# Actually: if we enforce E_2 = E_4 = exp(B) (pure shift, 2 params? No, fixed [-4,-3,-2,-1]!),
# let's check symbolically whether E_1 exp(B) E_3 exp(B) E_5 = I_5 has ANY non-Vinciguerra solution!
m1 = sp.symbols('c1 a1 b1 d1')
m3 = sp.symbols('c3 a3 b3 d3')
m5 = sp.symbols('c5 a5 b5 d5')
mb = [-4, -3, -2, -1]  # pure B!

def sym_exp(sub):
    r = len(sub) + 1
    M = sp.zeros(r, r)
    for i in range(r):
        M[i, i] = 1; prod = sp.Integer(1); fact = 1
        for d in range(1, i + 1):
            prod *= sub[i - d]; fact *= d
            M[i, i - d] = prod / fact
    return M

# Wait: for r=5, if E_1 E_b E_3 E_b E_5 = I_5:
# Sum of subdiagonals must be 0: m1 + mb + m3 + mb + m5 = 0 => m5 = -(m1 + m3 + 2*mb)!
m5_expr = [-(u + v + 2*w) for u, v, w in zip(m1, m3, mb)]
# Check x^2 entries (2,0), (3,1), (4,2) of E1 * Eb * E3 * Eb * E5!
P5 = sp.expand(sym_exp(m1) * sym_exp(mb) * sym_exp(m3) * sym_exp(mb) * sym_exp(m5_expr))
print("For E1*exp(B)*E3*exp(B)*E5 = I_5 (two pure-B steps at t=5!), x^2 residuals:")
for i in range(2, 5):
    print(f"  entry ({i}, {i-2}) [x^2]: {sp.factor(P5[i, i-2])}")

print("\n=== 2. TEST GENERAL ASYMMETRIC NESTED TRIANGULAR LOOPS WITH NON-MONOTONIC / REPEATED SHIFTS AT r=5, t=5 AND r=4, t=5 ===")
rng = random.Random(202612)
def test_nested_general(r, t, shifts, d_vec, N_list, label=""):
    k_reg = r - 2; dim = r
    X = {(1,) + (0,)*(dim - 1): 1}
    U = {(0, 1) + (0,)*(dim - 2): 1}
    Vs = [{tuple(1 if j == 2 + i else 0 for j in range(dim)): 1} for i in range(k_reg)]
    us = [padd(U, X, s) for s in shifts]
    vs = []; ndims = []
    for i in range(k_reg):
        di = d_vec[i]
        up = [[ppow(us[k], e) for e in range(di + 1)] for k in range(t)]
        vp = [[[ppow(vs[l][k], e) for e in range(di // d_vec[l] + 1)] for k in range(t)] for l in range(i)]
        jtups = []
        def rec_j(idx, rem, cur):
            if idx == i: jtups.append((tuple(cur), rem)); return
            dl = d_vec[idx]
            for e in range(rem // dl + 1):
                cur.append(e); rec_j(idx + 1, rem - dl * e, cur); cur.pop()
        rec_j(0, di, [])
        gt = []
        for k in range(t):
            for jtup, rem in jtups:
                poly = up[k][rem]
                for l, e in enumerate(jtup):
                    if e > 0: poly = pmul(poly, vp[l][k][e])
                gt.append((k, poly))
        mg = sorted({m for _, poly in gt for m in poly})
        ns = nullspace_modp_fast([[gt[c][1].get(m, 0) for c in range(len(gt))] for m in mg])
        ndims.append(len(ns))
        if not ns: return
        cw = [rng.randint(1, 50000) for _ in ns]
        deltas = [{} for _ in range(t)]
        for cb, bvec in zip(cw, ns):
            for c, val in enumerate(bvec):
                if val: ks, poly = gt[c]; deltas[ks] = padd(deltas[ks], poly, (cb*val)%P)
        vc = dict(Vs[i]); vh = []
        for k in range(t): vh.append(dict(vc)); vc = padd(vc, deltas[k], 1)
        assert vc == Vs[i]
        if all(v_ == Vs[i] for v_ in vh): return
        vs.append(vh)
    maxN = max(N_list)
    up = [[ppow(us[k], e) for e in range(maxN + 1)] for k in range(t)]
    vp = [[[ppow(vs[l][k], e) for e in range(maxN // d_vec[l] + 1)] for k in range(t)] for l in range(k_reg)]
    for N in N_list:
        ot = []
        def rec_o(idx, rem, step, cur):
            if idx == k_reg:
                ot.append(pmul(cur, up[step][rem])); return
            dl = d_vec[idx]
            for e in range(rem // dl + 1):
                rec_o(idx + 1, rem - dl * e, step, cur if e == 0 else pmul(cur, vp[idx][step][e]))
        for step in range(t):
            rec_o(0, N, step, {(0,)*dim: 1})
        target = (N,) + (0,)*(dim - 1)
        mo = sorted({m for p in ot for m in p} | {target})
        rows = [[p.get(m, 0) for p in ot] + [1 if m == target else 0] for m in mo]
        piv, rk, _ = rref_modp_fast(rows)
        ok = (len(ot) not in piv)
        if ok:
            print(f"  [{label}] r={r} t={t} shifts={shifts} d={d_vec} nulls={ndims} N={N}: ok=TRUE rk={rk}/{len(mo)} cols={len(ot)} *** HIT!!! ***")
        else:
            print(f"  [{label}] r={r} t={t} shifts={shifts} d={d_vec} nulls={ndims} N={N}: ok=False rk={rk}/{len(mo)} cols={len(ot)}")

for shifts5 in [
    [0, 2, 1, 3, 2],
    [0, 1, 0, 2, 1],
    [0, 2, 1, 4, 3],
    [0, 1, 2, 0, 1],
    [0, 2, 0, 2, 1],
    [0, 1, 3, 2, 4],
]:
    test_nested_general(4, 5, shifts5, (2, 3), [10], label="r4t5")
    test_nested_general(5, 5, shifts5, (2, 3, 4), [13], label="r5t5")
    test_nested_general(5, 5, shifts5, (2, 2, 3), [13], label="r5t5")
    test_nested_general(5, 5, shifts5, (2, 3, 3), [13], label="r5t5")