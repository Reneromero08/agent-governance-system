#!/usr/bin/env python3
"""
THE GENERAL UNIPOTENT MATRIX LOOP ATTACK: prod_{k=1}^t exp(x M_k) = I_r!

Each M_k is an r x r strictly lower-triangular subdiagonal (weighted-homogeneous) matrix:
  (M_k)_{j, j-1} = m_{k, j}  (for j = 1, ..., r-1),  with c_k = m_{k, 1} != 0!
Every exp(x M_k) is a triangular locally nilpotent derivation with D_k(y_1) = c_k != 0,
hence implementable with EXACTLY ONE input access by Vinciguerra Lemma 2.7!
And EVERY intermediate state (y_1^{(k)}, ..., y_{r-1}^{(k)}) is AFFINE-LINEAR in y^{(0)}!

Look at the PALINDROMIC t = 5 loop:
  exp(x M_1) exp(x M_2) exp(x M_3) exp(x M_2) exp(x M_1) = I_r,
  with M_3 = -2*(M_1 + M_2)!
  * Linear x^1 term vanishes IDENTICALLY!
  * Quadratic x^2 term vanishes IDENTICALLY by palindrome symmetry!
  * Quartic x^4 term vanishes IDENTICALLY by palindrome symmetry!
  * For r = 4: ONLY 1 cubic equation (entry (3, 0) of x^3) in 6 params!
  * For r = 5: ONLY 2 cubic equations (entries (3, 0) and (4, 1) of x^3) in 8 params!
  * For r = 6: ONLY 3 cubic + 1 quintic = 4 equations in 10 params!

AND we can ALSO test:
  * Asymmetric t = 5 loops (with M_5 = -log(exp(M_1)...exp(M_4)) when log is subdiagonal!)
  * Palindromic + general t = 4 and t = 6 loops with independent subdiagonals!
  * EVEN MORE GENERAL: lower-triangular nilpotent M_k (still linear in y_1..y_{r-1}, not just subdiagonal?
    No, weighted-homogeneous requires subdiagonal! What about non-homogeneous lower-triangular? We can test too!).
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

def mat_exp_subdiag_modp(r, sub):
    """
    Compute exp(x M) where M_{j, j-1} = sub[j-1] (j=1..r-1).
    Since M is weighted-homogeneous of degree 1, entry (i, j) (i >= j) is
      c_{i,j} * x^{i - j}
    where c_{i,j} = (prod_{l=j+1}^i sub[l-1]) / (i - j)!.
    We store the coefficient matrix C (so actual matrix is C_{i,j} * x^{i-j}).
    """
    C = [[0] * r for _ in range(r)]
    for i in range(r):
        C[i][i] = 1
        prod = 1
        fact = 1
        for d in range(1, i + 1):
            # entry (i, i-d) uses sub[i-d], ..., sub[i-1]
            prod = (prod * sub[i - d]) % P
            fact = (fact * d) % P
            C[i][i - d] = (prod * modinv(fact)) % P
    return C

def mat_mul_modp(A, B, r):
    """Multiply two lower-triangular weighted matrices (entry (i,j) has implicit x^{i-j})."""
    C = [[0] * r for _ in range(r)]
    for i in range(r):
        for j in range(i + 1):
            s = 0
            for k in range(j, i + 1):
                s = (s + A[i][k] * B[k][j]) % P
            C[i][j] = s
    return C

def is_identity_modp(A, r):
    for i in range(r):
        for j in range(r):
            if A[i][j] != (1 if i == j else 0):
                return False
    return True

def test_unipotent_loop(r, sub_list, N_list, max_c_deg=None, label=""):
    """
    sub_list: list of t subdiagonal vectors (length r-1 each).
    Verifies prod exp(x M_k) == I_r and all c_k = sub[0] != 0, then tests output degree N!
    NOTE: Matrix acts on column vector (1, y_1, ..., y_{r-1})^T:
      state_0 = I_r, state_{k+1} = exp(x M_k) @ state_k (Wait: check order!
      In operator notation, step k replaces y -> exp(x D_k)(y).
      Since D_k(y_j) = m_{k,j} y_{j-1}, the matrix acting on the vector of variables (1, y_1, ..., y_{r-1})^T
      updates v_new = exp(x M_k) v_old — Wait: when you apply step 2 AFTER step 1 to a register machine,
      the current register values get transformed by step 2, i.e., ring hom composition:
        phi_2(phi_1(y)) = phi_2(E_1 y) = E_1 (phi_2(y)) = E_1 E_2 y!
      Either order is a valid closed loop as long as the product is I_r!).
    """
    t = len(sub_list)
    for k, sub in enumerate(sub_list):
        if sub[0] % P == 0:
            return
    Es = [mat_exp_subdiag_modp(r, sub) for sub in sub_list]
    # Track cumulative product S_0 = I, S_{k+1} = S_k @ E_k
    S = [[1 if i == j else 0 for j in range(r)] for i in range(r)]
    states_mat = []
    for k in range(t):
        states_mat.append(S)
        S = mat_mul_modp(S, Es[k], r)
    if not is_identity_modp(S, r):
        print(f"  [{label}] NOT CLOSED! final S = {S}")
        return

    # Convert state matrices to sparse polynomials in (x, y_1, ..., y_{r-1})
    dim = r
    states = []
    for k in range(t):
        Sk = states_mat[k]
        y_polys = []
        for i in range(1, r):
            poly = {}
            for j in range(i + 1):
                c = Sk[i][j]
                if c:
                    if j == 0:
                        mon = (i,) + (0,)*(dim - 1)
                    else:
                        mon = (i - j,) + tuple(1 if idx == j else 0 for idx in range(1, dim))
                    poly[mon] = c
            y_polys.append(poly)
        states.append(y_polys)

    maxN = max(N_list)
    y_pows = [[[ppow(states[k][j], e) for e in range(maxN // (j + 1) + 1)] for j in range(r - 1)] for k in range(t)]
    vinc_eps = math.log(4) / math.log(2 * r - 1)
    for N in N_list:
        ot = []
        def rec_rev(j, rem, cdeg, step, cur_poly):
            if j == 0:
                ot.append(pmul(cur_poly, y_pows[step][0][rem]))
                return
            w = j + 1
            max_e = rem // w
            if max_c_deg is not None:
                max_e = min(max_e, max_c_deg - cdeg)
            for e in range(max_e + 1):
                np_ = cur_poly if e == 0 else pmul(cur_poly, y_pows[step][j][e])
                rec_rev(j - 1, rem - w * e, cdeg + e, step, np_)
        for step in range(t):
            rec_rev(r - 2, N, 0, step, {(0,)*dim: 1})
        target = (N,) + (0,)*(dim - 1)
        mo = sorted({m for p in ot for m in p} | {target})
        rows = [[p.get(m, 0) for p in ot] + [1 if m == target else 0] for m in mo]
        piv, rk, _ = rref_modp_fast(rows)
        ok = (len(ot) not in piv)
        eps = math.log(t) / math.log(N)
        beat = " *** BEATS VINCIGUERRA!!! ***" if (ok and eps < vinc_eps) else (" (ok)" if ok else "")
        print(f"  [{label}] r={r} t={t} N={N:2d} (cdeg={max_c_deg}): ok={ok} rk={rk}/{len(mo)} cols={len(ot)} eps={eps:.6f} (vinc={vinc_eps:.6f}){beat}")

print("=== 1. SOLVE SYMBOLIC PALINDROMIC t=5 EQUATION: exp(M1) exp(M2) exp(-2(M1+M2)) exp(M2) exp(M1) = I ===")
# First compute exact symbolic product for r = 5 (covers r = 4 too as top-left 4x4 block!)
m1 = sp.symbols('c1 a1 b1 d1')
m2 = sp.symbols('c2 a2 b2 d2')
m3 = [-2*(u + v) for u, v in zip(m1, m2)]

def sym_exp(sub):
    r = len(sub) + 1
    M = sp.zeros(r, r)
    for i in range(r):
        M[i, i] = 1
        prod = sp.Integer(1)
        fact = 1
        for d in range(1, i + 1):
            prod *= sub[i - d]
            fact *= d
            M[i, i - d] = prod / fact
    return M

E1 = sym_exp(m1)
E2 = sym_exp(m2)
E3 = sym_exp(m3)
Prod5 = sp.expand(E1 * E2 * E3 * E2 * E1)
print("Strictly lower-triangular entries of E1*E2*E3*E2*E1 for r=5:")
for i in range(1, 5):
    for j in range(i):
        val = sp.factor(Prod5[i, j])
        if val != 0:
            print(f"  entry ({i}, {j}) [x^{i-j}]: {val}")

print("\n=== 2. TEST EXACT RATIONAL PALINDROMIC t=5 LOOPS ON r=4 AND r=5!! ===")
# Solve Prod5[3, 0] == 0 for r=4, and BOTH Prod5[3, 0] == 0 AND Prod5[4, 1] == 0 for r=5!
eq_30 = sp.simplify(Prod5[3, 0])
eq_41 = sp.simplify(Prod5[4, 1])
eq_40 = sp.simplify(Prod5[4, 0])
print(f"  Check x^4 entry (4,0) == 0? {eq_40 == 0}")

# Notice eq_30 is LINEAR in b2 (and b1)! And eq_41 is LINEAR in d2 (and d1)!!
# WAIT A SECOND!! CHECK IF eq_30 IS LINEAR IN b2 AND eq_41 IS LINEAR IN d2!!
sol_b2 = sp.solve(eq_30, m2[2])
print("  Solve (3,0)=0 for b2:", sol_b2)
sol_d2 = sp.solve(eq_41, m2[3])
print("  Solve (4,1)=0 for d2:", sol_d2)

# Plug in several generic integer choices for (c1, a1, b1, d1, c2, a2)!
rng = random.Random(2026)
print("\n--- Testing r = 4, t = 5 palindromic unipotent loops (target N = 10 -> 0.698970!) ---")
for c1v, a1v, b1v, c2v, a2v in [
    (1, 2, 3, 2, 1),
    (1, 3, 1, 2, -1),
    (1, 1, 2, 3, -2),
    (1, 0, 1, 2, 3),  # a1=0!
    (1, 2, 0, 2, 1),  # b1=0!
]:
    subs_d = {m1[0]: c1v, m1[1]: a1v, m1[2]: b1v, m2[0]: c2v, m2[1]: a2v}
    if not sol_b2: continue
    b2v = sp.simplify(sol_b2[0].subs(subs_d))
    if b2v == sp.zoo or b2v == sp.nan or b2v.has(sp.oo): continue
    s1 = [c1v % P, a1v % P, (int(b1v)) % P]
    b2_mod = (int(b2v.p) * modinv(int(b2v.q))) % P
    s2 = [c2v % P, a2v % P, b2_mod]
    s3 = [(-2 * (x + y)) % P for x, y in zip(s1, s2)]
    test_unipotent_loop(4, [s1, s2, s3, s2, s1], [8, 9, 10, 11], label=f"r4 t5 pal {(c1v,a1v,b1v,c2v,a2v)}")

print("\n--- Testing r = 5, t = 5 palindromic unipotent loops (target N = 13 -> 0.627494 < Vinciguerra 0.630930!) ---")
for c1v, a1v, b1v, d1v, c2v, a2v in [
    (1, 2, 3, 5, 2, 1),
    (1, 3, 2, 1, 2, -1),
    (1, 1, 2, 3, 3, -2),
    (1, 2, 0, 1, 3, 1),
    (2, 1, 3, 2, -1, 4),
]:
    subs_d = {m1[0]: c1v, m1[1]: a1v, m1[2]: b1v, m1[3]: d1v, m2[0]: c2v, m2[1]: a2v}
    b2v = sp.simplify(sol_b2[0].subs(subs_d))
    if b2v.has(sp.zoo, sp.oo, sp.nan): continue
    subs_d[m2[2]] = b2v
    d2v = sp.simplify(sol_d2[0].subs(subs_d))
    if d2v.has(sp.zoo, sp.oo, sp.nan): continue
    s1 = [c1v % P, a1v % P, b1v % P, d1v % P]
    s2 = [c2v % P, a2v % P, (int(b2v.p)*modinv(int(b2v.q))) % P, (int(d2v.p)*modinv(int(d2v.q))) % P]
    s3 = [(-2 * (x + y)) % P for x, y in zip(s1, s2)]
    # Check non-degenerate
    if s3[0] == 0: continue
    test_unipotent_loop(5, [s1, s2, s3, s2, s1], [10, 11, 12, 13, 14], max_c_deg=None, label=f"r5 t5 pal {(c1v,a1v,b1v,d1v,c2v,a2v)}")

print("\n=== 3. ALSO TEST GENERAL (NON-PALINDROMIC) t = 4 AND t = 5 UNIPOTENT LOOPS ON r=4, r=5! ===")
# For t=4: exp(M1) exp(M2) exp(M3) exp(M4) = I_5!
# Notice Vinciguerra's t=4 has M3 = M1, M4 = -(2*M1 + M2)!
# What if M1, M2, M3, M4 are GENERAL (distinct subdiagonals, not locked to alpha*(r-j))?!
# Solve exp(M1) exp(M2) exp(M1) = exp(D) where D is subdiagonal!
# Check symbolically: E1*E2*E1 = exp(D)?
E4_prod = sp.expand(E1 * E2 * E1)
# For E1*E2*E1 to equal exp(D) for some subdiagonal D:
# D must equal (E1*E2*E1 - I) at subdiagonal (entries (i, i-1)) = 2*M1 + M2!
D_sub = [2*u + v for u, v in zip(m1, m2)]
ED = sym_exp(D_sub)
Diff4 = sp.expand(E4_prod - ED)
print("For t=4 palindromic exp(M1)exp(M2)exp(M1)exp(-(2M1+M2)) = I_5, nonzero residuals:")
for i in range(1, 5):
    for j in range(i):
        val = sp.factor(Diff4[i, j])
        if val != 0:
            print(f"  entry ({i}, {j}): {val}")
