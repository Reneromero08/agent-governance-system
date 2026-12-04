#!/usr/bin/env python3
"""
1. EXACT Q-VERIFICATION & LITERAL DEF. 2.2 COMPILATION of r = 4, t = 6 -> x^{13}
   (log_13(6) = 0.698555 < 0.70 < 0.706227 < 0.712414 — SHATTERS BOTH VINCIGUERRA & N8-B!)
2. ATTACK r = 5, t = 5 -> x^{13} (log_13(5) = 0.627494 < Vinciguerra log_9(4) = 0.630930!)
   and r = 4, t = 5 -> x^{10} (log_10(5) = 0.698970!)
   via 5-step repeated-R Strang loops (R = [0, 1, 2, 0, 1, 0] etc.)!
3. CHECK r = 6, t = 6 with cdeg = 5, 6 (can it reach N = 23 -> log_23(6) = 0.571444 < 0.578130?!)
   and r = 5, t = 8 with cdeg = 4, 5!
"""
import math
import random
from fractions import Fraction
import numpy as np
import sympy as sp
from sympy.polys.matrices import DomainMatrix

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

def step_poly_coeffs_modp(r, y_polys, alpha, lam):
    dim = r; deg = r - 1; new_y = []
    alpha_m = alpha % P; lam_m = lam % P
    one_plus_lam = (1 + lam_m) % P
    for j in range(1, deg + 1):
        p = {}
        c0 = (one_plus_lam * math.comb(deg, j) % P * pow(alpha_m, j, P)) % P
        if c0: p[(j,) + (0,)*(dim - 1)] = c0
        for l in range(1, j + 1):
            cl = (math.comb(deg - l, j - l) * pow(alpha_m, j - l, P)) % P
            if cl:
                shift_x = j - l
                for mon, val in y_polys[l - 1].items():
                    nmon = (mon[0] + shift_x,) + mon[1:]
                    nv = (p.get(nmon, 0) + cl * val) % P
                    if nv: p[nmon] = nv
                    else: p.pop(nmon, None)
        new_y.append(p)
    return new_y

def test_general_loop(r, alphas, lams, N_list, max_c_deg=None, label=""):
    t = len(alphas); dim = r
    for k in range(t):
        if alphas[k] % P == 0 or (1 + lams[k]) % P == 0:
            return
    y0 = [{tuple(1 if idx == j else 0 for idx in range(dim)): 1} for j in range(1, r)]
    yc = y0; states = []
    for k in range(t):
        states.append(yc)
        yc = step_poly_coeffs_modp(r, yc, alphas[k], lams[k])
    assert yc == y0, f"{label}: loop did not close!"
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
        print(f"  [{label}] r={r} t={t} N={N:2d} (cdeg={max_c_deg}): ok={ok} rk={rk}/{len(mo)} cols={len(ot)} eps={eps:.6f}{beat}")

print("==========================================================================")
print("PART 1: EXACT Q-VERIFICATION OF r = 4, t = 6 -> x^{13} (log_13 6 = 0.698555!!)")
print("==========================================================================")
# First check minimum cdeg needed for r=4, t=6 -> x^{13} with lams = [1, 2, 1]!
for cdeg in [2, 3, 4, None]:
    test_general_loop(4, [1, -1, 1, -1, 1, -1], [1, 0, 2, 0, 1, 4], [13], max_c_deg=cdeg, label=f"r4 t6 lams=[1,2,1] cdeg={cdeg}")

# NOW SOLVE OVER EXACT Q (SymPy QQ DomainMatrix) AND COMPILE INTO LITERAL DEF 2.2 INSTRUCTIONS!
x, y1, y2, y3, o = sp.symbols('x y1 y2 y3 o')

def step_Q(r, y_vec, alpha, lam):
    """Exact Q-action of exp(x D_{alpha, lam*alpha}) on P(u) = u^{r-1} + y1 u^{r-2} + ... + y_{r-1}."""
    deg = r - 1
    alpha = sp.Rational(alpha); lam = sp.Rational(lam)
    new_y = []
    for j in range(1, deg + 1):
        expr = (1 + lam) * math.comb(deg, j) * (alpha * x)**j
        for l in range(1, j + 1):
            expr += math.comb(deg - l, j - l) * (alpha * x)**(j - l) * y_vec[l - 1]
        new_y.append(sp.expand(expr))
    return new_y

def compile_step_to_def22(r, alpha, lam):
    """
    By Vinciguerra Lemma 2.7 (lem:one-call-implementation), implement exp(x D)
    on (y_1, ..., y_{r-1}) using:
      1. Triangular automorphism Pi: y_i -> V_i(y_1, ..., y_i) = sum_{n>=0} ((-y_1/c)^n / n!) D^n(y_i)
         where c = D(y_1) = (r-1) * alpha * (1 + lam) != 0!
         Notice V_1 = y_1, and V_i = y_i + h_i(y_1, ..., y_{i-1})!
         So Pi is a sequence of (r-2) triangular basic instructions (order i = r-1 down to 2: y_i <- y_i + h_i(y_1..y_{i-1}))!
      2. ONE input access: y_1 <- y_1 + c * x!
      3. Inverse Pi^{-1}: apply i = 2 up to r-1: y_i <- y_i - h_i(y_1..y_{i-1})!
    Verify SYMBOLICALLY that Pi^{-1} o (y_1 += c*x) o Pi == step_Q(r, y, alpha, lam) IDENTICALLY!
    """
    deg = r - 1
    alpha = sp.Rational(alpha); lam = sp.Rational(lam)
    c = deg * alpha * (1 + lam)
    assert c != 0
    ys = sp.symbols(f'Y1:{r}')  # Y1, ..., Y_{r-1}
    # Compute D^n(Y_i):
    # Recall D(P) = alpha * dP/du + lam*alpha * d(u^{r-1})/du
    # So D(Y_1) = (r-1)*alpha*(1 + lam) = c
    #    D(Y_j) = (r-j)*alpha*Y_{j-1}  for j >= 2!
    def apply_D(expr):
        res = sp.Integer(0)
        res += sp.diff(expr, ys[0]) * c
        for j in range(1, deg):
            res += sp.diff(expr, ys[j]) * ((deg - j) * alpha * ys[j - 1])
        return sp.expand(res)

    h_polys = {}  # h_i for i = 2..deg (0-indexed: 1..deg-1)
    for idx in range(1, deg):
        # V_{idx} = sum_{n>=0} ((-Y1/c)^n / n!) D^n(Y_{idx})
        cur = ys[idx]
        V_expr = sp.Integer(0)
        fact = 1
        for n in range(idx + 2):
            V_expr += ((-ys[0] / c)**n / fact) * cur
            cur = apply_D(cur)
            fact *= (n + 1)
        V_expr = sp.expand(V_expr)
        h_expr = sp.expand(V_expr - ys[idx])
        assert sp.diff(h_expr, ys[idx]) == 0, f"h_{idx+1} depends on Y_{idx+1}!"
        for k_hi in range(idx + 1, deg):
            assert sp.diff(h_expr, ys[k_hi]) == 0, f"h_{idx+1} depends on higher Y_{k_hi+1}!"
        h_polys[idx] = h_expr

    # Symbolically execute Pi -> (Y1 += c*x) -> Pi^{-1} on (y1, ..., y_{r-1})!
    st = list(ys)
    # Pi: idx = deg-1 down to 1: st[idx] <- st[idx] + h_polys[idx](st)
    for idx in range(deg - 1, 0, -1):
        sub_map = {ys[m]: st[m] for m in range(idx)}
        st[idx] = sp.expand(st[idx] + h_polys[idx].subs(sub_map))
    # 1 input access: st[0] <- st[0] + c * x
    st[0] = sp.expand(st[0] + c * x)
    # Pi^{-1}: idx = 1 up to deg-1: st[idx] <- st[idx] - h_polys[idx](st)
    for idx in range(1, deg):
        sub_map = {ys[m]: st[m] for m in range(idx)}
        st[idx] = sp.expand(st[idx] - h_polys[idx].subs(sub_map))

    # Compare against step_Q!
    expected = step_Q(r, ys, alpha, lam)
    for idx in range(deg):
        assert sp.expand(st[idx] - expected[idx]) == 0, f"Mismatch at register {idx+1}: {st[idx]} vs {expected[idx]}"
    return c, h_polys

# Verify exact Q compilation of r=4, t=6, lams=[1, 2, 1]!
alphas_46 = [1, -1, 1, -1, 1, -1]
lams_46 = [1, 0, 2, 0, 1, 4]
print("\nVerifying literal Def 2.2 compilation of all 6 steps for r=4, t=6, lams=[1, 2, 1]:")
for k in range(6):
    c_k, h_k = compile_step_to_def22(4, alphas_46[k], lams_46[k])
    print(f"  step {k}: alpha={alphas_46[k]:+d}, lam={lams_46[k]}, c={c_k}, h2={h_k[1]}, h3={h_k[2]}")

# Solve exact Q output polynomials F_0..F_5 for r=4, t=6 -> x^{13} with cdeg=4 (or 3)!
# Wait: let's check if cdeg=4 suffices over Q!
y0_4 = [y1, y2, y3]
yc = y0_4; st_Q = []
for k in range(6):
    st_Q.append(yc)
    yc = step_Q(4, yc, alphas_46[k], lams_46[k])
assert all(sp.expand(yc[i] - y0_4[i]) == 0 for i in range(3)), "Exact Q loop did not close!"
print("Exact Q loop closed IDENTICALLY in Q[x, y1, y2, y3]!")

# Build exact Q linear system for N = 13 (with cdeg = 4, or full)!
# First check what cdeg worked above (we'll know from output), let's try full (only 126 cols, fast in QQ!).
N = 13
terms_Q = []
meta_Q = []
for k in range(6):
    y1k, y2k, y3k = st_Q[k]
    for e3 in range(N // 3 + 1):
        for e2 in range((N - 3 * e3) // 2 + 1):
            e1 = N - 3 * e3 - 2 * e2
            p = sp.Poly(sp.expand(y1k**e1 * y2k**e2 * y3k**e3), x, y1, y2, y3)
            terms_Q.append(p.as_dict())
            meta_Q.append((k, e1, e2, e3))
mons_Q = sorted({m for d in terms_Q for m in d} | {(N, 0, 0, 0)})
mat_rows = [[sp.Rational(d.get(m, 0)) for d in terms_Q] + [sp.Rational(1 if m == (N, 0, 0, 0) else 0)] for m in mons_Q]
dm = DomainMatrix.from_Matrix(sp.Matrix(mat_rows)).convert_to(sp.QQ)
rref_dm, pivs = dm.rref()
n_cols = len(terms_Q)
if n_cols in pivs:
    print("!!! UNSOLVABLE OVER Q (WAS A MOD-P FLUKE) !!!")
else:
    rref_mat = rref_dm.to_Matrix()
    sol_Q = [Fraction(0)] * n_cols
    for ri, ci in enumerate(pivs):
        val = rref_mat[ri, n_cols]
        if val != 0:
            sol_Q[ci] = Fraction(int(val.p), int(val.q))
    D = 1
    for v in sol_Q:
        if v != 0: D = D // math.gcd(D, v.denominator) * v.denominator
    c_int = [int(v * D) for v in sol_Q]
    g = 0
    for v in c_int: g = math.gcd(g, abs(v))
    c_int = [v // g for v in c_int]; D //= g
    # Replay EXACTLY in Z[x, y1, y2, y3]!
    total_O = sp.Integer(0)
    nz = 0
    for ci, (k, e1, e2, e3) in zip(c_int, meta_Q):
        if ci != 0:
            nz += 1
            y1k, y2k, y3k = st_Q[k]
            total_O += ci * y1k**e1 * y2k**e2 * y3k**e3
    diff = sp.expand(total_O - D * x**13)
    assert diff == 0, f"EXACT Q REPLAY FAILED: {diff}"
    print(f"*** EXACT Q WORLD RECORD CERTIFIED: x^13 in RP^pass_Q(4, 6)!! ***")
    print(f"    eps = log_13(6) = {math.log(6)/math.log(13):.10f} < 0.70 < 0.706227 < 0.712414!!")
    print(f"    nonzero terms = {nz}, D = {D} ({len(str(D))} digits), factors(D) = {sp.factorint(D)}")

print("\n==========================================================================")
print("PART 2: ATTACK r = 5, t = 5 -> x^{13} AND r = 4, t = 5 -> x^{10} (5-STEP LOOPS!)")
print("==========================================================================")
# 5-step closed loop R = [0, 1, 2, 0, 1, 0]: alphas = [-1, -1, 2, -1, 1], lams = [a, b, b, c, c + a - b]!
for a, b, c in [(1, 2, 3), (1, 0, 2), (2, 0, 3), (1, 3, 0), (1, 2, 0), (0, 2, 3), (2, 5, 7)]:
    lams5 = [a, b, b, c, c + a - b]
    test_general_loop(4, [-1, -1, 2, -1, 1], lams5, [9, 10], max_c_deg=None, label=f"r4 t5 R012010 l={lams5}")
    test_general_loop(5, [-1, -1, 2, -1, 1], lams5, [11, 12, 13], max_c_deg=None, label=f"r5 t5 R012010 l={lams5}")

# Also test 5-step loop with 3 values: R = [0, 1, -1, 0, 1, 0] => alphas = [-1, 2, -1, -1, 1], SAME closure lams = [a, b, b, c, c+a-b]!
for a, b, c in [(1, 0, 2), (1, 2, 3), (2, 0, 5)]:
    lams5 = [a, b, b, c, c + a - b]
    test_general_loop(4, [-1, 2, -1, -1, 1], lams5, [9, 10], max_c_deg=None, label=f"r4 t5 R01m1010 l={lams5}")
    test_general_loop(5, [-1, 2, -1, -1, 1], lams5, [11, 12, 13], max_c_deg=None, label=f"r5 t5 R01m1010 l={lams5}")

# Also test r=6, t=6 with cdeg=5, 6 (can it hit N=23?) and r=5, t=8 with cdeg=4, 5!
print("\n==========================================================================")
print("PART 3: TEST r = 6, t = 6 (cdeg=5,6) AND r = 5, t = 8 (cdeg=4,5)")
print("==========================================================================")
test_general_loop(6, [1, -1, 1, -1, 1, -1], [1, 2, 1, 0, 0, 0][:0] + [1, 0, 2, 0, 1, 4], [21, 22, 23], max_c_deg=5, label="r6 t6 c5 [1,2,1]")
test_general_loop(5, [1, -1, 1, -1, 1, -1, 1, -1], [1, 0, 2, 0, 2, 0, 1, 6], [23, 25, 27, 28], max_c_deg=4, label="r5 t8 c4 [1,2,2,1]")
test_general_loop(5, [1, -1, 1, -1, 1, -1, 1, -1], [1, 0, 2, 0, 2, 0, 1, 6], [25, 27, 28], max_c_deg=5, label="r5 t8 c5 [1,2,2,1]")
