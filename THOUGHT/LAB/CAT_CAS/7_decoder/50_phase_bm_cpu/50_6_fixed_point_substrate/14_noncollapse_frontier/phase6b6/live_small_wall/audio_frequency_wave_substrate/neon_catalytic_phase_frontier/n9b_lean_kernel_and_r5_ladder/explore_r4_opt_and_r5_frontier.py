#!/usr/bin/env python3
"""
1. Optimize r = 4, t = 6 -> x^{13} (Iterated Strang Chain):
   Test lams = [-2, 1, -2], [1, 2, 1], [-2, 3, -2], [2, 1, 2], [1, -3, 2], etc.
   Find minimal bad primes (can we get ONLY {2, 3} -> valid for ALL char >= 5?!) and minimal D!
2. Deep assault on r = 5 beating Vinciguerra log_9(4) = 0.630930:
   (a) Non-equal alpha Strang chains (e.g. alpha = [a1, -a1, a2, -a2, a3, -a3] or general closed derivation loops)
   (b) Nested triangular loops with REPEATED / NON-MONOTONIC u-shifts at t=5 (N=13), t=6 (N=18), t=7 (N=22)
   (c) Two-input-register (non-triangular) loops on (u1, u2, v1, v2) at t=5, 6, 7, 8!
   (d) Verify r=5, t=8 (cdeg=6) and r=5, t=6 (N=17) exact Strang chain law!
   (e) Check if ANY r=4 loop at t=5 (N=10), t=6 (N=14), t=7 (N=16), t=8 (N=20) breaks 0.698555!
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

def step_Q(r, y_vec, alpha, lam, x):
    deg = r - 1
    alpha = sp.Rational(alpha); lam = sp.Rational(lam)
    new_y = []
    for j in range(1, deg + 1):
        expr = (1 + lam) * math.comb(deg, j) * (alpha * x)**j
        for l in range(1, j + 1):
            expr += math.comb(deg - l, j - l) * (alpha * x)**(j - l) * y_vec[l - 1]
        new_y.append(sp.expand(expr))
    return new_y

print("==========================================================================")
print("1. OPTIMIZING r = 4, t = 6 -> x^{13} BAD PRIMES & DENOMINATOR D (cdeg=4)")
print("==========================================================================")
x, y1, y2, y3 = sp.symbols('x y1 y2 y3')
for lams in [
    [-2, 1, -2],   # 1+lam = [-1, 1, 2, 1, -1, -2] -> step primes ONLY {2, 3}!!
    [1, -4, 1],    # 1+lam = [2, 1, -3, 1, 2, -1]  -> step primes ONLY {2, 3}!!
    [-2, -2, 1],   # 1+lam = [-1, 1, -1, 1, 2, -2] -> step primes ONLY {2, 3}!!
    [2, -5, 2],    # 1+lam = [3, 1, -4, 1, 3, 0] -> degenerate! skip
    [-3, 2, -3],   # 1+lam = [-2, 1, 3, 1, -2, -3] -> step primes ONLY {2, 3}!!
    [1, 2, 1],     # 1+lam = [2, 1, 3, 1, 2, 5]    -> step primes {2, 3, 5}
    [2, -4, 2],    # 1+lam = [3, 1, -3, 1, 3, 1]   -> step primes ONLY {3}!!
    [3, -6, 3],    # 1+lam = [4, 1, -5, 1, 4, 1]
    [-2, 5, -2],   # 1+lam = [-1, 1, 6, 1, -1, 2]  -> step primes ONLY {2, 3}!!
    [-4, 5, -4],   # 1+lam = [-3, 1, 6, 1, -3, -2] -> step primes ONLY {2, 3}!!
]:
    S = sum(lams)
    if any(1 + l == 0 for l in lams) or (1 + S == 0):
        continue
    alphas = [1, -1, 1, -1, 1, -1]
    lam_full = [lams[0], 0, lams[1], 0, lams[2], S]
    c_vals = [3 * alphas[k] * (1 + lam_full[k]) for k in range(6)]
    yc = [y1, y2, y3]; st_Q = []
    for k in range(6):
        st_Q.append(yc)
        yc = step_Q(4, yc, alphas[k], lam_full[k], x)
    assert all(sp.expand(yc[i] - [y1, y2, y3][i]) == 0 for i in range(3))

    # Solve with cdeg = 4!
    N = 13
    terms_Q = []; meta_Q = []
    for k in range(6):
        y1k, y2k, y3k = st_Q[k]
        for e3 in range(N // 3 + 1):
            for e2 in range((N - 3 * e3) // 2 + 1):
                if e2 + e3 > 4: continue
                e1 = N - 3 * e3 - 2 * e2
                p = sp.Poly(sp.expand(y1k**e1 * y2k**e2 * y3k**e3), x, y1, y2, y3)
                terms_Q.append(p.as_dict()); meta_Q.append((k, e1, e2, e3))
    mons_Q = sorted({m for d in terms_Q for m in d} | {(N, 0, 0, 0)})
    mat_rows = [[sp.Rational(d.get(m, 0)) for d in terms_Q] + [sp.Rational(1 if m == (N, 0, 0, 0) else 0)] for m in mons_Q]
    dm = DomainMatrix.from_Matrix(sp.Matrix(mat_rows)).convert_to(sp.QQ)
    rref_dm, pivs = dm.rref()
    nc = len(terms_Q)
    if nc in pivs:
        print(f"  lams={lams} c={c_vals}: UNSOLVABLE at cdeg=4")
        continue
    rm = rref_dm.to_Matrix()
    sol_Q = [Fraction(0)] * nc
    for ri, ci in enumerate(pivs):
        v = rm[ri, nc]
        if v != 0: sol_Q[ci] = Fraction(int(v.p), int(v.q))
    D = 1
    for v in sol_Q:
        if v != 0: D = D // math.gcd(D, v.denominator) * v.denominator
    c_int = [int(v * D) for v in sol_Q]
    g = 0
    for v in c_int: g = math.gcd(g, abs(v))
    D //= g
    nz = sum(1 for v in c_int if v != 0)
    print(f"  lams={lams} c={c_vals}: SOLVED! nz={nz}, D={D} ({len(str(D))} digits), factors(D)={sp.factorint(D)}")

print("\n==========================================================================")
print("2. GENERALIZED STRANG CHAINS (NON-EQUAL ALPHAS & HIGHER-DEGREE P(u)) ON r=5")
print("==========================================================================")
def step_poly_modp(r, y_polys, alpha, lam):
    dim = r; deg = r - 1; new_y = []
    alpha_m = alpha % P; lam_m = lam % P; one_plus_lam = (1 + lam_m) % P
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

# Wait: what about NON-EQUAL alpha pairs? E.g., alpha = [a1, -a1, a2, -a2, a3, -a3]?!
# Wait: with alpha = [a1, -a1, a2, -a2, a3, -a3]:
#   R = [0, -a1, 0, -a2, 0, -a3, 0]!
#   For the loop to close: sum_{k=0}^5 (lam_{k+1} - lam_k) (u + R_k x)^4 == 0!
#   Notice at odd k (R = -a_j distinct), need lam_{2j} = lam_{2j-1}, which merges them!
#   So distinct a_j collapses unless a_1 = a_2 = a_3 (which is our alternating chain!) OR t >= 2r!
# What about a 2-variable Strang loop on r = 5 registers (O, u1, u2, v1, v2) where BOTH u1 and u2 get x?!
# Let's test!
print("Testing 2-base-variable non-triangular loops on r = 5: (O, u1, u2, v1, v2)...")
rng = random.Random(777)

def test_2base_r5(t, ops, N_list, label=""):
    """
    ops: list of t tuples (which_base in {0, 1}, alpha, d1, d2) or general 2-variable triangular/parallel!
    Wait: suppose u1 gets accesses at steps S1, u2 gets accesses at steps S2 (|S1| + |S2| = t).
    Between accesses, v1 and v2 can be updated by ANY polynomials in (u1, u2) that sum to 0!
    EVEN BETTER: u1 and u2 have weight 1, v1 has weight d1, v2 has weight d2!
    Wait: can u1 read u2 (no, linear combo of u1, u2 doesn't change span unless nonlinear!)?
    Wait: if u1 and u2 only shift by alpha_k x and beta_k x, then at step k:
      u1_k = u1 + s1_k * x,  u2_k = u2 + s2_k * x.
    And v1 <- v1 + P_{1,k}(u1_k, u2_k) (homog deg d1, summing to 0!)
    And v2 <- v2 + P_{2,k}(u1_k, u2_k, v1_k) (homog deg d2, summing to 0!)
    """
    dim = 5  # (x, u1, u2, v1, v2)
    X = {(1,0,0,0,0): 1}; U1 = {(0,1,0,0,0): 1}; U2 = {(0,0,1,0,0): 1}
    V1 = {(0,0,0,1,0): 1}; V2 = {(0,0,0,0,1): 1}
    shifts1, shifts2, d1, d2 = ops
    u1s = [padd(U1, X, s) for s in shifts1]
    u2s = [padd(U2, X, s) for s in shifts2]

    # Solve nullspace for v1 (homog deg d1 in u1_k, u2_k)
    gt1 = []
    for k in range(t):
        for a in range(d1 + 1):
            gt1.append((k, pmul(ppow(u1s[k], a), ppow(u2s[k], d1 - a))))
    m1 = sorted({m for _, p in gt1 for m in p})
    ns1 = nullspace_modp_fast([[gt1[c][1].get(m, 0) for c in range(len(gt1))] for m in m1])
    if not ns1:
        print(f"  [{label}] no v1 nullspace"); return
    c1 = [rng.randint(1, 10000) for _ in ns1]
    d1s = [{} for _ in range(t)]
    for cb, bvec in zip(c1, ns1):
        for c, val in enumerate(bvec):
            if val: ks, poly = gt1[c]; d1s[ks] = padd(d1s[ks], poly, (cb*val)%P)
    vc1 = dict(V1); v1s = []
    for k in range(t): v1s.append(dict(vc1)); vc1 = padd(vc1, d1s[k], 1)
    assert vc1 == V1

    # Solve nullspace for v2 (homog deg d2 in u1_k, u2_k, v1_k)
    gt2 = []
    for k in range(t):
        for e1 in range(d2 // d1 + 1):
            rem = d2 - d1 * e1
            vp = ppow(v1s[k], e1)
            for a in range(rem + 1):
                gt2.append((k, pmul(vp, pmul(ppow(u1s[k], a), ppow(u2s[k], rem - a)))))
    m2 = sorted({m for _, p in gt2 for m in p})
    ns2 = nullspace_modp_fast([[gt2[c][1].get(m, 0) for c in range(len(gt2))] for m in m2])
    if not ns2:
        print(f"  [{label}] no v2 nullspace"); return
    c2 = [rng.randint(1, 10000) for _ in ns2]
    d2s = [{} for _ in range(t)]
    for cb, bvec in zip(c2, ns2):
        for c, val in enumerate(bvec):
            if val: ks, poly = gt2[c]; d2s[ks] = padd(d2s[ks], poly, (cb*val)%P)
    vc2 = dict(V2); v2s = []
    for k in range(t): v2s.append(dict(vc2)); vc2 = padd(vc2, d2s[k], 1)
    assert vc2 == V2

    # Test output degrees N
    maxN = max(N_list)
    for N in N_list:
        ot = []
        for k in range(t):
            u1p = [ppow(u1s[k], e) for e in range(N + 1)]
            u2p = [ppow(u2s[k], e) for e in range(N + 1)]
            v1p = [ppow(v1s[k], e) for e in range(N // d1 + 1)]
            v2p = [ppow(v2s[k], e) for e in range(N // d2 + 1)]
            for e2 in range(N // d2 + 1):
                for e1 in range((N - d2*e2) // d1 + 1):
                    rem = N - d2*e2 - d1*e1
                    pv = pmul(v1p[e1], v2p[e2])
                    for a in range(rem + 1):
                        ot.append(pmul(pv, pmul(u1p[a], u2p[rem - a])))
        target = (N, 0, 0, 0, 0)
        mo = sorted({m for p in ot for m in p} | {target})
        rows = [[p.get(m, 0) for p in ot] + [1 if m == target else 0] for m in mo]
        piv, rk, _ = rref_modp_fast(rows)
        ok = (len(ot) not in piv)
        print(f"  [{label}] t={t} d=({d1},{d2}) ns=({len(ns1)},{len(ns2)}) N={N:2d}: ok={ok} rk={rk}/{len(mo)} cols={len(ot)} eps={math.log(t)/math.log(N):.6f}")

# Test 2-base walks on Z^2 of length t=4, 5, 6 (only ONE coordinate changes per step = 1 access per step!)
# t=4 rectangle: (0,0) -> (1,0) -> (1,1) -> (0,1) -> (0,0)
test_2base_r5(4, ([0, 1, 1, 0], [0, 0, 1, 1], 2, 3), [7, 8, 9, 10], label="2base t4 rect")
# t=5: can't close axis-aligned 2D walk in 5 steps unless non-unit steps!
# (0,0) -> (1,0) -> (1,1) -> (2,1) -> (2,0) -> (0,0) (steps: +x1, +x2, +x1, -x2, -2*x1 -> 5 accesses!)
test_2base_r5(5, ([0, 1, 1, 2, 2], [0, 0, 1, 1, 0], 2, 3), [10, 11, 12, 13], label="2base t5 d=(2,3)")
# t=6: (0,0) -> (1,0) -> (1,1) -> (2,1) -> (2,2) -> (0,2) -> (0,0)
test_2base_r5(6, ([0, 1, 1, 2, 2, 0], [0, 0, 1, 1, 2, 2], 2, 3), [13, 14, 15, 16, 17], label="2base t6 d=(2,3)")
