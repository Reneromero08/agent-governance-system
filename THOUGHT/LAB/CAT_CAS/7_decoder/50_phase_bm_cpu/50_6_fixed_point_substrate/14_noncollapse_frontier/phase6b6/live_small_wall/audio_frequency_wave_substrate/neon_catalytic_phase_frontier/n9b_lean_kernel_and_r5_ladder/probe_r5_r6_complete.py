#!/usr/bin/env python3
"""
Complete systematic audit of the r = 5 and r = 6 frontiers:
  1. Exact parallel Pascal-row shear degree table N_par(r, t) for r = 5 (t = 6..11) and r = 6 (t = 7..10)
     across (2,4,6), (3,6,9), (2,3,5), (3,5,7), (2,4,8), (3,4,6), (3,5,6), (2,3,4,5), (2,4,6,8), etc.
  2. Test Iterated Strang Chain at r = 5, t = 8 (cdeg = 6 -> N = 25?) and r = 6, t = 6 (cdeg = 4 -> N = 21)
     and r = 7, t = 6 (cdeg = 4 -> N = 25?) to confirm the UNIVERSAL law N_Strang(r, 2m) = (r-1)(2m-2) + 1!
  3. Test nonlinear weighted-homogeneous triangular derivations (t = 5, r = 5, N = 13)
     and general asymmetric 5-step unipotent loops (with beta_k = 0 / non-subdiagonal M_k) at r = 5, t = 5!
  4. Test non-homogeneous lower-triangular 5x5 unipotent loops at r = 5, t = 5 (N = 13)!
"""
import math
import random
import numpy as np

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

inv2 = modinv(2)

print("=== 1. PARALLEL PASCAL-ROW SHEAR DEGREE LAW FOR r = 5 AND r = 6 ===")
def test_par_pascal_sym(r, t, d_vec, N_list):
    """Exact symmetry-projected test for parallel Pascal-row (t-1) shears."""
    k_reg = r - 2; dim = r
    # Centered shifts s_k = 2k - (t - 1) so tau: x -> -x fixes u!
    shifts = [2 * k - (t - 1) for k in range(t)]
    a_pas = [((-1)**(t - 1 - k)) * math.comb(t - 1, k) % P for k in range(t)]
    v_rev = 1 if (t % 2 == 0) else -1
    X = {(1,) + (0,)*(dim - 1): 1}
    U = {(0, 1) + (0,)*(dim - 2): 1}
    Vs = [{tuple(1 if j == 2 + i else 0 for j in range(dim)): 1} for i in range(k_reg)]
    us = [padd(U, X, s) for s in shifts]
    vs_sym = []
    for i in range(k_reg):
        vc = dict(Vs[i]); vh = []
        for k in range(t):
            delta = ppow(us[k], d_vec[i])
            vh.append(padd(vc, delta, (a_pas[k] * inv2) % P))
            vc = padd(vc, delta, a_pas[k])
        assert vc == Vs[i]
        vs_sym.append(vh)

    maxN = max(N_list)
    up = [[ppow(us[k], e) for e in range(maxN + 1)] for k in range(t)]
    vp = [[[ppow(vs_sym[l][k], e) for e in range(maxN // d_vec[l] + 1)] for k in range(t)] for l in range(k_reg)]

    best = None
    for N in N_list:
        target_sign = -1 if (N % 2 == 1) else 1
        jtups = []
        def rec(idx, rem, cur):
            if idx == k_reg: jtups.append((tuple(cur), rem)); return
            dl = d_vec[idx]
            for e in range(rem // dl + 1):
                cur.append(e); rec(idx + 1, rem - dl * e, cur); cur.pop()
        rec(0, N, [])
        ot = []
        for jtup, rem in jtups:
            vpar = 1
            for l, e in enumerate(jtup):
                if v_rev == -1 and (e % 2 == 1): vpar = -vpar
            psgn = (target_sign * vpar) % P
            for k in range(t // 2):
                p1 = up[k][rem]; p2 = up[t - 1 - k][rem]
                for l, e in enumerate(jtup):
                    if e > 0:
                        p1 = pmul(p1, vp[l][k][e]); p2 = pmul(p2, vp[l][t - 1 - k][e])
                col = padd(p1, p2, psgn)
                if col: ot.append(col)
            if (t % 2 == 1) and (vpar == target_sign):
                km = t // 2; pm = up[km][rem]
                for l, e in enumerate(jtup):
                    if e > 0: pm = pmul(pm, vp[l][km][e])
                if pm: ot.append(pm)
        target = (N,) + (0,)*(dim - 1)
        mo = sorted({m for p in ot for m in p} | {target})
        if len(ot) > 650 or len(mo) > 650:
            print(f"  r={r} t={t:2d} d={d_vec} N={N:2d}: skipped (cols={len(ot)}, rows={len(mo)})")
            continue
        rows = [[p.get(m, 0) for p in ot] + [1 if m == target else 0] for m in mo]
        piv, rk, _ = rref_modp_fast(rows)
        ok = (len(ot) not in piv)
        if ok: best = N
        print(f"  r={r} t={t:2d} d={d_vec} N={N:2d}: ok={str(ok):5s} rk={rk:3d}/{len(mo):3d} cols={len(ot):3d} eps={math.log(t)/math.log(N):.6f}")
    return best

# r = 5 parallel Pascal-row shears (note: distinct d_i <= t - 2; try multiples & spaced degrees!)
# Remember for r=4: d=(2,4) at t=7 -> N=15; d=(3,6) at t=8 -> N=19, t=10 -> N=25 (slope 3: 3t - 5!)
# For r=5: try:
#   t=6 (d<=4): (2,3,4) -> N=11..15
#   t=7 (d<=5): (2,3,5), (2,4,5), (3,4,5) -> N=15..19
#   t=8 (d<=6): (2,4,6), (3,4,6), (3,5,6), (4,5,6) -> N=19..25
#   t=9 (d<=7): (3,5,7), (3,6,7), (4,6,7) -> N=23..29
#   t=10 (d<=8): (3,6,8), (4,6,8), (4,7,8), (2,4,8) -> N=27..33
#   t=11 (d<=9): (3,6,9), (4,7,9), (5,7,9) -> N=31..37
#   t=12 (d<=10): (3,6,9), (4,8,10) -> N=35..41
for r, t, d_vec, Ns in [
    (5, 6, (2, 3, 4), [13, 14, 15]),
    (5, 7, (2, 4, 5), [17, 18, 19]),
    (5, 7, (3, 4, 5), [17, 18, 19]),
    (5, 8, (3, 5, 6), [21, 22, 23, 25]),
    (5, 8, (4, 5, 6), [21, 22, 23, 25]),
    (5, 9, (3, 5, 7), [25, 27, 29]),
    (5, 9, (4, 6, 7), [25, 27, 29]),
    (5, 10, (4, 6, 8), [29, 31, 33]),
    (5, 10, (4, 7, 8), [29, 31, 33]),
    (5, 11, (3, 6, 9), [31, 33, 35, 37]),
    (5, 12, (3, 6, 9), [35, 37, 39, 41]),
    (5, 12, (4, 8, 10), [37, 39, 41]),
    # r = 6 parallel Pascal-row shears!
    (6, 8, (3, 4, 5, 6), [25, 27, 29]),
    (6, 10, (4, 6, 7, 8), [35, 37, 39, 41]),
    (6, 10, (5, 6, 7, 8), [35, 37, 39, 41]),
    (6, 12, (4, 6, 8, 10), [45, 47, 49, 51]),
]:
    test_par_pascal_sym(r, t, d_vec, Ns)

print("\n=== 2. CONFIRM UNIVERSAL ITERATED STRANG-CHAIN LAW N = (r-1)(t-2) + 1 ===")
def step_strang(r, y_polys, alpha, lam):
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

def test_strang_exact(r, lams, N_list, max_c_deg):
    m = len(lams); t = 2 * m; dim = r
    alphas = []; lam_full = []
    for j in range(m):
        alphas.append(1); lam_full.append(lams[j])
        if j < m - 1: alphas.append(-1); lam_full.append(0)
        else: alphas.append(-1); lam_full.append(sum(lams))
    y0 = [{tuple(1 if idx == j else 0 for idx in range(dim)): 1} for j in range(1, r)]
    yc = y0; states = []
    for k in range(t):
        states.append(yc); yc = step_strang(r, yc, alphas[k], lam_full[k])
    assert yc == y0
    maxN = max(N_list)
    yp = [[[ppow(states[k][j], e) for e in range(min(max_c_deg if j > 0 else maxN, maxN // (j + 1)) + 1)] for j in range(r - 1)] for k in range(t)]
    for N in N_list:
        ot = []
        def rec(j, rem, cdeg, step, cur):
            if j == 0:
                ot.append(pmul(cur, yp[step][0][rem])); return
            w = j + 1
            for e in range(min(rem // w, max_c_deg - cdeg) + 1):
                rec(j - 1, rem - w * e, cdeg + e, step, cur if e == 0 else pmul(cur, yp[step][j][e]))
        for step in range(t):
            rec(r - 2, N, 0, step, {(0,)*dim: 1})
        target = (N,) + (0,)*(dim - 1)
        mo = sorted({m for p in ot for m in p} | {target})
        if len(ot) > 900 or len(mo) > 1600:
            print(f"  [STRANG] r={r} t={t} N={N} cdeg={max_c_deg}: cols={len(ot)}, rows={len(mo)} (large)")
            continue
        rows = [[p.get(m, 0) for p in ot] + [1 if m == target else 0] for m in mo]
        piv, rk, _ = rref_modp_fast(rows)
        ok = (len(ot) not in piv)
        print(f"  [STRANG] r={r} t={t} lams={lams} N={N:2d} cdeg={max_c_deg}: ok={str(ok):5s} rk={rk:3d}/{len(mo):4d} cols={len(ot):3d} eps={math.log(t)/math.log(N):.6f}")

# Confirm r=5, t=6 -> N=17 at cdeg=4 (exact!) and r=7, t=6 -> N=25 at cdeg=4!
test_strang_exact(5, [1, 2, 1], [17, 18], 4)
test_strang_exact(6, [1, 2, 1], [21, 22], 4)
test_strang_exact(7, [1, 2, 1], [25, 26], 4)
# Check r=5, t=8 at cdeg=6 (cols = 8 * C(6+3, 3) = 8 * 84 = 672 -> fits fast in NumPy!)
test_strang_exact(5, [1, 2, 2, 1], [25, 26, 27], 6)
