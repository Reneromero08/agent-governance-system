#!/usr/bin/env python3
"""
1. Systematic search over TIME-REVERSAL-SYMMETRIC multi-step Vinciguerra derivation loops
   (including sparse beta_k = 0 Strang/Yoshida-type loops!) for r = 4, 5, 6 at t = 5, 6, 7, 8!
   Checks BOTH cdeg=2, cdeg=3, and FULL polynomial outputs!
2. Exact characterization of the general r-register parallel shear degree law N_par(r, t)
   for r = 3, 4, 5, 6!
"""
import math
import random
import numpy as np
from itertools import combinations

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
    ps = set(pivs)
    res = []
    for fc in range(nc):
        if fc in ps: continue
        v = [0] * nc; v[fc] = 1
        for i, pc in enumerate(pivs): v[pc] = (-int(A[i, fc])) % mod
        res.append(v)
    return res

def step_poly_coeffs(r, y_polys, alpha, beta):
    dim = r; deg = r - 1; new_y = []
    alpha_m = alpha % P; beta_m = beta % P
    if alpha_m == 0:
        for j in range(1, deg + 1):
            p = dict(y_polys[j - 1])
            if j == 1:
                p = padd(p, {(1,) + (0,)*(dim - 1): 1}, (beta_m * deg) % P)
            new_y.append(p)
        return new_y
    lam = (beta_m * modinv(alpha_m)) % P
    one_plus_lam = (1 + lam) % P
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

def find_vinc_loops_with_constraints(r, R_seq, zero_beta_slots=(), sym_mode=None):
    """
    Solve closure for beta_0..beta_{t-1} given R_seq, with optional:
      - zero_beta_slots: indices k where beta_k = 0 (pure translation exp(alpha_k x B)!)
      - sym_mode:
          'pal_beta': beta[t-1-k] = beta[k]
          'anti_beta': beta[t-1-k] = -beta[k]
          'vinc_pal': beta[t-2-k] = beta[k] for k=0..t-2 (like Vinciguerra's [1/2, 0, 1/2, -1]!)
    """
    t = len(R_seq) - 1
    alphas = [(R_seq[k] - R_seq[k + 1]) % P for k in range(t)]
    dim = r
    y0 = [{tuple(1 if idx == j else 0 for idx in range(dim)): 1} for j in range(1, r)]
    cols = []
    for k_idx in range(t):
        betas = [0] * t; betas[k_idx] = 1
        yc = y0
        for step in range(t):
            yc = step_poly_coeffs(r, yc, alphas[step], betas[step])
        diff = [padd(yc[j], y0[j], -1) for j in range(r - 1)]
        vec = [diff[j].get((j + 1,) + (0,)*(dim - 1), 0) for j in range(r - 1)]
        cols.append(vec)
    mat = [[cols[c][row] for c in range(t)] for row in range(r - 1)]
    for k in zero_beta_slots:
        row = [0] * t; row[k] = 1; mat.append(row)
    if sym_mode == 'pal_beta':
        for k in range(t // 2):
            row = [0] * t; row[k] = 1; row[t - 1 - k] = P - 1; mat.append(row)
    elif sym_mode == 'anti_beta':
        for k in range((t + 1) // 2):
            row = [0] * t; row[k] = 1; row[t - 1 - k] = (row[t - 1 - k] + 1) % P; mat.append(row)
    elif sym_mode == 'vinc_pal':
        # First t-1 steps palindromic, last step is the closing -exp(x D)!
        for k in range((t - 1) // 2):
            row = [0] * t; row[k] = 1; row[t - 2 - k] = P - 1; mat.append(row)
    ns = nullspace_modp_fast(mat)
    return alphas, ns

def test_vinc_max_N(r, alphas, betas, N_list, max_c_deg=None):
    t = len(alphas)
    if any((alphas[k] + betas[k]) % P == 0 for k in range(t)):
        return None
    if all(b % P == 0 for b in betas):
        return None
    dim = r
    y0 = [{tuple(1 if idx == j else 0 for idx in range(dim)): 1} for j in range(1, r)]
    yc = y0; states = []
    for k in range(t):
        states.append(yc)
        yc = step_poly_coeffs(r, yc, alphas[k], betas[k])
    assert yc == y0
    maxN = max(N_list)
    y_pows = [[[ppow(states[k][j], e) for e in range(maxN // (j + 1) + 1)] for j in range(r - 1)] for k in range(t)]
    hits = []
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
        if len(ot) not in piv:
            hits.append((N, rk, len(mo), len(ot)))
    return hits

rng = random.Random(999)

print("=== 1. PALINDROMIC / STRANG-YOSHIDA VINCIGUERRA LOOPS FOR r=4 (t=5, 6) AND r=5 (t=5, 6, 7) ===")
# Check Vinciguerra-type palindromic loops: first t-1 steps palindromic in alpha and beta, last step closes!
# For t=5: alpha_0..alpha_3 palindromic: [a, b, b, a, -2a-2b]! Wait: for t=4 it was [1, -1, 1, -1] (first 3: [1, -1, 1], last: -1)!
# For t=6: first 5 palindromic: [a, b, c, b, a, -(2a+2b+c)]! E.g. [1, -1, 1, -1, 1, -1] or [1, -2, 3, -2, 1, -1]!
# For t=5: full palindrome [a, b, -2a-2b, b, a] or first-4 palindrome [a, b, b, a, -2a-2b]!

vinc_tests = [
    # (r, t, R_seq, zero_beta_slots, sym_mode, N_list, cdeg)
    # Sanity: r=4, t=4: alpha=[1,-1,1,-1] => R=[0,-1,0,-1,0], zero=(1,), vinc_pal
    (4, 4, [0, -1, 0, -1, 0], (1,), 'vinc_pal', [7, 8], 2),
    # r=4, t=5:
    (4, 5, [0, 1, 0, 1, 2, 0], (1,), 'vinc_pal', [8, 9, 10], None),
    (4, 5, [0, 1, -1, 1, -1, 0], (1, 3), None, [8, 9, 10], None),
    (4, 5, [0, 1, 2, 1, 2, 0], (2,), 'pal_beta', [8, 9, 10], None),
    (4, 5, [0, -1, 1, -1, 1, 0], (), 'pal_beta', [8, 9, 10], None),
    (4, 5, [0, 1, 2, -2, -1, 0], (2,), 'pal_beta', [8, 9, 10], None),
    # r=4, t=6 (Strang-Yoshida 5-step palindrome + closing step!):
    # alpha = [1, -1, 1, -1, 1, -1] => R = [0, -1, 0, -1, 0, -1, 0]
    (4, 6, [0, -1, 0, -1, 0, -1, 0], (1, 3), 'vinc_pal', [10, 11, 12, 13], None),
    # alpha = [1, -2, 1, -2, 1, 1] -> wait, palindromic first 5: [1, -2, 2, -2, 1, 0]? alpha_5 != 0: [1, -2, 3, -2, 1, -1] => R = [0,-1,1,-2,0,-1,0]
    (4, 6, [0, -1, 1, -2, 0, -1, 0], (1, 3), 'vinc_pal', [10, 11, 12, 13], None),
    (4, 6, [0, -1, 1, -2, 0, -1, 0], (2,), 'vinc_pal', [10, 11, 12, 13], None),
    (4, 6, [0, -1, 1, -2, 0, -1, 0], (), 'vinc_pal', [10, 11, 12, 13], None),
    # alpha = [1, 1, -1, 1, 1, -3] => R = [0, -1, -2, -1, -2, -3, 0]
    (4, 6, [0, -1, -2, -1, -2, -3, 0], (2,), 'vinc_pal', [10, 11, 12, 13], None),
    (4, 6, [0, -1, -2, -1, -2, -3, 0], (1, 3), 'vinc_pal', [10, 11, 12, 13], None),
    # alpha = [2, -1, -1, -1, 2, -1] => R = [0, -2, -1, 0, 1, -1, 0]
    (4, 6, [0, -2, -1, 0, 1, -1, 0], (2,), 'vinc_pal', [10, 11, 12, 13], None),
    (4, 6, [0, -2, -1, 0, 1, -1, 0], (1, 3), 'vinc_pal', [10, 11, 12, 13], None),
    # r=5, t=6 (Strang-Yoshida 5-step palindrome + closing step!):
    (5, 6, [0, -1, 0, -1, 0, -1, 0], (1, 3), 'vinc_pal', [11, 12, 13, 14, 15, 16, 17, 18], 2),
    (5, 6, [0, -1, 1, -2, 0, -1, 0], (1, 3), 'vinc_pal', [11, 12, 13, 14, 15, 16, 17, 18], 2),
    (5, 6, [0, -1, 1, -2, 0, -1, 0], (2,), 'vinc_pal', [11, 12, 13, 14, 15, 16, 17, 18], 2),
    (5, 6, [0, -1, 1, -2, 0, -1, 0], (), 'vinc_pal', [11, 12, 13, 14, 15, 16, 17, 18], 2),
    (5, 6, [0, -2, -1, 0, 1, -1, 0], (2,), 'vinc_pal', [11, 12, 13, 14, 15, 16, 17, 18], 2),
    (5, 6, [0, -2, -1, 0, 1, -1, 0], (), 'vinc_pal', [11, 12, 13, 14, 15, 16, 17, 18], 2),
    (5, 6, [0, -1, -2, -1, -2, -3, 0], (2,), 'vinc_pal', [11, 12, 13, 14, 15, 16, 17, 18], 2),
    (5, 6, [0, -1, -2, -1, -2, -3, 0], (), 'vinc_pal', [11, 12, 13, 14, 15, 16, 17, 18], 2),
    # r=5, t=5:
    (5, 5, [0, 1, 2, -2, -1, 0], (), 'pal_beta', [10, 11, 12, 13], 3),
    (5, 5, [0, 1, -1, 1, -1, 0], (), None, [10, 11, 12, 13], 3),
    (5, 5, [0, 1, 0, -1, 0, 0], (1, 3), None, [10, 11, 12, 13], 3),
    # r=5, t=8 (7-step palindrome + closing step!):
    # alpha = [1, -1, 1, -1, 1, -1, 1, -1]
    (5, 8, [0, -1, 0, -1, 0, -1, 0, -1, 0], (1, 3, 5), 'vinc_pal', [13, 15, 17, 19], 2),
    # alpha = [1, -2, 3, -4, 3, -2, 1, 0] -> adjust: [1, -2, 3, -2, 3, -2, 1, -2] => R=[0,-1,1,-2,0,-3,-1,-2,0]
    (5, 8, [0, -1, 1, -2, 0, -3, -1, -2, 0], (1, 3, 5), 'vinc_pal', [13, 15, 17, 19, 21, 23, 25, 27, 28], 2),
    (5, 8, [0, -1, 1, -2, 0, -3, -1, -2, 0], (1, 5), 'vinc_pal', [13, 15, 17, 19, 21, 23, 25, 27, 28], 2),
]

for r, t, R_seq, zslots, smode, N_list, cdeg in vinc_tests:
    alphas, ns = find_vinc_loops_with_constraints(r, R_seq, zslots, smode)
    if not ns:
        continue
    # Try each basis vector + a random combo
    tried = [b for b in ns[:2]]
    if len(ns) >= 2:
        cs = [rng.randint(1, 1000) for _ in ns]
        tried.append([sum(c*b[k] for c, b in zip(cs, ns)) % P for k in range(t)])
    best_hits = []
    for betas in tried:
        h = test_vinc_max_N(r, alphas, betas, N_list, max_c_deg=cdeg)
        if h and (not best_hits or h[-1][0] > best_hits[-1][0]):
            best_hits = h
    if best_hits:
        mx = best_hits[-1][0]
        print(f"  r={r} t={t} R={R_seq} z={zslots} sym={smode} ns={len(ns)} cdeg={cdeg}: maxN={mx} eps={math.log(t)/math.log(mx):.6f} hits={[x[0] for x in best_hits]}")
    else:
        print(f"  r={r} t={t} R={R_seq} z={zslots} sym={smode} ns={len(ns)} cdeg={cdeg}: NO hits in {N_list}")
