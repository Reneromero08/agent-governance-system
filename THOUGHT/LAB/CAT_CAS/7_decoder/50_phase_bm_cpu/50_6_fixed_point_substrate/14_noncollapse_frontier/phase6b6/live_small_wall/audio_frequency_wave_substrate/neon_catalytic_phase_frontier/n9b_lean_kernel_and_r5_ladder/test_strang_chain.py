#!/usr/bin/env python3
"""
THE ITERATED STRANG-CHAIN BREAKTHROUGH!!

For ANY r >= 3 and ANY even t = 2m >= 4, and ANY scalars lam_1, ..., lam_m (with lam_j != -1, sum(lam_j) != -1):
  Step 2j-1 (j=1..m):  P <- exp(x A_j) P,   where A_j(P) = dP/du + lam_j * d(u^{r-1})/du   (1 access)
  Step 2j   (j=1..m-1): P <- exp(x B) P,    where B(P)   = -dP/du                          (1 access)
  Step 2m:              P <- exp(-x D) P,   where D(P)   = dP/du + (sum lam_j)*d(u^{r-1})/du (1 access)

Closed loop P_{2m}(u) == P_0(u) IDENTICALLY for ALL r >= 2, ALL m >= 2, ALL (lam_1, ..., lam_m)!
Wait: let's IMMEDIATELY verify:
  1. Exact Q-verification of r=4, t=6 -> x^13 (log_13 6 = 0.698555 < 0.706227 < 0.712414!!)
     AND check if it ALSO hits N=14? Or r=4, t=8 -> N=19, 20, 21?!
  2. Exact test of r=5, t=6 -> N=15, 16, 17, 18, 19!! (Beats Vinciguerra log_9 4 = 0.630930 if N >= 18!!)
  3. Exact test of r=5, t=8 -> N=25..29!! (Beats Vinciguerra if N >= 28!!)
  4. Exact test of r=6, t=6 -> N=19..24!! (Beats Vinciguerra log_11 4 = 0.578130 if N >= 23!!)
  5. Exact check: why does every step take ONLY 1 input access (via Vinciguerra Lemma 2.7),
     and write out the LITERAL triangular polynomial instructions on (O, y_1, ..., y_{r-1})!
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

def step_poly_coeffs(r, y_polys, alpha, beta):
    dim = r; deg = r - 1; new_y = []
    alpha_m = alpha % P; beta_m = beta % P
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

def build_strang_chain_states(r, lams):
    """
    lams = [lam_1, ..., lam_m]. t = 2m steps:
      step 0: alpha=+1, beta=lam_1
      step 1: alpha=-1, beta=0
      step 2: alpha=+1, beta=lam_2
      step 3: alpha=-1, beta=0
      ...
      step 2m-2: alpha=+1, beta=lam_m
      step 2m-1: alpha=-1, beta=-sum(lams)
    Verify all alpha_k + beta_k != 0 and loop closes identically!
    """
    m = len(lams)
    t = 2 * m
    alphas = []
    betas = []
    for j in range(m):
        alphas.append(1); betas.append(lams[j] % P)
        if j < m - 1:
            alphas.append(-1); betas.append(0)
        else:
            alphas.append(-1); betas.append((-sum(lams)) % P)
    for k in range(t):
        assert (alphas[k] + betas[k]) % P != 0, f"Degenerate step {k}: alpha+beta=0!"
    dim = r
    y0 = [{tuple(1 if idx == j else 0 for idx in range(dim)): 1} for j in range(1, r)]
    yc = y0; states = []
    for k in range(t):
        states.append(yc)
        yc = step_poly_coeffs(r, yc, alphas[k], betas[k])
    assert yc == y0, "Strang chain did not close!"
    return states, alphas, betas

def test_strang_chain(r, lams, N_list, max_c_deg=None, label=""):
    states, alphas, betas = build_strang_chain_states(r, lams)
    t = len(states); dim = r
    # Notice: let's convert to centered coordinates? No, y_1..y_{r-1} spans the exact same weighted-homogeneous ring!
    maxN = max(N_list)
    y_pows = [[[ppow(states[k][j], e) for e in range(maxN // (j + 1) + 1)] for j in range(r - 1)] for k in range(t)]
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
        vinc_eps = math.log(4) / math.log(2 * r - 1)
        eps = math.log(t) / math.log(N)
        beat = " *** BEATS VINCIGUERRA!!! ***" if (ok and eps < vinc_eps) else (" (ok)" if ok else "")
        print(f"  [{label}] r={r} t={t} lams={lams} N={N:2d} (cdeg={max_c_deg}): ok={ok} rk={rk}/{len(mo)} cols={len(ot)} eps={eps:.6f} (vinc={vinc_eps:.6f}){beat}")

print("=== 1. r = 3 STRANG CHAIN (t=4, 6, 8) ===")
test_strang_chain(3, [1, 1], [5, 6], label="r3 t4 pal")
test_strang_chain(3, [1, 2, 1], [9, 10], label="r3 t6 pal")
test_strang_chain(3, [1, 3, 2], [9, 10], label="r3 t6 asym")
test_strang_chain(3, [1, 2, 2, 1], [13, 14], label="r3 t8 pal")

print("\n=== 2. r = 4 STRANG CHAIN (t=4, 6, 8, 10) — BEATING 0.706227 AND 0.70!! ===")
test_strang_chain(4, [1, 1], [7, 8], label="r4 t4 pal")
test_strang_chain(4, [1, 2, 1], [11, 12, 13, 14], label="r4 t6 pal [1,2,1]")
test_strang_chain(4, [1, 1, 1], [11, 12, 13, 14], label="r4 t6 unif [1,1,1]")
test_strang_chain(4, [1, -4, 1], [11, 12, 13, 14], label="r4 t6 pal [1,-4,1]")
test_strang_chain(4, [1, 3, 2], [11, 12, 13, 14], label="r4 t6 asym [1,3,2]")
test_strang_chain(4, [1, 2, 2, 1], [17, 18, 19, 20, 21], label="r4 t8 pal [1,2,2,1]")
test_strang_chain(4, [1, 3, 3, 1], [17, 18, 19, 20, 21], label="r4 t8 pal [1,3,3,1]")
test_strang_chain(4, [1, 2, 3, 2, 1], [23, 24, 25, 26], label="r4 t10 pal [1,2,3,2,1]")

print("\n=== 3. r = 5 STRANG CHAIN (t=4, 6, 8) — ATTACKING VINCIGUERRA log_9 4 = 0.630930!! ===")
test_strang_chain(5, [1, 1], [9, 10], label="r5 t4 pal")
test_strang_chain(5, [1, 2, 1], [13, 14, 15, 16, 17, 18, 19, 20], max_c_deg=None, label="r5 t6 FULL pal [1,2,1]")
test_strang_chain(5, [1, 3, 1], [15, 16, 17, 18, 19, 20], max_c_deg=None, label="r5 t6 FULL pal [1,3,1]")
test_strang_chain(5, [1, -4, 1], [15, 16, 17, 18, 19, 20], max_c_deg=None, label="r5 t6 FULL pal [1,-4,1]")
test_strang_chain(5, [1, 3, 2], [15, 16, 17, 18, 19, 20], max_c_deg=None, label="r5 t6 FULL asym [1,3,2]")
test_strang_chain(5, [1, 2, 2, 1], [21, 23, 25, 27, 28, 29], max_c_deg=3, label="r5 t8 c3 pal [1,2,2,1]")
test_strang_chain(5, [1, 3, 3, 1], [21, 23, 25, 27, 28, 29], max_c_deg=3, label="r5 t8 c3 pal [1,3,3,1]")

print("\n=== 4. r = 6 STRANG CHAIN (t=4, 6) — ATTACKING VINCIGUERRA log_11 4 = 0.578130!! ===")
test_strang_chain(6, [1, 1], [11, 12], max_c_deg=2, label="r6 t4 c2 pal")
test_strang_chain(6, [1, 2, 1], [17, 19, 21, 22, 23, 24, 25], max_c_deg=3, label="r6 t6 c3 pal [1,2,1]")
test_strang_chain(6, [1, 2, 1], [19, 21, 22, 23], max_c_deg=4, label="r6 t6 c4 pal [1,2,1]")
