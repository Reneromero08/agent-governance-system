#!/usr/bin/env python3
"""
THE GENERAL t-STEP VINCIGUERRA OPERATOR-LOOP ENGINE!

In Vinciguerra's operator framework (arXiv:2609.18692, Section 4):
  Registers R_1, ..., R_{r-1} hold coefficients y_1, ..., y_{r-1} of
    P(u) = u^{r-1} + y_1 u^{r-2} + ... + y_{r-1}.
  Each single-access step k = 1, ..., t applies exp(x D_k) where
    D_k(P) = alpha_k * dP/du + beta_k * d(u^{r-1})/du
  (requires (alpha_k + beta_k) != 0 so D_k(y_1) = (r-1)(alpha_k + beta_k) != 0, Lemma 2.7!).
  Setting lambda_k = beta_k / alpha_k (for alpha_k != 0):
    P_k(u) = P_{k-1}(u + alpha_k x) + lambda_k * ((u + alpha_k x)^{r-1} - u^{r-1})
  (or for alpha_k == 0, beta_k != 0: P_k(u) = P_{k-1}(u) + beta_k * (r-1) * x * u^{r-2}).

  Closed-loop condition P_t(u) == P_0(u) identically in (u, x, y_1..y_{r-1}):
    1. sum_{k=1}^t alpha_k = 0
    2. With R_k = sum_{j=k+1}^t alpha_j (R_0 = R_t = 0, R_{k-1} - R_k = alpha_k):
       sum_{k=0}^{t-1} (lambda_{k+1} - lambda_k) * (u + R_k x)^{r-1} == 0  (for alpha_k != 0)
       (plus beta_k * (r-1) * x * (u + R_k x)^{r-2} for any alpha_k == 0 steps!).

  Wait: Notice that for ANY closed loop (alpha, lambda), EVERY intermediate state y^{(k)}
  is AFFINE LINEAR in y^{(0)} = (y_1, ..., y_{r-1})!
  And notice EVEN BETTER: what if we pick ANY closed loop of t steps where R_k has
  repeated values (like Vinciguerra's t=4: R = [0, -1, 0, -1]) OR distinct values (for t >= r+1),
  AND test the FULL weighted-homogeneous output space F_k(y_1, ..., y_{r-1}) of degree N!

Let's test r = 3, 4, 5, 6 across t = 4, 5, 6, 7, 8!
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
    """
    Apply exp(x D_{alpha, beta}) to P(u) = u^{r-1} + sum_{j=1}^{r-1} y_j u^{r-1-j}.
    Each y_j is a polynomial in (x, y_1^0, ..., y_{r-1}^0) (dim = r).
    Returns new y_polys of length r-1!
    Formula:
      If alpha != 0, lam = beta / alpha:
        P_new(u) = P(u + alpha*x) + lam * ((u + alpha*x)^{r-1} - u^{r-1})
      Coeff of u^{r-1-j} (for j = 1..r-1):
        From u^{r-1} in P(u + alpha*x): C(r-1, j) * (alpha*x)^j
        From lam * ((u+alpha*x)^{r-1} - u^{r-1}): lam * C(r-1, j) * (alpha*x)^j
        From y_l * (u + alpha*x)^{r-1-l} (1 <= l <= j): C(r-1-l, j-l) * (alpha*x)^{j-l} * y_l
      So for alpha != 0:
        y_j^{new} = (1 + lam) * C(r-1, j) * alpha^j * x^j + sum_{l=1}^j C(r-1-l, j-l) * alpha^{j-l} * x^{j-l} * y_l
      Note: (1 + lam) * alpha = alpha + beta!
      And for alpha == 0:
        y_1^{new} = y_1 + beta * (r-1) * x; y_j^{new} = y_j (j >= 2)!
    """
    dim = r
    deg = r - 1
    new_y = []
    alpha_m = alpha % P
    beta_m = beta % P
    if alpha_m == 0:
        for j in range(1, deg + 1):
            p = dict(y_polys[j - 1])
            if j == 1:
                x_mon = (1,) + (0,)*(dim - 1)
                p = padd(p, {x_mon: 1}, (beta_m * deg) % P)
            new_y.append(p)
        return new_y

    lam = (beta_m * modinv(alpha_m)) % P
    one_plus_lam = (1 + lam) % P
    for j in range(1, deg + 1):
        p = {}
        # Leading u^{r-1} contribution
        c0 = (one_plus_lam * math.comb(deg, j) % P * pow(alpha_m, j, P)) % P
        if c0:
            x_mon = (j,) + (0,)*(dim - 1)
            p[x_mon] = c0
        # Previous y_l contributions
        for l in range(1, j + 1):
            cl = (math.comb(deg - l, j - l) * pow(alpha_m, j - l, P)) % P
            if cl:
                # Multiply y_polys[l-1] by cl * x^{j-l}
                shift_x = j - l
                for mon, val in y_polys[l - 1].items():
                    nmon = (mon[0] + shift_x,) + mon[1:]
                    nv = (p.get(nmon, 0) + cl * val) % P
                    if nv: p[nmon] = nv
                    else: p.pop(nmon, None)
        new_y.append(p)
    return new_y

def build_closed_vinc_loop(r, R_seq, rng, allow_zero_alpha=False):
    """
    Given R_0=0, R_1, ..., R_{t-1}, R_t=0 (length t+1, with R_0=R_t=0):
      alpha_k = R_{k-1} - R_k (k = 1..t).
    Solve for beta_1..beta_t (with alpha_k + beta_k != 0 for all k!) such that
      P_t(u) == P_0(u) identically!
    Notice P_t(u) - P_0(u) is LINEAR in (beta_1, ..., beta_t)!
    Let's solve directly by running the linear system in beta_1..beta_t!
    """
    t = len(R_seq) - 1
    alphas = [(R_seq[k] - R_seq[k + 1]) % P for k in range(t)]
    if not allow_zero_alpha and any(a == 0 for a in alphas):
        return None
    # P_t(u) - P_0(u) as a function of beta_1..beta_t:
    # Since y_j^{new} is affine in y and linear in beta_k, let's compute the constant term (all beta=0)
    # and the response to e_k (beta_k = 1, others 0)!
    dim = r
    y0 = [{tuple(1 if idx == j else 0 for idx in range(dim)): 1} for j in range(1, r)]
    # Wait: with all beta = 0, P_k(u) = P_{k-1}(u + alpha_k x) => P_t(u) = P_0(u + sum(alpha) x) = P_0(u)!
    # So the constant term is IDENTICALLY ZERO! The closure condition is PURELY HOMOGENEOUS LINEAR in beta!
    cols = []
    for k_idx in range(t):
        betas = [0] * t; betas[k_idx] = 1
        yc = y0
        for step in range(t):
            yc = step_poly_coeffs(r, yc, alphas[step], betas[step])
        # Difference yc - y0 (only pure x^j terms appear!)
        diff = [padd(yc[j], y0[j], -1) for j in range(r - 1)]
        # Extract coeff of x^{j+1} in diff[j]
        vec = [diff[j].get((j + 1,) + (0,)*(dim - 1), 0) for j in range(r - 1)]
        cols.append(vec)
    # Matrix is (r-1) x t
    mat = [[cols[c][row] for c in range(t)] for row in range(r - 1)]
    ns = nullspace_modp_fast(mat)
    if not ns:
        return None
    # Try random combo until alpha_k + beta_k != 0 for all k AND not all beta_k == 0
    for _ in range(30):
        coeffs = [rng.randint(1, 50000) for _ in ns]
        betas = [sum(c * b[k] for c, b in zip(coeffs, ns)) % P for k in range(t)]
        if all((alphas[k] + betas[k]) % P != 0 for k in range(t)) and any(b != 0 for b in betas):
            return alphas, betas, len(ns)
    return None

def test_vinc_loop(r, alphas, betas, N_list, max_c_deg=None, label=""):
    """
    Execute the closed loop (alphas, betas) on (y_1, ..., y_{r-1}) and test if x^N is
    in the span of weighted-homogeneous polynomials F_k(y_1, ..., y_{r-1}) of degree N
    (optionally restricted to degree <= max_c_deg in y_2..y_{r-1}).
    """
    t = len(alphas)
    dim = r
    y0 = [{tuple(1 if idx == j else 0 for idx in range(dim)): 1} for j in range(1, r)]
    # Simulate states k = 0..t-1
    yc = y0
    states = []
    for k in range(t):
        states.append(yc)
        yc = step_poly_coeffs(r, yc, alphas[k], betas[k])
    assert yc == y0, "Loop did not close!"

    maxN = max(N_list)
    # Precompute powers of y_j at each step
    # weights are 1, 2, ..., r-1
    y_pows = [[[ppow(states[k][j], e) for e in range(maxN // (j + 1) + 1)] for j in range(r - 1)] for k in range(t)]

    for N in N_list:
        ot = []
        # Enumerate (e_1, ..., e_{r-1}) with sum (j+1)*e_j == N and (if max_c_deg) sum_{j>=2} e_j <= max_c_deg
        def rec(j, rem, cdeg, step, cur_poly):
            if j == r - 1:
                if rem == 0:
                    ot.append(cur_poly)
                return
            w = j + 1
            if j == 0:
                # e_1 is fixed by rem after choosing j>=1; wait let's recurse j from r-2 down to 0!
                pass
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
        flag = " *** HIT!!! ***" if ok else ""
        print(f"  [{label}] r={r} t={t} N={N:2d} (cdeg={max_c_deg}): ok={ok} rk={rk}/{len(mo)} cols={len(ot)} eps={math.log(t)/math.log(N):.6f}{flag}")

rng = random.Random(12345)

print("=== 1. SANITY CHECKS: Vinciguerra t=4 for r=4 (x^7) and r=5 (x^9) ===")
# Vinciguerra: alpha = [1, -1, 1, -1] => R = [0, -1, 0, -1, 0], beta = [1/2, 0, 1/2, -1]
inv2 = modinv(2)
test_vinc_loop(4, [1, -1, 1, -1], [inv2, 0, inv2, -1], [7, 8], max_c_deg=2, label="Vinc r=4 t=4")
test_vinc_loop(5, [1, -1, 1, -1], [inv2, 0, inv2, -1], [9, 10], max_c_deg=2, label="Vinc r=5 t=4")
# Also check FULL polynomial output (no cdeg limit) at t=4!
test_vinc_loop(4, [1, -1, 1, -1], [inv2, 0, inv2, -1], [7, 8], max_c_deg=None, label="Vinc r=4 t=4 FULL")
test_vinc_loop(5, [1, -1, 1, -1], [inv2, 0, inv2, -1], [9, 10], max_c_deg=None, label="Vinc r=5 t=4 FULL")

print("\n=== 2. ATTACK r=4, t=5 (target N=10 -> log_10 5 = 0.698970 < 0.706227!) ===")
for R_seq in [
    [0, 1, 2, 1, 2, 0],
    [0, 1, 2, 3, 1, 0],
    [0, 1, 2, 3, 4, 0],
    [0, 1, 0, -1, 1, 0],
    [0, 1, -1, 2, -2, 0],
    [0, 2, 1, -1, -2, 0],  # symmetric R!
    [0, 1, 3, 4, 2, 0],
]:
    res = build_closed_vinc_loop(4, R_seq, rng)
    if res is None:
        print(f"  R={R_seq}: no valid closed loop")
        continue
    al, be, nd = res
    test_vinc_loop(4, al, be, [9, 10], max_c_deg=None, label=f"r4 t5 R={R_seq} ns={nd}")

print("\n=== 3. ATTACK r=4, t=6 (target N=13 -> log_13 6 = 0.698555 < 0.706227!) ===")
for R_seq in [
    [0, 1, 2, 0, 1, 2, 0],
    [0, 1, 2, 3, 4, 5, 0],
    [0, 1, 2, 3, 2, 1, 0],
    [0, 2, 1, 3, 1, 2, 0],
    [0, 1, -1, 2, -2, 1, 0],
    [0, 1, 2, -1, -2, -1, 0],
]:
    res = build_closed_vinc_loop(4, R_seq, rng)
    if res is None:
        print(f"  R={R_seq}: no valid closed loop")
        continue
    al, be, nd = res
    test_vinc_loop(4, al, be, [12, 13], max_c_deg=None, label=f"r4 t6 R={R_seq} ns={nd}")

print("\n=== 4. ATTACK r=5, t=5 (target N=13 -> log_13 5 = 0.627494 < Vinciguerra 0.630930!) ===")
for R_seq in [
    [0, 1, 2, 1, 2, 0],
    [0, 1, 0, 1, 2, 0],
    [0, 1, 2, 0, 1, 0],
    [0, 1, -1, 0, 1, 0],
    [0, 1, 2, 3, 4, 0],
    [0, 2, 1, -1, -2, 0],
    [0, 1, -1, 1, -1, 0],
]:
    res = build_closed_vinc_loop(5, R_seq, rng)
    if res is None:
        print(f"  R={R_seq}: no valid closed loop")
        continue
    al, be, nd = res
    test_vinc_loop(5, al, be, [11, 12, 13], max_c_deg=3, label=f"r5 t5 R={R_seq} ns={nd}")
    test_vinc_loop(5, al, be, [13], max_c_deg=None, label=f"r5 t5 FULL R={R_seq} ns={nd}")

print("\n=== 5. ATTACK r=5, t=6 (target N=18 -> log_18 6 = 0.6199 < Vinciguerra 0.630930!) ===")
for R_seq in [
    [0, 1, 2, 0, 1, 2, 0],
    [0, 1, 2, 3, 4, 5, 0],
    [0, 1, -1, 1, -1, 1, 0],
    [0, 1, 2, 3, 2, 1, 0],
]:
    res = build_closed_vinc_loop(5, R_seq, rng)
    if res is None:
        print(f"  R={R_seq}: no valid closed loop")
        continue
    al, be, nd = res
    test_vinc_loop(5, al, be, [14, 15, 16, 17, 18], max_c_deg=2, label=f"r5 t6 c2 R={R_seq} ns={nd}")
    test_vinc_loop(5, al, be, [15, 16, 17, 18], max_c_deg=3, label=f"r5 t6 c3 R={R_seq} ns={nd}")
