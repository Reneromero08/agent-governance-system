#!/usr/bin/env python3
"""
1. IMMEDIATE TEST: r=4, t=6, d=(2,2) -> x^13 (parallel antisymmetric shears!)
   Wait: does d=(2,2) have rank 84/84 or a syzygy? Let's check!
2. EXACT corrected combinatorial scan allowing REPEATED degrees d_1 <= d_2 <= ... <= d_{r-2}
   with exact rem==0 telescoping correction across r = 4, 5, 6, 7 and t = 4..14!
"""
import math
import random
from itertools import product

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

def rref_modp(mat, mod=P):
    nr = len(mat)
    if nr == 0: return [], 0
    nc = len(mat[0])
    pivs = []; row = 0
    for c in range(nc):
        piv = next((r for r in range(row, nr) if mat[r][c]), None)
        if piv is None: continue
        if piv != row: mat[row], mat[piv] = mat[piv], mat[row]
        inv = modinv(mat[row][c], mod); rr = mat[row]
        for j in range(c, nc): rr[j] = (rr[j] * inv) % mod
        for r in range(nr):
            if r != row and mat[r][c]:
                fac = mat[r][c]; mr = mat[r]
                for j in range(c, nc): mr[j] = (mr[j] - fac * rr[j]) % mod
        pivs.append(c); row += 1
    return pivs, row

def nullspace_modp(mat, mod=P):
    nr, nc = len(mat), len(mat[0])
    A = [list(r) for r in mat]
    pivs, _ = rref_modp(A, mod); ps = set(pivs)
    res = []
    for fc in range(nc):
        if fc in ps: continue
        v = [0] * nc; v[fc] = 1
        for i, pc in enumerate(pivs): v[pc] = (-A[i][fc]) % mod
        res.append(v)
    return res

def test_parallel_r(r, t, shifts, d_vec, a_vecs, N_list):
    """Test parallel shears v_i <- v_i + a_vecs[i][k] * u_k^{d_i} for general r."""
    k_reg = r - 2
    dim = r  # (x, u, v_1, ..., v_{r-2})
    X = {(1,) + (0,)*(dim-1): 1}
    U = {(0, 1) + (0,)*(dim-2): 1}
    Vs = [{tuple(1 if j == 2 + i else 0 for j in range(dim)): 1} for i in range(k_reg)]

    us = [padd(U, X, s) for s in shifts]
    vs_hist = []
    for i in range(k_reg):
        vc = dict(Vs[i])
        vh = []
        for step in range(t):
            vh.append(dict(vc))
            vc = padd(vc, ppow(us[step], d_vec[i]), a_vecs[i][step])
        assert vc == Vs[i], f"Register v_{i} did not close!"
        vs_hist.append(vh)

    # Precompute powers of u and v_i at each step!
    maxN = max(N_list)
    u_pows = [[ppow(us[step], e) for e in range(maxN + 1)] for step in range(t)]
    v_pows = [[[ppow(vs_hist[i][step], e) for e in range(maxN // d_vec[i] + 1)] for step in range(t)] for i in range(k_reg)]

    for N in N_list:
        ot = []
        # Enumerate tuples
        def enum_t(idx, rem, step, cur_poly):
            if idx == k_reg:
                ot.append(pmul(cur_poly, u_pows[step][rem]))
                return
            d = d_vec[idx]
            for j in range(rem // d + 1):
                enum_t(idx + 1, rem - d * j, step, pmul(cur_poly, v_pows[idx][step][j]))
        for step in range(t):
            enum_t(0, N, step, {(0,)*dim: 1})
        target = (N,) + (0,)*(dim-1)
        mo = sorted({m for p in ot for m in p} | {target})
        A = [[p.get(m, 0) for p in ot] + [1 if m == target else 0] for m in mo]
        piv, rk = rref_modp(A)
        ok = (len(ot) not in piv)
        print(f"  r={r} t={t} d={d_vec} N={N:2d}: ok={ok} rk={rk}/{len(mo)} cols={len(ot)} eps={math.log(t)/math.log(N):.6f}")

print("=== IMMEDIATE TEST 1: r=4, t=6, d=(2, 2), shifts=[0,1,2,3,4,5] ===")
# Antisymmetric nullspace of d=2 on shifts [0,1,2,3,4,5]:
# a = [a0, a1, a2, -a2, -a1, -a0]. Sum k*a_k = -5*a0 - 3*a1 - 1*a2 = 0 => a2 = -5*a0 - 3*a1!
# Basis 1: a0=1, a1=0 => [1, 0, -5, 5, 0, -1]
# Basis 2: a0=0, a1=1 => [0, 1, -3, 3, -1, 0]
# (Pascal row 5 is [1, -5, 10, -10, 5, -1] = Basis1 - 5*Basis2)
av1 = [1, 0, -5, 5, 0, -1]
av2 = [0, 1, -3, 3, -1, 0]
test_parallel_r(4, 6, [0,1,2,3,4,5], (2, 2), [av1, av2], [11, 12, 13])

print("\n=== IMMEDIATE TEST 2: r=4, t=6, d=(2, 2), non-uniform symmetric shifts [0,1,3,5,7,8] ===")
# Check with non-uniform symmetric shifts!
shifts_nu = [0, 1, 3, 5, 7, 8]
# sum (s_k - 4) a_k = 0 => -4*a0 - 3*a1 - 1*a2 = 0 => a2 = -4*a0 - 3*a1
av1_nu = [1, 0, -4, 4, 0, -1]
av2_nu = [0, 1, -3, 3, -1, 0]
test_parallel_r(4, 6, shifts_nu, (2, 2), [av1_nu, av2_nu], [11, 12, 13])

print("\n=== IMMEDIATE TEST 3: r=4, t=8, d=(2, 2) and (3, 3) and (2, 3), shifts=[0..7] ===")
# At t=8, d=2 has 3 antisymmetric vectors: -7*a0 - 5*a1 - 3*a2 - 1*a3 = 0
av1_8 = [1, 0, 0, -7, 7, 0, 0, -1]
av2_8 = [0, 1, 0, -5, 5, 0, -1, 0]
test_parallel_r(4, 8, list(range(8)), (2, 2), [av1_8, av2_8], [19, 20, 21])
# At t=8, d=3 has 2 antisymmetric vectors:
# sum (k - 7/2) a_k = 0 and sum (k - 7/2)^3 a_k = 0 => let's compute via nullspace_modp
def get_sym_null(t, shifts, d, a_sign):
    mat = [[pow(s % P, j, P) for s in shifts] for j in range(d + 1)]
    for k in range(t // 2 + 1):
        row = [0] * t
        row[k] = 1
        row[t - 1 - k] = (row[t - 1 - k] - a_sign) % P
        if any(row):
            mat.append(row)
    return nullspace_modp(mat)

ns_8_d3 = get_sym_null(8, list(range(8)), 3, -1)
print(f"  t=8 d=3 antisym null dim = {len(ns_8_d3)}")
if len(ns_8_d3) >= 2:
    test_parallel_r(4, 8, list(range(8)), (3, 3), [ns_8_d3[0], ns_8_d3[1]], [19, 20, 21])

print("\n=== IMMEDIATE TEST 4: r=5, t=8, d=(2, 2, 2) and (2, 3, 4) and (2, 4, 6), shifts=[0..7] ===")
ns_8_d2 = get_sym_null(8, list(range(8)), 2, -1)
print(f"  t=8 d=2 antisym null dim = {len(ns_8_d2)}")
if len(ns_8_d2) >= 3:
    test_parallel_r(5, 8, list(range(8)), (2, 2, 2), ns_8_d2[:3], [25])

print("\n=== EXACT DP COMBINATORIAL SCAN (WITH rem==0 TELESCOPING + REPEATED d_i ALLOWED!) ===")
def counts_eff_dp(t, N, d_vec, v_rev_signs):
    """Exact O(N * k) DP for M_sec and C_eff_sec (accounting for rem==0 telescoping)."""
    # dp[w] = (count_even_vpar, count_odd_vpar) for sum d_i j_i == w
    # vpar == +1 is index 0, vpar == -1 is index 1
    dp = [(0, 0)] * (N + 1)
    dp[0] = (1, 0)
    for d, s in zip(d_vec, v_rev_signs):
        ndp = list(dp)
        if s == 1:
            for w in range(d, N + 1):
                ndp[w] = (ndp[w][0] + ndp[w - d][0], ndp[w][1] + ndp[w - d][1])
        else:
            for w in range(d, N + 1):
                ndp[w] = (ndp[w][0] + ndp[w - d][1], ndp[w][1] + ndp[w - d][0])
        dp = ndp

    target_idx = 1 if (N % 2 == 1) else 0  # target_sign = -1 (idx 1) if N odd else +1 (idx 0)
    n_pairs = t // 2
    has_mid = (t % 2 == 1)
    M_sec = 0
    C_eff = 0
    for w in range(N + 1):
        rem = N - w
        for v_idx in (0, 1):
            cnt = dp[w][v_idx]
            if cnt == 0:
                continue
            same_sign = (v_idx == target_idx)
            if rem == 0:
                # Telescoping: if same_sign, 1 monomial and 1 effective column; else 0 and 0!
                if same_sign:
                    M_sec += cnt
                    C_eff += cnt
            else:
                # need_a_odd iff not same_sign
                m_add = (rem + 1) // 2 if (not same_sign) else (rem // 2 + 1)
                c_add = n_pairs + (1 if (has_mid and same_sign) else 0)
                M_sec += cnt * m_add
                C_eff += cnt * c_add
    return M_sec, C_eff

# Wait: check what max N with C_eff >= M_sec is for EVERY (r, t) across parallel and general d_vec!
for r in [4, 5, 6]:
    vinc_eps = math.log(4) / math.log(2 * r - 1)
    thresh_eps = math.log(8) / math.log(19) if r == 4 else vinc_eps
    print(f"\n--- EXACT DP SCAN r={r} (Vinciguerra log_{2*r-1}(4)={vinc_eps:.6f}, target < {thresh_eps:.6f}) ---")
    k = r - 2
    for t in range(4, 15):
        N_min = int(math.floor(t ** (1.0 / thresh_eps))) + 1
        while math.log(t) / math.log(N_min) >= thresh_eps - 1e-12:
            N_min += 1
        # Check parallel d_vec (2 <= d_1 <= ... <= d_k <= t-2, with multiplicity <= nullspace dim!)
        # Wait: for parallel shears with symmetry signs:
        # Let null_dim(t, d, sign) = dimension of Vandermonde nullspace with a_{t-1-k} = a_sign * a_k
        # Remember a_sign = -v_rev_sign!
        # Let's precompute null_dim(t, d, v_rev_sign) for consecutive shifts!
        # For shifts symmetric around 0:
        #   a_{t-1-k} = -a_k (v_rev = +1): #vars = floor(t/2), #eqs = ceil(d/2) (odd j in 1..d: wait j=0 is 0! odd j=1,3,... <= d: (d+1)//2 eqs!)
        #   Wait: j=0..d:
        #     if a_{t-1-k} = -a_k (v_rev = +1): even j auto-zero; odd j = 1, 3, ..., <= d => (d+1)//2 eqs! dim = (t//2) - (d+1)//2.
        #     if a_{t-1-k} = +a_k (v_rev = -1): odd j auto-zero; even j = 0, 2, ..., <= d => (d//2 + 1) eqs! dim = ((t+1)//2) - (d//2 + 1).
        def par_null_dim(t, d, v_rev):
            if v_rev == 1:
                return max(0, (t // 2) - ((d + 1) // 2))
            else:
                return max(0, ((t + 1) // 2) - (d // 2 + 1))

        # Generate non-decreasing d_vec with d_i in 2..min(t-2, 10) for parallel,
        # and also 2..12 for general (nested)!
        def gen_nd(idx, start, max_d, cur):
            if idx == k:
                yield tuple(cur)
                return
            for d in range(start, max_d + 1):
                cur.append(d)
                yield from gen_nd(idx + 1, d, max_d, cur)
                cur.pop()

        best_par = []
        best_gen = []
        max_d_par = min(t - 2, 10)
        max_d_gen = min(N_min - 1, 10 if r == 6 else 12)

        for d_vec in gen_nd(0, 2, max_d_gen, []):
            for N in range(N_min, N_min + 5):
                for signs in product([1, -1], repeat=k):
                    # Canonicalize signs for equal d_i
                    ok_canon = True
                    for i in range(k - 1):
                        if d_vec[i] == d_vec[i+1] and signs[i] < signs[i+1]:
                            ok_canon = False; break
                    if not ok_canon: continue

                    M_s, C_e = counts_eff_dp(t, N, d_vec, signs)
                    if C_e < M_s:
                        continue
                    # Check if feasible as parallel (multiplicity of each (d, s) <= par_null_dim(t, d, s))
                    is_par = True
                    if d_vec[-1] > t - 2:
                        is_par = False
                    else:
                        cnts = {}
                        for d, s in zip(d_vec, signs):
                            cnts[(d, s)] = cnts.get((d, s), 0) + 1
                        for (d, s), c in cnts.items():
                            if c > par_null_dim(t, d, s):
                                is_par = False; break
                    rec = (math.log(t)/math.log(N), -(C_e - M_s), N, d_vec, signs, M_s, C_e)
                    if is_par:
                        best_par.append(rec)
                    else:
                        best_gen.append(rec)
        best_par.sort()
        best_gen.sort()
        p_str = f"PAR({len(best_par)}): best eps={best_par[0][0]:.6f} N={best_par[0][2]} d={best_par[0][3]} s={best_par[0][4]} M={best_par[0][5]} C={best_par[0][6]}" if best_par else "PAR: NONE"
        g_str = f"GEN({len(best_gen)}): best eps={best_gen[0][0]:.6f} N={best_gen[0][2]} d={best_gen[0][3]} s={best_gen[0][4]} M={best_gen[0][5]} C={best_gen[0][6]}" if best_gen else "GEN: NONE"
        print(f"  t={t:2d} (N>={N_min:2d}): {p_str}  ||  {g_str}")
