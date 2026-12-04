#!/usr/bin/env python3
"""
Detailed inspection & live F_p testing of ALL combinatorially feasible (C_eff >= M_sec)
candidates for:
  1. r = 5 beating Vinciguerra log_9(4) = 0.630930:
     - t = 5, N = 13 (log_13 5 = 0.627494!)
     - t = 7, N = 22 (log_22 7 = 0.629584!)
  2. r = 4 beating N8-B log_19(8) = 0.706227:
     - t = 5, N = 10 (log_10 5 = 0.698970!)
     - t = 6, N = 13 (log_13 6 = 0.698555!)
     - t = 7, N = 16 (log_16 7 = 0.701839!)
  3. r = 4, t = 8, N = 19 with LOW shear degrees d=(2,3), (3,3), (2,4), (3,4)
     (Theta(m^6) matrix powering world record!).
  4. Exact r = 5, 6 parallel & nested degree frontier table (max N with C_eff >= M_sec).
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

def counts_eff_dp(t, N, d_vec, v_rev_signs):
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
    target_idx = 1 if (N % 2 == 1) else 0
    n_pairs = t // 2
    has_mid = (t % 2 == 1)
    M_sec = 0; C_eff = 0
    for w in range(N + 1):
        rem = N - w
        for v_idx in (0, 1):
            cnt = dp[w][v_idx]
            if cnt == 0: continue
            same_sign = (v_idx == target_idx)
            if rem == 0:
                if same_sign:
                    M_sec += cnt; C_eff += cnt
            else:
                m_add = (rem + 1) // 2 if (not same_sign) else (rem // 2 + 1)
                c_add = n_pairs + (1 if (has_mid and same_sign) else 0)
                M_sec += cnt * m_add; C_eff += cnt * c_add
    return M_sec, C_eff

def gen_nd(idx, k, start, max_d, cur):
    if idx == k:
        yield tuple(cur); return
    for d in range(start, max_d + 1):
        cur.append(d)
        yield from gen_nd(idx + 1, k, d, max_d, cur)
        cur.pop()

print("=== 1. ALL COMBINATORIAL HITS FOR r=5 (t=5, N=13) AND (t=7, N=22) ===")
for t, N in [(5, 13), (7, 22)]:
    print(f"\n  r=5, t={t}, N={N} (eps={math.log(t)/math.log(N):.6f} vs Vinciguerra 0.630930):")
    for d_vec in gen_nd(0, 3, 2, N - 1, []):
        for signs in product([1, -1], repeat=3):
            ok_c = True
            for i in range(2):
                if d_vec[i] == d_vec[i+1] and signs[i] < signs[i+1]: ok_c = False; break
            if not ok_c: continue
            M_s, C_e = counts_eff_dp(t, N, d_vec, signs)
            if C_e >= M_s:
                print(f"    d={d_vec} v_rev={signs} M_sec={M_s} C_eff={C_e} (surplus={C_e - M_s:+d})")

print("\n=== 2. ALL COMBINATORIAL HITS FOR r=4 (t=5,N=10), (t=6,N=13), (t=7,N=16) ===")
for t, N in [(5, 10), (6, 13), (7, 16)]:
    print(f"\n  r=4, t={t}, N={N} (eps={math.log(t)/math.log(N):.6f} vs N8-B 0.706227):")
    for d_vec in gen_nd(0, 2, 2, N - 1, []):
        for signs in product([1, -1], repeat=2):
            if d_vec[0] == d_vec[1] and signs[0] < signs[1]: continue
            M_s, C_e = counts_eff_dp(t, N, d_vec, signs)
            if C_e >= M_s:
                print(f"    d={d_vec} v_rev={signs} M_sec={M_s} C_eff={C_e} (surplus={C_e - M_s:+d})")

print("\n=== 3. LIVE NESTED TRIANGULAR F_p TEST ENGINE (SYMMETRIC GAUGE) ===")
rng = random.Random(42)
inv2 = modinv(2)

def test_nested_sym(r, t, shifts, d_vec, v_rev_signs, N_list, n_trials=3, verbose=True):
    """
    Build a general triangular nested passive loop for registers (u, v_1, ..., v_{r-2})
    with exact time-reversal symmetry v_{i, k}^{sym} -> v_rev_signs[i] * v_{i, t-1-k}^{sym}!
    At stage i (0-indexed, weight d_i):
      Delta_{i, k} is a linear combination of weighted-degree d_i monomials in (u_k, v_{0,k}^{sym}, ..., v_{i-1,k}^{sym})!
      Constraint 1: sum_{k=0}^{t-1} Delta_{i, k} == 0 (identically in x, u, v_0..v_{i-1}) -> v_i restores cleanly!
      Constraint 2: time-reversal symmetry Delta_{i, t-1-k}(tau(...)) = (-v_rev_signs[i]) * Delta_{i, k}
        (Wait: check sign! v_{i,k} = v_i + sum_{j<k} Delta_{i,j}.
         v_{i,k}^{sym} = v_{i,k} + (1/2) Delta_{i,k}.
         Under tau: v_{i, t-1-k}^{sym} = v_i + sum_{j < t-1-k} tau(Delta_{i,j}) + (1/2) tau(Delta_{i, t-1-k})
         = v_i - sum_{m <= k} tau(Delta_{i, t-1-m}) + (1/2) tau(Delta_{i, t-1-k})
         = v_i - sum_{m < k} tau(Delta_{i, t-1-m}) - (1/2) tau(Delta_{i, t-1-k}).
         So if tau(Delta_{i, t-1-m}) == -s_i * Delta_{i, m} AND tau(v_i) == s_i * v_i, then:
         tau(v_{i, t-1-k}^{sym}) = s_i * v_i + s_i * sum_{m < k} Delta_{i, m} + (1/2) s_i * Delta_{i, k} = s_i * v_{i, k}^{sym}!!
         YES!! For a monomial M = u^a * prod_{l<i} (v_l^{sym})^{j_l}, tau(M_k) = (prod_{l<i} s_l^{j_l}) * M_{t-1-k}.
         So coeff c_{t-1-k, j} = (-s_i * prod_{l<i} s_l^{j_l}) * c_{k, j}!!)
    """
    k_reg = r - 2
    dim = r  # (x, u, v_0, ..., v_{k_reg-1})
    X = {(1,) + (0,)*(dim-1): 1}
    U = {(0, 1) + (0,)*(dim-2): 1}
    Vs = [{tuple(1 if j == 2 + i else 0 for j in range(dim)): 1} for i in range(k_reg)]
    us = [padd(U, X, s) for s in shifts]

    for trial in range(n_trials):
        vs_raw = []
        vs_sym = []
        null_dims = []
        failed = False
        for i in range(k_reg):
            di = d_vec[i]
            si = v_rev_signs[i]
            # Enumerate all monomials in (u, v_0^{sym}, ..., v_{i-1}^{sym}) of weight di
            # Precompute powers of u and vs_sym[0..i-1] at each step
            up = [[ppow(us[k], e) for e in range(di + 1)] for k in range(t)]
            vp = [[[ppow(vs_sym[l][k], e) for e in range(di // d_vec[l] + 1)] for k in range(t)] for l in range(i)]

            # Collect tuples jtup of length i
            jtups = []
            def rec_j(idx, rem, cur):
                if idx == i:
                    jtups.append((tuple(cur), rem)); return
                dl = d_vec[idx]
                for e in range(rem // dl + 1):
                    cur.append(e)
                    rec_j(idx + 1, rem - dl * e, cur)
                    cur.pop()
            rec_j(0, di, [])

            gt = []
            idx_map = {}
            for k in range(t):
                for jtup, rem in jtups:
                    poly = up[k][rem]
                    for l, e in enumerate(jtup):
                        if e > 0:
                            poly = pmul(poly, vp[l][k][e])
                    idx_map[(k, jtup)] = len(gt)
                    gt.append((k, jtup, poly))
            mg = sorted({m for _, _, poly in gt for m in poly})
            mat_g = [[gt[c][2].get(m, 0) for c in range(len(gt))] for m in mg]
            # Add symmetry constraints: c_{t-1-k, j} = (-si * prod s_l^{j_l}) * c_{k, j}
            for k in range(t // 2 + 1):
                for jtup, _ in jtups:
                    vpar = 1
                    for l, e in enumerate(jtup):
                        if v_rev_signs[l] == -1 and (e % 2 == 1):
                            vpar = -vpar
                    sgn = (-si * vpar) % P
                    c1 = idx_map[(k, jtup)]
                    c2 = idx_map[(t - 1 - k, jtup)]
                    row = [0] * len(gt)
                    row[c1] = sgn
                    row[c2] = (row[c2] - 1) % P
                    if any(row):
                        mat_g.append(row)
            bw = nullspace_modp(mat_g)
            null_dims.append(len(bw))
            if not bw:
                failed = True
                break
            cw = [rng.randint(1, 50000) for _ in bw]
            deltas = [{} for _ in range(t)]
            for cb, bvec in zip(cw, bw):
                for c, val in enumerate(bvec):
                    if val:
                        ks, _, poly = gt[c]
                        deltas[ks] = padd(deltas[ks], poly, (cb * val) % P)
            vc = dict(Vs[i])
            vh_raw = []; vh_sym = []
            for k in range(t):
                vh_raw.append(dict(vc))
                vh_sym.append(padd(vc, deltas[k], inv2))
                vc = padd(vc, deltas[k], 1)
            assert vc == Vs[i], f"Stage {i} failed to close!"
            if all(v_ == Vs[i] for v_ in vh_raw):
                failed = True; break
            vs_raw.append(vh_raw)
            vs_sym.append(vh_sym)
        if failed:
            if verbose and trial == 0:
                print(f"  r={r} t={t} d={d_vec} v_rev={v_rev_signs}: NO valid nested shear (null_dims={null_dims})")
            return False

        # Test output space in SYMMETRIC GAUGE (restricted to target symmetry sector for huge speedup!)
        # Wait: even better, test in symmetric gauge using ONLY the symmetrized columns!
        maxN = max(N_list)
        up_out = [[ppow(us[k], e) for e in range(maxN + 1)] for k in range(t)]
        vp_out = [[[ppow(vs_sym[l][k], e) for e in range(maxN // d_vec[l] + 1)] for k in range(t)] for l in range(k_reg)]

        for N in N_list:
            target_sign = -1 if (N % 2 == 1) else 1
            jtups = []
            def rec_o(idx, rem, cur):
                if idx == k_reg:
                    jtups.append((tuple(cur), rem)); return
                dl = d_vec[idx]
                for e in range(rem // dl + 1):
                    cur.append(e)
                    rec_o(idx + 1, rem - dl * e, cur)
                    cur.pop()
            rec_o(0, N, [])

            ot = []
            for jtup, rem in jtups:
                vpar = 1
                for l, e in enumerate(jtup):
                    if v_rev_signs[l] == -1 and (e % 2 == 1):
                        vpar = -vpar
                # Build symmetrized columns:
                # For k < t//2: col(k) + (target_sign * vpar) * col(t-1-k)
                pair_sgn = (target_sign * vpar) % P
                for k in range(t // 2):
                    p1 = up_out[k][rem]
                    p2 = up_out[t - 1 - k][rem]
                    for l, e in enumerate(jtup):
                        if e > 0:
                            p1 = pmul(p1, vp_out[l][k][e])
                            p2 = pmul(p2, vp_out[l][t - 1 - k][e])
                    col = padd(p1, p2, pair_sgn)
                    if col:
                        ot.append(col)
                if (t % 2 == 1) and (vpar == target_sign):
                    km = t // 2
                    pm = up_out[km][rem]
                    for l, e in enumerate(jtup):
                        if e > 0:
                            pm = pmul(pm, vp_out[l][km][e])
                    if pm:
                        ot.append(pm)

            target = (N,) + (0,)*(dim-1)
            mo = sorted({m for p in ot for m in p} | {target})
            # Note: since we didn't change u -> u_mid, the monomials in (x, u, v) still live in
            # a larger list len(mo), OR we can directly solve in full (x,u,v) monomials (still tiny!).
            A = [[p.get(m, 0) for p in ot] + [1 if m == target else 0] for m in mo]
            piv, rk = rref_modp(A)
            ok = (len(ot) not in piv)
            if ok or trial == 0:
                flag = "  *** HIT!!! ***" if ok else ""
                print(f"  r={r} t={t} d={d_vec} v_rev={v_rev_signs} nulls={null_dims} N={N:2d} (tr={trial}): ok={ok} rk={rk}/{len(mo)} sym_cols={len(ot)}{flag}")
            if ok:
                return True
    return False

print("\n--- Testing r=5, t=5, N=13 (BEATS VINCIGUERRA log_9 4 = 0.630930 -> log_13 5 = 0.627494!) ---")
shifts5 = [0, 1, 2, 3, 4]
for d_vec, signs in [
    ((2, 3, 4), (-1, -1, -1)),
    ((2, 3, 4), (1, -1, -1)),
    ((2, 3, 5), (-1, -1, -1)),
    ((2, 4, 4), (-1, -1, -1)),
    ((2, 4, 6), (-1, -1, -1)),
    ((3, 3, 4), (-1, -1, -1)),
    ((3, 4, 4), (-1, -1, -1)),
    ((4, 4, 4), (-1, -1, -1)),
    ((2, 3, 4), (1, 1, 1)),
    ((2, 3, 4), (-1, 1, -1)),
    ((2, 3, 4), (1, -1, 1)),
    ((2, 3, 4), (-1, -1, 1)),
]:
    test_nested_sym(5, 5, shifts5, d_vec, signs, [13], n_trials=2)

print("\n--- Testing r=4, t=5, N=10 (log_10 5 = 0.698970 < 0.706227!) ---")
for d_vec, signs in [
    ((2, 3), (1, 1)),
    ((2, 3), (-1, -1)),
    ((2, 4), (1, 1)),
    ((2, 5), (1, 1)),
    ((3, 3), (1, 1)),
    ((3, 4), (1, 1)),
    ((3, 5), (1, 1)),
    ((3, 6), (1, 1)),
]:
    test_nested_sym(4, 5, shifts5, d_vec, signs, [10], n_trials=2)

print("\n--- Testing r=4, t=6, N=13 (log_13 6 = 0.698555 < 0.706227!) ---")
shifts6 = [0, 1, 2, 3, 4, 5]
for d_vec, signs in [
    ((2, 2), (1, -1)),
    ((2, 3), (1, 1)),
    ((2, 3), (1, -1)),
    ((2, 4), (1, 1)),
    ((2, 5), (1, 1)),
    ((3, 3), (1, 1)),
    ((3, 4), (1, 1)),
    ((3, 5), (1, 1)),
    ((3, 6), (1, 1)),
]:
    test_nested_sym(4, 6, shifts6, d_vec, signs, [13], n_trials=2)

print("\n--- Testing r=4, t=8, N=19 LOW DEGREES (Theta(m^6) matrix lift!) ---")
shifts8 = list(range(8))
for d_vec, signs in [
    ((2, 3), (1, 1)),
    ((2, 4), (1, 1)),
    ((3, 3), (1, 1)),
    ((3, 4), (1, 1)),
]:
    test_nested_sym(4, 8, shifts8, d_vec, signs, [19], n_trials=2)
