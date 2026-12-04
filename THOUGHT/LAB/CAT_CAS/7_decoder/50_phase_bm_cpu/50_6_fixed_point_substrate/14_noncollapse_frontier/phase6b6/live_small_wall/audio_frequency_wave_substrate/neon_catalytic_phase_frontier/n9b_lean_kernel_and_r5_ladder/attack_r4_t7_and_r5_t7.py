#!/usr/bin/env python3
"""
1. Test r=4, t=7, N=16 (d=(2,3), (3,3), (3,6), (5,5)) — beats log_19(8)=0.706227 with log_16(7)=0.701839!
2. Test r=5, t=7, N=22 (d=(3,3,3), (3,3,6)) — beats Vinciguerra log_9(4)=0.630930 with log_22(7)=0.629584!
3. Also test r=4, t=6, N=13 and r=4, t=5, N=10 across MULTIPLE random shear trials & non-uniform shifts!
4. Map exact achievable degrees N(r=5, t) and N(r=6, t) for parallel Pascal-row shears!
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
    """Fast vectorized NumPy Gaussian elimination mod P (for 30-bit P, int64 products <= 1e18 < 9e18!)."""
    nr = len(rows)
    if nr == 0: return [], 0
    nc = len(rows[0])
    A = np.array(rows, dtype=np.int64) % mod
    pivs = []
    row = 0
    for c in range(nc):
        # Find pivot
        col_slice = A[row:, c]
        nz = np.nonzero(col_slice)[0]
        if len(nz) == 0:
            continue
        piv = row + int(nz[0])
        if piv != row:
            A[[row, piv]] = A[[piv, row]]
        inv = pow(int(A[row, c]), mod - 2, mod)
        A[row, c:] = (A[row, c:] * inv) % mod
        # Eliminate other rows
        factors = A[:, c].copy()
        factors[row] = 0
        nz_r = np.nonzero(factors)[0]
        if len(nz_r) > 0:
            # Broadcast subtraction mod P
            # Careful: factors[nz_r] < 1e9, A[row, c:] < 1e9 => product < 1e18 < 2^63-1 (9.22e18)!
            A[nz_r, c:] = (A[nz_r, c:] - factors[nz_r, None] * A[row, None, c:]) % mod
        pivs.append(c)
        row += 1
        if row == nr:
            break
    return pivs, row, A

def nullspace_modp_fast(rows, mod=P):
    nr, nc = len(rows), len(rows[0])
    pivs, _, A = rref_modp_fast(rows, mod)
    ps = set(pivs)
    res = []
    for fc in range(nc):
        if fc in ps: continue
        v = [0] * nc
        v[fc] = 1
        for i, pc in enumerate(pivs):
            v[pc] = (-int(A[i, fc])) % mod
        res.append(v)
    return res

inv2 = modinv(2)
rng = random.Random(202612)

def test_nested_sym_fast(r, t, shifts, d_vec, v_rev_signs, N_list, n_trials=2):
    k_reg = r - 2
    dim = r
    X = {(1,) + (0,)*(dim-1): 1}
    U = {(0, 1) + (0,)*(dim-2): 1}
    Vs = [{tuple(1 if j == 2 + i else 0 for j in range(dim)): 1} for i in range(k_reg)]
    us = [padd(U, X, s) for s in shifts]

    for trial in range(n_trials):
        vs_sym = []
        null_dims = []
        failed = False
        for i in range(k_reg):
            di = d_vec[i]; si = v_rev_signs[i]
            up = [[ppow(us[k], e) for e in range(di + 1)] for k in range(t)]
            vp = [[[ppow(vs_sym[l][k], e) for e in range(di // d_vec[l] + 1)] for k in range(t)] for l in range(i)]
            jtups = []
            def rec_j(idx, rem, cur):
                if idx == i: jtups.append((tuple(cur), rem)); return
                dl = d_vec[idx]
                for e in range(rem // dl + 1):
                    cur.append(e); rec_j(idx + 1, rem - dl * e, cur); cur.pop()
            rec_j(0, di, [])
            gt = []; idx_map = {}
            for k in range(t):
                for jtup, rem in jtups:
                    poly = up[k][rem]
                    for l, e in enumerate(jtup):
                        if e > 0: poly = pmul(poly, vp[l][k][e])
                    idx_map[(k, jtup)] = len(gt); gt.append((k, jtup, poly))
            mg = sorted({m for _, _, poly in gt for m in poly})
            mat_g = [[gt[c][2].get(m, 0) for c in range(len(gt))] for m in mg]
            for k in range(t // 2 + 1):
                for jtup, _ in jtups:
                    vpar = 1
                    for l, e in enumerate(jtup):
                        if v_rev_signs[l] == -1 and (e % 2 == 1): vpar = -vpar
                    sgn = (-si * vpar) % P
                    c1 = idx_map[(k, jtup)]; c2 = idx_map[(t - 1 - k, jtup)]
                    row = [0] * len(gt); row[c1] = sgn; row[c2] = (row[c2] - 1) % P
                    if any(row): mat_g.append(row)
            bw = nullspace_modp_fast(mat_g)
            null_dims.append(len(bw))
            if not bw:
                failed = True; break
            cw = [rng.randint(1, 50000) for _ in bw]
            deltas = [{} for _ in range(t)]
            for cb, bvec in zip(cw, bw):
                for c, val in enumerate(bvec):
                    if val:
                        ks, _, poly = gt[c]
                        deltas[ks] = padd(deltas[ks], poly, (cb * val) % P)
            vc = dict(Vs[i]); vh_sym = []
            for k in range(t):
                vh_sym.append(padd(vc, deltas[k], inv2))
                vc = padd(vc, deltas[k], 1)
            assert vc == Vs[i]
            if all(padd(v_, Vs[i], -1) == {} for v_ in vh_sym):
                failed = True; break
            vs_sym.append(vh_sym)
        if failed:
            if trial == 0:
                print(f"  r={r} t={t} d={d_vec} s={v_rev_signs}: NO valid nested shear (nulls={null_dims})")
            return False

        # Center u -> u_mid = u + (S/2) x so monomials split cleanly into symmetry sectors!
        # Wait: even simpler, shifts are centered if we shift u by -S/2!
        # Let's just use full monomials; NumPy rref on 500x500 takes < 0.1s!
        maxN = max(N_list)
        up_out = [[ppow(us[k], e) for e in range(maxN + 1)] for k in range(t)]
        vp_out = [[[ppow(vs_sym[l][k], e) for e in range(maxN // d_vec[l] + 1)] for k in range(t)] for l in range(k_reg)]

        for N in N_list:
            target_sign = -1 if (N % 2 == 1) else 1
            jtups = []
            def rec_o(idx, rem, cur):
                if idx == k_reg: jtups.append((tuple(cur), rem)); return
                dl = d_vec[idx]
                for e in range(rem // dl + 1):
                    cur.append(e); rec_o(idx + 1, rem - dl * e, cur); cur.pop()
            rec_o(0, N, [])
            ot = []
            for jtup, rem in jtups:
                vpar = 1
                for l, e in enumerate(jtup):
                    if v_rev_signs[l] == -1 and (e % 2 == 1): vpar = -vpar
                pair_sgn = (target_sign * vpar) % P
                for k in range(t // 2):
                    p1 = up_out[k][rem]; p2 = up_out[t - 1 - k][rem]
                    for l, e in enumerate(jtup):
                        if e > 0:
                            p1 = pmul(p1, vp_out[l][k][e])
                            p2 = pmul(p2, vp_out[l][t - 1 - k][e])
                    col = padd(p1, p2, pair_sgn)
                    if col: ot.append(col)
                if (t % 2 == 1) and (vpar == target_sign):
                    km = t // 2
                    pm = up_out[km][rem]
                    for l, e in enumerate(jtup):
                        if e > 0: pm = pmul(pm, vp_out[l][km][e])
                    if pm: ot.append(pm)
            target = (N,) + (0,)*(dim-1)
            mo = sorted({m for p in ot for m in p} | {target})
            rows = [[p.get(m, 0) for p in ot] + [1 if m == target else 0] for m in mo]
            piv, rk, _ = rref_modp_fast(rows)
            ok = (len(ot) not in piv)
            flag = "  *** WORLD RECORD HIT!!! ***" if ok else ""
            print(f"  r={r} t={t} shifts={shifts} d={d_vec} s={v_rev_signs} nulls={null_dims} N={N:2d} (tr={trial}): ok={ok} rk={rk}/{len(mo)} cols={len(ot)} eps={math.log(t)/math.log(N):.6f}{flag}")
            if ok: return True
    return False

print("=== 1. TEST r=4, t=7, N=16 (eps=0.701839 < 0.706227!) ===")
for shifts7 in [list(range(7)), [0, 1, 3, 5, 7, 9, 10]]:
    for d_vec, signs in [
        ((2, 3), (1, 1)),
        ((3, 3), (1, 1)),
        ((3, 6), (1, 1)),
        ((5, 5), (1, 1)),
    ]:
        test_nested_sym_fast(4, 7, shifts7, d_vec, signs, [16], n_trials=2)

print("\n=== 2. TEST r=5, t=7, N=22 (eps=0.629584 < Vinciguerra 0.630930!) ===")
for shifts7 in [list(range(7))]:
    for d_vec, signs in [
        ((3, 3, 3), (1, 1, 1)),
        ((3, 3, 6), (1, 1, 1)),
    ]:
        test_nested_sym_fast(5, 7, shifts7, d_vec, signs, [22], n_trials=2)

print("\n=== 3. MAP EXACT PARALLEL PASCAL-ROW DEGREE LAW FOR r=5 (t=5..10) & r=6 (t=6..10) ===")
def test_parallel_pascal_r(r, t, d_vec, N_list):
    """Test parallel Pascal-row (t-1) shears a_k = (-1)^{t-1-k} C(t-1, k) with distinct d_i <= t-2."""
    k_reg = r - 2
    dim = r
    shifts = list(range(t))
    # Pascal row t-1
    a_pas = [((-1)**(t - 1 - k)) * math.comb(t - 1, k) % P for k in range(t)]
    v_rev_sign = 1 if (t % 2 == 0) else -1
    X = {(1,) + (0,)*(dim-1): 1}
    U = {(0, 1) + (0,)*(dim-2): 1}
    Vs = [{tuple(1 if j == 2 + i else 0 for j in range(dim)): 1} for i in range(k_reg)]
    # Center shifts around 0: s_k = 2*k - (t - 1) so symmetry is exact on monomials!
    us = [padd(U, X, 2*k - (t - 1)) for k in range(t)]
    vs_sym = []
    for i in range(k_reg):
        vc = dict(Vs[i]); vh = []
        # Use sign (-1)^i * a_pas (nonzero scalar doesn't change span, just parallel Pascal!)
        for k in range(t):
            delta = ppow(us[k], d_vec[i])
            vh.append(padd(vc, delta, (a_pas[k] * inv2) % P))
            vc = padd(vc, delta, a_pas[k])
        assert vc == Vs[i]
        vs_sym.append(vh)

    maxN = max(N_list)
    up_out = [[ppow(us[k], e) for e in range(maxN + 1)] for k in range(t)]
    vp_out = [[[ppow(vs_sym[l][k], e) for e in range(maxN // d_vec[l] + 1)] for k in range(t)] for l in range(k_reg)]

    for N in N_list:
        target_sign = -1 if (N % 2 == 1) else 1
        jtups = []
        def rec_o(idx, rem, cur):
            if idx == k_reg: jtups.append((tuple(cur), rem)); return
            dl = d_vec[idx]
            for e in range(rem // dl + 1):
                cur.append(e); rec_o(idx + 1, rem - dl * e, cur); cur.pop()
        rec_o(0, N, [])
        ot = []
        for jtup, rem in jtups:
            vpar = 1
            for l, e in enumerate(jtup):
                if v_rev_sign == -1 and (e % 2 == 1): vpar = -vpar
            pair_sgn = (target_sign * vpar) % P
            for k in range(t // 2):
                p1 = up_out[k][rem]; p2 = up_out[t - 1 - k][rem]
                for l, e in enumerate(jtup):
                    if e > 0:
                        p1 = pmul(p1, vp_out[l][k][e])
                        p2 = pmul(p2, vp_out[l][t - 1 - k][e])
                col = padd(p1, p2, pair_sgn)
                if col: ot.append(col)
            if (t % 2 == 1) and (vpar == target_sign):
                km = t // 2
                pm = up_out[km][rem]
                for l, e in enumerate(jtup):
                    if e > 0: pm = pmul(pm, vp_out[l][km][e])
                if pm: ot.append(pm)
        target = (N,) + (0,)*(dim-1)
        mo = sorted({m for p in ot for m in p} | {target})
        rows = [[p.get(m, 0) for p in ot] + [1 if m == target else 0] for m in mo]
        piv, rk, _ = rref_modp_fast(rows)
        ok = (len(ot) not in piv)
        print(f"  [PAR PASCAL] r={r} t={t:2d} d={d_vec} N={N:2d}: ok={ok} rk={rk}/{len(mo)} cols={len(ot)} eps={math.log(t)/math.log(N):.6f}")

# Test r=5 parallel Pascal-row shears!
# Recall for r=4: d=(2,4) at t=7 -> N=15; d=(3,6) at t=8 -> N=19, t=10 -> N=25 (slope 3: 3t - 5!)
# For r=5: try d=(2,4,6) at t=8,9,10 and d=(3,6,9) at t=11,12 and d=(2,3,4) at t=6,7,8!
test_parallel_pascal_r(5, 6, (2, 3, 4), [15, 16, 17])
test_parallel_pascal_r(5, 7, (2, 3, 5), [19, 20, 21])
test_parallel_pascal_r(5, 8, (2, 4, 6), [23, 24, 25, 26])
test_parallel_pascal_r(5, 8, (3, 4, 6), [23, 24, 25])
test_parallel_pascal_r(5, 8, (2, 3, 6), [23, 24, 25])
test_parallel_pascal_r(5, 10, (2, 4, 8), [31, 32, 33])
test_parallel_pascal_r(5, 10, (3, 6, 8), [31, 32, 33])
# Test r=6 parallel Pascal-row shears!
test_parallel_pascal_r(6, 8, (2, 3, 4, 6), [29, 30, 31])
test_parallel_pascal_r(6, 10, (2, 4, 6, 8), [39, 40, 41])
