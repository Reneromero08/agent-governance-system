#!/usr/bin/env python3
"""Find & verify universal algebraic rays and test Mode-B+ 4-var Macaulay solver."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

N8C_DIR = Path(__file__).resolve().parent.parent / "n8c_poseidon_algebraic_cryptanalysis"
sys.path.insert(0, str(N8C_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from algebraic_analysis_n9c import (
    G,
    P,
    cbrt,
    interp_2d_res_deg,
    interp_deg_1d,
    inv,
    mat_inv,
    mat_mul_vec,
    ntt_inplace,
    poly_gcd,
    poly_res_scalar,
    poly_roots_fp,
    poly_trim,
    rref_solve,
)
from poseidon_koalabear_ref import PoseidonParameters, PoseidonReference, cauchy_mds

M = cauchy_mds(16, P)
Minv = mat_inv(M)


def solve_macaulay_4var(polys: list[dict[tuple[int, int, int, int], int]], degs: list[int], expected_bezout: int):
    """Exact sparse Macaulay + Krylov multiplication-matrix solver for 4-var 0-dim systems over F_p."""
    t0 = time.perf_counter()
    D = 1 + sum(d - 1 for d in degs)
    mons = []
    for deg in range(D + 1):
        for e0 in range(deg + 1):
            for e1 in range(deg - e0 + 1):
                for e2 in range(deg - e0 - e1 + 1):
                    e3 = deg - e0 - e1 - e2
                    mons.append((e0, e1, e2, e3))
    mons.sort(key=lambda e: (sum(e), -e[3], -e[2], -e[1], -e[0]), reverse=True)
    mon_idx = {m: i for i, m in enumerate(mons)}
    n_cols = len(mons)

    rows = []
    for pm, dp in zip(polys, degs):
        max_m = D - dp
        for deg in range(max_m + 1):
            for e0 in range(deg + 1):
                for e1 in range(deg - e0 + 1):
                    for e2 in range(deg - e0 - e1 + 1):
                        e3 = deg - e0 - e1 - e2
                        row = {}
                        for (m0, m1, m2, m3), val in pm.items():
                            row[mon_idx[(m0 + e0, m1 + e1, m2 + e2, m3 + e3)]] = val
                        rows.append(row)

    pivots: dict[int, dict[int, int]] = {}
    for row in rows:
        while row:
            lead = min(row.keys())
            if lead in pivots:
                prow = pivots[lead]
                f = row[lead]
                for col, pval in prow.items():
                    nv = (row.get(col, 0) - f * pval) % P
                    if nv:
                        row[col] = nv
                    elif col in row:
                        del row[col]
            else:
                inv_l = inv(row[lead])
                pivots[lead] = {col: (val * inv_l) % P for col, val in row.items()}
                break

    std_cols = [c for c in range(n_cols) if c not in pivots]
    B_dim = len(std_cols)
    if B_dim != expected_bezout:
        print(f"    [Macaulay D={D}, cols={n_cols}] B_dim={B_dim} (expected {expected_bezout}) in {time.perf_counter()-t0:.2f}s")
    if B_dim == 0 or B_dim > expected_bezout:
        return []

    piv_keys_desc = sorted(pivots.keys(), reverse=True)
    red: dict[int, dict[int, int]] = {}
    for pk in piv_keys_desc:
        row = dict(pivots[pk])
        del row[pk]
        out = {}
        for col, val in row.items():
            if col in red:
                for sc, sval in red[col].items():
                    out[sc] = (out.get(sc, 0) - val * sval) % P
            else:
                out[col] = (out.get(col, 0) - val) % P
        red[pk] = {k: v for k, v in out.items() if v}

    std_pos = {c: i for i, c in enumerate(std_cols)}
    # Check x3 multiplication matrix
    Mx = [[0] * B_dim for _ in range(B_dim)]
    for j, col in enumerate(std_cols):
        e0, e1, e2, e3 = mons[col]
        tc = mon_idx[(e0, e1, e2, e3 + 1)]
        if tc in std_pos:
            Mx[std_pos[tc]][j] = 1
        else:
            for sc, sval in red[tc].items():
                Mx[std_pos[sc]][j] = sval

    # Krylov sequence for charpoly
    v = [1 if i == 0 else ((i * 37 + 13) % P) for i in range(B_dim)]
    seq = [v]
    for _ in range(B_dim):
        prev = seq[-1]
        seq.append([sum(Mx[r][c] * prev[c] for c in range(B_dim)) % P for r in range(B_dim)])
    A_k = [[seq[k][r] for k in range(B_dim)] for r in range(B_dim)]
    rhs_k = [(-seq[B_dim][r]) % P for r in range(B_dim)]
    sol_k = rref_solve(A_k, rhs_k)
    if sol_k is None:
        return []
    charpoly = sol_k[0] + [1]
    x3_roots = poly_roots_fp(charpoly)

    idx_1 = std_pos[mon_idx[(0, 0, 0, 0)]]
    idx_x0 = std_pos[mon_idx[(1, 0, 0, 0)]]
    idx_x1 = std_pos[mon_idx[(0, 1, 0, 0)]]
    idx_x2 = std_pos[mon_idx[(0, 0, 1, 0)]]
    idx_x3 = std_pos[mon_idx[(0, 0, 0, 1)]]
    sols = []
    for lam in x3_roots:
        M_eig = [[(Mx[c][r] - (lam if r == c else 0)) % P for c in range(B_dim)] for r in range(B_dim)]
        _, ebas = rref_solve(M_eig, [0] * B_dim)
        if len(ebas) == 1 and ebas[0][idx_1] != 0:
            ev = ebas[0]
            sc = inv(ev[idx_1])
            sols.append(((ev[idx_x0] * sc) % P, (ev[idx_x1] * sc) % P, (ev[idx_x2] * sc) % P, (ev[idx_x3] * sc) % P))
    print(f"    [Macaulay D={D}, cols={n_cols}, B={B_dim}] solved in {time.perf_counter()-t0:.2f}s -> {len(sols)} F_p solutions!")
    return sols


def expand_cube_4var(coeffs5):
    out = {}
    for i in range(5):
        if not coeffs5[i]: continue
        for j in range(5):
            if not coeffs5[j]: continue
            cij = (coeffs5[i] * coeffs5[j]) % P
            for k in range(5):
                if not coeffs5[k]: continue
                e = [0, 0, 0, 0]
                if i < 4: e[i] += 1
                if j < 4: e[j] += 1
                if k < 4: e[k] += 1
                key = tuple(e)
                out[key] = (out.get(key, 0) + cij * coeffs5[k]) % P
    return {k: v for k, v in out.items() if v}


def find_rf4_zt_rb4_rays():
    print("=== 1. Finding Disjoint RF=4 Zero-Test r_b=(4,4) Universal Rays (|J1|=7, |J2|=7, |J0|=2) ===")
    B_v = [[1] + [0] * 15]
    for _ in range(4):
        prev = B_v[-1]
        nxt_m = [sum(prev[r] * M[r][c] for r in range(16)) % P for c in range(16)]
        B_v.append([0] + nxt_m[1:])

    def find_ray_on_J(J):
        A_c = [[Minv[r][j] for j in J] for r in (0, 1)]
        _, bas5 = rref_solve(A_c, [0, 0])
        W = [[sum(B_v[m][r] * M[r][j] for r in range(16)) % P for j in J] for m in range(4)]
        polys = []
        for m in range(4):
            pm = {}
            for idx in range(7):
                cub = expand_cube_4var([bas5[k][idx] for k in range(5)])
                wm = W[m][idx]
                for mon, val in cub.items():
                    pm[mon] = (pm.get(mon, 0) + wm * val) % P
            polys.append({k: v for k, v in pm.items() if v})
        sols = solve_macaulay_4var(polys, [3, 3, 3, 3], 81)
        for x0, x1, x2, x3 in sols:
            d = [0] * 16
            for k, j in enumerate(J):
                d[j] = (bas5[4][k] + x0 * bas5[0][k] + x1 * bas5[1][k] + x2 * bas5[2][k] + x3 * bas5[3][k]) % P
            assert sum(Minv[0][i] * d[i] for i in range(16)) % P == 0
            assert sum(Minv[1][i] * d[i] for i in range(16)) % P == 0
            v = mat_mul_vec(M, [pow(u, 3, P) for u in d])
            if all(sum(B_v[m][i] * v[i] for i in range(16)) % P == 0 for m in range(4)):
                return d
        return None

    import random
    rng = random.Random(12345)
    for trial in range(10):
        perm = list(range(16))
        if trial > 0:
            rng.shuffle(perm)
        J1, J2, J0 = sorted(perm[:7]), sorted(perm[7:14]), sorted(perm[14:])
        print(f"  Trial {trial}: J1={J1}, J2={J2}, J0={J0}")
        d1 = find_ray_on_J(J1)
        if d1 is None:
            continue
        d2 = find_ray_on_J(J2)
        if d2 is None:
            continue
        print(f"  SUCCESS! Found disjoint RF=4 Zero-Test r_b=(4,4) pair!")
        return {"J1": J1, "J2": J2, "J0": J0, "d1": d1, "d2": d2}
    raise RuntimeError("Failed to find RF=4 r_b=4 pair")


def find_rf4_cico1_rb8_ray():
    print("\n=== 2. Finding Universal RF=4 CICO-1 r_b=8 Ray (5 pairs + 5 unpaired, J0=[15]) ===")
    alpha = Minv[15]
    B_v = [[1] + [0] * 15]
    for _ in range(8):
        prev = B_v[-1]
        nxt_m = [sum(prev[r] * M[r][c] for r in range(16)) % P for c in range(16)]
        B_v.append([0] + nxt_m[1:])

    # J1 = [0..14] (size 15 = 5 pairs + 5 unpaired), J0 = [15] (or any j0!)
    # 5 pairs give y0..y4 linear in v; 5 unpaired give d0=1, d1=x, d2=y, d3=z -> d4 linear in (x,y,z)!
    # Use B_v[0..4] to eliminate y0..y4 linearly -> 3 PURE CUBICS (B_v[5..7]) in (x, y, z)!
    for shift in range(15):
        perm = [(i + shift) % 15 for i in range(15)]
        pairs5 = [(perm[2 * k], perm[2 * k + 1]) for k in range(5)]
        unp = perm[10:15]
        V5 = []
        rats5 = []
        for pi, qi in pairs5:
            rat = (-alpha[pi] * inv(alpha[qi])) % P
            rats5.append(rat)
            V5.append([(M[r][pi] + pow(rat, 3, P) * M[r][qi]) % P for r in range(16)])
        M5 = [[sum(B_v[k][i] * V5[c][i] for i in range(16)) % P for c in range(5)] for k in range(5)]
        M5inv = mat_inv(M5)
        inv_a4 = inv(alpha[unp[4]])

        def eval_r8(x, y, z):
            d0, d1, d2, d3 = 1, x, y, z
            d4 = (-(alpha[unp[0]] * d0 + alpha[unp[1]] * d1 + alpha[unp[2]] * d2 + alpha[unp[3]] * d3) * inv_a4) % P
            cs = [1, pow(d1, 3, P), pow(d2, 3, P), pow(d3, 3, P), pow(d4, 3, P)]
            vu = [sum(cs[k] * M[r][unp[k]] for k in range(5)) % P for r in range(16)]
            rv = [(-sum(B_v[k][i] * vu[i] for i in range(16))) % P for k in range(5)]
            yv = mat_mul_vec(M5inv, rv)
            v = [(vu[i] + sum(yv[c] * V5[c][i] for c in range(5))) % P for i in range(16)]
            return tuple(sum(B_v[k][i] * v[i] for i in range(16)) % P for k in (5, 6, 7))

        # Solve 3 cubics in 3 vars: Ny=8, Nx=16, Nz=128
        Ny, Nx, Nz = 8, 16, 128
        wz, wx, wy = pow(G, (P - 1) // Nz, P), pow(G, (P - 1) // Nx, P), pow(G, (P - 1) // Ny, P)
        U = []
        for iz in range(Nz):
            z = pow(wz, iz, P)
            r01, r02 = [], []
            for ix in range(Nx):
                x = pow(wx, ix, P)
                p0, p1, p2 = [], [], []
                for iy in range(Ny):
                    a, b_, c = eval_r8(x, pow(wy, iy, P), z)
                    p0.append(a); p1.append(b_); p2.append(c)
                ntt_inplace(p0, True); ntt_inplace(p1, True); ntt_inplace(p2, True)
                r01.append(poly_res_scalar(p0, p1)); r02.append(poly_res_scalar(p0, p2))
            ntt_inplace(r01, True); ntt_inplace(r02, True)
            U.append(poly_res_scalar(r01, r02))
        ntt_inplace(U, True)
        Up = poly_trim(U)
        z_roots = poly_roots_fp(Up)
        print(f"  shift={shift}: deg(U)={len(Up)-1}, F_p roots={len(z_roots)}")
        for zr in z_roots:
            r01, r02 = [], []
            for ix in range(Nx):
                x = pow(wx, ix, P)
                p0, p1, p2 = [], [], []
                for iy in range(Ny):
                    a, b_, c = eval_r8(x, pow(wy, iy, P), zr)
                    p0.append(a); p1.append(b_); p2.append(c)
                ntt_inplace(p0, True); ntt_inplace(p1, True); ntt_inplace(p2, True)
                r01.append(poly_res_scalar(p0, p1)); r02.append(poly_res_scalar(p0, p2))
            ntt_inplace(r01, True); ntt_inplace(r02, True)
            for xr in poly_roots_fp(poly_gcd(r01, r02)):
                p0, p1, p2 = [], [], []
                for iy in range(Ny):
                    a, b_, c = eval_r8(xr, pow(wy, iy, P), zr)
                    p0.append(a); p1.append(b_); p2.append(c)
                ntt_inplace(p0, True); ntt_inplace(p1, True); ntt_inplace(p2, True)
                for yr in poly_roots_fp(poly_gcd(poly_gcd(p0, p1), p2)):
                    if eval_r8(xr, yr, zr) == (0, 0, 0):
                        # Reconstruct d!
                        d0, d1, d2, d3 = 1, xr, yr, zr
                        d4 = (-(alpha[unp[0]] * d0 + alpha[unp[1]] * d1 + alpha[unp[2]] * d2 + alpha[unp[3]] * d3) * inv_a4) % P
                        cs = [1, pow(d1, 3, P), pow(d2, 3, P), pow(d3, 3, P), pow(d4, 3, P)]
                        vu = [sum(cs[k] * M[r][unp[k]] for k in range(5)) % P for r in range(16)]
                        rv = [(-sum(B_v[k][i] * vu[i] for i in range(16))) % P for k in range(5)]
                        yv = mat_mul_vec(M5inv, rv)
                        d = [0] * 16
                        for k, (pi, qi) in enumerate(pairs5):
                            dp = cbrt(yv[k])
                            d[pi] = dp; d[qi] = (rats5[k] * dp) % P
                        for k, val in enumerate((d0, d1, d2, d3, d4)):
                            d[unp[k]] = val
                        assert sum(alpha[i] * d[i] for i in range(16)) % P == 0
                        v = mat_mul_vec(M, [pow(u, 3, P) for u in d])
                        for k in range(8):
                            assert sum(B_v[k][i] * v[i] for i in range(16)) % P == 0
                        print(f"  SUCCESS! Verified universal RF=4 CICO-1 r_b=8 ray (243x degree drop over N8-C)!")
                        return {"J0": [15], "d": d}
    raise RuntimeError("Failed to find RF=4 r_b=8 ray")


if __name__ == "__main__":
    r4_zt = find_rf4_zt_rb4_rays()
    r4_c1 = find_rf4_cico1_rb8_ray()
    out_path = Path(__file__).resolve().parent / "universal_rays_n9c.json"
    out_path.write_text(json.dumps({"rf4_zt_rb4": r4_zt, "rf4_cico1_rb8": r4_c1}, indent=2) + "\n")
    print(f"\nSaved verified universal rays -> {out_path}")
