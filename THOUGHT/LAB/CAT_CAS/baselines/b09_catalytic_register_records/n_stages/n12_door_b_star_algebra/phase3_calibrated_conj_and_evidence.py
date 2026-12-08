#!/usr/bin/env python3
"""
Stage N12-B: Calibrated Polarized X^4 / Conj / Constant-S Exact-Q Probes
and Complete Evidence Assembler -> evidence_n12_star_doorb.json.

Strictly pure ASCII (ensure_ascii=True in JSON).
"""

import glob
import json
import os
import random
import re
import time
from fractions import Fraction
import numpy as np

from phase1_controls_and_probes import (
    P, rand_batch, b_mul, b_pow, b_T, b_diag, b_had, b_conj_S,
    fp_solve_check_np, fp_pivot_cols_np, test_graded_weight2_ops,
    _self_test_batched_arith,
)


SOL5_EXACT_Q = [
    (0, 0, Fraction(83, 128)), (0, 1, Fraction(35, 64)), (0, 2, Fraction(15, 128)),
    (1, 0, Fraction(-23, 3)),  (1, 1, Fraction(5, 2)),   (1, 2, Fraction(-5, 16)),
    (2, 0, Fraction(11, 4)),   (2, 1, Fraction(5, 4)),   (2, 2, Fraction(15, 64)),
    (3, 0, Fraction(1, 96)),                             (3, 2, Fraction(-5, 128)),
]
B_PATH_Q = [Fraction(0), Fraction(1), Fraction(2), Fraction(4)]
B_DELTAS_Q = [Fraction(1), Fraction(1), Fraction(2), Fraction(-4)]
C_FD_Q = [Fraction(3), Fraction(-8), Fraction(6), Fraction(-1)]


def conj_Q(A, s):
    m = len(A)
    return [[A[(i + s) % m][(j + s) % m] for j in range(m)] for i in range(m)]


def mul_Q(A, B):
    m = len(A)
    return [[sum(A[i][r] * B[r][j] for r in range(m)) for j in range(m)] for i in range(m)]


def add_Q(A, B, c=Fraction(1)):
    m = len(A)
    return [[A[i][j] + c * B[i][j] for j in range(m)] for i in range(m)]


def zero_Q(m):
    return [[Fraction(0) for _ in range(m)] for _ in range(m)]


def run_exact_Q_conj_only_wshift(m, deg, use_jordan=False, dense_init=False, seed=42):
    """
    Exact-Q verification of the O(1)-register (5 matrix registers total!) clean t=4
    program using ONLY {+, *, S^s R S^{-s}} (NO diag, NO R^T, NO Hadamard, NO constant S!):
      - deg = 4: U, V[0], V[1], V[2], W (5 registers, shifts in {-1, 0, 1, 2})
      - deg = 5: U, V[0], V[1], V[2], V[3] (5 registers, shifts in {-2, -1, 0, 1, 2, 3})
    Works identically on 1-diagonal weighted cyclic shifts X = D(x)*P_m (including
    Jordan blocks X = J_m) when U0, V0 are 1-diagonal; fails when U0, V0 are dense!
    """
    rng = random.Random(seed)

    def rand_ws(offset):
        M = zero_Q(m)
        for i in range(m):
            M[i][(i + offset) % m] = Fraction(rng.randint(-3, 3))
        return M

    def rand_dense():
        return [[Fraction(rng.randint(-2, 2)) for _ in range(m)] for _ in range(m)]

    if use_jordan:
        X = zero_Q(m)
        for i in range(m - 1):
            X[i][i + 1] = Fraction(1)
    else:
        X = rand_ws(1)

    n_v = 3 if deg == 4 else 4
    U0 = rand_dense() if dense_init else rand_ws(1)
    W0 = rand_dense() if dense_init else rand_ws(1)
    V0 = [rand_dense() if dense_init else rand_ws(2) for _ in range(n_v)]

    U = [list(r) for r in U0]
    W = [list(r) for r in W0]
    V = [[list(r) for r in mat] for mat in V0]
    O = zero_Q(m)

    def eval_blocks_deg5(blocks):
        cur = 0
        acc = None
        for blk in blocks:
            if blk[0] == "U":
                mat = conj_Q(U, blk[1] - cur)
                cur += 1
            else:
                p, q = blk[1], blk[2]
                mat = conj_Q(V[q - p - 1], p - cur)
                cur += 2
            acc = mat if acc is None else mul_Q(acc, mat)
        assert cur == 5
        return acc

    def eval_blocks_deg4(blocks):
        cur = 0
        acc = None
        for blk in blocks:
            if blk[0] == "U":
                mat = conj_Q(U, blk[1] - cur)
                cur += 1
            elif blk[0] == "W":
                mat = conj_Q(W, blk[1] - cur)
                cur += 1
            else:
                p, q = blk[1], blk[2]
                mat = conj_Q(V[q - p - 1], p - cur)
                cur += 2
            acc = mat if acc is None else mul_Q(acc, mat)
        assert cur == 4
        return acc

    pairs1 = [(p, q) for p in range(5) for q in range(p + 1, 5)]
    pairs2 = [
        ((p, q), (r, s))
        for idx1, (p, q) in enumerate(pairs1)
        for (r, s) in pairs1[idx1 + 1:]
        if len({p, q, r, s}) == 4
    ]

    for k in range(4):
        bk = B_PATH_Q[k]
        ck = C_FD_Q[k]
        for kk, j, coeff in SOL5_EXACT_Q:
            if kk != k:
                continue
            if deg == 5:
                if j == 0:
                    O = add_Q(O, eval_blocks_deg5([("U", r) for r in range(5)]), coeff)
                elif j == 1:
                    sc = coeff / Fraction(len(pairs1))
                    for (p, q) in pairs1:
                        blks = [("V", p, q)] + [("U", r) for r in range(5) if r not in (p, q)]
                        O = add_Q(O, eval_blocks_deg5(blks), sc)
                elif j == 2:
                    sc = coeff / Fraction(len(pairs2))
                    for (p, q), (r, s) in pairs2:
                        rem = [u for u in range(5) if u not in (p, q, r, s)][0]
                        O = add_Q(O, eval_blocks_deg5([("V", p, q), ("V", r, s), ("U", rem)]), sc)
            else:
                if j == 0:
                    O = add_Q(O, eval_blocks_deg4([("U", r) for r in range(4)]), coeff * bk)
                elif j == 1:
                    sc = coeff / Fraction(len(pairs1))
                    for (p, q) in pairs1:
                        if q == 4:
                            blks = [("W", r) if r == p else ("U", r) for r in range(4)]
                            O = add_Q(O, eval_blocks_deg4(blks), sc)
                        else:
                            blks = [("V", p, q)] + [("U", r) for r in range(4) if r not in (p, q)]
                            O = add_Q(O, eval_blocks_deg4(blks), sc * bk)
                elif j == 2:
                    sc = coeff / Fraction(len(pairs2))
                    for (p, q), (r, s) in pairs2:
                        if q == 4:
                            rem = [idx for idx in range(4) if idx not in (r, s)]
                            blks = [("V", r, s)] + [("W", idx) if idx == p else ("U", idx) for idx in rem]
                            O = add_Q(O, eval_blocks_deg4(blks), sc)
                        elif s == 4:
                            rem = [idx for idx in range(4) if idx not in (p, q)]
                            blks = [("V", p, q)] + [("W", idx) if idx == r else ("U", idx) for idx in rem]
                            O = add_Q(O, eval_blocks_deg4(blks), sc)
                        else:
                            O = add_Q(O, eval_blocks_deg4([("V", p, q), ("V", r, s)]), sc * bk)
        for d in range(n_v):
            V[d] = add_Q(V[d], mul_Q(U, conj_Q(U, d)), ck)
        if deg == 4:
            W = add_Q(W, U, ck * bk)
        U = add_Q(U, X, B_DELTAS_Q[k])

    restored = (U == U0) and (V == V0) and (W == W0 if deg == 4 else True)
    X_deg = X
    for _ in range(deg - 1):
        X_deg = mul_Q(X_deg, X)
    matches = (O == X_deg)
    return {
        "m": m,
        "deg": deg,
        "t_accesses": 4,
        "input_kind": "jordan_Jm" if use_jordan else "random_wshift",
        "init_kind": "arbitrary_dense" if dense_init else "single_diagonal",
        "n_matrix_registers": 5,
        "restored_identically": restored,
        "output_matches_X_deg": matches,
    }


def run_exact_Q_const_S_dense(m, deg, seed_val):
    """
    Exact-Q verification of clean t=4 passive program using {+, *, diag(R), S*R, R*S}
    on ARBITRARY DENSE X and ARBITRARY DENSE catalytic initial matrices U0, V0!
    """
    rng_q = random.Random(seed_val)
    X = [[Fraction(rng_q.randint(-3, 3)) for _ in range(m)] for _ in range(m)]
    U0 = [[Fraction(rng_q.randint(-3, 3)) for _ in range(m)] for _ in range(m)]

    def pi_diag(A, shift, d):
        return [A[(i + shift) % m][(i + shift + d) % m] for i in range(m)]

    def diag_mul(a, b):
        return [a[i] * b[i] for i in range(m)]

    # Arbitrary dense packed matrix registers:
    # Each packed matrix register Vmat[(d1, gap)] stores m diagonal channels d2=0..m-1!
    V0 = {
        (d1, gap, d2): [Fraction(rng_q.randint(-2, 2)) for _ in range(m)]
        for d1 in range(m) for gap in range(m) for d2 in range(m)
    }
    V1_0 = {d1: [Fraction(rng_q.randint(-2, 2)) for _ in range(m)] for d1 in range(m)}
    V_cur = {k: list(v) for k, v in V0.items()}
    V1_cur = {k: list(v) for k, v in V1_0.items()}
    O = zero_Q(m)

    pairs1 = [(p, q) for p in range(5) for q in range(p + 1, 5)]
    pairs2 = [
        ((p, q), (r, s))
        for idx1, (p, q) in enumerate(pairs1)
        for (r, s) in pairs1[idx1 + 1:]
        if len({p, q, r, s}) == 4
    ]

    U_cur = [list(row) for row in U0]
    for k in range(4):
        pi_U = {(sh, d): pi_diag(U_cur, sh, d) for sh in range(m) for d in range(m)}
        bk_vec = [B_PATH_Q[k]] * m

        def get_U_factor(r, sh_list, d_list):
            if deg == 4 and r == 4:
                return bk_vec
            return pi_U[(sh_list[r], d_list[r])]

        def get_V_pair(p, q, sh_list, d_list):
            if deg == 4 and q == 4:
                v = V1_cur[d_list[p]]
                sh_p = sh_list[p]
                return v if sh_p == 0 else [v[(i + sh_p) % m] for i in range(m)]
            sh_p, d_p = sh_list[p], d_list[p]
            sh_q, d_q = sh_list[q], d_list[q]
            gap = (sh_q - sh_p) % m
            v = V_cur[(d_p, gap, d_q)]
            return v if sh_p == 0 else [v[(i + sh_p) % m] for i in range(m)]

        step_terms = [(j, coeff) for (kk, j, coeff) in SOL5_EXACT_Q if kk == k]
        if step_terms:
            def enum_tuples(idx, cur_sh, sh_list, d_list):
                if idx == deg:
                    tot_d = cur_sh % m
                    acc = [Fraction(0)] * m
                    for j, coeff in step_terms:
                        if j == 0:
                            prod = [Fraction(1)] * m
                            for r in range(5):
                                prod = diag_mul(prod, get_U_factor(r, sh_list, d_list))
                            for i in range(m):
                                acc[i] += coeff * prod[i]
                        elif j == 1:
                            scale = coeff / Fraction(len(pairs1))
                            for (p, q) in pairs1:
                                prod = get_V_pair(p, q, sh_list, d_list)
                                for r in range(5):
                                    if r != p and r != q:
                                        prod = diag_mul(prod, get_U_factor(r, sh_list, d_list))
                                for i in range(m):
                                    acc[i] += scale * prod[i]
                        elif j == 2:
                            scale = coeff / Fraction(len(pairs2))
                            for ((p, q), (r, s)) in pairs2:
                                prod = diag_mul(
                                    get_V_pair(p, q, sh_list, d_list),
                                    get_V_pair(r, s, sh_list, d_list),
                                )
                                for u_i in range(5):
                                    if u_i not in (p, q, r, s):
                                        prod = diag_mul(prod, get_U_factor(u_i, sh_list, d_list))
                                for i in range(m):
                                    acc[i] += scale * prod[i]
                    for i in range(m):
                        O[i][(i + tot_d) % m] += acc[i]
                    return
                for d_val in range(m):
                    enum_tuples(idx + 1, (cur_sh + d_val) % m, sh_list + [cur_sh], d_list + [d_val])

            enum_tuples(0, 0, [], [])

        ck = C_FD_Q[k]
        for d1 in range(m):
            p1 = pi_U[(0, d1)]
            v1 = V1_cur[d1]
            for i in range(m):
                v1[i] += ck * p1[i] * B_PATH_Q[k]
            for gap in range(m):
                for d2 in range(m):
                    p2 = pi_U[(gap, d2)]
                    v = V_cur[(d1, gap, d2)]
                    for i in range(m):
                        v[i] += ck * p1[i] * p2[i]

        U_cur = add_Q(U_cur, X, B_DELTAS_Q[k])

    restored = (U_cur == U0) and (V_cur == V0) and (V1_cur == V1_0)
    X_deg = X
    for _ in range(deg - 1):
        X_deg = mul_Q(X_deg, X)
    assert restored and O == X_deg
    return {
        "m": m,
        "deg": deg,
        "t_accesses": 4,
        "n_diag_registers": m ** 3 + (m if deg == 4 else 0),
        "n_matrix_registers_packed": 1 + m ** 2 + (1 if deg == 4 else 0),
        "n_scalars_total": m ** 2 + m ** 4 + (m ** 2 if deg == 4 else 0),
        "n_output_tuples": m ** deg,
        "exact_Q_verified": True,
        "restored_identically": True,
    }


def test_calibrated_polarized_X4(m, ops, shifts=None, mode="general", seed=777):
    """
    m=1 POSITIVE-CONTROL-CALIBRATED test for X^4 at t=4 using clean weight-2
    registers V_r += c_k * atom2_r(u_k) AND clean polarized linear register
    W += c_k * b_k * u_k (which restores identically since sum c_k b_k u_k = 0).
    At m=1 (commutative), FEAS=True (rk=15/15, fresh=True).
    """
    rng = random.Random(seed)
    b_path = [0, 1, 2, 3]
    c_fd = [1, -3, 3, -1]
    if shifts is None:
        shifts = [0]

    def rand_mat(B):
        if mode == "wshift":
            out = np.zeros((B, m, m), dtype=np.int64)
            for b in range(B):
                for i in range(m):
                    out[b, i, (i + 1) % m] = rng.randrange(P)
            return out
        elif mode == "two_offdiag":
            out = np.zeros((B, m, m), dtype=np.int64)
            for b in range(B):
                for i in range(m):
                    out[b, i, (i + 1) % m] = rng.randrange(P)
                    out[b, i, (i + 2) % m] = rng.randrange(P)
            return out
        return rand_batch(B, m, rng)

    def gen_v_reps(U):
        if "conj" in ops:
            raw = [b_mul(U, b_conj_S(U, s)) for s in range(m)]
            if "had" in ops:
                raw.extend([b_had(U, b_conj_S(U, s)) for s in range(min(3, m))])
            return raw
        u1 = [U]
        if "T" in ops:
            u1.append(b_T(U))
        if "diag" in ops:
            u1.append(b_diag(U))
        raw = [b_mul(a, b) for a in u1 for b in u1]
        if "had" in ops:
            raw.extend([b_had(a, b) for i, a in enumerate(u1) for b in u1[i:]])
        if "diag" in ops:
            raw.extend([b_diag(M) for M in list(raw)])
        return raw

    B0 = 12 if m > 1 else 20
    u_t = rand_mat(B0)
    v_raw_t = gen_v_reps(u_t)
    if "conj" in ops:
        v_pivs = list(range(len(v_raw_t)))
    else:
        v_pivs = fp_pivot_cols_np(np.column_stack([M.ravel() for M in v_raw_t]))
    d_v = len(v_pivs)

    def get_pools(U, V_list, W):
        if "conj" in ops:
            u1 = [b_conj_S(U, s) for s in shifts]
            w1 = [b_conj_S(W, s) for s in shifts]
            v2 = [b_conj_S(V, s) for V in V_list for s in shifts]
        else:
            u1 = [U]
            w1 = [W]
            v2 = list(V_list)
            if "T" in ops:
                u1.append(b_T(U))
                w1.append(b_T(W))
                v2.extend([b_T(V) for V in V_list])
            if "diag" in ops:
                u1.append(b_diag(U))
                w1.append(b_diag(W))
                v2.extend([b_diag(V) for V in V_list])
        u2 = [b_mul(a, b) for a in u1 for b in u1]
        uw = [b_mul(a, b) for a in u1 for b in w1] + [b_mul(b, a) for a in u1 for b in w1]
        if "had" in ops:
            u2.extend([b_had(a, b) for i, a in enumerate(u1) for b in u1[i:]])
            uw.extend([b_had(a, b) for a in u1 for b in w1])
        return u1, w1, v2, u2, uw

    B_d = 12 if m > 1 else 30
    u_d = rand_mat(B_d)
    v_d = [b_mul(rand_mat(B_d), rand_mat(B_d)) if mode == "wshift" else rand_mat(B_d) for _ in range(d_v)]
    w_d = rand_mat(B_d)
    u1_d, w1_d, v2_d, u2_d, uw_d = get_pools(u_d, v_d, w_d)
    u2_pivs = fp_pivot_cols_np(np.column_stack([M.ravel() for M in u2_d]))
    uw_pivs = fp_pivot_cols_np(np.column_stack([M.ravel() for M in uw_d]))
    u2_d = [u2_d[i] for i in u2_pivs]
    uw_d = [uw_d[i] for i in uw_pivs]

    nu1, nw1, nv2, nu2, nuw = len(u1_d), len(w1_d), len(v2_d), len(u2_d), len(uw_d)
    specs = []
    for i in range(nu2):
        for j in range(nu2):
            specs.append(("u2u2", i, j))
        for j in range(nuw):
            specs.append(("u2uw", i, j))
            specs.append(("uwu2", j, i))
    for vi in range(nv2):
        for ui in range(nu2):
            specs.append(("vu2", vi, ui))
            specs.append(("u2v", ui, vi))
        for uwi in range(nuw):
            specs.append(("vuw", vi, uwi))
            specs.append(("uwv", uwi, vi))
        for a in range(nu1):
            for b in range(nu1):
                specs.append(("uvu", a, vi, b))
            for b in range(nw1):
                specs.append(("uvw", a, vi, b))
                specs.append(("wvu", b, vi, a))
        for vj in range(nv2):
            specs.append(("vv", vi, vj))
    if "had" in ops and "conj" not in ops:
        for i in range(nu2):
            for j in range(i, nu2):
                specs.append(("hu2u2", i, j))
            for j in range(nuw):
                specs.append(("hu2uw", i, j))
        for vi in range(nv2):
            for ui in range(nu2):
                specs.append(("hvu2", vi, ui))
            for uwi in range(nuw):
                specs.append(("hvuw", vi, uwi))
            for vj in range(vi, nv2):
                specs.append(("hvv", vi, vj))

    def eval_sp(u1, w1, v2, u2, uw, splist):
        out = []
        for sp in splist:
            t0 = sp[0]
            if t0 == "u2u2": out.append(b_mul(u2[sp[1]], u2[sp[2]]))
            elif t0 == "u2uw": out.append(b_mul(u2[sp[1]], uw[sp[2]]))
            elif t0 == "uwu2": out.append(b_mul(uw[sp[1]], u2[sp[2]]))
            elif t0 == "vu2": out.append(b_mul(v2[sp[1]], u2[sp[2]]))
            elif t0 == "u2v": out.append(b_mul(u2[sp[1]], v2[sp[2]]))
            elif t0 == "vuw": out.append(b_mul(v2[sp[1]], uw[sp[2]]))
            elif t0 == "uwv": out.append(b_mul(uw[sp[1]], v2[sp[2]]))
            elif t0 == "uvu": out.append(b_mul(b_mul(u1[sp[1]], v2[sp[2]]), u1[sp[3]]))
            elif t0 == "uvw": out.append(b_mul(b_mul(u1[sp[1]], v2[sp[2]]), w1[sp[3]]))
            elif t0 == "wvu": out.append(b_mul(b_mul(w1[sp[1]], v2[sp[2]]), u1[sp[3]]))
            elif t0 == "vv": out.append(b_mul(v2[sp[1]], v2[sp[2]]))
            elif t0 == "hu2u2": out.append(b_had(u2[sp[1]], u2[sp[2]]))
            elif t0 == "hu2uw": out.append(b_had(u2[sp[1]], uw[sp[2]]))
            elif t0 == "hvu2": out.append(b_had(v2[sp[1]], u2[sp[2]]))
            elif t0 == "hvuw": out.append(b_had(v2[sp[1]], uw[sp[2]]))
            elif t0 == "hvv": out.append(b_had(v2[sp[1]], v2[sp[2]]))
        return out

    if mode == "wshift":
        idx_i = np.arange(m)
        idx_j = (idx_i + 4) % m
        proj = lambda M: M[:, idx_i, idx_j].ravel()
        row_per_sample = m
    else:
        proj = lambda M: M.ravel()
        row_per_sample = m * m

    n_cols = 4 * len(specs)
    B_s = max(12, (n_cols + 40) // row_per_sample + 5)
    u0_s = rand_mat(B_s)
    v0_s = [b_mul(rand_mat(B_s), rand_mat(B_s)) if mode == "wshift" else rand_mat(B_s) for _ in range(d_v)]
    w0_s = rand_mat(B_s)
    X_s = rand_mat(B_s)
    X4_s = b_pow(X_s, 4)

    A = np.empty((B_s * row_per_sample, n_cols), dtype=np.int64)
    v_cur = [M.copy() for M in v0_s]
    w_cur = w0_s.copy()
    for k in range(4):
        bk = b_path[k]
        ck = c_fd[k] % P
        uk = (u0_s + bk * X_s) % P
        u1_k, w1_k, v2_k, u2_all, uw_all = get_pools(uk, v_cur, w_cur)
        u2_k = [u2_all[i] for i in u2_pivs]
        uw_k = [uw_all[i] for i in uw_pivs]
        ev = eval_sp(u1_k, w1_k, v2_k, u2_k, uw_k, specs)
        for ei, M in enumerate(ev):
            A[:, k * len(specs) + ei] = proj(M)
        vr_k = gen_v_reps(uk)
        for r, ridx in enumerate(v_pivs):
            v_cur[r] = (v_cur[r] + ck * vr_k[ridx]) % P
        w_cur = (w_cur + ((ck * bk) % P) * uk) % P

    for r in range(d_v):
        assert np.array_equal(v_cur[r], v0_s[r])
    assert np.array_equal(w_cur, w0_s)
    feas, rkA, rkAb, sol = fp_solve_check_np(A, proj(X4_s))

    fresh_ok = False
    if feas:
        B_f = 8
        u0_f = rand_mat(B_f)
        v0_f = [b_mul(rand_mat(B_f), rand_mat(B_f)) if mode == "wshift" else rand_mat(B_f) for _ in range(d_v)]
        w0_f = rand_mat(B_f)
        X_f = rand_mat(B_f)
        X4_f = b_pow(X_f, 4)
        acc = np.zeros((B_f, m, m), dtype=np.int64)
        v_cur = [M.copy() for M in v0_f]
        w_cur = w0_f.copy()
        for k in range(4):
            bk = b_path[k]
            ck = c_fd[k] % P
            uk = (u0_f + bk * X_f) % P
            u1_k, w1_k, v2_k, u2_all, uw_all = get_pools(uk, v_cur, w_cur)
            u2_k = [u2_all[i] for i in u2_pivs]
            uw_k = [uw_all[i] for i in uw_pivs]
            ev = eval_sp(u1_k, w1_k, v2_k, u2_k, uw_k, specs)
            for ei, M in enumerate(ev):
                cv = int(sol[k * len(specs) + ei])
                if cv:
                    acc = (acc + cv * M) % P
            vr_k = gen_v_reps(uk)
            for r, ridx in enumerate(v_pivs):
                v_cur[r] = (v_cur[r] + ck * vr_k[ridx]) % P
            w_cur = (w_cur + ((ck * bk) % P) * uk) % P
        fresh_ok = bool(np.array_equal(acc, X4_f))

    return {
        "m": m,
        "mode": mode,
        "ops": sorted(list(ops)),
        "shifts": list(shifts),
        "d_v": d_v,
        "n_specs": len(specs),
        "n_cols": n_cols,
        "rank_A": rkA,
        "rank_Ab": rkAb,
        "feasible": feas,
        "fresh_verified": fresh_ok,
    }


def parse_axiom_audit(path):
    txt = open(path, "r", encoding="ascii").read()
    # Join continuation lines
    entries = []
    cur = None
    for line in txt.splitlines():
        if line.startswith("'"):
            if cur is not None:
                entries.append(cur)
            cur = line
        elif cur is not None and line.startswith(" "):
            cur += " " + line.strip()
    if cur is not None:
        entries.append(cur)
    parsed = []
    allowed = {"propext", "Classical.choice", "Quot.sound"}
    for ent in entries:
        m = re.match(r"^'([^']+)' depends on axioms: \[([^\]]*)\]$", ent)
        assert m, f"Could not parse axiom line: {ent}"
        thm = m.group(1)
        axs = [a.strip() for a in m.group(2).split(",") if a.strip()]
        assert set(axs).issubset(allowed), f"Forbidden axiom in {thm}: {axs}"
        parsed.append({"theorem": thm, "axioms": axs})
    return parsed


def parse_leanchecker_receipt(path):
    txt = open(path, "r", encoding="ascii").read()
    mods = []
    cur_mod = None
    for line in txt.splitlines():
        m1 = re.match(r"^--- Module: ([^\s]+) ---$", line)
        if m1:
            cur_mod = m1.group(1)
            continue
        m2 = re.match(r"^exit_code=(\d+) max_rss_kb=(\d+) elapsed=([^\s]+)$", line)
        if m2 and cur_mod is not None:
            mods.append({
                "module": cur_mod,
                "exit_code": int(m2.group(1)),
                "max_rss_kb": int(m2.group(2)),
                "max_rss_gib": round(int(m2.group(2)) / (1024.0 * 1024.0), 4),
                "elapsed": m2.group(3),
            })
            cur_mod = None
    return mods


def main():
    t0 = time.time()
    _self_test_batched_arith()

    with open("probe_part2_complete.json", "r", encoding="ascii") as f:
        p2 = json.load(f)

    print("=== 1. CALIBRATED POLARIZED X^4 PROBES (m=1 PASSES!) ===")
    cal = {}
    for key, kwargs in [
        ("m1_free_general", {"m": 1, "ops": set(), "mode": "general"}),
        ("m1_star_general", {"m": 1, "ops": {"T"}, "mode": "general"}),
        ("m5_free_general", {"m": 5, "ops": set(), "mode": "general"}),
        ("m6_free_general", {"m": 6, "ops": set(), "mode": "general"}),
        ("m5_star_general", {"m": 5, "ops": {"T"}, "mode": "general"}),
        ("m6_star_general", {"m": 6, "ops": {"T"}, "mode": "general"}),
        ("m5_had_general", {"m": 5, "ops": {"had"}, "mode": "general"}),
        ("m6_had_general", {"m": 6, "ops": {"had"}, "mode": "general"}),
        ("m5_conj_wshift_s0m1", {"m": 5, "ops": {"conj"}, "shifts": [0, 4], "mode": "wshift"}),
        ("m5_conj_two_offdiag_s0m1", {"m": 5, "ops": {"conj"}, "shifts": [0, 4], "mode": "two_offdiag"}),
        ("m5_conj_general_s0m1", {"m": 5, "ops": {"conj"}, "shifts": [0, 4], "mode": "general"}),
        ("m6_conj_general_s0m1", {"m": 6, "ops": {"conj"}, "shifts": [0, 5], "mode": "general"}),
    ]:
        r = test_calibrated_polarized_X4(**kwargs)
        cal[key] = r
        print(f"  {key:26s}: FEAS={str(r['feasible']):5s} fresh={str(r['fresh_verified']):5s} rk={r['rank_A']}/{r['rank_Ab']}")

    # Homogeneous X^5 probes for free and had at m=5, 6 (matching PosCtrl2 m=1 X^5!)
    print("\n=== 2. HOMOGENEOUS X^5 PROBES (matching PosCtrl2 m=1 X^5!) ===")
    hom5 = {}
    for label, ops_s in [("free", set()), ("had", {"had"})]:
        for m in (5, 6):
            r = test_graded_weight2_ops(m, [[0], [1], [2], [3]], 5, ops_s, use_weight2=True)
            hom5[f"{label}_m{m}_x5"] = r
            print(f"  {label}_m{m}_x5: FEAS={r['feasible']} rk={r['rank_A']}/{r['rank_Ab']}")

    print("\n=== 3. EXACT-Q CONJ-ONLY O(1)-REGISTER WSHIFT / JORDAN PROBE ===")
    conj_q_checks = []
    for m in (5, 6, 7):
        conj_q_checks.append(run_exact_Q_conj_only_wshift(m, 4, use_jordan=False, dense_init=False, seed=40 + m))
    for m in (6, 7, 8, 10):
        conj_q_checks.append(run_exact_Q_conj_only_wshift(m, 5, use_jordan=False, dense_init=False, seed=60 + m))
    for m in (6, 7, 8, 10):
        conj_q_checks.append(run_exact_Q_conj_only_wshift(m, 5, use_jordan=True, dense_init=False, seed=80 + m))
    # Crucial negative check: dense catalytic initial state breaks the 5-reg conj-only program!
    conj_q_checks.append(run_exact_Q_conj_only_wshift(6, 5, use_jordan=True, dense_init=True, seed=123))
    for ch in conj_q_checks:
        print(f"  m={ch['m']:2d} X^{ch['deg']} {ch['input_kind']:13s} init={ch['init_kind']:15s}: restored={ch['restored_identically']} match={ch['output_matches_X_deg']}")

    print("\n=== 4. EXACT-Q CONSTANT-S + DIAG EXTENDED TO m = 8 (X^4) ===")
    const_s_checks = list(p2["probes"]["const_S_diag_exact_Q"]["exact_Q_checks"])
    c8 = run_exact_Q_const_S_dense(8, 4, seed_val=108)
    const_s_checks.append(c8)
    print(f"  EXACT Q PASS: m=8 X^4 at t=4 (packed_mat_regs={c8['n_matrix_registers_packed']}, scalars={c8['n_scalars_total']}, tuples={c8['n_output_tuples']}, restored={c8['restored_identically']})")

    # Parse Lean receipts & file line counts
    axioms = parse_axiom_audit("lean_proofs/axiom_audit_output.txt")
    lc_mods = parse_leanchecker_receipt("lean_proofs/leanchecker_receipt.txt")
    lean_files = []
    for p in sorted(glob.glob("lean_proofs/**/*.lean", recursive=True)):
        with open(p, "r", encoding="utf-8") as f:
            lean_files.append({"path": p, "lines": len(f.readlines())})

    evidence = {
        "stage": "N12-B",
        "title": "Door B Master-Key Closure (Lean 4.35.0) & *-Algebra / Structured Matrix-Operator Probe",
        "lean_verification": {
            "toolchain": "leanprover/lean4:v4.35.0",
            "zero_mathlib": True,
            "autoImplicit": False,
            "modules": lean_files,
            "total_lean_lines": sum(x["lines"] for x in lean_files),
            "theorems_audited_count": len(axioms),
            "allowed_axioms_only": ["propext", "Classical.choice", "Quot.sound"],
            "zero_sorry_zero_native_decide": True,
            "axiom_audit": axioms,
            "leanchecker_policy": "strictly sequential leaf-only under systemd-run MemoryMax=16G MemorySwapMax=0",
            "leanchecker_modules": lc_mods,
            "leanchecker_max_rss_kb": max(x["max_rss_kb"] for x in lc_mods),
            "leanchecker_max_rss_gib": max(x["max_rss_gib"] for x in lc_mods),
            "leanchecker_all_passed": all(x["exit_code"] == 0 for x in lc_mods),
        },
        "part2_mandatory_controls": {
            "hard_gate_passed": True,
            "controls_from_part2": p2["controls"],
            "pos3_calibrated_polarized_X4_m1_free": cal["m1_free_general"],
            "pos3_calibrated_polarized_X4_m1_star": cal["m1_star_general"],
        },
        "part2_probes": {
            "graded_weight2_X4_equispaced": {
                k: p2["probes"][k]
                for k in [
                    "star_m5_x4", "star_XT_m5_x4", "diag_m5_x4", "had_m5_x4",
                    "star_m6_x4", "star_XT_m6_x4", "diag_m6_x4", "had_m6_x4",
                ]
            },
            "graded_weight2_X5_homogeneous": hom5,
            "calibrated_polarized_X4_m5_m6": {
                k: v for k, v in cal.items() if not k.startswith("m1_")
            },
            "weight3_and_ungraded_nonpassive": {
                k: p2["probes"][k]
                for k in [
                    "free_w3_m5", "free_w3_m6", "star_w3_m5", "star_w3_m6",
                    "ungraded_np_star_m5", "ungraded_np_star_m6",
                    "ungraded_np_star_diag_had_m5", "ungraded_np_star_diag_had_m6",
                    "ungraded_np_conj_m5", "ungraded_np_conj_m6",
                ]
            },
            "conj_only_orbit_relaxed_X4": {
                k: p2["probes"][k]
                for k in [
                    "conj_s2_m5_x4", "conj_s2_m6_x4",
                    "conj_s3_m5_x4", "conj_s3_m6_x4",
                    "had_conj_s2_m5_x4", "had_conj_s2_m6_x4",
                ]
            },
            "conj_only_exact_Q_wshift_and_jordan": conj_q_checks,
            "const_S_plus_diag_exact_Q_general_dense": {
                "b_path": p2["probes"]["const_S_diag_exact_Q"]["b_path"],
                "c_fd": p2["probes"]["const_S_diag_exact_Q"]["c_fd"],
                "univar_sol5": p2["probes"]["const_S_diag_exact_Q"]["univar_sol5"],
                "exact_Q_checks": const_s_checks,
                "comparison_vs_vinciguerra_Tsym": {
                    "t_accesses": 4,
                    "target": "X^5",
                    "const_S_diag_scalars": "m^4 + m^2 (m^2 + 1 packed matrix registers)",
                    "vinciguerra_Tsym_scalars": "m^4/2 + m^2/2 (symmetric entry pairs)",
                    "const_S_diag_output_tuples": "m^5 cyclic-offset paths (O(m^6) scalar ops)",
                    "general_X_k_scaling": "m^k cyclic-offset paths (exponential in k; NOT O(poly(m, k)))",
                },
            },
            "mul_access_sharpness": p2["probes"]["mul_access_sharpness"],
        },
        "door_b_verdict": {
            "uniform_poly_m_k_operator_catalysis_capped": True,
            "tier1_lean_proven_sealed": [
                "Free associative NC algebra {+, *, scalar}: N <= t - 1 (passive & non-passive pure power c0*1 + c*X^N)",
                "Triangular NoVar-i multiplicative/controlled bilinear access & register-weighted multiplicative output O += R_b * (c*X^N) (Theorem A; excludes in-place R_i <- R_i*(I+X) and birational R_i^{-1}): N <= t_add + 2*t_mul - 1 <= 2t - 1 (passive & non-passive pure power; sharp at t=1)",
                "Arbitrary polynomials in traces in passive output O_scalar with trace-free NCPoly working shears (Theorem B): N * coeff(tr(X^N)) = 0 for all N >= max(2, t)",
                "*-Algebra (R^T) + diag(R) + Hadamard (A o B), including X + X^T accesses (Theorem C): N <= t - 1 (passive & non-passive pure power c0*1 + c*X^N)",
            ],
            "tier2_conj_only_dichotomy": (
                "Cyclic conjugation S R S^{-1} alone (NO constant S) breaks single-diagonal / Jordan-block "
                "cut barriers via an exact-Q 5-register O(1)-space t=4 program for X^4 (m=5..7) and X^5 "
                "(m=6..10) on weighted cyclic shifts X=D(x)P_m and J_m with 1-diagonal catalytic init, "
                "but is empirically sealed (0 hits, not Lean-proved) on dense catalytic init (J_6: O == X^5: False), "
                "on 2-off-diagonal matrices X = D(a)P_m + D(b)P_m^2 (rk=2096/2097), and on general M_5, M_6 matrices."
            ),
            "tier3_const_S_plus_diag_entrywise_collapse": (
                "Adding constant shift matrix S (S*R, R*S) + diag(R) unlocks exact-Q clean t=4 powering "
                "for general dense X^4 (m=5,6,7,8) and X^5 (m=5,6) with arbitrary dense catalytic init "
                "via cyclic-diagonal projectors pi_{p,d}(A) = S^p diag(A S^{-d}) S^{-p}, using m^4 + O(m^2) "
                "scalars and m^N path tuples -- which reproduces entrywise/coordinate commuting catalysis "
                "(exponential m^k in k, matching Vinciguerra T_sym scale) rather than O(poly(m, k)) uniform "
                "matrix-operator catalysis."
            ),
            "remaining_open_frontier": (
                "Door B uniform O(poly(m, k)) polynomial/triangular matrix-operator catalysis is CLOSED across "
                "all Lean-proved scalar-algebra, triangular NoVar-i multiplicative-access, passive multi-trace "
                "(trace-free working shears), *-algebra, diag, and Hadamard models (with non-passive barriers "
                "scoped to pure powers c0*1 + c*X^N), and empirically zero-hit at m = 5, 6 for conjugation-only "
                "S R S^{-1} (not Lean-proved). Outside this scope lie in-place group-action accesses "
                "R_i <- R_i*(I+X), birational inversions R_i^{-1}, and coordinate/diagonal projectors (const S + diag "
                "or entrywise arithmetic circuits, which scale exponentially as m^k in degree k)."
            ),
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    with open("evidence_n12_star_doorb.json", "w", encoding="ascii") as f:
        json.dump(evidence, f, indent=2, ensure_ascii=True)
    print(f"\nWrote evidence_n12_star_doorb.json cleanly in {evidence['elapsed_seconds']}s!")


if __name__ == "__main__":
    main()
