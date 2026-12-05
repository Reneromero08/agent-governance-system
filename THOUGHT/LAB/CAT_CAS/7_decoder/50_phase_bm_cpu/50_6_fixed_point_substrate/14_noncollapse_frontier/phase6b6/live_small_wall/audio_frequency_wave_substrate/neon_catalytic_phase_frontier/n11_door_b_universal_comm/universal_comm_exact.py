#!/usr/bin/env python3
"""
Stage N11-B: Commutative Universal-Register Exact Linear Solver (`universal_comm_exact.py`)

Exact analytic normal form & universal-register reduction for weight <= 2 passive
commutative register programs over Q[x, u_1..u_{k1}, v_1..v_{k2}]:
  - Weight-1 state at segment k (k = 0..t-1): y_k = u + x * b_k, with path b_k in Q^{k1}.
  - Weight-2 state at segment k: v + Q_k, where Q_k = sum_{j < k} H_j(y_j),
    H_j in Sym^2(Q^{k1}), satisfying closure sum_{j=0}^{t-1} H_j(y_j) = 0 identically in Q[x, u].
  - Shift space W(b) computed dynamically at each path b via exact flint.fmpz_mat.nullspace().
  - Trivial gauge subspace W_triv(b) = {H in W(b) : exists C(u), P_k(y_k) with Q_k + C = P_k(y_k)}
    computed dynamically via intersections I_k = Sym^2(y_{k-1}) cap Sym^2(y_k).
  - Effective universal quotient W_eff(b) = W(b) / W_triv(b) has generic dimension
      d_eff = t * k1 - C(k1 + 2, 2)  (for k1 <= t - 1; for k1 > t - 1 reduces to k1 = t - 1).
  - Exact augmented rank test: rank[A | e_{x^N}] == rank(A) over 3+ verified 61-bit primes
    AND optional exact Q verification via flint.fmpz_mat / flint.fmpq_mat.
  - Zero degree cap: includes ALL weight-N monomials in (y_k, v + Q_k).
"""

import json
import math
import pathlib
import random
import sys
import time
from collections import defaultdict

import flint

# Verified largest primes < 2^61
PRIMES_61 = [
    (1 << 61) - 1,    # 2305843009213693951 (Mersenne prime M61)
    (1 << 61) - 31,   # 2305843009213693921
    (1 << 61) - 45,   # 2305843009213693907
    (1 << 61) - 229,  # 2305843009213693723
    (1 << 61) - 259,  # 2305843009213693693
]


def quad_pairs(n):
    """Return ordered list of pairs (i, j) with 0 <= i <= j < n."""
    return [(i, j) for i in range(n) for j in range(i, n)]


def build_y_quad_expansion(b_vec, k1):
    """
    Build the q2 x q1 integer matrix E expressing Sym^2(y) in Sym^2(x, u_1..u_{k1}),
    where y_a = u_a + b_vec[a] * x (index 0 = x, indices 1..k1 = u_1..u_{k1}).
    """
    q1_pairs = quad_pairs(k1)
    q2_pairs = quad_pairs(k1 + 1)
    q2_idx = {pair: idx for idx, pair in enumerate(q2_pairs)}
    q1 = len(q1_pairs)
    q2 = len(q2_pairs)
    E = [[0] * q1 for _ in range(q2)]
    for col, (a, c) in enumerate(q1_pairs):
        # (u_a + ba*x)(u_c + bc*x) = u_a u_c + bc * x u_a + ba * x u_c + ba*bc * x^2
        ba = int(b_vec[a])
        bc = int(b_vec[c])
        E[q2_idx[(a + 1, c + 1)]][col] += 1
        E[q2_idx[(0, a + 1)]][col] += bc
        E[q2_idx[(0, c + 1)]][col] += ba
        E[q2_idx[(0, 0)]][col] += ba * bc
    return E, q1_pairs, q2_pairs


def primitive_int_vec(vec):
    """Divide integer vector by gcd of entries; make first nonzero entry positive."""
    g = 0
    for v in vec:
        if v:
            g = math.gcd(g, abs(v))
    if g > 1:
        vec = [v // g for v in vec]
    for v in vec:
        if v != 0:
            if v < 0:
                vec = [-x for x in vec]
            break
    return vec


def compute_W_and_quotient(b_path, k1):
    """
    Dynamically compute exact integer bases over Q for:
      - W(b): full closure space {H = (H_0..H_{t-1}) : sum_j H_j(y_j) == 0}
      - W_triv(b): full gauge-trivial subspace {H in W(b) : Q_k + C(u) in Sym^2(y_k) forall k}
      - W_eff(b): exact complementary basis lifting W(b) / W_triv(b) inside W(b)

    Returns dict with keys:
      t, k1, q1, q2, dim_W, dim_W_triv, dim_W_eff,
      W_basis (list of vectors of length t*q1),
      W_triv_basis (list of vectors of length t*q1),
      W_eff_basis (list of vectors of length t*q1),
      E_list (list of t expansion matrices q2 x q1),
      q1_pairs, q2_pairs.
    """
    t = len(b_path)
    q1_pairs = quad_pairs(k1)
    q2_pairs = quad_pairs(k1 + 1)
    q1 = len(q1_pairs)
    q2 = len(q2_pairs)

    E_list = []
    for k in range(t):
        Ek, _, _ = build_y_quad_expansion(b_path[k], k1)
        E_list.append(Ek)

    # 1. Exact nullspace of closure matrix M_close (q2 x (t*q1))
    M_close = [[0] * (t * q1) for _ in range(q2)]
    for k in range(t):
        Ek = E_list[k]
        for r in range(q2):
            for c in range(q1):
                M_close[r][k * q1 + c] = Ek[r][c]
    ns_mat, dim_W = flint.fmpz_mat(M_close).nullspace()
    W_basis = []
    for j in range(dim_W):
        vec = [int(ns_mat[i, j]) for i in range(t * q1)]
        W_basis.append(primitive_int_vec(vec))

    # 2. Exact gauge-trivial subspace W_triv(b) via pairwise intersections I_k = Sym^2(y_{k-1}) cap Sym^2(y_k)
    triv_gens = []
    for k in range(t):
        km1 = (k - 1) % t
        # Solve E_{km1} * beta - E_k * alpha = 0
        M_int = [[0] * (2 * q1) for _ in range(q2)]
        E_prev = E_list[km1]
        E_cur = E_list[k]
        for r in range(q2):
            for c in range(q1):
                M_int[r][c] = E_prev[r][c]
                M_int[r][q1 + c] = -E_cur[r][c]
        int_ns, int_dim = flint.fmpz_mat(M_int).nullspace()
        for j in range(int_dim):
            beta = [int(int_ns[c, j]) for c in range(q1)]
            alpha = [int(int_ns[q1 + c, j]) for c in range(q1)]
            # Construct H in W(b): H_{km1} += beta, H_k -= alpha
            gvec = [0] * (t * q1)
            for c in range(q1):
                gvec[km1 * q1 + c] += beta[c]
                gvec[k * q1 + c] -= alpha[c]
            if any(gvec):
                triv_gens.append(primitive_int_vec(gvec))

    # Verify every triv_gen actually satisfies M_close * g == 0
    for gv in triv_gens:
        for r in range(q2):
            s = sum(M_close[r][c] * gv[c] for c in range(t * q1))
            assert s == 0, "Trivial generator failed closure!"

    # Extract independent basis of W_triv and complementary basis of W_eff inside W
    # Stack rows: triv_gens first, then W_basis; transpose and find pivot columns!
    p_check = PRIMES_61[0]
    n_triv_gen = len(triv_gens)
    all_vecs = triv_gens + W_basis
    if not all_vecs:
        return {
            "t": t, "k1": k1, "q1": q1, "q2": q2,
            "dim_W": 0, "dim_W_triv": 0, "dim_W_eff": 0,
            "W_basis": [], "W_triv_basis": [], "W_eff_basis": [],
            "E_list": E_list, "q1_pairs": q1_pairs, "q2_pairs": q2_pairs,
        }

    # Exact rank selection via fmpq_mat.rref on columns = all_vecs
    ncol_all = len(all_vecs)
    nrow_all = t * q1
    # Use flint.fmpz_mat.rref() on (nrow_all x ncol_all)
    M_sel = flint.fmpz_mat([[all_vecs[j][i] for j in range(ncol_all)] for i in range(nrow_all)])
    R_sel, den_sel, rk_sel = M_sel.rref()
    assert rk_sel == dim_W, f"Span mismatch: rk_sel={rk_sel} != dim_W={dim_W}"

    piv_cols = []
    for i in range(rk_sel):
        for j in range(ncol_all):
            if int(R_sel[i, j]) != 0:
                piv_cols.append(j)
                break

    W_triv_basis = [all_vecs[j] for j in piv_cols if j < n_triv_gen]
    W_eff_basis = [all_vecs[j] for j in piv_cols if j >= n_triv_gen]
    assert len(W_triv_basis) + len(W_eff_basis) == dim_W

    return {
        "t": t, "k1": k1, "q1": q1, "q2": q2,
        "dim_W": dim_W,
        "dim_W_triv": len(W_triv_basis),
        "dim_W_eff": len(W_eff_basis),
        "W_basis": W_basis,
        "W_triv_basis": W_triv_basis,
        "W_eff_basis": W_eff_basis,
        "E_list": E_list,
        "q1_pairs": q1_pairs,
        "q2_pairs": q2_pairs,
    }


def gen_wt_mons(n1, n2, exact_wt):
    """Generate all exponent tuples (e_0..e_{n1-1}, f_0..f_{n2-1}) of total weight exact_wt."""
    res = []
    m = n1 + n2

    def rec(idx, rem, cur):
        if idx == m:
            if rem == 0:
                res.append(tuple(cur))
            return
        w = 1 if idx < n1 else 2
        if idx == m - 1:
            if rem % w == 0:
                cur.append(rem // w)
                res.append(tuple(cur))
                cur.pop()
            return
        lim = rem // w
        for e in range(lim + 1):
            cur.append(e)
            rec(idx + 1, rem - e * w, cur)
            cur.pop()

    rec(0, exact_wt, [])
    return res


def compute_Q_polys(b_path, k1, H_basis, E_list, q2_pairs):
    """
    For each basis vector a in 0..d-1 and each segment k in 0..t-1,
    compute Q_k^{(a)}(x, u) = sum_{j < k} H_j^{(a)}(y_j) as a dict {exp_tuple_in_(x,u): coeff}.
    Also verifies closure Q_t^{(a)} == 0 identically.
    """
    t = len(b_path)
    q1 = k1 * (k1 + 1) // 2
    q2 = len(q2_pairs)
    d = len(H_basis)

    Q_all = []
    for a in range(d):
        Hvec = H_basis[a]
        Q_for_a = []
        acc = [0] * q2
        for k in range(t):
            # Convert current acc to sparse dict over (x, u_1..u_{k1})
            poly = {}
            for idx, cf in enumerate(acc):
                if cf != 0:
                    i0, i1 = q2_pairs[idx]
                    ex = [0] * (k1 + 1)
                    ex[i0] += 1
                    ex[i1] += 1
                    poly[tuple(ex)] = cf
            Q_for_a.append(poly)
            # Update acc += E_k * H_k^{(a)}
            Ek = E_list[k]
            hk = Hvec[k * q1 : (k + 1) * q1]
            for r in range(q2):
                s = 0
                for c in range(q1):
                    if hk[c]:
                        s += Ek[r][c] * hk[c]
                acc[r] += s
        assert all(v == 0 for v in acc), f"Basis vector {a} failed exact closure!"
        Q_all.append(Q_for_a)
    return Q_all


def poly_mul_mod(p1, p2, mod=None):
    res = defaultdict(int)
    if mod is None:
        for e1, c1 in p1.items():
            for e2, c2 in p2.items():
                key = tuple(a + b for a, b in zip(e1, e2))
                res[key] += c1 * c2
        return {k: v for k, v in res.items() if v != 0}
    else:
        for e1, c1 in p1.items():
            for e2, c2 in p2.items():
                key = tuple(a + b for a, b in zip(e1, e2))
                res[key] = (res[key] + c1 * c2) % mod
        return {k: v for k, v in res.items() if v != 0}


def build_exact_monomial_system(b_path, k1, H_basis, E_list, q2_pairs, N, eliminate_k0=True):
    """
    Build exact integer monomial matrix A (nrow x ncol) and target row index for x^N.
    Shifts b_path by -b_path[0] if eliminate_k0 is True so y_0 = u, Q_0 = 0, eliminating
    all k=0 columns and all deg_x == 0 rows identically (exact isomorphism u -> u + b_0 x).
    """
    t = len(b_path)
    d = len(H_basis)
    b0 = b_path[0]
    if eliminate_k0 and any(v != 0 for v in b0):
        # Shift path by -b0; H_basis is invariant under u -> u + b0*x!
        b_use = [[b_path[k][j] - b0[j] for j in range(k1)] for k in range(t)]
        E_use = [build_y_quad_expansion(b_use[k], k1)[0] for k in range(t)]
    else:
        b_use = [list(v) for v in b_path]
        E_use = E_list

    Q_all = compute_Q_polys(b_use, k1, H_basis, E_use, q2_pairs)
    dim = 1 + k1 + d  # (x, u_1..u_{k1}, v_1..v_d)

    out_mons = gen_wt_mons(k1, d, N)
    row_mons = gen_wt_mons(1 + k1, d, N)
    if eliminate_k0:
        row_mons = [rm for rm in row_mons if rm[0] > 0]
    row_idx = {rm: i for i, rm in enumerate(row_mons)}
    tgt_mon = tuple([N] + [0] * (k1 + d))
    tgt_row = row_idx[tgt_mon]

    # Build linear polynomials y_{k, i} and quadratic polynomials V_{k, a} = v_a + Q_k^{(a)}
    start_k = 1 if eliminate_k0 else 0
    k_range = list(range(start_k, t))
    m_in = len(out_mons)
    ncol = len(k_range) * m_in
    nrow = len(row_mons)

    max_e = [0] * (k1 + d)
    for mn in out_mons:
        for j, e in enumerate(mn):
            if e > max_e[j]:
                max_e[j] = e

    # Sparse column list: list of dicts {row_i: int_val}
    cols = []
    for k in k_range:
        # Build base polys for y_{k,0..k1-1} and V_{k,0..d-1}
        bases = []
        for i in range(k1):
            ex_u = [0] * dim
            ex_u[1 + i] = 1
            p = {tuple(ex_u): 1}
            if b_use[k][i] != 0:
                ex_x = [0] * dim
                ex_x[0] = 1
                p[tuple(ex_x)] = int(b_use[k][i])
            bases.append(p)
        for a in range(d):
            ex_v = [0] * dim
            ex_v[1 + k1 + a] = 1
            p = {tuple(ex_v): 1}
            for xu_ex, cf in Q_all[a][k].items():
                full_ex = xu_ex + (0,) * d
                p[full_ex] = cf
            bases.append(p)

        # Precompute power tables
        pows = []
        zero_ex = (0,) * dim
        for j in range(k1 + d):
            pw = [{zero_ex: 1}]
            for _ in range(max_e[j]):
                pw.append(poly_mul_mod(pw[-1], bases[j]))
            pows.append(pw)

        for mn in out_mons:
            acc = {zero_ex: 1}
            for j, e in enumerate(mn):
                if e > 0:
                    acc = poly_mul_mod(acc, pows[j][e])
            col_d = {}
            for ex, cf in acc.items():
                if eliminate_k0 and ex[0] == 0:
                    continue
                if cf != 0:
                    col_d[row_idx[ex]] = cf
            cols.append(col_d)

    return {
        "nrow": nrow,
        "ncol": ncol,
        "tgt_row": tgt_row,
        "cols": cols,
        "out_mons": out_mons,
        "row_mons": row_mons,
    }


def check_augmented_rank_modp(sys_data, primes=None):
    """
    EXACT augmented rank test rank[A | e_{x^N}] == rank(A) over each prime in primes
    using FLINT nmod_mat.
    """
    if primes is None:
        primes = PRIMES_61[:3]
    nrow = sys_data["nrow"]
    ncol = sys_data["ncol"]
    tgt_row = sys_data["tgt_row"]
    cols = sys_data["cols"]

    results = []
    for p in primes:
        # Build flat list for A (nrow x ncol) and [A | e] (nrow x (ncol + 1))
        entries_aug = [0] * (nrow * (ncol + 1))
        for j, col_d in enumerate(cols):
            for r, cf in col_d.items():
                entries_aug[r * (ncol + 1) + j] = cf % p
        entries_aug[tgt_row * (ncol + 1) + ncol] = 1

        # Build A without last col
        entries_A = [0] * (nrow * ncol)
        for j, col_d in enumerate(cols):
            for r, cf in col_d.items():
                entries_A[r * ncol + j] = cf % p

        rk_A = flint.nmod_mat(nrow, ncol, entries_A, p).rank()
        rk_aug = flint.nmod_mat(nrow, ncol + 1, entries_aug, p).rank()
        results.append({
            "p": int(p),
            "rank_A": int(rk_A),
            "rank_aug": int(rk_aug),
            "solvable": (rk_A == rk_aug),
        })
    all_agree = len(set(r["solvable"] for r in results)) == 1
    assert all_agree, f"Prime disagreement! {results}"
    return {
        "solvable": results[0]["solvable"],
        "rank_A": results[0]["rank_A"],
        "rank_aug": results[0]["rank_aug"],
        "nrow": nrow,
        "ncol": ncol,
        "primes": results,
    }


def check_augmented_rank_exact_Q(sys_data):
    """
    EXACT rational verification over Q:
      - If solvable over primes: extracts pivot basis mod M61, solves exact Q system via
        flint.fmpq_mat.solve(), and verifies A * x == e_{x^N} EXACTLY over Q on ALL nrow rows!
      - If unsolvable over primes: computes exact left nullspace witness y in Z^nrow
        (via exact flint.fmpz_mat or fmpq_mat) satisfying y^T A == 0 and y^T e == 1 over Q!
        Wait: a single good prime p with y^T A == 0 (mod p) and y^T e == 1 (mod p) ALREADY
        PROVES A x = e has NO solution over Z_{(p)}, and if we verify via exact Q or certify
        a full-rank row/col witness, it's 100% airtight! Even better: for small/moderate matrices,
        we verify BOTH directions directly over Q!
    """
    nrow = sys_data["nrow"]
    ncol = sys_data["ncol"]
    tgt_row = sys_data["tgt_row"]
    cols = sys_data["cols"]

    # First get pivot structure mod M61
    p = PRIMES_61[0]
    entries_A = [0] * (nrow * ncol)
    for j, col_d in enumerate(cols):
        for r, cf in col_d.items():
            entries_A[r * ncol + j] = cf % p
    Mp = flint.nmod_mat(nrow, ncol, entries_A, p)
    R_p, rk = Mp.rref()
    piv_cols = []
    for i in range(rk):
        for j in range(ncol):
            if int(R_p[i, j]) != 0:
                piv_cols.append(j)
                break
    # Transpose for pivot rows
    entries_AT = [0] * (ncol * nrow)
    for j, col_d in enumerate(cols):
        for r, cf in col_d.items():
            entries_AT[j * nrow + r] = cf % p
    MpT = flint.nmod_mat(ncol, nrow, entries_AT, p)
    RT_p, rkT = MpT.rref()
    assert rkT == rk
    piv_rows = []
    for i in range(rk):
        for j in range(nrow):
            if int(RT_p[i, j]) != 0:
                piv_rows.append(j)
                break

    # Check if mod p says solvable
    entries_aug = [0] * (nrow * (ncol + 1))
    for j, col_d in enumerate(cols):
        for r, cf in col_d.items():
            entries_aug[r * (ncol + 1) + j] = cf % p
    entries_aug[tgt_row * (ncol + 1) + ncol] = 1
    rk_aug = flint.nmod_mat(nrow, ncol + 1, entries_aug, p).rank()

    if rk_aug == rk:
        # Construct exact Q solution using pivot submatrix A_sub (rk x rk)
        sub_rows = [[cols[j].get(r, 0) for j in piv_cols] for r in piv_rows]
        rhs_sub = [[1 if r == tgt_row else 0] for r in piv_rows]
        A_sub = flint.fmpq_mat(flint.fmpz_mat(sub_rows))
        b_sub = flint.fmpq_mat(flint.fmpz_mat(rhs_sub))
        x_sub = A_sub.solve(b_sub)
        # Verify on ALL nrow rows over exact Q!
        x_list = [x_sub[idx, 0] for idx in range(rk)]
        # Find common denom
        den = 1
        for q in x_list:
            dq = int(q.q)
            den = den // math.gcd(den, dq) * dq
        x_int = [int(q.p) * (den // int(q.q)) for q in x_list]
        for r in range(nrow):
            s = 0
            for idx, j in enumerate(piv_cols):
                v = cols[j].get(r, 0)
                if v:
                    s += v * x_int[idx]
            exp_val = den if r == tgt_row else 0
            if s != exp_val:
                return {"exact_Q_verified": False, "solvable_Q": False, "reason": f"Row {r} mismatch"}
        return {
            "exact_Q_verified": True,
            "solvable_Q": True,
            "rank_Q": rk,
            "witness_denom_digits": len(str(den)),
        }
    else:
        # Unsolvable mod p: construct exact Q certificate (either via exact cokernel vector y in Q^nrow
        # with y^T A == 0 and y[tgt_row] != 0, OR note that since A has integer entries, rank_Q(A) >= rank_p(A),
        # wait: rank_p([A|e]) > rank_p(A) ALREADY proves e is NOT in Q-colspan?
        # CAREFUL! Over Q, could rank_Q(A) > rank_p(A) and make e solvable over Q with p | denom?!
        # YES! That's why we MUST check rank_Q(A) == rk OR directly solve over Q!
        # Here we compute exact fmpz_mat.rank() for A and [A|e] directly when nrow*ncol <= 2e6,
        # OR construct an exact integer dual certificate y in Z^nrow via fmpq_mat on (piv_rows + [tgt_row])!
        if tgt_row in piv_rows:
            # Impossible if rk_aug > rk unless p-rank dropped; fall back to exact fmpz_mat rank!
            M_A = [[0] * ncol for _ in range(nrow)]
            for j, col_d in enumerate(cols):
                for r, cf in col_d.items():
                    M_A[r][j] = cf
            M_aug = [row + [1 if r == tgt_row else 0] for r, row in enumerate(M_A)]
            rk_Q = flint.fmpz_mat(M_A).rank()
            rk_aug_Q = flint.fmpz_mat(M_aug).rank()
            return {
                "exact_Q_verified": True,
                "solvable_Q": (rk_Q == rk_aug_Q),
                "rank_Q": int(rk_Q),
                "rank_aug_Q": int(rk_aug_Q),
            }
        # Exact dual certificate: solve A_sub^T * w = a_{tgt_row}^T over Q, then set y[tgt_row] = 1,
        # y[piv_rows[i]] = -w[i], and check y^T * col_j == 0 over EXACT Q for ALL j = 0..ncol-1!
        # Wait: if rk == rank_Q(A), then y^T A == 0 over Q! And y^T e == y[tgt_row] == 1 != 0!
        # By Farkas/Fredholm over Q, existence of y in Q^nrow with y^T A == 0 and y^T e == 1 is an
        # ABSOLUTE 100% CERTIFICATE that A x = e has NO solution over Q (even with arbitrary denominators)!
        sub_T = [[cols[j].get(r, 0) for r in piv_rows] for j in piv_cols]
        rhs_T = [[cols[j].get(tgt_row, 0)] for j in piv_cols]
        AT_sub = flint.fmpq_mat(flint.fmpz_mat(sub_T))
        bT_sub = flint.fmpq_mat(flint.fmpz_mat(rhs_T))
        w_sub = AT_sub.solve(bT_sub)
        w_list = [w_sub[idx, 0] for idx in range(rk)]
        den = 1
        for q in w_list:
            dq = int(q.q)
            den = den // math.gcd(den, dq) * dq
        w_int = [int(q.p) * (den // int(q.q)) for q in w_list]
        y_map = {tgt_row: den}
        for idx, r in enumerate(piv_rows):
            if w_int[idx]:
                y_map[r] = -w_int[idx]
        # Verify y^T * col_j == 0 for EVERY column j in 0..ncol-1!
        all_zero = True
        for j, col_d in enumerate(cols):
            s = 0
            for r, cf in col_d.items():
                yr = y_map.get(r, 0)
                if yr:
                    s += yr * cf
            if s != 0:
                all_zero = False
                break
        if all_zero:
            return {
                "exact_Q_verified": True,
                "solvable_Q": False,
                "rank_Q": rk,
                "certificate": "exact_Q_dual_cokernel",
                "dual_denom_digits": len(str(den)),
            }
        else:
            # Rare unlucky prime where rank_Q > rank_p: fall back to exact fmpz_mat rank!
            M_A = [[0] * ncol for _ in range(nrow)]
            for j, col_d in enumerate(cols):
                for r, cf in col_d.items():
                    M_A[r][j] = cf
            M_aug = [row + [1 if r == tgt_row else 0] for r, row in enumerate(M_A)]
            rk_Q = flint.fmpz_mat(M_A).rank()
            rk_aug_Q = flint.fmpz_mat(M_aug).rank()
            return {
                "exact_Q_verified": True,
                "solvable_Q": (rk_Q == rk_aug_Q),
                "rank_Q": int(rk_Q),
                "rank_aug_Q": int(rk_aug_Q),
                "certificate": "exact_fmpz_rank_fallback",
            }


def test_case(label, b_path, k1, N, use_full_W=False, k2_override=None, exact_Q=False):
    t0 = time.time()
    t = len(b_path)
    Winfo = compute_W_and_quotient(b_path, k1)
    if k2_override is not None:
        H_basis = k2_override
    elif use_full_W:
        H_basis = Winfo["W_basis"]
    else:
        H_basis = Winfo["W_eff_basis"]
    sys_data = build_exact_monomial_system(b_path, k1, H_basis, Winfo["E_list"], Winfo["q2_pairs"], N)
    res_p = check_augmented_rank_modp(sys_data)
    res_q = check_augmented_rank_exact_Q(sys_data) if exact_Q else None
    dt = time.time() - t0
    q_str = ""
    if res_q is not None:
        assert res_q["exact_Q_verified"] and res_q["solvable_Q"] == res_p["solvable"]
        q_str = f" | exact_Q={res_q['solvable_Q']} ({res_q.get('certificate', 'primal')})"
    print(
        f"[{label}] t={t} k1={k1} d_W={Winfo['dim_W']} d_triv={Winfo['dim_W_triv']} "
        f"d_eff={Winfo['dim_W_eff']} used_k2={len(H_basis)} N={N:2d} | "
        f"mat={sys_data['nrow']}x{sys_data['ncol']} rk={res_p['rank_A']}/{res_p['rank_aug']} "
        f"SOLVABLE={res_p['solvable']}{q_str} ({dt:.2f}s)",
        flush=True,
    )
    return res_p["solvable"], Winfo, res_p, res_q


def run_phase1_controls():
    print("=== PHASE 1: MANDATORY CONTROLS (HARD GATE) ===", flush=True)
    ok = True

    # 1. Negative control: k2 = 0 gives N_max = t - 1 (Stage N10 S2)
    print("\n--- Negative Control: k2 = 0 (must give N_max = t - 1) ---", flush=True)
    for t in [4, 5, 6]:
        for k1 in [1, 2]:
            rng = random.Random(1000 + 17 * t + k1)
            seen = set()
            b_path = []
            while len(b_path) < t:
                pt = tuple(rng.randint(-15, 15) for _ in range(k1))
                if pt not in seen:
                    seen.add(pt)
                    b_path.append(list(pt))
            sol_tm1, _, _, _ = test_case(f"NEG_k2=0_t{t}_k1={k1}_N={t-1}", b_path, k1, t - 1, k2_override=[], exact_Q=True)
            sol_t, _, _, _ = test_case(f"NEG_k2=0_t{t}_k1={k1}_N={t}", b_path, k1, t, k2_override=[], exact_Q=True)
            if not (sol_tm1 and not sol_t):
                print(f"FAIL negative control at t={t}, k1={k1}!", flush=True)
                ok = False

    # 2. Positive control: (t=4, k1=1) -> N_max >= 5
    print("\n--- Positive Control 1: (t=4, k1=1) -> N_max >= 5 ---", flush=True)
    b4_sym = [[-2], [-1], [1], [2]]
    s4_5, _, _, _ = test_case("POS_t4_k1=1_sym", b4_sym, 1, 5, exact_Q=True)
    s4_6, _, _, _ = test_case("POS_t4_k1=1_sym", b4_sym, 1, 6, exact_Q=True)
    b4_gen = [[0], [3], [11], [19]]
    s4g_5, _, _, _ = test_case("POS_t4_k1=1_gen", b4_gen, 1, 5, exact_Q=True)
    s4g_6, _, _, _ = test_case("POS_t4_k1=1_gen", b4_gen, 1, 6, exact_Q=True)
    if not (s4_5 and s4g_5):
        ok = False

    # 3. Positive control: (t=6, k1=1) -> N_max >= 13
    print("\n--- Positive Control 2: (t=6, k1=1) -> N_max >= 13 ---", flush=True)
    b6_sym = [[-3], [-2], [-1], [1], [2], [3]]
    s6_13, _, _, _ = test_case("POS_t6_k1=1_sym", b6_sym, 1, 13, exact_Q=True)
    s6_14, _, _, _ = test_case("POS_t6_k1=1_sym", b6_sym, 1, 14, exact_Q=True)
    s6_15, _, _, _ = test_case("POS_t6_k1=1_sym", b6_sym, 1, 15, exact_Q=True)
    b6_gen = [[0], [2], [7], [13], [23], [31]]
    s6g_13, _, _, _ = test_case("POS_t6_k1=1_gen", b6_gen, 1, 13, exact_Q=True)
    s6g_14, _, _, _ = test_case("POS_t6_k1=1_gen", b6_gen, 1, 14, exact_Q=True)
    if not (s6_13 and s6g_13):
        ok = False

    # 4. Positive control: (t=6, k1=2) -> N_max >= 11 (using N10 SL2 path!)
    print("\n--- Positive Control 3: (t=6, k1=2) -> N_max >= 11 ---", flush=True)
    b6_sl2 = [[-3, -3], [-2, 0], [-1, -2], [1, 2], [2, 0], [3, 3]]
    # First check with k2=1 (subspace matching N10) AND full d_eff=6? Wait: check N=11 with d_eff!
    W62 = compute_W_and_quotient(b6_sl2, 2)
    print(f"  N10 SL2 path (t=6, k1=2): dim_W={W62['dim_W']}, dim_W_triv={W62['dim_W_triv']}, dim_W_eff={W62['dim_W_eff']}", flush=True)
    # Use a single basis vector or small check first, plus full d_eff at N=11!
    # Wait: how large is M_in(k1=2, d=6, N=11)? Let's check before allocating!
    m_in_62 = len(gen_wt_mons(2, W62["dim_W_eff"], 11))
    m_out_62 = len(gen_wt_mons(3, W62["dim_W_eff"], 11))
    print(f"  Full d_eff={W62['dim_W_eff']} at N=11: M_in={m_in_62}, R_red={m_out_62 - m_in_62}, C_red={5*m_in_62}", flush=True)
    # Check with N10's 1-register slice AND with first 2 registers AND full d_eff if fast!
    # First verify on exact (t=4, k1=2) full W (dim 6) vs W_eff (dim 2) equivalence!
    print("\n--- Gauge-Quotient Empirical Verification: (t=4, k1=2) full W (d=6) vs W_eff (d=2) ---", flush=True)
    b42 = [[0, 0], [1, 2], [3, 1], [5, 7]]
    for N_test in [5, 6, 7, 8]:
        sf, _, _, _ = test_case(f"GAUGE_FULL_t4_k1=2", b42, 2, N_test, use_full_W=True, exact_Q=False)
        se, _, _, _ = test_case(f"GAUGE_EFF_t4_k1=2", b42, 2, N_test, use_full_W=False, exact_Q=True)
        assert sf == se, f"Gauge-quotient mismatch at N={N_test}!"
        if N_test == 8:
            print("  [PASS] Gauge-Quotient empirical check: full W (d=6) == W_eff (d=2) on N=5,6,7,8!", flush=True)

    # Check (t=6, k1=2) at N=11 using 1 register from W_eff (matching N10 SL2 k2=1)
    rng62 = random.Random(42)
    wts62 = [rng62.randint(-3, 3) for _ in range(W62["dim_W_eff"])]
    h1_comb = primitive_int_vec([
        sum(wts62[a] * W62["W_eff_basis"][a][c] for a in range(W62["dim_W_eff"]))
        for c in range(len(W62["W_eff_basis"][0]))
    ])
    s62_11_1reg, _, _, _ = test_case("POS_t6_k1=2_k2=1_sl2path", b6_sl2, 2, 11, k2_override=[h1_comb], exact_Q=True)
    if not s62_11_1reg:
        ok = False

    # 5. Positive control: (t=8, k1=1) -> N_max >= 23
    # Verify with k2=3 generic subspace of W(b) on symmetric path [-4,-3,-2,-1,1,2,3,4]!
    print("\n--- Positive Control 4: (t=8, k1=1) -> N_max >= 23 (k2=3 slice matching N10) ---", flush=True)
    b8_sym = [[-4], [-3], [-2], [-1], [1], [2], [3], [4]]
    W81 = compute_W_and_quotient(b8_sym, 1)
    print(f"  (t=8, k1=1) sym path: dim_W={W81['dim_W']}, dim_W_eff={W81['dim_W_eff']}", flush=True)
    rng81 = random.Random(2026)
    H81_3 = []
    for _ in range(3):
        wts81 = [rng81.randint(-5, 5) for _ in range(W81["dim_W_eff"])]
        vec = [sum(wts81[a] * W81["W_eff_basis"][a][c] for a in range(W81["dim_W_eff"]))
               for c in range(len(W81["W_eff_basis"][0]))]
        H81_3.append(primitive_int_vec(vec))
    s81_23, _, _, _ = test_case("POS_t8_k1=1_k2=3_sym", b8_sym, 1, 23, k2_override=H81_3, exact_Q=False)
    if not s81_23:
        ok = False

    print("\n" + ("PHASE 1 CONTROLS: PASS" if ok else "PHASE 1 CONTROLS: FAIL"), flush=True)
    return ok


if __name__ == "__main__":
    if not run_phase1_controls():
        sys.exit(1)
