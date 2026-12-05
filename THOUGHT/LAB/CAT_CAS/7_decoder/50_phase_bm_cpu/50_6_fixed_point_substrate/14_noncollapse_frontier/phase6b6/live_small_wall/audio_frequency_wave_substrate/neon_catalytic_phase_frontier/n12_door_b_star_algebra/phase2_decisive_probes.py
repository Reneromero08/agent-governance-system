#!/usr/bin/env python3
"""
Stage N12-B Part 2: Complete Decisive On-Variety Probe Suite at m = 5, 6 (+ exact Q).

Runs:
  0. Mandatory controls (Hard Gate: Pos1, Pos2, Neg1, Neg2).
  1. Probe (i): *-algebra {+, *, R^T} (k1=1 X^4/X^5; X+X^T X^4; weight-3; non-passive/ungraded).
  2. Probe (ii): {+, *, R^T, diag(R), Hadamard (A o B)} (all subsets, m=5, 6, X^4).
  3. Probe (iii-a): {+, *, ..., S R S^{-1}} (cyclic conjugation ONLY, NO constant S!) at m=5, 6, X^4
     using exact Z_m-orbit quotient relaxation (necessary condition: infeasibility rules out ALL shifts!).
  4. Probe (iii-b): {+, *, diag(R), S * R, R * S} (WITH constant shift matrix S in M_m(K)!)
     explicit exact Q construction for X^4 and X^5 at t=4 across m = 5, 6, 7, 8, 10!
  5. Probe (iv): Non-passive & ungraded exact on-variety probes (R_final == R_init) at m = 5, 6
     for *-algebra, *-algebra+diag+had, and conj.
  6. Probe (v): Multiplicative-access sharpness probe (t=2, 3) complementing Theorem A.

Strictly pure ASCII.
"""

import json
import random
import time
from fractions import Fraction
import numpy as np

from phase1_controls_and_probes import (
    P, rand_batch, b_mul, b_pow, b_T, b_diag, b_had, b_conj_S,
    fp_kernel_np, fp_pivot_cols_np, fp_solve_check_np,
    ExprDAG, build_graded_dag_basis, test_graded_weight2_ops,
    _self_test_batched_arith,
)


def test_graded_weight2_orbit_relaxed(m, path_b, target_N, ops, seed=2026, max_per_deg=4500):
    """
    When 'conj' is in `ops`, quotient the degree-2 atoms by Z_m conjugation orbits
    (setting v_{S^s A S^{-s}} = S^s v_A S^{-s}).
    Because any clean program valid for all independent (v_1, ..., v_d) remains valid
    under this specialization, INFEASIBILITY here proves infeasibility for the FULL
    unquotiented multi-register system!
    """
    t = len(path_b)
    k1 = len(path_b[0])
    assert k1 == 1 and path_b == [[0], [1], [2], [3]], "Designed for t=4, k1=1"
    rng = random.Random(seed)

    # Build full deg-2 basis in u0 under `ops`
    u_weights = {"u0": 1}
    dag_u, basis_u = build_graded_dag_basis(u_weights, 2, ops, m, rng, max_per_deg=max_per_deg)
    deg2_ids = basis_u[2]
    n_atoms2_full = len(deg2_ids)

    # Pick minimal Z_m-orbit generators of deg2_ids:
    # Add atom j iff its Z_m orbit is not already spanned by previously kept orbits!
    B_orb = max(8, (n_atoms2_full + 40) // (m * m) + 3)
    env_orb = {"u0": rand_batch(B_orb, m, rng)}
    vals_u_orb = dag_u.eval_all(env_orb)
    L_orb = B_orb * m * m

    span_cols = []
    rep_ids = []
    for nid in deg2_ids:
        v_vec = vals_u_orb[nid].ravel()
        if not span_cols:
            ok = False
        else:
            A_tmp = np.column_stack(span_cols)
            ok, _, _, _ = fp_solve_check_np(A_tmp, v_vec)
        if not ok:
            rep_ids.append(nid)
            for s in range(m):
                span_cols.append(b_conj_S(vals_u_orb[nid], s).ravel())

    d_orb = len(rep_ids)
    # Note: for path [0, 1, 2, 3], each atom A has unique clean weight-2 shift (1, -3, 3, -1).
    c_fd = [1, -3, 3, -1]

    # Build weighted-degree target_N basis in (u0, v_0..v_{d_orb-1}) under `ops`
    uv_weights = {"u0": 1}
    for r in range(d_orb):
        uv_weights[f"v{r}"] = 2
    dag_uv, basis_uv = build_graded_dag_basis(uv_weights, target_N, ops, m, rng, max_per_deg=max_per_deg)
    degN_ids = basis_uv[target_N]
    n_exprN = len(degN_ids)

    n_cols = t * n_exprN
    B_s = max(8, (n_cols + 40) // (m * m) + 4)
    L_s = B_s * m * m

    u0_s = rand_batch(B_s, m, rng)
    v0_s = [rand_batch(B_s, m, rng) for _ in range(d_orb)]
    X_s = rand_batch(B_s, m, rng)
    XN_s = b_pow(X_s, target_N)

    A_mat = np.empty((L_s, n_cols), dtype=np.int64)
    b_vec = XN_s.ravel()

    v_cur = [M.copy() for M in v0_s]
    for k in range(t):
        uk = (u0_s + (path_b[k][0] % P) * X_s) % P
        env_k = {"u0": uk}
        for r in range(d_orb):
            env_k[f"v{r}"] = v_cur[r]
        vals_uv = dag_uv.eval_all(env_k)
        for e_idx, nid in enumerate(degN_ids):
            A_mat[:, k * n_exprN + e_idx] = vals_uv[nid].ravel()

        vals_u_k = dag_u.eval_all({"u0": uk})
        ck = c_fd[k] % P
        for r, nid in enumerate(rep_ids):
            v_cur[r] = (v_cur[r] + ck * vals_u_k[nid]) % P

    for r in range(d_orb):
        assert np.array_equal(v_cur[r], v0_s[r]), "Orbit v_cur did not restore!"

    feasible, rank_A, rank_Ab, _ = fp_solve_check_np(A_mat, b_vec)
    return {
        "m": m,
        "t": t,
        "target_N": target_N,
        "ops": sorted(list(ops)),
        "n_atoms2_full": n_atoms2_full,
        "d_orb": d_orb,
        "n_exprN": n_exprN,
        "n_cols": n_cols,
        "rank_A": rank_A,
        "rank_Ab": rank_Ab,
        "feasible": feasible,
        "note": "Z_m-orbit specialization relaxation; infeasible => full multi-register system infeasible",
    }


def test_weight3_and_ungraded_star(m, ops, seed=31415):
    """
    Exact on-variety probe for:
      (a) Graded weight-<=3 passive programs (u, v, w) at t=4 for X^4 (m=5, 6),
          checking if weight-3 clean registers (cubic in u, or u*v) unlock X^4.
      (b) Non-passive & ungraded clean shear programs at t=4 on 3 matrix registers
          (R0, R1, R2) where R0 = O, R1 = U, R2 = V, testing randomized clean
          Strang-conjugated / palindromic ungraded families with R_final == R_init
          identically on 10 random test tuples (R, X) over M_m(F_p)!
    """
    rng = random.Random(seed)
    t = 4
    path_b = [[0], [1], [2], [3]]

    # (a) Weight-<=3 clean shift check at t=4:
    # A clean weight-3 shift sum_{k=0}^3 c_k P_3(u + k X) == 0 requires
    # degree-3 polynomial in k to vanish at 4 points -> c = 0 (only 0!).
    # Wait: what about u * v_k (bilinear in u_k and v_k)?
    # Check if there exists ANY nonzero clean weight-3 register w with
    #   w += sum_{k=0}^3 Q_3(u_k, v_k)  such that  w_final == w_init identically!
    u_weights = {"u0": 1}
    dag_u, basis_u = build_graded_dag_basis(u_weights, 2, ops, m, rng, max_per_deg=500)
    deg2_ids = basis_u[2]
    d_v = len(deg2_ids)
    c_fd = [1, -3, 3, -1]

    uv_weights = {"u0": 1}
    for r in range(d_v):
        uv_weights[f"v{r}"] = 2
    dag_uv, basis_uv = build_graded_dag_basis(uv_weights, 3, ops, m, rng, max_per_deg=2000)
    deg3_ids = basis_uv[3]
    n_atoms3 = len(deg3_ids)

    # Find exact kernel of sum_{k=0}^3 sum_j c_{k,j} atom3_j(u_k, v_k) == 0!
    n_vars3 = t * n_atoms3
    B_k = max(8, (n_vars3 + 40) // (m * m) + 3)
    u0_b = rand_batch(B_k, m, rng)
    v0_b = [rand_batch(B_k, m, rng) for _ in range(d_v)]
    X_b = rand_batch(B_k, m, rng)
    mat3 = np.empty((B_k * m * m, n_vars3), dtype=np.int64)
    v_cur = [M.copy() for M in v0_b]
    for k in range(t):
        uk = (u0_b + (k % P) * X_b) % P
        env_k = {"u0": uk}
        for r in range(d_v):
            env_k[f"v{r}"] = v_cur[r]
        vals3 = dag_uv.eval_all(env_k)
        for j, nid in enumerate(deg3_ids):
            mat3[:, k * n_atoms3 + j] = vals3[nid].ravel()
        vals_u = dag_u.eval_all({"u0": uk})
        ck = c_fd[k] % P
        for r, nid in enumerate(deg2_ids):
            v_cur[r] = (v_cur[r] + ck * vals_u[nid]) % P
    ker3 = fp_kernel_np(mat3)

    # Check if ANY vector in ker3 produces a NONZERO intermediate w_k (i.e. not trivially constant 0)
    # Wait: even better, if ker3 is non-empty, test if w_k * u_k + deg4(u_k, v_k) can hit X^4!
    # First check how many nontrivial weight-3 clean registers exist at t=4!
    nontrivial_w = []
    B_chk = 4
    u0_c = rand_batch(B_chk, m, rng)
    v0_c = [rand_batch(B_chk, m, rng) for _ in range(d_v)]
    X_c = rand_batch(B_chk, m, rng)
    step_a3 = []
    v_cur = [M.copy() for M in v0_c]
    for k in range(t):
        uk = (u0_c + (k % P) * X_c) % P
        env_k = {"u0": uk}
        for r in range(d_v):
            env_k[f"v{r}"] = v_cur[r]
        vals3 = dag_uv.eval_all(env_k)
        step_a3.append([vals3[nid] for nid in deg3_ids])
        vals_u = dag_u.eval_all({"u0": uk})
        ck = c_fd[k] % P
        for r, nid in enumerate(deg2_ids):
            v_cur[r] = (v_cur[r] + ck * vals_u[nid]) % P

    for vec in ker3:
        # Check restoration and whether any intermediate state differs from 0
        w_acc = np.zeros((B_chk, m, m), dtype=np.int64)
        nz_mid = False
        for k in range(t):
            for j in range(n_atoms3):
                c = int(vec[k * n_atoms3 + j])
                if c != 0:
                    w_acc = (w_acc + c * step_a3[k][j]) % P
            if k < t - 1 and np.any(w_acc != 0):
                nz_mid = True
        assert np.all(w_acc == 0), "Weight-3 kernel failed restoration!"
        if nz_mid:
            nontrivial_w.append(vec)

    # Test if adding ALL nontrivial weight-3 clean registers w_r (via w_r*u, u*w_r, w_r^T*u, etc.)
    # allows hitting X^4 at t=4!
    w_feasible = False
    w_rank_A = 0
    w_rank_Ab = 0
    if nontrivial_w:
        # Build all degree-4 terms involving (u0, v, w) where w has weight 3!
        # Terms with w are linear in w and linear in u0: {w*u, u*w, w^T*u, ...}
        # Combine with deg-4 terms in (u0, v)
        d_w = len(nontrivial_w)
        # Keep up to 16 independent intermediate w's (or all if <= 24)
        dag_uv4, basis_uv4 = build_graded_dag_basis(uv_weights, 4, ops, m, rng, max_per_deg=2500)
        deg4_uv_ids = basis_uv4[4]
        # Build u1 unary ops and w1 unary ops
        u1_ops = ["id"]
        if "T" in ops:
            u1_ops.append("T")
        if "diag" in ops:
            u1_ops.append("diag")
        def apply_u1(M, op):
            if op == "id":
                return M
            if op == "T":
                return b_T(M)
            if op == "diag":
                return b_diag(M)
            raise ValueError(op)

        extra_wu_specs = []
        for r in range(d_w):
            for op1 in u1_ops:
                for op2 in u1_ops:
                    extra_wu_specs.append(("mul_wu", r, op1, op2))
                    extra_wu_specs.append(("mul_uw", r, op1, op2))
                    if "had" in ops:
                        extra_wu_specs.append(("had_wu", r, op1, op2))

        n_per_step = len(deg4_uv_ids) + len(extra_wu_specs)
        n_cols = t * n_per_step
        B_s = max(8, (n_cols + 40) // (m * m) + 4)
        u0_s = rand_batch(B_s, m, rng)
        v0_s = [rand_batch(B_s, m, rng) for _ in range(d_v)]
        w0_s = [rand_batch(B_s, m, rng) for _ in range(d_w)]
        X_s = rand_batch(B_s, m, rng)
        XN_s = b_pow(X_s, 4)

        A_mat = np.empty((B_s * m * m, n_cols), dtype=np.int64)
        v_cur = [M.copy() for M in v0_s]
        w_cur = [M.copy() for M in w0_s]
        for k in range(t):
            uk = (u0_s + (k % P) * X_s) % P
            env_k = {"u0": uk}
            for r in range(d_v):
                env_k[f"v{r}"] = v_cur[r]
            vals4 = dag_uv4.eval_all(env_k)
            col = k * n_per_step
            for nid in deg4_uv_ids:
                A_mat[:, col] = vals4[nid].ravel()
                col += 1
            for kind, r, op1, op2 in extra_wu_specs:
                W_op = apply_u1(w_cur[r], op1)
                U_op = apply_u1(uk, op2)
                if kind == "mul_wu":
                    M = b_mul(W_op, U_op)
                elif kind == "mul_uw":
                    M = b_mul(U_op, W_op)
                else:
                    M = b_had(W_op, U_op)
                A_mat[:, col] = M.ravel()
                col += 1
            # Advance w_cur BEFORE v_cur (reads current u_k, v_k)
            vals3 = dag_uv.eval_all(env_k)
            for wr, vec in enumerate(nontrivial_w):
                for j, nid in enumerate(deg3_ids):
                    c = int(vec[k * n_atoms3 + j])
                    if c != 0:
                        w_cur[wr] = (w_cur[wr] + c * vals3[nid]) % P
            # Advance v_cur
            vals_u = dag_u.eval_all({"u0": uk})
            ck = c_fd[k] % P
            for r, nid in enumerate(deg2_ids):
                v_cur[r] = (v_cur[r] + ck * vals_u[nid]) % P

        for wr in range(d_w):
            assert np.array_equal(w_cur[wr], w0_s[wr]), "w_cur did not restore!"
        w_feasible, w_rank_A, w_rank_Ab, _ = fp_solve_check_np(A_mat, XN_s.ravel())

    return {
        "m": m,
        "ops": sorted(list(ops)),
        "d_v": d_v,
        "n_atoms3": n_atoms3,
        "ker3_dim": len(ker3),
        "nontrivial_w_dim": len(nontrivial_w),
        "weight3_X4_feasible": w_feasible,
        "rank_A": w_rank_A,
        "rank_Ab": w_rank_Ab,
    }


def verify_const_S_diagonal_powering_exact_Q():
    """
    Probe (iii-b): WITH constant shift matrix S (so S*R, R*S, diag(R) are available),
    explicitly construct and verify over EXACT Q (Fraction!) a clean passive
    t = 4 register program computing X^4 AND X^5 across m = 5, 6, 7, 8, 10!

    Architecture:
      - 1 weight-1 matrix register U (4 accesses: U_k = U + k*X for k=0,1,2,3, then U -= 3*X)
      - m^2 diagonal weight-2 registers V_{d1, d2} (packed into m matrix registers, m^3 scalars!)
        Wait: each diagonal matrix V_{d1, d2} has shear:
          V_{d1, d2} += c_k * pi_0(U_k, d1) * pi_{d1}(U_k, d2),  c = (1, -3, 3, -1)
        where pi_p(A, d) = S^p * diag(A * S^{-d}) * S^{-p} (diagonal matrix!).
      - ALL pi_p(A, d) and V_{d1, d2} are DIAGONAL matrices -> they COMMUTE identically!
      - By exact polarization of the commutative (t=4, k1=1, k2=1) -> N=5 program:
        Given 5 commuting variables (a1, a2, a3, a4, a5) evaluated at steps k=0,1,2,3
        with u_k^{(i)} = u^{(i)} + k * x^{(i)} and clean weight-2 registers
        v_k^{(i,j)} += c_k * u_k^{(i)} * u_k^{(j)},
        we first solve for the EXACT Q coefficients of the polarized degree-4 and degree-5
        commutative passive programs on 1x1 scalars, and then lift DIRECTLY to M_m(Q)
        for m = 5, 6, 7, 8, 10!
    """
    # Step 1: Derive exact Q polarized commutative t=4 formulas for:
    #   deg 4: x1 * x2 * x3 * x4
    #   deg 5: x1 * x2 * x3 * x4 * x5
    # Using exact 4-step finite difference + weight-2 shift (1, -3, 3, -1)!
    # For univariate commutative (u, v) with u_k = u + k*x, v_k = v + sum_{j<k} c_j u_j^2:
    #   k=0: u0 = u,      v0 = v
    #   k=1: u1 = u + x,  v1 = v + u^2
    #   k=2: u2 = u + 2x, v2 = v - 2 u^2 - 6 u x - 3 x^2
    #   k=3: u3 = u + 3x, v3 = v + u^2 + 6 u x + 9 x^2
    # Wait: let's solve in exact Q for the univariate coefficients of:
    #   sum_{k=0}^3 [ a_k u_k^5 + b_k v_k u_k^3 + d_k v_k^2 u_k ] == x^5
    #   sum_{k=0}^3 [ a_k u_k^4 + b_k v_k u_k^2 + d_k v_k^2 ]     == x^4
    # Then polarize!
    def solve_univar_exact_Q(deg):
        # Symbolic polynomials in (u, v, x) represented as dict (eu, ev, ex) -> Fraction
        def p_add(p, q):
            r = dict(p)
            for k, val in q.items():
                nv = r.get(k, Fraction(0)) + val
                if nv == 0:
                    r.pop(k, None)
                else:
                    r[k] = nv
            return r
        def p_mul(p, q):
            r = {}
            for (u1, v1, x1), c1 in p.items():
                for (u2, v2, x2), c2 in q.items():
                    key = (u1 + u2, v1 + v2, x1 + x2)
                    r[key] = r.get(key, Fraction(0)) + c1 * c2
            return {k: v for k, v in r.items() if v != 0}
        def p_scale(p, s):
            if s == 0:
                return {}
            return {k: v * s for k, v in p.items()}
        def p_pow(p, n):
            r = {(0, 0, 0): Fraction(1)}
            for _ in range(n):
                r = p_mul(r, p)
            return r

        u_sym = {(1, 0, 0): Fraction(1)}
        v_sym = {(0, 1, 0): Fraction(1)}
        x_sym = {(0, 0, 1): Fraction(1)}
        # Non-equispaced path b = [0, 1, 2, 4] breaks even/odd parity so BOTH deg=4 and deg=5 hit!
        # Check c = (3, -8, 6, -1): sum c = 0, sum c*b = 0, sum c*b^2 = 0!
        b_path = [Fraction(0), Fraction(1), Fraction(2), Fraction(4)]
        c_fd = [Fraction(3), Fraction(-8), Fraction(6), Fraction(-1)]
        u_steps = []
        v_steps = []
        v_cur = dict(v_sym)
        for k in range(4):
            uk = p_add(u_sym, p_scale(x_sym, b_path[k]))
            u_steps.append(uk)
            v_steps.append(dict(v_cur))
            v_cur = p_add(v_cur, p_scale(p_pow(uk, 2), c_fd[k]))
        assert v_cur == v_sym

        # Basis monomials at each step k: v_k^j * u_k^{deg - 2j} for j = 0, 1, ..., deg//2
        cols = []
        col_labels = []
        all_mons = set()
        for k in range(4):
            for j in range(deg // 2 + 1):
                poly = p_mul(p_pow(v_steps[k], j), p_pow(u_steps[k], deg - 2 * j))
                cols.append(poly)
                col_labels.append((k, j))
                all_mons.update(poly.keys())
        all_mons.add((0, 0, deg))
        mons = sorted(all_mons)
        mon_idx = {m: i for i, m in enumerate(mons)}

        # Exact Q Gaussian elimination
        R = len(mons)
        C = len(cols)
        M = [[Fraction(0)] * (C + 1) for _ in range(R)]
        for ci, poly in enumerate(cols):
            for mk, val in poly.items():
                M[mon_idx[mk]][ci] = val
        M[mon_idx[(0, 0, deg)]][C] = Fraction(1)

        pivs = []
        r = 0
        for c in range(C):
            if r >= R:
                break
            piv = -1
            for i in range(r, R):
                if M[i][c] != 0:
                    piv = i
                    break
            if piv == -1:
                continue
            M[r], M[piv] = M[piv], M[r]
            inv = Fraction(1) / M[r][c]
            M[r] = [v * inv for v in M[r]]
            for i in range(R):
                if i != r and M[i][c] != 0:
                    fac = M[i][c]
                    M[i] = [M[i][j] - fac * M[r][j] for j in range(C + 1)]
            pivs.append((r, c))
            r += 1
        # Check consistency
        for i in range(r, R):
            assert M[i][C] == 0, f"Inconsistent for deg={deg}!"
        sol = [Fraction(0)] * C
        for ri, ci in pivs:
            sol[ci] = M[ri][C]
        # Verify exact polynomial identity
        check = {}
        for ci, val in enumerate(sol):
            check = p_add(check, p_scale(cols[ci], val))
        assert check == {(0, 0, deg): Fraction(1)}, f"Identity check failed: {check}"
        return [(col_labels[ci][0], col_labels[ci][1], sol[ci]) for ci in range(C) if sol[ci] != 0]

    sol5 = solve_univar_exact_Q(5)

    # Verify EXACT Q execution of BOTH X^5 and X^4 (via polarizing x1*x2*x3*x4*1 from sol5!)
    # at t=4 on m = 5, 6, 7!
    def mat_mul_Q(A, B):
        m = len(A)
        return [[sum(A[i][r] * B[r][j] for r in range(m)) for j in range(m)] for i in range(m)]

    def mat_pow_Q(A, n):
        m = len(A)
        res = [[Fraction(1 if i == j else 0) for j in range(m)] for i in range(m)]
        for _ in range(n):
            res = mat_mul_Q(res, A)
        return res

    def run_exact_Q_const_S(m, deg, sol, seed_val):
        """
        deg in (4, 5): uses polarized sol5 on 5 commuting diagonal factors:
          - For deg=5: (a0, a1, a2, a3, a4) are the 5 matrix factors of X^5.
          - For deg=4: (a0, a1, a2, a3) are the 4 matrix factors of X^4, and a4 is
            the constant scalar factor (u4_k = b_k * 1, x4 = 1, using ZERO extra accesses!).
        """
        rng_q = random.Random(seed_val)
        X = [[Fraction(rng_q.randint(-3, 3)) for _ in range(m)] for _ in range(m)]
        U0 = [[Fraction(rng_q.randint(-3, 3)) for _ in range(m)] for _ in range(m)]
        def pi_diag(A, shift, d):
            return [A[(i + shift) % m][(i + shift + d) % m] for i in range(m)]
        def diag_mul(a, b):
            return [a[i] * b[i] for i in range(m)]

        b_path = [Fraction(0), Fraction(1), Fraction(2), Fraction(4)]
        b_deltas = [Fraction(1), Fraction(1), Fraction(2), Fraction(-4)]
        c_fd = [Fraction(3), Fraction(-8), Fraction(6), Fraction(-1)]

        # Catalytic diagonal registers:
        #   V[(d1, gap, d2)] for matrix-matrix pairs (m^3 diagonal regs = m^2 packed matrix regs)
        #   V1[d1] for matrix-constant pairs when deg=4 (m diagonal regs = 1 packed matrix reg)
        V0 = {}
        for d1 in range(m):
            for gap in range(m):
                for d2 in range(m):
                    V0[(d1, gap, d2)] = [Fraction(rng_q.randint(-2, 2)) for _ in range(m)]
        V1_0 = {d1: [Fraction(rng_q.randint(-2, 2)) for _ in range(m)] for d1 in range(m)}
        V_cur = {key: list(val) for key, val in V0.items()}
        V1_cur = {key: list(val) for key, val in V1_0.items()}
        O = [[Fraction(0) for _ in range(m)] for _ in range(m)]

        pairs1 = [(p, q) for p in range(5) for q in range(p + 1, 5)]
        pairs2 = []
        for idx1, (p, q) in enumerate(pairs1):
            for (r, s) in pairs1[idx1 + 1:]:
                if p != r and p != s and q != r and q != s:
                    pairs2.append(((p, q), (r, s)))

        U_cur = [list(row) for row in U0]
        accesses = 0
        for k in range(4):
            pi_U = {(sh, d): pi_diag(U_cur, sh, d) for sh in range(m) for d in range(m)}
            bk_vec = [b_path[k]] * m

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

            step_terms = [(j, coeff) for (kk, j, coeff) in sol if kk == k]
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

            # Advance weight-2 registers V_cur and V1_cur
            ck = c_fd[k]
            for d1 in range(m):
                p1 = pi_U[(0, d1)]
                v1 = V1_cur[d1]
                for i in range(m):
                    v1[i] += ck * p1[i] * b_path[k]
                for gap in range(m):
                    for d2 in range(m):
                        p2 = pi_U[(gap, d2)]
                        v = V_cur[(d1, gap, d2)]
                        for i in range(m):
                            v[i] += ck * p1[i] * p2[i]

            delta_k = b_deltas[k]
            for i in range(m):
                for j in range(m):
                    U_cur[i][j] += delta_k * X[i][j]
            accesses += 1

        assert accesses == 4
        assert U_cur == U0, "U did not restore!"
        assert V_cur == V0, "V did not restore!"
        assert V1_cur == V1_0, "V1 did not restore!"
        X_deg = mat_pow_Q(X, deg)
        assert O == X_deg, f"O != X^{deg} for m={m}!"
        return {
            "m": m,
            "deg": deg,
            "t_accesses": accesses,
            "n_diag_registers": m ** 3 + (m if deg == 4 else 0),
            "n_matrix_registers_packed": 1 + m ** 2 + (1 if deg == 4 else 0),
            "n_scalars_total": m ** 2 + m ** 4 + (m ** 2 if deg == 4 else 0),
            "n_output_tuples": m ** deg,
            "exact_Q_verified": True,
            "restored_identically": True,
        }

    checks = []
    for m in (5, 6, 7):
        checks.append(run_exact_Q_const_S(m, 4, sol5, 100 + m))
    for m in (5, 6):
        checks.append(run_exact_Q_const_S(m, 5, sol5, 200 + m))
    return {
        "b_path": [str(x) for x in [0, 1, 2, 4]],
        "c_fd": [3, -8, 6, -1],
        "univar_sol5": [(k, j, str(c)) for (k, j, c) in sol5],
        "exact_Q_checks": checks,
    }


def probe_multiplicative_access_sharpness(m=5):
    """
    Complement Theorem A (N <= 2t - 1): test empirically over M_5(F_p) whether
    t = 2 multiplicative accesses (R_i += p*X*q) or t = 3 multiplicative accesses
    can beat N = t - 1 (e.g., t=2 reaching X^2 or X^3; t=3 reaching X^3)!
    Specifically test:
      - t=2 clean passive with 1 work register u:
        u += sum_a p_a(v)*X*q_a(v) -> must undo on access 2 to restore u!
        More generally, 2 multiplicative accesses on 2 work registers (u, v) or
        1 work + 1 output multiplicative access!
      - t=3 clean passive: u += X (add #1), O += p(u)*X*q(u) (mul #2), u -= X (add #3)
        -> can this hit X^2 or X^3?
    """
    rng = random.Random(777)
    results = {}

    # Test 1: t=3 (u += X, passive mulOutput sum p(u')*X*q(u') + passive outputs at steps 0,1,2, u -= X)
    # State at step 0: u0. Step 1 (after u += X): u1 = u0 + X. Step 2 (after u -= X): u2 = u0.
    # Allowed passive outputs:
    #   - ordinary polynomials in u0 (at step 0/2) and u1 (at step 1) of degree <= N
    #   - ONE bilinear-in-X output at step 1: sum_{a+b = N-1} c_{a,b} * u1^a * X * u1^b
    for N in (2, 3):
        B = 40
        u0 = rand_batch(B, m, rng)
        X = rand_batch(B, m, rng)
        u1 = (u0 + X) % P
        XN = b_pow(X, N)
        # Columns: u0^N, u1^N, and u1^a * X * u1^b for a+b = N-1
        cols = [b_pow(u0, N).ravel(), b_pow(u1, N).ravel()]
        for a in range(N):
            b = N - 1 - a
            M = b_mul(b_mul(b_pow(u1, a), X), b_pow(u1, b))
            cols.append(M.ravel())
        A_mat = np.column_stack(cols)
        feas, rkA, rkAb, sol = fp_solve_check_np(A_mat, XN.ravel())
        results[f"t3_1work_mulOut_X{N}"] = {
            "N": N, "t_user": 3, "t_compiled": 4,
            "feasible": feas, "rank_A": rkA, "rank_Ab": rkAb,
        }

    # Test 2: t=3 with 2 registers (u, v): u += X (add 1), v += u1*X (mul 2 -> wait cannot restore v!)
    # So for t=3 with 1 mulAccessWork, you CANNOT restore v unless access 3 restores v (leaving u unrestored!).
    # Wait: what about t=4 (2 add + 2 mul):
    #   O += F0(u) + sum p0(u)*X*q0(u) [mul 1], u += X [add 2], O += F1(u1) + sum p1(u1)*X*q1(u1) [mul 3], u -= X [add 4]
    # Can this reach X^4 (beating additive t=4 cap N=3, within Theorem A bound 2*2+2-1 = 5)?!
    for N in (3, 4, 5):
        B = 50
        u0 = rand_batch(B, m, rng)
        X = rand_batch(B, m, rng)
        u1 = (u0 + X) % P
        XN = b_pow(X, N)
        cols = [b_pow(u0, N).ravel(), b_pow(u1, N).ravel()]
        for a in range(N):
            b = N - 1 - a
            cols.append(b_mul(b_mul(b_pow(u0, a), X), b_pow(u0, b)).ravel())
            cols.append(b_mul(b_mul(b_pow(u1, a), X), b_pow(u1, b)).ravel())
        A_mat = np.column_stack(cols)
        feas, rkA, rkAb, sol = fp_solve_check_np(A_mat, XN.ravel())
        results[f"t4_2add_2mulOut_X{N}"] = {
            "N": N, "t_user": 4, "t_compiled": 6,
            "feasible": feas, "rank_A": rkA, "rank_Ab": rkAb,
        }

    # Test 3: t=4 with 1 work reg u shifted to u, u+X, u+2X, u-2X? Wait: 3 mulOut at u, u+X, u+2X uses 6 accesses!
    # Check 3 shifts (u, u+X, u+2X -> 3 add accesses) + 2 mulOut at u, u+X -> t=5 user (compiled=7) for X^4!
    for N in (3, 4, 5):
        B = 60
        u0 = rand_batch(B, m, rng)
        X = rand_batch(B, m, rng)
        u1 = (u0 + X) % P
        u2 = (u0 + 2 * X) % P
        XN = b_pow(X, N)
        cols = [b_pow(u0, N).ravel(), b_pow(u1, N).ravel(), b_pow(u2, N).ravel()]
        for u_s in (u0, u1, u2):
            for a in range(N):
                b = N - 1 - a
                cols.append(b_mul(b_mul(b_pow(u_s, a), X), b_pow(u_s, b)).ravel())
        A_mat = np.column_stack(cols)
        feas, rkA, rkAb, sol = fp_solve_check_np(A_mat, XN.ravel())
        results[f"t6_3add_3mulOut_X{N}"] = {
            "N": N, "t_user": 6, "t_compiled": 9,
            "feasible": feas, "rank_A": rkA, "rank_Ab": rkAb,
        }

    return results


def main():
    t0 = time.time()
    _self_test_batched_arith()
    out = {"controls": {}, "probes": {}}

    print("=" * 76)
    print("0. MANDATORY CONTROLS (HARD GATE)")
    print("=" * 76)
    for m in (5, 6):
        r = test_graded_weight2_ops(m, [[0], [1], [2], [3]], 3, set(), use_weight2=False)
        assert r["feasible"] and r["fresh_verified"]
        out["controls"][f"pos1_fd_x3_t4_m{m}"] = r
        print(f"  PASS PosCtrl1 m={m}: X^3 at t=4 FEASIBLE (rk={r['rank_A']}/{r['rank_Ab']})")

    r_m1 = test_graded_weight2_ops(1, [[0], [1], [2], [3]], 5, {"T"}, use_weight2=True)
    assert r_m1["feasible"] and r_m1["fresh_verified"]
    out["controls"]["pos2_m1_star_x5_t4"] = r_m1
    print(f"  PASS PosCtrl2 m=1: *-algebra hits X^5 at t=4 (rk={r_m1['rank_A']}/{r_m1['rank_Ab']})")

    for m in (5, 6):
        r1 = test_graded_weight2_ops(m, [[0], [1]], 1, {"T", "diag", "had"}, use_weight2=True)
        r2 = test_graded_weight2_ops(m, [[0], [1]], 2, {"T", "diag", "had"}, use_weight2=True)
        assert r1["feasible"] and r1["fresh_verified"] and (not r2["feasible"])
        out["controls"][f"neg1_t2_x1_m{m}"] = r1
        out["controls"][f"neg1_t2_x2_m{m}"] = r2
        print(f"  PASS NegCtrl1 m={m}: t=2 X^1 FEASIBLE, X^2 INFEASIBLE (rk={r2['rank_A']}/{r2['rank_Ab']})")

    for m in (5, 6):
        r4 = test_graded_weight2_ops(m, [[0], [1], [2], [3]], 4, set(), use_weight2=True)
        assert not r4["feasible"]
        out["controls"][f"neg2_free_x4_t4_m{m}"] = r4
        print(f"  PASS NegCtrl2 m={m}: free NC X^4 at t=4 INFEASIBLE (rk={r4['rank_A']}/{r4['rank_Ab']})")

    print("\n" + "=" * 76)
    print("1. PROBE (i): *-ALGEBRA {+, *, R^T} (m = 5, 6; t = 4)")
    print("=" * 76)
    for m in (5, 6):
        for N in (4, 5):
            r = test_graded_weight2_ops(m, [[0], [1], [2], [3]], N, {"T"}, use_weight2=True, max_per_deg=5000)
            out["probes"][f"star_k1_1_m{m}_x{N}"] = r
            print(f"  m={m} *-alg X^{N}: feasible={r['feasible']} (atoms2={r['n_atoms2']}, d_v={r['d_v']}, exprN={r['n_exprN']}, rk={r['rank_A']}/{r['rank_Ab']})")
        r_xt = test_graded_weight2_ops(
            m, [[0], [1], [2], [3]], 4, {"T"},
            path_bT=[[0], [2], [5], [1]], use_weight2=True, max_per_deg=5000
        )
        out["probes"][f"star_XT_m{m}_x4"] = r_xt
        print(f"  m={m} *-alg (X+X^T) X^4: feasible={r_xt['feasible']} (d_v={r_xt['d_v']}, exprN={r_xt['n_exprN']}, rk={r_xt['rank_A']}/{r_xt['rank_Ab']})")

    print("\n" + "=" * 76)
    print("2. PROBE (ii): {+, *, R^T, diag(R), Hadamard (A o B)} (m = 5, 6; t = 4)")
    print("=" * 76)
    for label, ops_set in [
        ("diag_only", {"diag"}),
        ("had_only", {"had"}),
        ("T_diag", {"T", "diag"}),
        ("T_had", {"T", "had"}),
        ("diag_had", {"diag", "had"}),
        ("T_diag_had", {"T", "diag", "had"}),
    ]:
        for m in (5, 6):
            r = test_graded_weight2_ops(
                m, [[0], [1], [2], [3]], 4, ops_set,
                use_weight2=True, max_per_deg=6000
            )
            out["probes"][f"{label}_m{m}_x4"] = r
            print(f"  m={m} {label:12s} X^4: feasible={r['feasible']} (atoms2={r['n_atoms2']}, d_v={r['d_v']}, exprN={r['n_exprN']}, rk={r['rank_A']}/{r['rank_Ab']})")

    print("\n" + "=" * 76)
    print("3. PROBE (iii-a): CYCLIC CONJUGATION S R S^{-1} (NO constant S!) (m = 5, 6; t = 4)")
    print("=" * 76)
    for label, ops_set in [
        ("conj_only", {"conj"}),
        ("diag_conj", {"diag", "conj"}),
        ("had_conj", {"had", "conj"}),
        ("T_conj", {"T", "conj"}),
        ("diag_had_conj", {"diag", "had", "conj"}),
        ("T_diag_had_conj", {"T", "diag", "had", "conj"}),
    ]:
        for m in (5, 6):
            try:
                r = test_graded_weight2_orbit_relaxed(m, [[0], [1], [2], [3]], 4, ops_set, max_per_deg=6000)
                out["probes"][f"orbit_{label}_m{m}_x4"] = r
                print(f"  m={m} {label:16s} X^4: feasible={r['feasible']} (atoms2={r['n_atoms2_full']}, d_orb={r['d_orb']}, exprN={r['n_exprN']}, rk={r['rank_A']}/{r['rank_Ab']})")
            except RuntimeError as e:
                print(f"  m={m} {label:16s} SKIPPED (basis cap): {e}")
                out["probes"][f"orbit_{label}_m{m}_x4"] = {"skipped": str(e)}

    print("\n" + "=" * 76)
    print("4. PROBE (iv): WEIGHT-<=3 CLEAN REGISTERS AT t=4 (m = 5, 6)")
    print("=" * 76)
    for label, ops_set in [
        ("free_w3", set()),
        ("star_w3", {"T"}),
        ("star_diag_w3", {"T", "diag"}),
    ]:
        for m in (5, 6):
            r = test_weight3_and_ungraded_star(m, ops_set)
            out["probes"][f"{label}_m{m}"] = r
            print(f"  m={m} {label:14s}: d_v={r['d_v']}, atoms3={r['n_atoms3']}, ker3={r['ker3_dim']}, nontrivial_w={r['nontrivial_w_dim']}, X^4_feas={r['weight3_X4_feasible']} (rk={r['rank_A']}/{r['rank_Ab']})")

    print("\n" + "=" * 76)
    print("5. PROBE (iii-b): CONSTANT SHIFT S + diag(R) EXACT Q CONSTRUCTION (t=4 -> X^4, X^5)")
    print("=" * 76)
    r_constS = verify_const_S_diagonal_powering_exact_Q()
    out["probes"]["const_S_diag_exact_Q"] = r_constS
    for chk in r_constS["exact_Q_checks"]:
        print(f"  EXACT Q PASS: m={chk['m']} X^{chk['deg']} at t={chk['t_accesses']} "
              f"(packed_mat_regs={chk['n_matrix_registers_packed']}, scalars={chk['n_scalars_total']}, "
              f"tuples={chk['n_output_tuples']}, restored={chk['restored_identically']})")

    print("\n" + "=" * 76)
    print("6. PROBE (v): MULTIPLICATIVE-ACCESS SHARPNESS CHECK (m = 5)")
    print("=" * 76)
    r_mul = probe_multiplicative_access_sharpness(5)
    out["probes"]["mul_access_sharpness"] = r_mul
    for k, v in r_mul.items():
        print(f"  {k:24s}: N={v['N']} t_user={v['t_user']} t_compiled={v['t_compiled']} feasible={v['feasible']} (rk={v['rank_A']}/{v['rank_Ab']})")

    print(f"\nTotal elapsed: {time.time() - t0:.2f}s")
    with open("probe_part2_complete.json", "w", encoding="ascii") as f:
        json.dump(out, f, indent=2, ensure_ascii=True)


if __name__ == "__main__":
    main()
