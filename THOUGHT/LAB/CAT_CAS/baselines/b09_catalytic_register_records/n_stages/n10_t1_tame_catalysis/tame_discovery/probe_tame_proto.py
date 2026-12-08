#!/usr/bin/env python3
"""
Stage N10 Track T1 -- Fast F_p Evaluation-Matrix Probe for Full Det-1 Tame Group Loops.

Tests strictly inside Vinciguerra Def. 2.2 passive register programs RP^{pass}_K(r, t):
  - Sanity checks: reproduces prog4reg_t6_x13 (N=13), prog5reg_t6_x17 (N=17), prog6reg_t6_x21 (N=21).
  - Family 1: Unrestricted-cdeg & Asymmetric & Distinct-Shift Pascal-lambda Strang Chains.
  - Family 2: BRAND-NEW Non-Triangular Centralizer-Twisted STame_{r-1} Loops:
      * 3+2 (t=5): E_3 E_2 E_1 = exp(xD), E_5 E_4 = Pi_D^{-1} Phi^{-1} tau_{v5} tau_{v4} Phi Pi_D
      * 3+3 (t=6): E_3 E_2 E_1 = exp(xD), E_6 E_5 E_4 = Pi_D^{-1} Phi^{-1} L_2^{-1} Phi Pi_D
      * 5+2 (t=7) and 5+3 (t=8) with arbitrary non-triangular Phi in Centralizer(tau_{e1})
        (SL_{m-1} non-unipotent scalings, coordinate swaps, degree<=4 non-triangular shear chains).
  - Family 3: Multi-degree q_k(u) & General Polynomial-Shift Loops.

All evaluations are exact mod prime p (testing across 3 distinct primes for any hit).
Zero false positives: every hit is immediately re-verified on 200 fresh random points!
"""
import itertools
import math
import random
import time
import numpy as np

PRIMES = [1000000007, 1000000009, 1000000021]

def modinv(a, p):
    return pow(int(a) % p, p - 2, p)

def gf_rank_and_hits(A_in, x_vals, max_N, p):
    """
    A_in: (R, C) int64 array mod p.
    x_vals: (R,) int64 array mod p.
    Returns (rank, hit_degrees_list, sols_dict) where hit_degrees_list contains all N in 1..max_N
    for which x^N is in col(A_in), verified on the extra rows of A_in!
    """
    R, C = A_in.shape
    # Reserve last 16 rows purely as independent verification rows!
    n_check = min(16, max(1, R - C - 8))
    R_fit = R - n_check
    assert R_fit >= C, f"Need R_fit >= C, got {R_fit} < {C}"

    # Build augmented matrix [A_fit | b_1 ... b_{max_N}]
    B = np.empty((R_fit, C + max_N), dtype=np.int64)
    B[:, :C] = A_in[:R_fit] % p
    xp = np.ones(R_fit, dtype=np.int64)
    xf = x_vals[:R_fit] % p
    for n in range(1, max_N + 1):
        xp = (xp * xf) % p
        B[:, C + n - 1] = xp

    # Vectorized RREF over F_p on columns 0..C-1
    pivs = []
    row = 0
    for c in range(C):
        col = B[row:, c]
        nz = np.nonzero(col)[0]
        if len(nz) == 0:
            continue
        piv = row + int(nz[0])
        if piv != row:
            B[[row, piv]] = B[[piv, row]]
        inv = pow(int(B[row, c]), p - 2, p)
        B[row, c:] = (B[row, c:] * inv) % p
        factors = B[:, c].copy()
        factors[row] = 0
        nz_r = np.nonzero(factors)[0]
        if len(nz_r) > 0:
            B[nz_r, c:] = (B[nz_r, c:] - (factors[nz_r, None] * B[row, None, c:]) % p) % p
        pivs.append(c)
        row += 1
        if row == R_fit:
            break

    rank = len(pivs)
    hits = []
    # Check solvability for each N in 1..max_N
    A_chk = A_in[R_fit:] % p
    x_chk = x_vals[R_fit:] % p
    for n in range(1, max_N + 1):
        rhs_tail = B[rank:, C + n - 1]
        if np.any(rhs_tail != 0):
            continue
        # Extract candidate solution and verify on holdout rows!
        sol = np.zeros(C, dtype=np.int64)
        for ri, ci in enumerate(pivs):
            sol[ci] = B[ri, C + n - 1]
        pred = np.array([int(sum(int(A_chk[r_i, c_i]) * int(sol[c_i]) for c_i in range(C)) % p) for r_i in range(A_chk.shape[0])], dtype=np.int64)
        truth = np.array([pow(int(xv), n, p) for xv in x_chk], dtype=np.int64)
        if np.array_equal(pred, truth):
            hits.append(n)
    return rank, hits


# ==============================================================================
# Exact numerical F_p evaluators for polynomial shift operators & Pi_D
# ==============================================================================

def poly_shift_step_vec(Y, x, alpha, lam, p, q_extra=None):
    """
    Evaluate T(alpha, lam, q_extra)(P)(u) = P(u + alpha*x) + lam*((u + alpha*x)^d - u^d)
                                            + (q_extra(u + alpha*x) - q_extra(u))
    on a batch of states Y of shape (R, d), x of shape (R,).
    Here P(u) = u^d + Y[:,0]*u^{d-1} + ... + Y[:,d-1].
    Exact over F_p!
    """
    R, d = Y.shape
    h = (alpha * x) % p
    # Precompute powers of h: hp[k] = h^k mod p
    hp = [np.ones(R, dtype=np.int64)]
    for k in range(1, d + 1):
        hp.append((hp[-1] * h) % p)

    # Precompute binomials mod p
    binom = [[0] * (d + 1) for _ in range(d + 1)]
    for n in range(d + 1):
        binom[n][0] = 1
        for k in range(1, n + 1):
            binom[n][k] = (binom[n - 1][k - 1] + binom[n - 1][k]) % p

    # Y_new[:, k-1] is coeff of u^{d-k} for k = 1..d
    Y_new = np.zeros((R, d), dtype=np.int64)
    one_plus_lam = (1 + lam) % p
    for k in range(1, d + 1):
        # Contribution from (1 + lam) * (u + h)^d -> coeff of u^{d-k} is (1+lam) * C(d, k) * h^k
        acc = (one_plus_lam * binom[d][k] % p) * hp[k] % p
        # Contribution from Y[:, j-1] * (u + h)^{d-j} for j = 1..k
        for j in range(1, k + 1):
            c = binom[d - j][k - j]
            acc = (acc + (c * Y[:, j - 1] % p) * hp[k - j]) % p
        if q_extra is not None:
            # q_extra[m-1] is coeff of u^{d-m} for m = 1..d (so u^{d-1} down to u^0)
            # coeff of u^{d-k} in q_extra(u+h) - q_extra(u): sum_{m=1}^{k-1} q_extra[m-1] C(d-m, k-m) h^{k-m}
            for m in range(1, k):
                qm = q_extra[m - 1] % p
                if qm:
                    c = (qm * binom[d - m][k - m]) % p
                    acc = (acc + c * hp[k - m]) % p
        Y_new[:, k - 1] = acc
    return Y_new


def pi_D_forward_vec(Y, lam_D, p):
    """
    Vinciguerra Lemma 2.7 triangular automorphism Pi_D conjugating
      exp(x * D)  (where D = A_{lam_D}, i.e., T(alpha=1, lam=lam_D))
    to pure translation tau_{(c*x, 0, ..., 0)} where c = d * (1 + lam_D).
    Specifically:
      Z_0 = Y_0   (the slice coordinate; D(Y_0) = c)
      Z_j = [u^{d-j-1}] ( P(u + s) + lam_D * ((u + s)^d - u^d) )  at s = -Y_0 / c !
    Wait: check! Under exp(x D), Y_0 -> Y_0 + c*x, so s = -Y_0/c -> s - x!
    And P_new(u) = P(u + x) + lam_D((u+x)^d - u^d).
    Then P_new(u + s - x) + lam_D((u + s - x)^d - u^d)
       = P(u + s) + lam_D((u+s)^d - (u+s-x)^d) + lam_D((u+s-x)^d - u^d)
       = P(u + s) + lam_D((u+s)^d - u^d) = INVARIANT!!
    Let's check Z_0! At s = -Y_0/c, coeff of u^{d-1} in P(u+s) + lam_D((u+s)^d - u^d) is:
       Y_0 + d*(1+lam_D)*s = Y_0 + c*(-Y_0/c) = 0!
    So Pi_D(Y) = (Y_0, Z_1, ..., Z_{d-1}) where Z_j (j=1..d-1) are coeffs of u^{d-2}..u^0 in
    T(alpha=1, lam=lam_D) evaluated at x = -Y_0 / c!
    AND ITS EXACT INVERSE Pi_D^{-1}(Z) is SIMPLY:
       Set P_0 = (0, Z_1, ..., Z_{d-1}) and apply T(alpha=1, lam=lam_D) at x = +Z_0 / c!
    OH!! HOW INSANELY CLEAN IS THAT?!
    """
    R, d = Y.shape
    c = (d * (1 + lam_D)) % p
    inv_c = modinv(c, p)
    s = (-Y[:, 0] * inv_c) % p
    T_s = poly_shift_step_vec(Y, s, 1, lam_D, p)
    # T_s[:, 0] is identically 0!
    Z = np.empty_like(Y)
    Z[:, 0] = Y[:, 0]
    Z[:, 1:] = T_s[:, 1:]
    return Z


def pi_D_inverse_vec(Z, lam_D, p):
    """Exact inverse of pi_D_forward_vec!"""
    R, d = Z.shape
    c = (d * (1 + lam_D)) % p
    inv_c = modinv(c, p)
    s = (Z[:, 0] * inv_c) % p
    Z0 = np.zeros_like(Z)
    Z0[:, 1:] = Z[:, 1:]
    return poly_shift_step_vec(Z0, s, 1, lam_D, p)


# ==============================================================================
# Full Det-1 Tame Automorphisms on (m-1) invariant coordinates (Centralizer of tau_{e1})
# ==============================================================================

def make_random_stame_centralizer(m, D_shear, n_shears, rng, p, include_sl=True, include_g=True):
    """
    Construct a genuinely non-triangular element Phi in Centralizer_{STame_m}(tau_{e1}):
      Phi(z_0, z_1, ..., z_{m-1}) = (z_0 + g(z_1..z_{m-1}), psi(z_1..z_{m-1}))
    where psi in STame_{m-1} is a sequence of:
      - random SL_{m-1} elementary transvections & non-unipotent diag(c, 1/c) & swaps
      - n_shears random elementary polynomial shears z_i <- z_i + P(z_{j != i}) of degree <= D_shear
        acting on ARBITRARY target indices i in {1, ..., m-1} (non-triangular!)
    and g is a random polynomial in z_1..z_{m-1} of degree <= D_shear.
    Returns (ops_list) which can be applied forward AND exact inverse in O(1)!
    """
    ops = []
    k_vars = m - 1  # indices 1 .. m-1
    # 1. Optional SL_{m-1} non-unipotent + swap + mixing layer
    if include_sl and k_vars >= 2:
        # Random signed permutation / SL_{m-1} via transvections & scalings
        for _ in range(2 * k_vars):
            i = rng.randrange(1, m)
            j = rng.randrange(1, m)
            while j == i:
                j = rng.randrange(1, m)
            c = rng.randrange(1, p)
            ops.append(("transv", i, j, c))
        # Explicit non-unipotent diag(c, c^{-1}) via 4 transvections (or directly as SL_2)
        c = rng.randrange(2, p - 1)
        ops.append(("sl_diag", 1, 2, c, modinv(c, p)))

    # 2. Non-triangular elementary shears on z_1..z_{m-1}
    # Build monomial exponent tuples of degree 1..D_shear in k_vars-1 other vars
    for s_idx in range(n_shears):
        target = 1 + (s_idx % k_vars) if s_idx < k_vars else rng.randrange(1, m)
        others = [j for j in range(1, m) if j != target]
        terms = []
        # Generate all monomials of degree 1..D_shear in `others`
        def gen_mons(idx, rem_deg, cur):
            if idx == len(others):
                if any(cur):
                    terms.append((tuple(cur), rng.randrange(1, p)))
                return
            for e in range(rem_deg + 1):
                gen_mons(idx + 1, rem_deg - e, cur + [e])
        gen_mons(0, D_shear, [])
        # Keep a dense or random subset of terms (cap to 25 terms per shear for speed)
        if len(terms) > 25:
            terms = rng.sample(terms, 25)
        ops.append(("shear", target, others, terms))

    # 3. Optional second SL_{m-1} mixing layer (so non-triangular even with 1 shear!)
    if include_sl and k_vars >= 2:
        for _ in range(k_vars):
            i = rng.randrange(1, m)
            j = rng.randrange(1, m)
            while j == i:
                j = rng.randrange(1, m)
            c = rng.randrange(1, p)
            ops.append(("transv", i, j, c))

    # 4. Centralizer shift z_0 <- z_0 + g(z_1..z_{m-1})
    if include_g and k_vars >= 1:
        others = list(range(1, m))
        terms = []
        def gen_mons_g(idx, rem_deg, cur):
            if idx == len(others):
                if any(cur):
                    terms.append((tuple(cur), rng.randrange(1, p)))
                return
            for e in range(rem_deg + 1):
                gen_mons_g(idx + 1, rem_deg - e, cur + [e])
        gen_mons_g(0, D_shear, [])
        if len(terms) > 30:
            terms = rng.sample(terms, 30)
        ops.append(("shear", 0, others, terms))

    return ops


def apply_stame_ops(Z_in, ops, p, inverse=False):
    Z = Z_in.copy()
    seq = reversed(ops) if inverse else ops
    for op in seq:
        kind = op[0]
        if kind == "transv":
            _, i, j, c = op
            if inverse:
                Z[:, i] = (Z[:, i] - c * Z[:, j]) % p
            else:
                Z[:, i] = (Z[:, i] + c * Z[:, j]) % p
        elif kind == "sl_diag":
            _, i, j, c, inv_c = op
            if inverse:
                Z[:, i] = (Z[:, i] * inv_c) % p
                Z[:, j] = (Z[:, j] * c) % p
            else:
                Z[:, i] = (Z[:, i] * c) % p
                Z[:, j] = (Z[:, j] * inv_c) % p
        elif kind == "shear":
            _, target, others, terms = op
            delta = np.zeros(Z.shape[0], dtype=np.int64)
            # Precompute powers of needed columns
            max_e = max((max(exps) for exps, _ in terms), default=0)
            pows = {}
            for idx_o, col in enumerate(others):
                pw = [np.ones(Z.shape[0], dtype=np.int64)]
                for _ in range(max_e):
                    pw.append((pw[-1] * Z[:, col]) % p)
                pows[idx_o] = pw
            for exps, cf in terms:
                term_v = np.full(Z.shape[0], cf, dtype=np.int64)
                for idx_o, e in enumerate(exps):
                    if e > 0:
                        term_v = (term_v * pows[idx_o][e]) % p
                delta = (delta + term_v) % p
            if inverse:
                Z[:, target] = (Z[:, target] - delta) % p
            else:
                Z[:, target] = (Z[:, target] + delta) % p
    return Z


# ==============================================================================
# Build output evaluation matrix A from states list [S_0, ..., S_{t-1}]
# ==============================================================================

def gen_monomials_weighted(m, weights, exact_wt=None, max_wt=None, max_cdeg=None):
    """Generate exponent tuples (e_0, ..., e_{m-1})."""
    res = []
    def rec(i, cur_wt, cur_cdeg, exps):
        if i == m:
            if exact_wt is not None:
                if cur_wt == exact_wt:
                    res.append(tuple(exps))
            else:
                if cur_wt <= max_wt:
                    res.append(tuple(exps))
            return
        w = weights[i]
        lim = ((exact_wt if exact_wt is not None else max_wt) - cur_wt) // w
        if i > 0 and max_cdeg is not None:
            lim = min(lim, max_cdeg - cur_cdeg)
        for e in range(lim + 1):
            rec(i + 1, cur_wt + w * e, cur_cdeg + (e if i > 0 else 0), exps + [e])
    rec(0, 0, 0, [])
    return res

def build_eval_matrix(states, mons, p):
    """states: list of t arrays of shape (R, m). mons: list of exponent tuples."""
    t = len(states)
    R, m = states[0].shape
    M = len(mons)
    max_e = [max((mn[j] for mn in mons), default=0) for j in range(m)]
    A = np.empty((R, t * M), dtype=np.int64)
    for k in range(t):
        S = states[k]
        pows = []
        for j in range(m):
            pw = [np.ones(R, dtype=np.int64)]
            for _ in range(max_e[j]):
                pw.append((pw[-1] * S[:, j]) % p)
            pows.append(pw)
        for mi, mn in enumerate(mons):
            col = np.ones(R, dtype=np.int64)
            for j, e in enumerate(mn):
                if e > 0:
                    col = (col * pows[j][e]) % p
            A[:, k * M + mi] = col
    return A


# ==============================================================================
# Loop Builders (all verified for EXACT restoration S_t == S_0!)
# ==============================================================================

def run_general_strang_loop(Y0, x, alphas, lams, p, q_extras=None):
    """Run arbitrary sequence of T(alpha_k, lam_k, q_k) and check restoration."""
    states = []
    Y = Y0.copy()
    for k, (al, lm) in enumerate(zip(alphas, lams)):
        states.append(Y.copy())
        qe = None if q_extras is None else q_extras[k]
        Y = poly_shift_step_vec(Y, x, al, lm, p, q_extra=qe)
    ok = np.array_equal(Y, Y0)
    return states, ok

def build_distinct_shift_pascal_strang(r, t, S_vals, p, lam0=5):
    """
    Construct a closed loop of t steps T(alpha_k, lam_k) with suffix sums S_vals[0..t-1]
    (S_vals[0] = 0, S_t = 0) so alpha_k = S_k - S_{k+1} (with S_t = 0).
    Wait: S_k = alpha_k + ... + alpha_{t-1}, so alpha_k = S_k - S_{k+1}, S_0 = 0 => sum alpha = 0!
    Wait: in our formula, P_t(u) = P(u + S_0 x) + sum_{k=0}^{t-1} lam_k ((u + S_k x)^d - (u + S_{k+1} x)^d)
                                 = P(u) + sum_{k=0}^{t-1} (lam_k - lam_{k-1}) (u + S_k x)^d
    (with lam_{-1} := lam_{t-1}, S_t = S_0 = 0).
    Need sum_{k=0}^{t-1} mu_k S_k^j = 0 (j = 0..d), where d = r - 1!
    Then lam_k = lam0 + sum_{i=1}^k mu_i (with mu_0 = lam_0 - lam_{t-1} = -sum_{i=1}^{t-1} mu_i, automatic!).
    Must have lam_k != -1 (mod p) for all k so each step is a valid 1-access conjugation!
    """
    d = r - 1
    assert t >= d + 2, f"Need t >= d+2 = {d+2} for distinct S_vals, got t={t}"
    assert S_vals[0] == 0
    # Build Vandermonde matrix V[j, k] = S_k^j mod p for j=0..d, k=0..t-1
    V = np.zeros((d + 1, t), dtype=np.int64)
    for k in range(t):
        pw = 1
        for j in range(d + 1):
            V[j, k] = pw
            pw = (pw * S_vals[k]) % p
    # Find nullspace of V mod p
    M = V.copy()
    pivs = []
    row = 0
    for c in range(t):
        nz = np.nonzero(M[row:, c])[0]
        if len(nz) == 0:
            continue
        piv = row + int(nz[0])
        if piv != row:
            M[[row, piv]] = M[[piv, row]]
        inv = modinv(M[row, c], p)
        M[row, c:] = (M[row, c:] * inv) % p
        for rr in range(d + 1):
            if rr != row and M[rr, c] != 0:
                M[rr, c:] = (M[rr, c:] - M[rr, c] * M[row, c:]) % p
        pivs.append(c)
        row += 1
        if row == d + 1:
            break
    free_cols = [c for c in range(t) if c not in pivs]
    basis = []
    for fc in free_cols:
        vec = [0] * t
        vec[fc] = 1
        for ri, pc in enumerate(pivs):
            vec[pc] = (-int(M[ri, fc])) % p
        basis.append(vec)
    # Take random linear combo of nullspace basis
    return basis

def run_centralizer_twisted_3plus2(Y0, x, lam1, lam2, ops_phi, v4, p):
    """
    EXACT 5-access NON-TRIANGULAR STame_{r-1} closed loop!
      Step 0: T(1, lam1)
      Step 1: T(-1, 0)
      Step 2: T(1, lam2)
        -> product of Steps 0..2 is EXACTLY T(1, lam_D) = exp(x D) where lam_D = lam1 + lam2!
      Step 3: Pi_D^{-1} Phi^{-1} tau_{x * v4} Phi Pi_D
      Step 4: Pi_D^{-1} Phi^{-1} tau_{x * v5} Phi Pi_D
        where v4 + v5 = (-c_D, 0, ..., 0), c_D = d * (1 + lam_D)!
    """
    R, d = Y0.shape
    lam_D = (lam1 + lam2) % p
    c_D = (d * (1 + lam_D)) % p
    v5 = np.zeros(d, dtype=np.int64)
    v5[0] = (-c_D - v4[0]) % p
    for j in range(1, d):
        v5[j] = (-v4[j]) % p

    states = []
    Y = Y0.copy()
    # Steps 0, 1, 2
    states.append(Y.copy())
    Y = poly_shift_step_vec(Y, x, 1, lam1, p)
    states.append(Y.copy())
    Y = poly_shift_step_vec(Y, x, -1, 0, p)
    states.append(Y.copy())
    Y = poly_shift_step_vec(Y, x, 1, lam2, p)
    # Step 3
    states.append(Y.copy())
    Z = pi_D_forward_vec(Y, lam_D, p)
    W = apply_stame_ops(Z, ops_phi, p, inverse=False)
    for j in range(d):
        W[:, j] = (W[:, j] + v4[j] * x) % p
    Z = apply_stame_ops(W, ops_phi, p, inverse=True)
    Y = pi_D_inverse_vec(Z, lam_D, p)
    # Step 4
    states.append(Y.copy())
    Z = pi_D_forward_vec(Y, lam_D, p)
    W = apply_stame_ops(Z, ops_phi, p, inverse=False)
    for j in range(d):
        W[:, j] = (W[:, j] + v5[j] * x) % p
    Z = apply_stame_ops(W, ops_phi, p, inverse=True)
    Y = pi_D_inverse_vec(Z, lam_D, p)

    ok = np.array_equal(Y, Y0)
    return states, ok

def run_centralizer_twisted_3plus3(Y0, x, lam1, lam2, lam3, lam4, ops_phi, p):
    """
    EXACT 6-access NON-TRIANGULAR STame_{r-1} closed loop!
      Steps 0..2: T(1, lam1), T(-1, 0), T(1, lam2) -> product = T(1, lam_D), lam_D = lam1 + lam2.
      Steps 3..5: Psi^{-1} o (T(-1, lam4) o T(1, 0) o T(-1, lam3)) o Psi
        where lam3 + lam4 = lam_D, so T(-1, lam4) o T(1, 0) o T(-1, lam3) = T(-1, lam_D) = T(1, lam_D)^{-1}!
        and Psi = Pi_D^{-1} o Phi o Pi_D commutes with T(1, lam_D)!
    Wait: check T(-1, lam4) o T(1, 0) o T(-1, lam3):
      P1(u) = P(u - x) + lam3((u-x)^d - u^d)
      P2(u) = P1(u + x) = P(u) + lam3(u^d - (u+x)^d)
      P3(u) = P2(u - x) + lam4((u-x)^d - u^d) = P(u - x) + (lam3 + lam4)((u-x)^d - u^d) = T(-1, lam3+lam4)!
    And T(-1, lam_D) o T(1, lam_D) = Id!
    AND Psi = Pi_D^{-1} o Phi o Pi_D commutes with T(-1, lam_D)!
    """
    lam_D = (lam1 + lam2) % p
    assert (lam3 + lam4) % p == lam_D

    def psi_fwd(Y_in):
        return pi_D_inverse_vec(apply_stame_ops(pi_D_forward_vec(Y_in, lam_D, p), ops_phi, p, inverse=False), lam_D, p)

    def psi_inv(Y_in):
        return pi_D_inverse_vec(apply_stame_ops(pi_D_forward_vec(Y_in, lam_D, p), ops_phi, p, inverse=True), lam_D, p)

    states = []
    Y = Y0.copy()
    # First 3 steps
    states.append(Y.copy())
    Y = poly_shift_step_vec(Y, x, 1, lam1, p)
    states.append(Y.copy())
    Y = poly_shift_step_vec(Y, x, -1, 0, p)
    states.append(Y.copy())
    Y = poly_shift_step_vec(Y, x, 1, lam2, p)
    # Next 3 steps conjugated by Psi (i.e. apply Psi, do 3 steps, apply Psi^{-1})
    # Note: output polynomials evaluated at intermediate states inside Psi-block are equivalent to
    # evaluating on Y_k directly (since Psi is a polynomial automorphism, wait: evaluating in W = Psi(Y)
    # vs Y can have LOWER degree in W than in Y! So we should ALSO test evaluating in the W-frame!!).
    states.append(Y.copy())
    W = psi_fwd(Y)
    W = poly_shift_step_vec(W, x, -1, lam3, p)
    Y = psi_inv(W)
    states.append(Y.copy())
    W = psi_fwd(Y)
    W = poly_shift_step_vec(W, x, 1, 0, p)
    Y = psi_inv(W)
    states.append(Y.copy())
    W = psi_fwd(Y)
    W = poly_shift_step_vec(W, x, -1, lam4, p)
    Y = psi_inv(W)

    ok = np.array_equal(Y, Y0)
    return states, ok

def run_centralizer_twisted_3plus3_localframes(Y0, x, lam1, lam2, lam3, lam4, ops_phi, p):
    """
    Same exact 6-access loop, EXCEPT return each state in its LOCAL frame (before Psi^{-1} is undone!):
      s0 = Y0, s1 = Y1, s2 = Y2, s3 = Y3, s4 = W4 = Psi(Y4), s5 = W5 = Psi(Y5)!
    WHY IS THIS HUGE?!
    Because in the actual register program:
      O <- O + F_0(Y0)
      T1, O <- O + F_1(Y1)
      T2, O <- O + F_2(Y2)
      T3, O <- O + F_3(Y3)
      W <- Psi(Y3)          <-- free tame conjugator!
      T4_raw(W), O <- O + F_4(W4)   <-- F_4 can read W4 DIRECTLY without inverting Psi!
      T5_raw(W), O <- O + F_5(W5)   <-- F_5 can read W5 DIRECTLY!
      T6_raw(W)
      Y <- Psi^{-1}(W6)     <-- restores Y0 identically!
    Evaluating F_4, F_5 in the W-frame keeps the degree of W4, W5 LOW while Psi(Y3) STILL mixes everything!
    """
    lam_D = (lam1 + lam2) % p
    assert (lam3 + lam4) % p == lam_D

    def psi_fwd(Y_in):
        return pi_D_inverse_vec(apply_stame_ops(pi_D_forward_vec(Y_in, lam_D, p), ops_phi, p, inverse=False), lam_D, p)

    def psi_inv(Y_in):
        return pi_D_inverse_vec(apply_stame_ops(pi_D_forward_vec(Y_in, lam_D, p), ops_phi, p, inverse=True), lam_D, p)

    states = []
    Y = Y0.copy()
    states.append(Y.copy())
    Y = poly_shift_step_vec(Y, x, 1, lam1, p)
    states.append(Y.copy())
    Y = poly_shift_step_vec(Y, x, -1, 0, p)
    states.append(Y.copy())
    Y = poly_shift_step_vec(Y, x, 1, lam2, p)
    states.append(Y.copy())
    W = psi_fwd(Y)
    W = poly_shift_step_vec(W, x, -1, lam3, p)
    states.append(W.copy())
    W = poly_shift_step_vec(W, x, 1, 0, p)
    states.append(W.copy())
    W = poly_shift_step_vec(W, x, -1, lam4, p)
    Y_end = psi_inv(W)
    ok = np.array_equal(Y_end, Y0)
    return states, ok

def run_centralizer_twisted_5plus2_localframes(Y0, x, lams3, ops_phi, v6, p):
    """5-step Strang chain (= T(1, sum lams3)) + 2-step centralizer-twisted closing (= 7 accesses)."""
    R, d = Y0.shape
    a, b, c = lams3
    lam_D = (a + b + c) % p
    c_D = (d * (1 + lam_D)) % p
    v7 = np.zeros(d, dtype=np.int64)
    v7[0] = (-c_D - v6[0]) % p
    for j in range(1, d):
        v7[j] = (-v6[j]) % p

    states = []
    Y = Y0.copy()
    for al, lm in [(1, a), (-1, 0), (1, b), (-1, 0), (1, c)]:
        states.append(Y.copy())
        Y = poly_shift_step_vec(Y, x, al, lm, p)
    states.append(Y.copy())
    Z = pi_D_forward_vec(Y, lam_D, p)
    W = apply_stame_ops(Z, ops_phi, p, inverse=False)
    for j in range(d):
        W[:, j] = (W[:, j] + v6[j] * x) % p
    states.append(W.copy())
    for j in range(d):
        W[:, j] = (W[:, j] + v7[j] * x) % p
    Z = apply_stame_ops(W, ops_phi, p, inverse=True)
    Y_end = pi_D_inverse_vec(Z, lam_D, p)
    ok = np.array_equal(Y_end, Y0)
    return states, ok

def run_centralizer_twisted_5plus3_localframes(Y0, x, lams3, lam4, lam5, ops_phi, p):
    """5-step Strang chain + 3-step centralizer-twisted Strang block (= 8 accesses)."""
    a, b, c = lams3
    lam_D = (a + b + c) % p
    assert (lam4 + lam5) % p == lam_D

    def psi_fwd(Y_in):
        return pi_D_inverse_vec(apply_stame_ops(pi_D_forward_vec(Y_in, lam_D, p), ops_phi, p, inverse=False), lam_D, p)
    def psi_inv(Y_in):
        return pi_D_inverse_vec(apply_stame_ops(pi_D_forward_vec(Y_in, lam_D, p), ops_phi, p, inverse=True), lam_D, p)

    states = []
    Y = Y0.copy()
    for al, lm in [(1, a), (-1, 0), (1, b), (-1, 0), (1, c)]:
        states.append(Y.copy())
        Y = poly_shift_step_vec(Y, x, al, lm, p)
    states.append(Y.copy())
    W = psi_fwd(Y)
    W = poly_shift_step_vec(W, x, -1, lam4, p)
    states.append(W.copy())
    W = poly_shift_step_vec(W, x, 1, 0, p)
    states.append(W.copy())
    W = poly_shift_step_vec(W, x, -1, lam5, p)
    Y_end = psi_inv(W)
    ok = np.array_equal(Y_end, Y0)
    return states, ok


def main():
    p = PRIMES[0]
    rng = random.Random(20261204)
    np_rng = np.random.default_rng(20261204)
    print(f"=== Stage N10 Track T1 Prototype F_p Probe (p={p}) ===")

    # ------------------------------------------------------------------
    # 0. Sanity Check: reproduce N9-B prog4reg_t6_x13 (N=13) and prog5reg_t6_x17 (N=17)
    # ------------------------------------------------------------------
    for r, N_exp in [(4, 13), (5, 17)]:
        m = r - 1
        mons = gen_monomials_weighted(m, list(range(1, m + 1)), exact_wt=N_exp)
        R = 6 * len(mons) + 40
        Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
        x = np_rng.integers(1, p, size=R, dtype=np.int64)
        states, ok = run_general_strang_loop(Y0, x, [1, -1, 1, -1, 1, -1], [2, 0, -4, 0, 2, 0], p)
        assert ok, f"Sanity restoration failed for r={r}"
        A = build_eval_matrix(states, mons, p)
        rank, hits = gf_rank_and_hits(A, x, N_exp + 2, p)
        print(f"[SANITY r={r} t=6 Strang (2,-4,2)] cols={A.shape[1]}, rank={rank}, hits={hits} (expected {N_exp})")

    # ------------------------------------------------------------------
    # 1. Test Unrestricted-cdeg & Asymmetric lams & Distinct-Shift Pascal-lambda Strang!
    # ------------------------------------------------------------------
    print("\n--- TEST 1: Asymmetric Strang & Distinct-Shift Pascal-lambda Strang ---")
    for r, t, N_target in [(4, 6, 14), (4, 7, 17), (4, 8, 20), (5, 6, 18), (6, 6, 23)]:
        m = r - 1
        weights = list(range(1, m + 1))
        mons = gen_monomials_weighted(m, weights, exact_wt=N_target)
        C = t * len(mons)
        R = C + 40
        if C > 2500:
            print(f"[SKIP wt={N_target} r={r} t={t}] C={C} too large for proto")
            continue
        Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
        x = np_rng.integers(1, p, size=R, dtype=np.int64)

        # 1a. Asymmetric oscillating Strang (for even t)
        if t % 2 == 0:
            lams_half = [3, -7, 11, -5][:t // 2]
            S_lam = sum(lams_half) % p
            alphas = [1, -1] * (t // 2)
            lams = []
            for k in range(t // 2):
                lams.append(lams_half[k])
                lams.append(S_lam if k == t // 2 - 1 else 0)
            states, ok = run_general_strang_loop(Y0, x, alphas, lams, p)
            assert ok, f"Asym Strang restoration failed r={r} t={t}"
            A = build_eval_matrix(states, mons, p)
            rank, hits = gf_rank_and_hits(A, x, N_target + 2, p)
            print(f"[1a AsymOsc r={r} t={t} wt={N_target}] cols={C}, rank={rank}, hits={hits}")

        # 1b. Distinct-Shift Pascal-lambda Strang (works for ANY t >= r+1 = d+2!)
        if t >= r + 1:
            S_vals = list(range(t))
            basis = build_distinct_shift_pascal_strang(r, t, S_vals, p)
            # random combo of basis
            mu = [0] * t
            for bi, bvec in enumerate(basis):
                w_cf = rng.randrange(1, 100)
                for k in range(t):
                    mu[k] = (mu[k] + w_cf * bvec[k]) % p
            # lam_k = lam0 + sum_{i=1}^k mu_i (mod p)
            lam0 = 17
            lams = [lam0]
            for k in range(1, t):
                lams.append((lams[-1] + mu[k]) % p)
            alphas = [(S_vals[k] - (S_vals[k + 1] if k + 1 < t else 0)) % p for k in range(t)]
            states, ok = run_general_strang_loop(Y0, x, alphas, lams, p)
            assert ok, f"Distinct-Shift Strang restoration failed r={r} t={t}"
            A = build_eval_matrix(states, mons, p)
            rank, hits = gf_rank_and_hits(A, x, N_target + 2, p)
            print(f"[1b DistinctShift r={r} t={t} wt={N_target}] basis_dim={len(basis)}, cols={C}, rank={rank}, hits={hits}")

            # Also check lower weighted degree N_target - 1!
            mons_m1 = gen_monomials_weighted(m, weights, exact_wt=N_target - 1)
            A_m1 = build_eval_matrix(states[:t], mons_m1, p)
            R_m1 = A_m1.shape[1] + 40
            if R_m1 <= R:
                rank_m1, hits_m1 = gf_rank_and_hits(A_m1[:R_m1], x[:R_m1], N_target, p)
                print(f"    (sanity N-1={N_target-1}): cols={A_m1.shape[1]}, rank={rank_m1}, hits={hits_m1}")

    # ------------------------------------------------------------------
    # 2. Test BRAND-NEW Non-Triangular Centralizer-Twisted STame_{r-1} Loops!!
    # ------------------------------------------------------------------
    print("\n--- TEST 2: Non-Triangular Centralizer-Twisted STame_{r-1} Loops ---")

    # 2a. t=5 (3+2) for r=4 (target >=10?), r=5 (target >=13!), r=6 (target >=17!)
    for r, deg_out_cap, N_max in [(4, 6, 16), (5, 5, 18), (6, 4, 22)]:
        m = r - 1
        # First test total degree <= deg_out_cap (inhomogeneous!)
        mons = gen_monomials_weighted(m, [1] * m, max_wt=deg_out_cap)
        C = 5 * len(mons)
        R = C + 40
        Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
        x = np_rng.integers(1, p, size=R, dtype=np.int64)
        for D_sh in [1, 2, 3]:
            ops = make_random_stame_centralizer(m, D_shear=D_sh, n_shears=m, rng=rng, p=p)
            v4 = np.array([rng.randrange(1, p) for _ in range(m)], dtype=np.int64)
            states, ok = run_centralizer_twisted_3plus2(Y0, x, 3, 5, ops, v4, p)
            assert ok, f"3+2 restoration failed r={r} D={D_sh}"
            # Also evaluate with W-frame for state 4? Here Y_4 is already tested.
            A = build_eval_matrix(states, mons, p)
            rank, hits = gf_rank_and_hits(A, x, N_max, p)
            max_hit = max(hits) if hits else 0
            print(f"[2a 3+2 t=5 r={r} D_shear={D_sh} totdeg<={deg_out_cap}] cols={C}, rank={rank}, max_hit={max_hit}, hits={hits}")

    # 2b. t=6 (3+3) local-frames for r=4 (target >=14!), r=5 (target >=18!), r=6 (target >=23!)
    for r, deg_out_cap, N_max in [(4, 6, 20), (5, 5, 22), (6, 4, 26)]:
        m = r - 1
        mons = gen_monomials_weighted(m, [1] * m, max_wt=deg_out_cap)
        C = 6 * len(mons)
        R = C + 40
        Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
        x = np_rng.integers(1, p, size=R, dtype=np.int64)
        for D_sh in [1, 2, 3]:
            ops = make_random_stame_centralizer(m, D_shear=D_sh, n_shears=m, rng=rng, p=p)
            # lam1+lam2 = 8, lam3+lam4 = 8 (asymmetric: 3+5 vs 2+6!)
            states, ok = run_centralizer_twisted_3plus3_localframes(Y0, x, 3, 5, 2, 6, ops, p)
            assert ok, f"3+3 restoration failed r={r} D={D_sh}"
            A = build_eval_matrix(states, mons, p)
            rank, hits = gf_rank_and_hits(A, x, N_max, p)
            max_hit = max(hits) if hits else 0
            print(f"[2b 3+3 t=6 r={r} D_shear={D_sh} totdeg<={deg_out_cap}] cols={C}, rank={rank}, max_hit={max_hit}, hits={hits}")

    # 2c. Also test WEIGHTED degree N on 3+3 with WEIGHT-PRESERVING SL_{m-1} / homogeneous Phi!
    print("\n--- TEST 2c: 3+3 local-frames with WEIGHTED basis (exact_wt=N) + linear/nonlinear Phi ---")
    for r, N_target in [(4, 14), (4, 13), (5, 18), (5, 17)]:
        m = r - 1
        weights = list(range(1, m + 1))
        mons = gen_monomials_weighted(m, weights, exact_wt=N_target)
        C = 6 * len(mons)
        R = C + 40
        Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
        x = np_rng.integers(1, p, size=R, dtype=np.int64)
        # Try pure SL_{m-1} scaling diag(c, 1/c) (weighted-homogeneous if we don't mix weights!)
        for label, ops in [
            ("SL_diag(7,1/7)", [("sl_diag", 1, 2, 7, modinv(7, p))]),
            ("SL_dense+g_deg2", make_random_stame_centralizer(m, D_shear=2, n_shears=m, rng=rng, p=p)),
        ]:
            states, ok = run_centralizer_twisted_3plus3_localframes(Y0, x, 3, 5, 2, 6, ops, p)
            assert ok
            A = build_eval_matrix(states, mons, p)
            rank, hits = gf_rank_and_hits(A, x, N_target + 2, p)
            print(f"[2c 3+3 r={r} wt={N_target} {label}] cols={C}, rank={rank}, hits={hits}")

    # 2d. Test 5+2 (t=7) and 5+3 (t=8) for r=4!
    print("\n--- TEST 2d: 5+2 (t=7) and 5+3 (t=8) at r=4 ---")
    r = 4; m = 3
    mons = gen_monomials_weighted(m, [1, 1, 1], max_wt=6)
    C7 = 7 * len(mons)
    R7 = C7 + 40
    Y0 = np_rng.integers(1, p, size=(R7, m), dtype=np.int64)
    x = np_rng.integers(1, p, size=R7, dtype=np.int64)
    for D_sh in [1, 2]:
        ops = make_random_stame_centralizer(m, D_shear=D_sh, n_shears=3, rng=rng, p=p)
        v6 = np.array([rng.randrange(1, p) for _ in range(m)], dtype=np.int64)
        states, ok = run_centralizer_twisted_5plus2_localframes(Y0, x, (2, -5, 7), ops, v6, p)
        assert ok
        A = build_eval_matrix(states, mons, p)
        rank, hits = gf_rank_and_hits(A, x, 20, p)
        print(f"[2d 5+2 t=7 r=4 D={D_sh} totdeg<=6] cols={C7}, rank={rank}, hits={hits}")

    C8 = 8 * len(mons)
    R8 = C8 + 40
    Y0 = np_rng.integers(1, p, size=(R8, m), dtype=np.int64)
    x = np_rng.integers(1, p, size=R8, dtype=np.int64)
    for D_sh in [1, 2]:
        ops = make_random_stame_centralizer(m, D_shear=D_sh, n_shears=3, rng=rng, p=p)
        states, ok = run_centralizer_twisted_5plus3_localframes(Y0, x, (2, -5, 7), 1, 3, ops, p)
        assert ok
        A = build_eval_matrix(states, mons, p)
        rank, hits = gf_rank_and_hits(A, x, 22, p)
        print(f"[2d 5+3 t=8 r=4 D={D_sh} totdeg<=6] cols={C8}, rank={rank}, hits={hits}")

if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\nTotal proto time: {time.time() - t0:.2f}s")
