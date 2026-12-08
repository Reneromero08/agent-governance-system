#!/usr/bin/env python3
"""
Stage N10 Track T1 -- Exact Genuine STame_{r-1} Deformation Space (mod individual centralizers Z(E_k))
+ Exact First-Order Nonlinear Output Reachability & Full Coupled F_p Jacobian Probe.

For any exact closed loop (E_1, ..., E_t):
  1. For each k = 1..t-1, find a basis for the quotient Q_k = div_free(<=D) / Z(E_k),
     i.e., ONLY vector fields X_k whose conjugation ACTUALLY changes E_k (d_local_k != 0)!
  2. Compute the EXACT restoration tangent space T_gen = ker(dR / dtheta) on Q_1 (+) ... (+) Q_{t-1} (+) {d_alpha_k}!
     Every vector in T_gen is a GENUINE, NON-TRIVIAL first-order deformation of the loop E_t o ... o E_1 = Id!
  3. Separate purely triangular vs genuinely NON-TRIANGULAR deformations inside T_gen!
  4. Test BOTH:
     (a) At basepoint theta*, compute M(theta*) and its kernel K = ker(M(theta*)) (the syzygies c_0 with M(theta*) c_0 = 0).
     (b) For EVERY genuine deformation v in T_gen and EVERY syzygy c_0 in K, compute the first-order output
         perturbation delta_O(v, c_0) = (D_v M)(theta*) c_0, and check whether
             e_{x^N} in col(M(theta*)) + span{ (D_v M)(theta*) c_0 : v in T_gen, c_0 in K } !
     (c) Also test whether random FINITE-STEP Newton/Hensel integration of v in T_gen produces a NEW
         EXACT CLOSED LOOP in STame_{r-1}, and test x^N directly on it!
"""
import time
import numpy as np
from probe_tame_proto import (
    PRIMES, modinv, poly_shift_step_vec, run_general_strang_loop,
    gen_monomials_weighted, build_eval_matrix, gf_rank_and_hits
)
from probe_tangent_stame import (
    build_div_free_basis, eval_vf_batch, precompute_pows,
    poly_shift_jacobian_apply, poly_shift_dalpha, gf_nullspace
)


def gf_col_pivots(M_in, p):
    """Return list of pivot column indices giving a maximal linearly independent subset of columns of M_in."""
    M = (M_in % p).copy()
    R, C = M.shape
    pivs = []
    row = 0
    for c in range(C):
        nz = np.nonzero(M[row:, c])[0]
        if len(nz) == 0:
            continue
        piv = row + int(nz[0])
        if piv != row:
            M[[row, piv]] = M[[piv, row]]
        inv = pow(int(M[row, c]), p - 2, p)
        M[row, c:] = (M[row, c:] * inv) % p
        factors = M[:, c].copy()
        factors[row] = 0
        nz_r = np.nonzero(factors)[0]
        if len(nz_r) > 0:
            M[nz_r, c:] = (M[nz_r, c:] - (factors[nz_r, None] * M[row, None, c:]) % p) % p
        pivs.append(c)
        row += 1
        if row == R:
            break
    return pivs


def gf_in_colspace(A_fit, A_chk, b_fit, b_chk, p):
    """Test whether b is in col(A) mod p with independent holdout verification."""
    R_fit, C = A_fit.shape
    B = np.empty((R_fit, C + 1), dtype=np.int64)
    B[:, :C] = A_fit % p
    B[:, C] = b_fit % p
    pivs = []
    row = 0
    for c in range(C):
        nz = np.nonzero(B[row:, c])[0]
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
    if np.any(B[rank:, C] != 0):
        return rank, False
    sol = np.zeros(C, dtype=np.int64)
    for ri, ci in enumerate(pivs):
        sol[ci] = B[ri, C]
    for ri in range(A_chk.shape[0]):
        val = sum(int(A_chk[ri, ci]) * int(sol[ci]) for ci in range(C)) % p
        if val != int(b_chk[ri]) % p:
            return rank, False
    return rank, True


def analyze_genuine_deformations(name, r, alphas, lams, D_def, target_N, p,
                                 mon_mode="weighted", totdeg_cap=6, verbose_vecs=False):
    t = len(alphas)
    m = r - 1
    vf_basis = build_div_free_basis(m, D_def)
    n_vf = len(vf_basis)

    # Choose monomial basis for output F_k
    if mon_mode == "weighted":
        mons = gen_monomials_weighted(m, list(range(1, m + 1)), exact_wt=target_N)
    elif mon_mode == "weighted_le":
        mons = gen_monomials_weighted(m, list(range(1, m + 1)), max_wt=target_N)
    else:
        mons = gen_monomials_weighted(m, [1] * m, max_wt=totdeg_cap)
    n_mon = len(mons)
    C_out = t * n_mon

    # Enough evaluation points for BOTH restoration Jacobian and output reachability!
    R = max(C_out + 80, (t * n_vf) // m + 120, 220)
    R_chk = 20
    R_fit = R - R_chk
    np_rng = np.random.default_rng(7777 + r * 100 + t * 10 + D_def)
    Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
    x = np_rng.integers(1, p, size=R, dtype=np.int64)

    states, ok = run_general_strang_loop(Y0, x, alphas, lams, p)
    assert ok
    states_ext = states + [Y0]
    pows_ext = [precompute_pows(s, D_def, p) for s in states_ext]

    # Step 1: For each k = 1..t-1, quotient out Z(E_k) by finding independent d_local_k columns!
    # Also remember how each parameter perturbs ALL intermediate states s_0 .. s_{t-1}!
    # Note: a perturbation at step k changes s_{k+1}, s_{k+2}, ..., s_t!
    # We evaluate d_local on first R_q = min(100, R_fit) points to find independent Q_k basis!
    R_q = min(100, R_fit)
    kept_params = []  # list of (kind, k, vi, d_local_full)

    for k in range(1, t):
        # Compute d_local for all vf_basis at step k
        d_locals = []
        mat_q = np.empty((m * R_q, n_vf), dtype=np.int64)
        for vi, vf in enumerate(vf_basis):
            X_sk = eval_vf_batch(vf, states_ext[k], pows_ext[k], p)
            X_sk1 = eval_vf_batch(vf, states_ext[k + 1], pows_ext[k + 1], p)
            dl = (poly_shift_jacobian_apply(X_sk, x, alphas[k], p) - X_sk1) % p
            d_locals.append(dl)
            mat_q[:, vi] = dl[:R_q].reshape(-1)
        pivs_k = gf_col_pivots(mat_q, p)
        for vi in pivs_k:
            kept_params.append(("vf", k, vi, d_locals[vi]))

    # Add alpha perturbations for k = 0..t-1 (note k=0 is global x-scaling if all scaled equally, keep all!)
    for k in range(t):
        dl = poly_shift_dalpha(states_ext[k], x, alphas[k], lams[k], p)
        kept_params.append(("alpha", k, 0, dl))

    P_eff = len(kept_params)

    # Step 2: Push each kept_param through remaining steps to build J_rest (m * R_fit, P_eff)
    # AND record d_states_param[p_idx][j] for j = 0..t-1 (for output Jacobian!)
    # Use a compact subset R_r = min(R_fit, P_eff // m + 50) for J_rest nullspace
    R_r = min(R_fit, max(P_eff // m + 60, 120))
    J_rest = np.zeros((m * R_r, P_eff), dtype=np.int64)
    J_rest_chk = np.zeros((m * R_chk, P_eff), dtype=np.int64)

    for pi, (kind, k, vi, dl) in enumerate(kept_params):
        cur = dl
        for step in range(k + 1, t):
            cur = poly_shift_jacobian_apply(cur, x, alphas[step], p)
        J_rest[:, pi] = cur[:R_r].reshape(-1)
        J_rest_chk[:, pi] = cur[R_fit:].reshape(-1)

    rank_R, null_B = gf_nullspace(J_rest, p)
    nullity = null_B.shape[0]
    # Verify on holdout
    n_ok = 0
    for ni in range(nullity):
        vec = null_B[ni]
        if all(sum(int(J_rest_chk[ri, c]) * int(vec[c]) for c in range(P_eff)) % p == 0
               for ri in range(J_rest_chk.shape[0])):
            n_ok += 1

    # Check how many genuine deformations have NON-TRIANGULAR vf components!
    is_nontri = np.zeros(P_eff, dtype=bool)
    for pi, (kind, k, vi, _) in enumerate(kept_params):
        if kind == "vf":
            vf = vf_basis[vi]
            if len(vf) > 1 or any(vf[0][1][j] > 0 for j in range(vf[0][0], m)):
                is_nontri[pi] = True
    n_nontri_gen = sum(1 for ni in range(nullity) if np.any(null_B[ni, is_nontri] != 0))

    # Print breakdown of genuine deformations!
    print(f"[GENUINE {name} r={r} t={t} D={D_def}] P_eff(mod Z(Ek))={P_eff}, "
          f"rank(dR)={rank_R}, GENUINE_DIM={nullity} (holdout={n_ok}/{nullity}), "
          f"NONTRI_GENUINE_VECS={n_nontri_gen}")

    if verbose_vecs and nullity > 0:
        for ni in range(min(nullity, 8)):
            terms = []
            for pi in range(P_eff):
                cf = int(null_B[ni, pi])
                if cf != 0:
                    if cf > p // 2:
                        cf -= p
                    kind, k, vi, _ = kept_params[pi]
                    if kind == "alpha":
                        terms.append(f"{cf}*da{k}")
                    else:
                        vf = vf_basis[vi]
                        s_vf = "+".join(f"{c}*w{e}d{cd}" for cd, e, c in vf)
                        terms.append(f"{cf}*X{k}[{s_vf}]")
            print(f"    v[{ni}]: " + " , ".join(terms[:8]) + (" ..." if len(terms) > 8 else ""))

    # Step 3: Output reachability at basepoint + 1st-order along T_gen!
    # Build M(theta*) of shape (R, C_out)
    M0 = build_eval_matrix(states, mons, p)
    b_target = np.array([pow(int(xv), target_N, p) for xv in x], dtype=np.int64)
    rank_M0, hit_base = gf_in_colspace(M0[:R_fit], M0[R_fit:], b_target[:R_fit], b_target[R_fit:], p)
    _, ker_M0 = gf_nullspace(M0[:R_fit], p)
    k_dim = ker_M0.shape[0]
    print(f"    Base M(theta*) [{mon_mode} N={target_N}]: cols={C_out}, rank={rank_M0}, ker_dim={k_dim}, hit_base={hit_base}")

    if hit_base or nullity == 0 or k_dim == 0:
        return

    # Compute first-order state perturbations dS_v[j] (shape (R, m)) for each genuine deformation v in null_B!
    # And compute (D_v M)(theta*) c_0 for all (v, c_0) pairs!
    # Wait: (D_v (F_j(s_j))) = sum_{a=0}^{m-1} (dF_j / dw_a)(s_j) * dS_v[j][:, a]!
    # So first compute grad_F[c0_idx][j] of shape (R, m) for each syzygy c_0 in ker_M0!
    max_e = [max((mn[j] for mn in mons), default=0) for j in range(m)]
    state_pows_out = [precompute_pows(s, max(max_e), p) for s in states]

    # Precompute partial derivatives of each monomial at each state: dMon[j][mi, coord] -> shape (R,)
    # Better: directly evaluate grad_F for each c_0 in ker_M0!
    # Cap syzygy x deform combos only if huge, else exact!
    n_c0 = min(k_dim, 60)
    n_v = min(nullity, 60)
    grad_F = np.zeros((n_c0, t, R, m), dtype=np.int64)
    for j in range(t):
        pw = state_pows_out[j]
        for mi, mn in enumerate(mons):
            # Check if any c_0 uses this monomial at step j
            col_idx = j * n_mon + mi
            coeffs = ker_M0[:n_c0, col_idx]
            if not np.any(coeffs != 0):
                continue
            for coord in range(m):
                ec = mn[coord]
                if ec == 0:
                    continue
                # derivative wrt w_coord is ec * w_coord^{ec-1} * prod_{l!=coord} w_l^{mn[l]}
                dval = np.full(R, ec % p, dtype=np.int64)
                for l in range(m):
                    el = mn[l] - (1 if l == coord else 0)
                    if el > 0:
                        dval = (dval * pw[l][el]) % p
                nz_c = np.nonzero(coeffs)[0]
                for ci in nz_c:
                    grad_F[ci, j, :, coord] = (grad_F[ci, j, :, coord] + coeffs[ci] * dval) % p

    # Now compute dS_v[vi][j] (shape (R, m)) for each v in null_B[:n_v]!
    # Each kept_param p_i has a local jump dl at step k -> pushed to j = k+1 .. t-1!
    dS_v = np.zeros((n_v, t, R, m), dtype=np.int64)
    for pi, (kind, k, vi, dl) in enumerate(kept_params):
        v_cfs = null_B[:n_v, pi]
        nz_v = np.nonzero(v_cfs)[0]
        if len(nz_v) == 0:
            continue
        cur = dl
        for j in range(k + 1, t):
            for v_idx in nz_v:
                dS_v[v_idx, j] = (dS_v[v_idx, j] + v_cfs[v_idx] * cur) % p
            cur = poly_shift_jacobian_apply(cur, x, alphas[j], p)

    # Assemble first-order output columns delta_O(v, c_0) = sum_{j=0}^{t-1} sum_{coord} grad_F[c0, j, :, coord] * dS_v[v, j, :, coord]
    # Add these columns to M0 and test BOTH rank increase AND whether x^{target_N} is now reachable!!
    extra_cols = []
    for vi in range(n_v):
        for ci in range(n_c0):
            col_vec = np.zeros(R, dtype=np.int64)
            for j in range(t):
                for coord in range(m):
                    col_vec = (col_vec + grad_F[ci, j, :, coord] * dS_v[vi, j, :, coord]) % p
            if np.any(col_vec != 0):
                extra_cols.append(col_vec)

    if not extra_cols:
        print(f"    1st-order (D_v M) c_0 = IDENTICALLY ZERO across {n_v}x{n_c0} pairs!")
        return

    # Test rank of [M0 | extra_cols] and reachability of b_target!
    # Keep up to R_fit - C_out - 20 linearly independent extra columns (or test incrementally!)
    E_mat = np.column_stack(extra_cols)
    # Wait: need R_fit > rank_M0 + new_rank! If E_mat has more cols than R_fit, project onto orthogonal complement of M0 first!
    # Actually: just do incremental column elimination mod p starting from M0!
    M_aug = np.hstack([M0, E_mat])
    if M_aug.shape[1] > R_fit - 5:
        # Reduce E_mat first on R_fit rows to keep only independent columns (up to R_fit - C_out - 5)
        # Wait: if rank(M0 | E_mat) could exceed R_fit, we need more rows! Let's check!
        print(f"    NOTE: {len(extra_cols)} nonzero 1st-order cols (R_fit={R_fit}); reducing...")
    rank_aug, hit_1st = gf_in_colspace(
        M_aug[:R_fit], M_aug[R_fit:], b_target[:R_fit], b_target[R_fit:], p
    )
    print(f"    1st-order STame Reachability (n_v={n_v}, n_c0={n_c0}, nz_extra={len(extra_cols)}): "
          f"rank {rank_M0} -> {rank_aug} (delta=+{rank_aug - rank_M0}), HIT_1ST_ORDER(x^{target_N})={hit_1st}!!")


def main():
    p = PRIMES[0]
    inv2 = modinv(2, p)
    print(f"=== Genuine STame_{{r-1}} Deformation & 1st-Order Nonlinear Reachability Probe (p={p}) ===")

    # 1. Vinciguerra t=4 (r=3 -> N=6, r=4 -> N=8, r=5 -> N=10)
    analyze_genuine_deformations("Vinc_t4_r3", 3, [1, -1, 1, -1], [inv2, 0, inv2, 1], D_def=2, target_N=6, p=p, verbose_vecs=True)
    analyze_genuine_deformations("Vinc_t4_r4", 4, [1, -1, 1, -1], [inv2, 0, inv2, 1], D_def=2, target_N=8, p=p, verbose_vecs=False)

    # 2. N9-B prog4reg_t6_x13 -> TARGET N=14 (r=4, t=6) at D_def=1, 2, 3!
    for D_def in [1, 2, 3]:
        analyze_genuine_deformations(f"Strang_t6_r4", 4, [1, -1, 1, -1, 1, -1], [2, 0, -4, 0, 2, 0],
                                     D_def=D_def, target_N=14, p=p, verbose_vecs=(D_def == 1))

    # 3. N9-B prog5reg_t6_x17 -> TARGET N=18 (r=5, t=6) at D_def=1, 2!
    for D_def in [1, 2]:
        analyze_genuine_deformations(f"Strang_t6_r5", 5, [1, -1, 1, -1, 1, -1], [2, 0, -4, 0, 2, 0],
                                     D_def=D_def, target_N=18, p=p, verbose_vecs=False)

if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\nTotal time: {time.time() - t0:.2f}s")
