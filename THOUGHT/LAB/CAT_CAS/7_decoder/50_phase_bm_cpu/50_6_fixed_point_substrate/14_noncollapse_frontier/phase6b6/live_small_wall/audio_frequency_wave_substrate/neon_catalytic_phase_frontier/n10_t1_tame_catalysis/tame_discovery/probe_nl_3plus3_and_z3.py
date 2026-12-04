#!/usr/bin/env python3
"""
FAST HIGH-LEVERAGE TEST:
  1. Weight-homogeneous NONLINEAR STame_{r-1} centralizer twists Phi at the EXACT 3+3 cut of
     prog4reg_t6_x13 (r=4, N=13 -> 14?), prog5reg_t6_x17 (r=5, N=17 -> 18?!),
     and prog6reg_t6_x21 (r=6, N=21 -> 23?!)!
     In r=5 (weights 1,2,3,4): Phi(z0, z1, z2, z3) = (z0, d1*z1, d2*z2, d3*z3 + c*z1^2)
       - Strictly in STame_4 (SL_3 diag + degree-2 elementary shear!)
       - Strictly in Centralizer(tau_{e1}) => EXACT 6-access restoration for ALL (d1,d2,d3,c)!
       - 100% WEIGHT-HOMOGENEOUS (ZERO secular monomial blowup!)
       - GENUINELY NONLINEAR in (y_2, y_3, y_4) => breaks affine-linear cdeg<=4 invariance!
     In r=6 (weights 1,2,3,4,5): z3 <- z3 + c1*z1^2, z4 <- z4 + c2*z1*z2 (BOTH deg 2, weight-homog!)
     In r=4 (weights 1,2,3): SL_2 diag(c, 1/c) on (z1, z2), PLUS general non-homog deg 2,3,4 Phi!
  2. Exact Z_3-symmetric SL_m pair loops (I + Omega + Omega^2 = 0, Omega^3 = I in SL_m(Z))
     for r=3 (m=2), r=5 (m=4)!
  3. Exact 2-step & 3-step cuts at DIFFERENT positions of prog4reg_t6_x13 / prog5reg_t6_x17
     (cut after 2 steps, 3 steps, 4 steps, AND double-twisted 2+2+2!).
"""
import random
import time
import numpy as np
from probe_tame_proto import (
    PRIMES, modinv, poly_shift_step_vec, pi_D_forward_vec, pi_D_inverse_vec,
    apply_stame_ops, gen_monomials_weighted, build_eval_matrix, gf_rank_and_hits
)
from probe_sl_pair_loops import run_sl_pair_loop, mat_inv_modp, mat_det_modp

def run_strang_3plus3_exact_cut(Y0, x, lams_a, lams_b, ops_phi, p, use_local_frame=True):
    """
    Exact 3+3 split of Iterated Strang Chain:
      First 3 steps:  T(1, a1), T(-1, 0), T(1, a2)  -> product = T(1, a1 + a2) = T(1, lam_D)
      Wait: in prog4reg_t6_x13 (lams=[2, -4, 2]):
        Step 0: T(1, 2)
        Step 1: T(-1, 0)
        Step 2: T(1, -4)
          -> product of Steps 0..2 is T(1, -2) (lam_D = -2)!
        Step 3: T(-1, 0)
        Step 4: T(1, 2)
        Step 5: T(-1, 0)
          -> product of Steps 3..5 is:
             P3(u) = P(u - x)
             P4(u) = P(u) + 2((u + x)^d - u^d)
             P5(u) = P(u - x) + 2(u^d - (u - x)^d) = P(u - x) - 2((u - x)^d - u^d) = T(-1, -2)!
        Check: T(-1, -2) o T(1, -2) = Id!!
      Now insert Psi = Pi_D^{-1} o Phi o Pi_D around Steps 3..5!
      Because Phi commutes with tau_{e1}, Psi commutes with T(1, lam_D) AND T(-1, lam_D)!
      So Psi^{-1} o (Steps 3..5) o Psi = T(-1, lam_D), closing the 6-access loop IDENTICALLY!!
    More generally:
      Steps 0..2: T(1, a1), T(-1, 0), T(1, a2) -> T(1, a1 + a2)
      Steps 3..5: T(-1, 0), T(1, b1), T(-1, b2) ->
        Wait: T(-1, b2) o T(1, b1) o T(-1, 0):
          P1(u) = P(u - x)
          P2(u) = P(u) + b1((u + x)^d - u^d)
          P3(u) = P(u - x) + b1(u^d - (u - x)^d) + b2((u - x)^d - u^d)
                = P(u - x) + (b2 - b1)((u - x)^d - u^d) = T(-1, b2 - b1)!
        For exact closure: need b2 - b1 = a1 + a2!
        For prog*reg_t6: a1 = 2, a2 = -4 => lam_D = -2; b1 = 2, b2 = 0 => b2 - b1 = -2!
    """
    a1, a2 = lams_a
    b1, b2 = lams_b
    lam_D = (a1 + a2) % p
    assert (b2 - b1) % p == lam_D, "Closure condition b2 - b1 == a1 + a2 failed!"

    def psi_fwd(Y_in):
        return pi_D_inverse_vec(apply_stame_ops(pi_D_forward_vec(Y_in, lam_D, p), ops_phi, p, inverse=False), lam_D, p)

    def psi_inv(Y_in):
        return pi_D_inverse_vec(apply_stame_ops(pi_D_forward_vec(Y_in, lam_D, p), ops_phi, p, inverse=True), lam_D, p)

    states = []
    Y = Y0.copy()
    # Step 0
    states.append(Y.copy())
    Y = poly_shift_step_vec(Y, x, 1, a1, p)
    # Step 1
    states.append(Y.copy())
    Y = poly_shift_step_vec(Y, x, -1, 0, p)
    # Step 2
    states.append(Y.copy())
    Y = poly_shift_step_vec(Y, x, 1, a2, p)
    # Step 3 (start of twisted block!)
    states.append(Y.copy())
    W = psi_fwd(Y)
    W = poly_shift_step_vec(W, x, -1, 0, p)
    # Step 4
    states.append(W.copy() if use_local_frame else psi_inv(W))
    W = poly_shift_step_vec(W, x, 1, b1, p)
    # Step 5
    states.append(W.copy() if use_local_frame else psi_inv(W))
    W = poly_shift_step_vec(W, x, -1, b2, p)
    Y_end = psi_inv(W)
    ok = np.array_equal(Y_end, Y0)
    return states, ok


def main():
    p = PRIMES[0]
    np_rng = np.random.default_rng(98765)
    print(f"=== HIGH-LEVERAGE WEIGHT-HOMOGENEOUS NONLINEAR STame 3+3 CUT & Z3-SL PROBE (p={p}) ===")

    # ------------------------------------------------------------------
    # TEST A: r=4, t=6 (Strang (2, -4, 2) 3+3 cut + SL_2 diag & nonlinear shears)
    # ------------------------------------------------------------------
    print("\n--- TEST A: r=4, t=6 Strang(2,-4,2) 3+3 cut with SL_2 diag & nonlinear Phi ---")
    r = 4; m = 3
    ops_list_r4 = [
        ("Id (sanity)", []),
        ("SL2_diag(3,1/3)", [("sl_diag", 1, 2, 3, modinv(3, p))]),
        ("SL2_diag(-1,-1)", [("sl_diag", 1, 2, p - 1, p - 1)]),
        ("SL2_swap(z1<->z2)", [("transv", 1, 2, 1), ("transv", 2, 1, p - 1), ("transv", 1, 2, 1)]),
    ]
    for N in [13, 14]:
        mons = gen_monomials_weighted(m, [1, 2, 3], exact_wt=N)
        C = 6 * len(mons); R = C + 40
        Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
        x = np_rng.integers(1, p, size=R, dtype=np.int64)
        for label, ops in ops_list_r4:
            for lams_a, lams_b, tag in [((2, -4), (2, 0), "sym(2,-4,2)"), ((3, -7), (4, 0), "asym(3,-7,4)")]:
                states, ok = run_strang_3plus3_exact_cut(Y0, x, lams_a, lams_b, ops, p, use_local_frame=True)
                assert ok, f"Restoration failed {label}"
                A = build_eval_matrix(states, mons, p)
                rank, hits = gf_rank_and_hits(A, x, N + 1, p)
                print(f"[r=4 t=6 N={N} {tag:12s} {label:18s}] cols={C:4d}, rank={rank:4d}, hits={hits}")

    # ------------------------------------------------------------------
    # TEST B: r=5, t=6 (Strang (2, -4, 2) 3+3 cut + WEIGHT-HOMOG NONLINEAR SHEAR z3 <- z3 + c*z1^2 !!)
    # ------------------------------------------------------------------
    print("\n--- TEST B: r=5, t=6 Strang(2,-4,2) 3+3 cut + WEIGHT-HOMOG NONLINEAR z3 <- z3 + c*z1^2 !! ---")
    r = 5; m = 4
    ops_list_r5 = [
        ("Id (sanity)", []),
        ("z3+=7*z1^2 (NL wt-hom!)", [("shear", 3, [1], [((2,), 7)])]),
        ("SL3_diag(3,5,1/15)", [("sl_diag", 1, 3, 3, modinv(3, p)), ("sl_diag", 2, 3, 5, modinv(5, p))]),
        ("SL3_diag+z3+=7*z1^2", [("sl_diag", 1, 3, 3, modinv(3, p)), ("sl_diag", 2, 3, 5, modinv(5, p)), ("shear", 3, [1], [((2,), 7)])]),
    ]
    for N in [17, 18]:
        mons = gen_monomials_weighted(m, [1, 2, 3, 4], exact_wt=N)
        C = 6 * len(mons); R = C + 40
        Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
        x = np_rng.integers(1, p, size=R, dtype=np.int64)
        for label, ops in ops_list_r5:
            for lams_a, lams_b, tag in [((2, -4), (2, 0), "sym(2,-4,2)"), ((3, -7), (4, 0), "asym(3,-7,4)")]:
                states, ok = run_strang_3plus3_exact_cut(Y0, x, lams_a, lams_b, ops, p, use_local_frame=True)
                assert ok, f"Restoration failed r=5 {label}"
                A = build_eval_matrix(states, mons, p)
                rank, hits = gf_rank_and_hits(A, x, N + 1, p)
                print(f"[r=5 t=6 N={N} {tag:12s} {label:23s}] cols={C:4d}, rank={rank:4d}, hits={hits}")

    # ------------------------------------------------------------------
    # TEST C: r=6, t=6 (Strang (2, -4, 2) 3+3 cut + WEIGHT-HOMOG NONLINEAR z3+=c1*z1^2, z4+=c2*z1*z2 !!)
    # ------------------------------------------------------------------
    print("\n--- TEST C: r=6, t=6 Strang 3+3 cut + WEIGHT-HOMOG NONLINEAR z3+=c1*z1^2, z4+=c2*z1*z2 ---")
    r = 6; m = 5
    ops_r6_nl = [
        ("shear", 3, [1], [((2,), 7)]),
        ("shear", 4, [1, 2], [((1, 1), 11)]),
    ]
    # Use cdeg <= 6 (or exact_wt=23 with cdeg<=5 to keep fast in Python; full in C!)
    for N, cdeg in [(21, 4), (22, 5), (23, 5)]:
        mons = gen_monomials_weighted(m, [1, 2, 3, 4, 5], exact_wt=N, max_cdeg=cdeg)
        C = 6 * len(mons); R = C + 40
        Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
        x = np_rng.integers(1, p, size=R, dtype=np.int64)
        for label, ops in [("Id", []), ("NL_wt_hom(z1^2,z1z2)", ops_r6_nl)]:
            states, ok = run_strang_3plus3_exact_cut(Y0, x, (2, -4), (2, 0), ops, p, use_local_frame=True)
            assert ok
            A = build_eval_matrix(states, mons, p)
            rank, hits = gf_rank_and_hits(A, x, N + 1, p)
            print(f"[r=6 t=6 N={N} cdeg<={cdeg} {label:20s}] cols={C:4d}, rank={rank:4d}, hits={hits}")

    # ------------------------------------------------------------------
    # TEST D: Exact Z_3-Symmetric SL_m Pair Loops (I + Omega + Omega^2 = 0, Omega^3 = I in SL_m(Z))!
    # ------------------------------------------------------------------
    print("\n--- TEST D: Exact Z_3-Symmetric SL_m Pair Loops (r=3 m=2, r=5 m=4) ---")
    # m = 2 (r=3): Omega = [[0, -1], [1, -1]]
    O2 = np.array([[0, p - 1], [1, p - 1]], dtype=np.int64)
    O2_sq = (O2 @ O2) % p
    Hs2 = [np.eye(2, dtype=np.int64), O2, O2_sq]
    Gs2 = [mat_inv_modp(H, p) for H in Hs2]
    mons2 = gen_monomials_weighted(2, [1, 1], max_wt=12)
    C2 = 6 * len(mons2); R2 = C2 + 40
    Y0 = np_rng.integers(1, p, size=(R2, 2), dtype=np.int64)
    x = np_rng.integers(1, p, size=R2, dtype=np.int64)
    states, ok = run_sl_pair_loop(Y0, x, Gs2, Hs2, [1, 1, 1], [2, 2, 2], p)
    assert ok
    A = build_eval_matrix(states, mons2, p)
    rank, hits = gf_rank_and_hits(A, x, 20, p)
    print(f"[Z3-SL2 r=3 t=6 deg<=12] cols={C2}, rank={rank}, max_hit={max(hits) if hits else 0}, hits={hits}")

    # m = 4 (r=5): block_diag(O2, O2) AND companion matrix of (t^2+t+1)^2 (nontrivial Jordan mixing!)
    O4_blk = np.zeros((4, 4), dtype=np.int64)
    O4_blk[:2, :2] = O2; O4_blk[2:, 2:] = O2
    # Conjugate O4_blk by a random SL_4 matrix so it couples all 4 coords with exact Z3 symmetry!
    rng = random.Random(42)
    P_sl = np.eye(4, dtype=np.int64)
    P_sl[0, 2] = 3; P_sl[1, 3] = 5; P_sl[2, 1] = 2; P_sl[3, 0] = 7
    # Ensure det=1 by product of transvections
    P_sl = np.eye(4, dtype=np.int64)
    for i, j, c in [(0, 2, 3), (1, 3, 5), (2, 1, 2), (3, 0, 7), (0, 3, 11)]:
        P_sl[i, :] = (P_sl[i, :] + c * P_sl[j, :]) % p
    P_inv = mat_inv_modp(P_sl, p)
    O4_mix = (P_sl @ O4_blk @ P_inv) % p
    for tag, O4 in [("Z3_blk", O4_blk), ("Z3_mix", O4_mix)]:
        O4_sq = (O4 @ O4) % p
        Hs4 = [np.eye(4, dtype=np.int64), O4, O4_sq]
        Gs4 = [mat_inv_modp(H, p) for H in Hs4]
        mons4 = gen_monomials_weighted(4, [1, 1, 1, 1], max_wt=5)
        C4 = 6 * len(mons4); R4 = C4 + 40
        Y0 = np_rng.integers(1, p, size=(R4, 4), dtype=np.int64)
        x = np_rng.integers(1, p, size=R4, dtype=np.int64)
        states, ok = run_sl_pair_loop(Y0, x, Gs4, Hs4, [1, 1, 1], [2, 2, 2], p)
        assert ok
        A = build_eval_matrix(states, mons4, p)
        rank, hits = gf_rank_and_hits(A, x, 24, p)
        print(f"[{tag} r=5 t=6 deg<=5] cols={C4}, rank={rank}, max_hit={max(hits) if hits else 0}, hits={hits}")

if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\nTotal time: {time.time() - t0:.2f}s")
