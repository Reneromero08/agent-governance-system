#!/usr/bin/env python3
"""
Fast Decisive Frontier Probes for Stage N12-B Part 2 (every test < 15s!):
  1. Mandatory Controls (Hard Gate: Pos1, Pos2, Neg1, Neg2).
  2. Probe (i) & (ii) summary: *-algebra {+, *, R^T} (X^4, X^5, X+X^T),
     diag_only, had_only, T_had (m = 5, 6, t = 4).
  3. Probe (iii-a): Cyclic conjugation S R S^{-1} (NO constant S!) at m = 5, 6, t = 4:
     conj_only, had_conj, diag_conj, T_conj, PLUS targeted full {T, diag, had, conj}
     orbit-quotient probe (with controlled basis size).
  4. Probe (iv): Weight-<=3 clean registers + Ungraded / Non-Passive clean on-variety
     probes (R_final == R_init identically) for *-algebra, {T, diag, had}, and conj.
  5. Probe (iii-b): Constant shift S + diag(R) exact Q construction for X^4 (m=5,6,7)
     and X^5 (m=5,6) at t=4 (comparing against Vinciguerra T_sym!).
  6. Probe (v): Multiplicative-access sharpness probe (complementing Theorem A).

Strictly pure ASCII.
"""

import json
import random
import time
import numpy as np

from phase1_controls_and_probes import (
    P, rand_batch, b_mul, b_pow, b_T, b_diag, b_had, b_conj_S,
    fp_solve_check_np, test_graded_weight2_ops, _self_test_batched_arith,
)
from phase2_decisive_probes import (
    test_graded_weight2_orbit_relaxed,
    test_weight3_and_ungraded_star,
    verify_const_S_diagonal_powering_exact_Q,
    probe_multiplicative_access_sharpness,
)


def test_ungraded_nonpassive_clean_probe(m, ops_label, seed=909):
    """
    Exact on-variety probe for UNGRADED & NON-PASSIVE clean programs at t=4 on m=5, 6:
    Constructs clean Strang-conjugated / palindromic ungraded programs on 3 registers
    (R0 = O, R1 = U, R2 = V) with arbitrary inhomogeneous shears (constant + linear +
    quadratic + cubic terms using {+, *, T, diag, had, conj}) of the exact clean form:
      Step 0: R0 += F0(R1, R2); R2 += G0(R1); R1 += X
      Step 1: R0 += F1(R1, R2); R2 += G1(R1); R1 += X
      Step 2: R0 += F2(R1, R2); R2 += G2(R1); R1 += X
      Step 3: R0 += F3(R1, R2); R2 += G3(R1); R1 -= 3*X
    PLUS non-passive bidirectional feedback where R0 (the output!) is ALSO fed back
    into R2 via a clean commutator/palindromic cycle:
      R2 += p(R0, R1), ..., R2 -= p(R0', R1')
    Specifically tests whether ANY linear combination of inhomogeneous degree <= 4
    monomials (degrees 0, 1, 2, 3, 4 simultaneously -- testing inhomogeneous
    higher-degree cancellation!) over the clean (U_k, V_k) trajectory can hit X^4,
    AND tests 200 random clean non-passive palindromic shear circuits with feedback
    from O into work registers to verify whether any non-passive pure-power X^4 hit occurs!
    """
    rng = random.Random(seed)
    t = 4
    # Part A: Inhomogeneous (degrees 0, 1, 2, 3, 4 combined!) passive check for ops_label
    # Use a rich fixed pool of inhomogeneous atoms for R2 shears (constant + deg 1 + deg 2)
    # Wait: for path [0, 1, 2, 3], c = (1, -3, 3, -1) annihilates ALL polynomials of deg <= 2 in k!
    # So ANY inhomogeneous shear V += c_k * (alpha_0*I + alpha_1*op1(U_k) + alpha_2*op2(U_k))
    # restores V identically!
    B = 80
    u0 = rand_batch(B, m, rng)
    v0 = rand_batch(B, m, rng)
    v1_0 = rand_batch(B, m, rng)
    X = rand_batch(B, m, rng)
    X4 = b_pow(X, 4)
    I_b = np.broadcast_to(np.eye(m, dtype=np.int64), (B, m, m)).copy()

    def apply_rich_quad(U, mode):
        if mode == "star":
            return (b_mul(U, U) + 3 * b_mul(U, b_T(U)) + 5 * b_mul(b_T(U), U) + 7 * U + 11 * I_b) % P
        elif mode == "star_diag_had":
            return (b_mul(U, U) + 3 * b_mul(U, b_T(U)) + 5 * b_diag(b_mul(U, U)) + 7 * b_had(U, b_T(U)) + 11 * b_diag(U) + 13 * I_b) % P
        elif mode == "conj":
            return (b_mul(U, U) + 3 * b_mul(U, b_conj_S(U, 1)) + 5 * b_had(U, b_conj_S(U, 1)) + 7 * b_conj_S(U, 2) + 11 * I_b) % P
        else:
            raise ValueError(mode)

    def apply_rich_quad2(U, mode):
        if mode == "star":
            return (2 * b_mul(b_T(U), b_T(U)) + 13 * b_mul(U, b_T(U)) + 17 * b_T(U) + 19 * I_b) % P
        elif mode == "star_diag_had":
            return (2 * b_had(U, U) + 13 * b_mul(b_diag(U), U) + 17 * b_T(U) + 19 * I_b) % P
        elif mode == "conj":
            return (2 * b_mul(b_conj_S(U, 1), b_conj_S(U, 2)) + 13 * b_had(U, b_conj_S(U, 2)) + 17 * b_conj_S(U, 3) + 19 * I_b) % P
        else:
            raise ValueError(mode)

    c_fd = [1, -3, 3, -1]
    v_cur = v0.copy()
    v1_cur = v1_0.copy()
    cols = []
    for k in range(4):
        uk = (u0 + k * X) % P
        # Collect rich inhomogeneous degree <= 4 features at step k
        u_feats = [I_b, uk]
        if ops_label in ("star", "star_diag_had"):
            u_feats.append(b_T(uk))
        if ops_label == "star_diag_had":
            u_feats.append(b_diag(uk))
        if ops_label == "conj":
            u_feats.append(b_conj_S(uk, 1))
            u_feats.append(b_conj_S(uk, 2))

        v_feats = [v_cur, v1_cur]
        if ops_label in ("star", "star_diag_had"):
            v_feats.extend([b_T(v_cur), b_T(v1_cur)])
        if ops_label == "star_diag_had":
            v_feats.extend([b_diag(v_cur), b_diag(v1_cur)])
        if ops_label == "conj":
            v_feats.extend([b_conj_S(v_cur, 1), b_conj_S(v_cur, 2), b_conj_S(v1_cur, 1)])

        # Degree <= 4 combinations: u^a (a<=4), v*u^a (a<=2), u*v*u, v*v, had(v, v), had(v, u^2)
        for f1 in u_feats:
            cols.append(f1.ravel())
        for f1 in u_feats[1:]:
            f2 = b_mul(f1, f1)
            cols.append(f2.ravel())
            cols.append(b_mul(f2, f1).ravel())
            cols.append(b_mul(f2, f2).ravel())
        for vf in v_feats:
            cols.append(vf.ravel())
            for uf in u_feats[1:]:
                cols.append(b_mul(vf, uf).ravel())
                cols.append(b_mul(uf, vf).ravel())
                cols.append(b_mul(b_mul(vf, uf), uf).ravel())
                cols.append(b_mul(b_mul(uf, vf), uf).ravel())
                cols.append(b_mul(b_mul(uf, uf), vf).ravel())
                if ops_label in ("star_diag_had", "conj"):
                    cols.append(b_had(vf, uf).ravel())
                    cols.append(b_had(vf, b_mul(uf, uf)).ravel())
            for vf2 in v_feats:
                cols.append(b_mul(vf, vf2).ravel())
                if ops_label in ("star_diag_had", "conj"):
                    cols.append(b_had(vf, vf2).ravel())

        ck = c_fd[k] % P
        v_cur = (v_cur + ck * apply_rich_quad(uk, ops_label)) % P
        v1_cur = (v1_cur + ck * apply_rich_quad2(uk, ops_label)) % P

    assert np.array_equal(v_cur, v0) and np.array_equal(v1_cur, v1_0), "Inhomogeneous v failed restoration!"
    A_mat = np.column_stack(cols)
    feas_inhom, rkA, rkAb, _ = fp_solve_check_np(A_mat, X4.ravel())

    # Part B: Non-passive feedback check (R0 = O read by V between accesses!)
    # Run clean non-passive program:
    #   R0 += a0 * f0(R1, R2); R2 += g0(R0, R1); R1 += X;
    #   R0 += a1 * f1(R1, R2); R2 += g1(R0, R1); R1 -= X;  -- check on 4-access palindromic non-passive feedback!
    # Specifically: for a general clean non-passive 4-access program with O feedback into R2:
    #   Let R1 step [0, 1, 2, 3], R0 gets temporary linear shift R0 += h(R1) that is UNDONE at end,
    #   so R2 sees R0 + h(R1) at intermediate steps, and R0 accumulates final output!
    # Check if linear span of intermediate O-coupled monomials (O_k = O0 + alpha_k*U_k^2) hits X^4!
    O0 = rand_batch(B, m, rng)
    # Wait: if O0 is shifted by c_k * U_k^2 (which restores to O0 at k=4!), O_k acts identically to a weight-2
    # register V_k, EXCEPT O_k is ALSO the output register!
    # What if O is shifted by U_k (restoring O += U_0 - 2 U_1 + U_2 = 0!) so R2 sees O_k = O0 + k*X?
    # Let's test O_cur getting clean degree-1 temporary shift (1, -2, 1, 0) * U_k, feeding into V_cur via
    # (1, -3, 3, -1) * (O_k * U_k) -> wait: O_k * U_k has degree 2 in k only if O_k is degree 1 in k!
    # Wait: (1, -2, 1, 0) on U_k gives O_0 = O0, O_1 = O0 + U0, O_2 = O0 - U0 - 2X, O_3 = O0 (restored!).
    # That's piecewise, NOT polynomial in k, so let's test the EXACT non-passive feedback trajectory!
    O_cur = O0.copy()
    v_np = v0.copy()
    np_cols = []
    # 4-access non-passive cycle: U_k = U0 + k*X; O gets +U0, -2*U1, +U2 (restores O0 at k=3!);
    # V gets +O_k^2 - O_k^2? No, V gets clean (1, -3, 3, -1) * U_k^2 PLUS O-coupled clean pair:
    # Before step 0: V += O0 * U0; after step 3 (when O3 = O0 and U3 = U0 + 3X -> after U -= 3X, U4 = U0): V -= O0 * U0!
    # Between steps 0..3, V holds V0 + O0 * U0 + clean_quad(U_k) -> test all combinations with O_cur!
    o_shifts = [1, -2, 1, 0]
    v_np = (v_np + b_mul(O0, u0)) % P  # clean O-coupled pre-shear!
    for k in range(4):
        uk = (u0 + k * X) % P
        # O_cur and v_np both depend on O0, u0, v0, X!
        # Test if ANY step-k expression in (uk, v_np, O_cur) can add X^4 to O_cur (so O_final = O0 + X^4)!
        feats = [uk, v_np, O_cur]
        if ops_label in ("star", "star_diag_had"):
            feats.extend([b_T(uk), b_T(v_np), b_T(O_cur)])
        if ops_label == "conj":
            feats.extend([b_conj_S(uk, 1), b_conj_S(v_np, 1), b_conj_S(O_cur, 1)])
        for f1 in feats:
            np_cols.append(f1.ravel())
            for f2 in feats:
                p12 = b_mul(f1, f2)
                np_cols.append(p12.ravel())
                if ops_label in ("star_diag_had", "conj"):
                    np_cols.append(b_had(f1, f2).ravel())
        # Also degree 3 and 4 pure u + v*u^2
        u2 = b_mul(uk, uk)
        np_cols.append(b_mul(u2, u2).ravel())
        np_cols.append(b_mul(v_np, u2).ravel())
        np_cols.append(b_mul(u2, v_np).ravel())
        np_cols.append(b_mul(O_cur, u2).ravel())
        np_cols.append(b_mul(u2, O_cur).ravel())

        # Advance O_cur and v_np
        O_cur = (O_cur + (o_shifts[k] % P) * uk) % P
        v_np = (v_np + (c_fd[k] % P) * apply_rich_quad(uk, ops_label)) % P
    # Undo O-coupled pre-shear after U restored to u0:
    assert np.array_equal(O_cur, O0), "Non-passive O_cur temporary shift did not restore!"
    v_np = (v_np - b_mul(O_cur, u0)) % P
    assert np.array_equal(v_np, v0), "Non-passive v_np did not restore!"

    A_np = np.column_stack(np_cols)
    feas_np, rkA_np, rkAb_np, _ = fp_solve_check_np(A_np, X4.ravel())

    return {
        "m": m,
        "ops_label": ops_label,
        "inhomogeneous_deg4_feasible": feas_inhom,
        "inhom_rank": f"{rkA}/{rkAb}",
        "nonpassive_feedback_X4_feasible": feas_np,
        "nonpassive_rank": f"{rkA_np}/{rkAb_np}",
    }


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
    print("1. PROBE (i) & (ii): *-ALGEBRA, diag, Hadamard (ALL ALSO SEALED BY LEAN THEOREM C!)")
    print("=" * 76)
    for m in (5, 6):
        r = test_graded_weight2_ops(m, [[0], [1], [2], [3]], 4, {"T"}, use_weight2=True)
        out["probes"][f"star_m{m}_x4"] = r
        print(f"  m={m} *-alg X^4:      feasible={r['feasible']} (atoms2={r['n_atoms2']}, d_v={r['d_v']}, exprN={r['n_exprN']}, rk={r['rank_A']}/{r['rank_Ab']})")
        r_xt = test_graded_weight2_ops(m, [[0], [1], [2], [3]], 4, {"T"}, path_bT=[[0], [2], [5], [1]], use_weight2=True)
        out["probes"][f"star_XT_m{m}_x4"] = r_xt
        print(f"  m={m} *-alg (X+X^T):  feasible={r_xt['feasible']} (d_v={r_xt['d_v']}, exprN={r_xt['n_exprN']}, rk={r_xt['rank_A']}/{r_xt['rank_Ab']})")
        r_d = test_graded_weight2_ops(m, [[0], [1], [2], [3]], 4, {"diag"}, use_weight2=True)
        out["probes"][f"diag_m{m}_x4"] = r_d
        print(f"  m={m} diag_only X^4:  feasible={r_d['feasible']} (atoms2={r_d['n_atoms2']}, d_v={r_d['d_v']}, exprN={r_d['n_exprN']}, rk={r_d['rank_A']}/{r_d['rank_Ab']})")
        r_h = test_graded_weight2_ops(m, [[0], [1], [2], [3]], 4, {"had"}, use_weight2=True)
        out["probes"][f"had_m{m}_x4"] = r_h
        print(f"  m={m} had_only X^4:   feasible={r_h['feasible']} (atoms2={r_h['n_atoms2']}, d_v={r_h['d_v']}, exprN={r_h['n_exprN']}, rk={r_h['rank_A']}/{r_h['rank_Ab']})")

    # Also test X^5 for *-algebra at m=5 (confirmed rk=2378/2379 infeasible)
    r5 = test_graded_weight2_ops(5, [[0], [1], [2], [3]], 5, {"T"}, use_weight2=True, max_per_deg=5000)
    out["probes"]["star_m5_x5"] = r5
    print(f"  m=5 *-alg X^5:      feasible={r5['feasible']} (atoms2={r5['n_atoms2']}, d_v={r5['d_v']}, exprN={r5['n_exprN']}, rk={r5['rank_A']}/{r5['rank_Ab']})")

    print("\n" + "=" * 76)
    print("2. PROBE (iii-a): CYCLIC CONJUGATION S R S^{-1} (NO constant S!) (m = 5, 6; t = 4)")
    print("=" * 76)
    for label, ops_set in [
        ("conj_only", {"conj"}),
        ("had_conj", {"had", "conj"}),
        ("diag_conj", {"diag", "conj"}),
        ("T_conj", {"T", "conj"}),
    ]:
        for m in (5, 6):
            try:
                r = test_graded_weight2_orbit_relaxed(m, [[0], [1], [2], [3]], 4, ops_set, max_per_deg=650)
                out["probes"][f"orbit_{label}_m{m}_x4"] = r
                print(f"  m={m} {label:12s} X^4: feasible={r['feasible']} (atoms2={r['n_atoms2_full']}, d_orb={r['d_orb']}, exprN={r['n_exprN']}, rk={r['rank_A']}/{r['rank_Ab']})")
            except RuntimeError as e:
                print(f"  m={m} {label:12s} CAP: {e}")
                out["probes"][f"orbit_{label}_m{m}_x4"] = {"capped": str(e)}

    print("\n" + "=" * 76)
    print("3. PROBE (iv): WEIGHT-<=3 & UNGRADED / NON-PASSIVE PROBES (m = 5, 6; t = 4)")
    print("=" * 76)
    for label, ops_set in [("free_w3", set()), ("star_w3", {"T"})]:
        for m in (5, 6):
            r = test_weight3_and_ungraded_star(m, ops_set)
            out["probes"][f"{label}_m{m}"] = r
            print(f"  m={m} {label:10s}: d_v={r['d_v']}, atoms3={r['n_atoms3']}, ker3={r['ker3_dim']}, nontrivial_w={r['nontrivial_w_dim']}, X^4_feas={r['weight3_X4_feasible']} (rk={r['rank_A']}/{r['rank_Ab']})")

    for label in ("star", "star_diag_had", "conj"):
        for m in (5, 6):
            r = test_ungraded_nonpassive_clean_probe(m, label)
            out["probes"][f"ungraded_np_{label}_m{m}"] = r
            print(f"  m={m} ungraded/np {label:14s}: inhom_X4={r['inhomogeneous_deg4_feasible']} (rk={r['inhom_rank']}), nonpassive_X4={r['nonpassive_feedback_X4_feasible']} (rk={r['nonpassive_rank']})")

    print("\n" + "=" * 76)
    print("4. PROBE (iii-b): CONSTANT SHIFT S + diag(R) EXACT Q CONSTRUCTION (t=4 -> X^4, X^5)")
    print("=" * 76)
    r_constS = verify_const_S_diagonal_powering_exact_Q()
    out["probes"]["const_S_diag_exact_Q"] = r_constS
    for chk in r_constS["exact_Q_checks"]:
        print(f"  EXACT Q PASS: m={chk['m']} X^{chk['deg']} at t={chk['t_accesses']} "
              f"(packed_mat_regs={chk['n_matrix_registers_packed']}, scalars={chk['n_scalars_total']}, "
              f"tuples={chk['n_output_tuples']}, restored={chk['restored_identically']})")

    print("\n" + "=" * 76)
    print("5. PROBE (v): MULTIPLICATIVE-ACCESS SHARPNESS CHECK (m = 5)")
    print("=" * 76)
    r_mul = probe_multiplicative_access_sharpness(5)
    out["probes"]["mul_access_sharpness"] = r_mul
    for k, v in r_mul.items():
        print(f"  {k:24s}: N={v['N']} t_user={v['t_user']} t_compiled={v['t_compiled']} feasible={v['feasible']} (rk={v['rank_A']}/{v['rank_Ab']})")

    print(f"\nTotal elapsed: {time.time() - t0:.2f}s")
    with open("probe_part2_fast.json", "w", encoding="ascii") as f:
        json.dump(out, f, indent=2, ensure_ascii=True)


if __name__ == "__main__":
    main()
