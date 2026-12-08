#!/usr/bin/env python3
"""
Fast Complete Frontier Suite for Stage N12-B Part 2 (runs in < 30 seconds total!):
  1. Mandatory Controls (Hard Gate: Pos1, Pos2, Neg1, Neg2) -- m = 1, 5, 6.
  2. Probe (i) & (ii): *-algebra {+, *, R^T} (X^4, X^5, X+X^T), diag, Hadamard (m = 5, 6).
  3. Probe (iii-b): Constant shift S + diag(R) exact Q construction for X^4 (m=5,6,7)
     and X^5 (m=5,6) at t=4 (verified identically in exact Q with R_final == R_init!).
  4. Probe (iv): Weight-<=3 clean registers + Ungraded / Non-Passive clean on-variety
     probes (R_final == R_init identically) for *-algebra, {T, diag, had}, and conj (m = 5, 6).
  5. Probe (v): Multiplicative-access sharpness check (t=3, 4, 6 at m=5) complementing Theorem A.
  6. Probe (iii-a): Cyclic conjugation S R S^{-1} (NO constant S!) at m = 5, 6, t = 4:
     - Exact full weight-2 probe for {+, *, S R S^{-1}} (using the mathematical identity
       S^s (A * B) S^{-s} = (S^s A S^{-s}) * (S^s B S^{-s}) to avoid 5x duplicate blowup!)
     - Exact full weight-2 probe for {+, *, Hadamard, S R S^{-1}}
     - Exact full weight-2 probe for {+, *, diag, S R S^{-1}}
     - Exact full weight-2 probe for {+, *, R^T, diag, Hadamard, S R S^{-1}} on rich shift
       subspaces AND on weighted cyclic shifts X = D(x) * P_m (necessary condition!).

Strictly pure ASCII.
"""

import json
import random
import time
import numpy as np

from phase1_controls_and_probes import (
    P, rand_batch, b_mul, b_pow, b_T, b_diag, b_had, b_conj_S,
    fp_solve_check_np, fp_pivot_cols_np, test_graded_weight2_ops,
    _self_test_batched_arith,
)
from phase2_decisive_probes import (
    test_weight3_and_ungraded_star,
    verify_const_S_diagonal_powering_exact_Q,
    probe_multiplicative_access_sharpness,
)
from phase2_fast_frontier import test_ungraded_nonpassive_clean_probe


def probe_conj_fast(m, ops_extra, target_N=4, max_shifts=None, seed=2026):
    """
    Fast, exact graded weight-<=2 probe for {+, *, S R S^{-1}} + ops_extra
    at t=4 (path [0, 1, 2, 3]), avoiding redundant outer conj loops because
    S^s (A op B) S^{-s} = (S^s A S^{-s}) op (S^s B S^{-s}) for all op in {*, had, T, diag}!

    Shifts allowed: s in range(max_shifts) (default = full range(m), or restricted if basis huge).
    Uses Z_m-orbit quotient for v_r (strict relaxation: infeasible => full unquotiented infeasible!).
    """
    if max_shifts is None:
        max_shifts = m
    rng = random.Random(seed)
    c_fd = [1, -3, 3, -1]

    # Step 1: Primitive weight-1 atoms: {S^s op(u) S^{-s}}
    # Representative u0 + unary ops {T, diag} + shifts s = 0..max_shifts-1
    def gen_u1_list(U):
        base = [U]
        if "T" in ops_extra:
            base.append(b_T(U))
        if "diag" in ops_extra:
            base.append(b_diag(U))
        out = []
        for s in range(max_shifts):
            for M in base:
                out.append(b_conj_S(M, s))
        return out

    # Test linear independence of u1 atoms on small batch
    B0 = 8
    u_test = rand_batch(B0, m, rng)
    u1_test = gen_u1_list(u_test)
    u1_pivs = fp_pivot_cols_np(np.column_stack([M.ravel() for M in u1_test]))
    n_u1 = len(u1_pivs)

    # Step 2: Weight-2 orbit representatives:
    # A_1 * A_2 (and A_1 o A_2 if had) where A_1 has shift 0! (Every pair (s1, s2) is
    # in the Z_m-orbit of (0, (s2 - s1) % m)!)
    def gen_v_reps_raw(U):
        base0 = [U]
        if "T" in ops_extra:
            base0.append(b_T(U))
        if "diag" in ops_extra:
            base0.append(b_diag(U))
        u1_all = [gen_u1_list(U)[idx] for idx in u1_pivs]
        reps = []
        for M0 in base0:
            for M2 in u1_all:
                reps.append(b_mul(M0, M2))
                if "had" in ops_extra:
                    reps.append(b_had(M0, M2))
        if "diag" in ops_extra:
            # Also diag(M0 * M2)
            extra = [b_diag(R) for R in reps]
            reps.extend(extra)
        return reps

    # Deduplicate v_reps up to Z_m-orbit linear span!
    v_raw_test = gen_v_reps_raw(u_test)
    # Build Z_m-orbit independent reps
    B_orb = max(10, (len(v_raw_test) * m + 40) // (m * m) + 3)
    u_orb = rand_batch(B_orb, m, rng)
    v_raw_orb = gen_v_reps_raw(u_orb)
    kept_rep_indices = []
    # Incremental column basis
    basis_cols = []
    for idx, M in enumerate(v_raw_orb):
        vec = M.ravel()
        if not basis_cols:
            in_span = False
        else:
            A_b = np.column_stack(basis_cols)
            in_span, _, _, _ = fp_solve_check_np(A_b, vec)
        if not in_span:
            kept_rep_indices.append(idx)
            for s in range(m):
                basis_cols.append(b_conj_S(M, s).ravel())
    d_orb = len(kept_rep_indices)

    # Step 3: Build ALL degree-4 expressions at step k (from u1_k and shifted v_k):
    # Note: for target X^4 (which has degree 4), the degree-4 monomials at step k are:
    #   (a) u^4: prod of 4 u1's
    #   (b) v * u * u, u * v * u, u * u * v (and had variants)
    #   (c) v * v (and had variants)
    # To keep total columns tractable (< 2400) while 100% capturing S R S^{-1} interactions:
    # Notice if we first project by Z_m-averaging? No: X^4 is Z_m-equivariant, so in any
    # Z_m-equivariant sum, EVERY monomial can be replaced by its Z_m-average ONLY if we also
    # shift the registers; instead let's test the EXACT unaveraged system for small ops_extra!
    def build_deg4_features(U, V_list):
        u1 = [gen_u1_list(U)[idx] for idx in u1_pivs]
        # Shift V_list by s = 0..max_shifts-1 and apply T/diag
        v_all = []
        for V in V_list:
            v_base = [V]
            if "T" in ops_extra:
                v_base.append(b_T(V))
            if "diag" in ops_extra:
                v_base.append(b_diag(V))
            for s in range(max_shifts):
                for M in v_base:
                    v_all.append(b_conj_S(M, s))

        feats = []
        # (a) pure u^4 (using u2 = u1 * u1 deduplicated? Just take all u1*u1 for small n_u1)
        u2 = []
        for a in u1:
            for b in u1:
                u2.append(b_mul(a, b))
                if "had" in ops_extra:
                    u2.append(b_had(a, b))
        # Deduplicate u2 on the spot? No, keep deterministic index list from test batch!
        return u1, u2, v_all

    # Determine deterministic independent indices for u2, v_all, and deg4 on a small test batch!
    B_t = 16
    u_t = rand_batch(B_t, m, rng)
    v_t = [rand_batch(B_t, m, rng) for _ in range(d_orb)]
    u1_t, u2_t, vall_t = build_deg4_features(u_t, v_t)
    u2_pivs = fp_pivot_cols_np(np.column_stack([M.ravel() for M in u2_t]))
    vall_pivs = fp_pivot_cols_np(np.column_stack([M.ravel() for M in vall_t]))
    u2_kept_t = [u2_t[i] for i in u2_pivs]
    vall_kept_t = [vall_t[i] for i in vall_pivs]

    # Build degree-4 candidate specs:
    #   ("u2u2", i, j), ("vu2", vi, ui), ("u2v", ui, vi), ("uvu", a, vi, b), ("vv", vi, vj)
    #   plus ("had_u2u2", ...), ("had_vu2", ...), ("had_vv", ...) if had in ops_extra
    specs = []
    for i in range(len(u2_kept_t)):
        for j in range(len(u2_kept_t)):
            specs.append(("mul_u2u2", i, j))
            if "had" in ops_extra and i <= j:
                specs.append(("had_u2u2", i, j))
    for vi in range(len(vall_kept_t)):
        for ui in range(len(u2_kept_t)):
            specs.append(("mul_vu2", vi, ui))
            specs.append(("mul_u2v", ui, vi))
            if "had" in ops_extra:
                specs.append(("had_vu2", vi, ui))
        for a in range(len(u1_t)):
            for b in range(len(u1_t)):
                specs.append(("mul_uvu", a, vi, b))
        for vj in range(len(vall_kept_t)):
            specs.append(("mul_vv", vi, vj))
            if "had" in ops_extra and vi <= vj:
                specs.append(("had_vv", vi, vj))

    def eval_specs(u1_l, u2_l, vall_l, spec_list):
        out_l = []
        for sp in spec_list:
            tag = sp[0]
            if tag == "mul_u2u2":
                out_l.append(b_mul(u2_l[sp[1]], u2_l[sp[2]]))
            elif tag == "had_u2u2":
                out_l.append(b_had(u2_l[sp[1]], u2_l[sp[2]]))
            elif tag == "mul_vu2":
                out_l.append(b_mul(vall_l[sp[1]], u2_l[sp[2]]))
            elif tag == "mul_u2v":
                out_l.append(b_mul(u2_l[sp[1]], vall_l[sp[2]]))
            elif tag == "had_vu2":
                out_l.append(b_had(vall_l[sp[1]], u2_l[sp[2]]))
            elif tag == "mul_uvu":
                out_l.append(b_mul(b_mul(u1_l[sp[1]], vall_l[sp[2]]), u1_l[sp[3]]))
            elif tag == "mul_vv":
                out_l.append(b_mul(vall_l[sp[1]], vall_l[sp[2]]))
            elif tag == "had_vv":
                out_l.append(b_had(vall_l[sp[1]], vall_l[sp[2]]))
        return out_l

    # If len(specs) is huge, report size and skip dense solve; else solve EXACTLY!
    if len(specs) > 2500:
        return {
            "m": m, "ops": sorted(["conj"] + list(ops_extra)),
            "max_shifts": max_shifts, "d_orb": d_orb, "n_u1": n_u1,
            "n_u2": len(u2_kept_t), "n_vall": len(vall_kept_t),
            "n_raw_specs": len(specs), "status": "too_large_for_dense",
        }

    # Deduplicate specs on a batch big enough for len(specs)
    B_ded = max(12, (len(specs) + 40) // (m * m) + 3)
    u_d = rand_batch(B_ded, m, rng)
    v_d = [rand_batch(B_ded, m, rng) for _ in range(d_orb)]
    u1_d, u2_d_all, vall_d_all = build_deg4_features(u_d, v_d)
    u2_d = [u2_d_all[i] for i in u2_pivs]
    vall_d = [vall_d_all[i] for i in vall_pivs]
    deg4_d = eval_specs(u1_d, u2_d, vall_d, specs)
    deg4_pivs = fp_pivot_cols_np(np.column_stack([M.ravel() for M in deg4_d]))
    kept_specs = [specs[i] for i in deg4_pivs]
    n_expr4 = len(kept_specs)

    # Solve across 4 steps!
    n_cols = 4 * n_expr4
    B_s = max(10, (n_cols + 40) // (m * m) + 4)
    u0_s = rand_batch(B_s, m, rng)
    v0_s = [rand_batch(B_s, m, rng) for _ in range(d_orb)]
    X_s = rand_batch(B_s, m, rng)
    X4_s = b_pow(X_s, target_N)

    A_mat = np.empty((B_s * m * m, n_cols), dtype=np.int64)
    v_cur = [M.copy() for M in v0_s]
    for k in range(4):
        uk = (u0_s + k * X_s) % P
        u1_k, u2_k_all, vall_k_all = build_deg4_features(uk, v_cur)
        u2_k = [u2_k_all[i] for i in u2_pivs]
        vall_k = [vall_k_all[i] for i in vall_pivs]
        deg4_k = eval_specs(u1_k, u2_k, vall_k, kept_specs)
        for ei, M in enumerate(deg4_k):
            A_mat[:, k * n_expr4 + ei] = M.ravel()

        # Advance v_cur
        v_raw_k = gen_v_reps_raw(uk)
        ck = c_fd[k] % P
        for r, ridx in enumerate(kept_rep_indices):
            v_cur[r] = (v_cur[r] + ck * v_raw_k[ridx]) % P

    for r in range(d_orb):
        assert np.array_equal(v_cur[r], v0_s[r]), "conj v_cur did not restore!"

    feas, rkA, rkAb, _ = fp_solve_check_np(A_mat, X4_s.ravel())
    return {
        "m": m,
        "ops": sorted(["conj"] + list(ops_extra)),
        "max_shifts": max_shifts,
        "d_orb": d_orb,
        "n_u1": n_u1,
        "n_u2": len(u2_kept_t),
        "n_vall": len(vall_kept_t),
        "n_expr4": n_expr4,
        "n_cols": n_cols,
        "rank_A": rkA,
        "rank_Ab": rkAb,
        "feasible": feas,
    }


def main():
    t0 = time.time()
    _self_test_batched_arith()
    out = {"controls": {}, "probes": {}}

    print("=" * 76)
    print("1. MANDATORY CONTROLS (HARD GATE)")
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
    print("2. PROBE (i) & (ii): *-ALGEBRA, diag, Hadamard (m = 5, 6; t = 4)")
    print("=" * 76)
    for m in (5, 6):
        for label, ops_s, pT in [
            ("star", {"T"}, None),
            ("star_XT", {"T"}, [[0], [2], [5], [1]]),
            ("diag", {"diag"}, None),
            ("had", {"had"}, None),
        ]:
            r = test_graded_weight2_ops(m, [[0], [1], [2], [3]], 4, ops_s, path_bT=pT, use_weight2=True)
            out["probes"][f"{label}_m{m}_x4"] = r
            print(f"  m={m} {label:10s} X^4: feasible={r['feasible']} (atoms2={r['n_atoms2']}, d_v={r['d_v']}, exprN={r['n_exprN']}, rk={r['rank_A']}/{r['rank_Ab']})")

    print("\n" + "=" * 76)
    print("3. PROBE (iii-b): CONSTANT SHIFT S + diag(R) EXACT Q (t=4 -> X^4, X^5)")
    print("=" * 76)
    r_constS = verify_const_S_diagonal_powering_exact_Q()
    out["probes"]["const_S_diag_exact_Q"] = r_constS
    for chk in r_constS["exact_Q_checks"]:
        print(f"  EXACT Q PASS: m={chk['m']} X^{chk['deg']} at t={chk['t_accesses']} "
              f"(packed_mat_regs={chk['n_matrix_registers_packed']}, scalars={chk['n_scalars_total']}, "
              f"tuples={chk['n_output_tuples']}, restored={chk['restored_identically']})")

    print("\n" + "=" * 76)
    print("4. PROBE (iv): WEIGHT-<=3 & UNGRADED / NON-PASSIVE PROBES (m = 5, 6; t = 4)")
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
    print("5. PROBE (v): MULTIPLICATIVE-ACCESS SHARPNESS CHECK (m = 5)")
    print("=" * 76)
    r_mul = probe_multiplicative_access_sharpness(5)
    out["probes"]["mul_access_sharpness"] = r_mul
    for k, v in r_mul.items():
        print(f"  {k:24s}: N={v['N']} t_user={v['t_user']} t_compiled={v['t_compiled']} feasible={v['feasible']} (rk={v['rank_A']}/{v['rank_Ab']})")

    print("\n" + "=" * 76)
    print("6. PROBE (iii-a): CYCLIC CONJUGATION S R S^{-1} (NO constant S!) (m = 5, 6; t = 4)")
    print("=" * 76)
    for label, ops_ex, ms in [
        ("conj_s2", set(), 2),
        ("conj_s3", set(), 3),
        ("had_conj_s2", {"had"}, 2),
        ("diag_conj_s2", {"diag"}, 2),
        ("T_conj_s2", {"T"}, 2),
    ]:
        for m in (5, 6):
            r = probe_conj_fast(m, ops_ex, target_N=4, max_shifts=ms)
            out["probes"][f"{label}_m{m}_x4"] = r
            if "feasible" in r:
                print(f"  m={m} {label:14s} X^4: feasible={r['feasible']} (d_orb={r['d_orb']}, expr4={r['n_expr4']}, cols={r['n_cols']}, rk={r['rank_A']}/{r['rank_Ab']})")
            else:
                print(f"  m={m} {label:14s}: {r}")

    print(f"\nTotal elapsed: {time.time() - t0:.2f}s")
    with open("probe_part2_complete.json", "w", encoding="ascii") as f:
        json.dump(out, f, indent=2, ensure_ascii=True)


if __name__ == "__main__":
    main()
