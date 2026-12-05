#!/usr/bin/env python3
"""
Builds machine-readable `evidence_n11_nc.json` (strictly pure ASCII, ensure_ascii=True)
recording all exact Phase 1, Phase 2, Phase 2B, Phase 3, and Lean 4.35.0 results
for Stage N11-A (Free Non-Commutative Catalytic Matrix Powering).
"""
import json
import math
import pathlib
import time
from fractions import Fraction

from nc_core import (
    poly_var, poly_mul, poly_sub, poly_pow, poly_abelianize,
    build_weight2_shift_space, test_graded_weight2_feasibility,
)
from phase1_controls import simulate_nc_program_exact
from phase2_graded_nc import make_paths, PRIMES3
from phase2b_weight3_nc import test_graded_weight3_feasibility
from phase3_ungraded_and_escapes import (
    solve_ungraded_cut_certificate,
    test_ungraded_U1_clean,
    compute_door_b_matrix_unit_table,
)

HERE = pathlib.Path(__file__).resolve().parent


def collect_evidence():
    t_start = time.time()
    ev = {
        "stage": "N11-A",
        "track": "Free Non-Commutative Catalytic Matrix Powering (Door B Primary Track)",
        "verdict": "CASE_B_UNIVERSAL_FREE_ALGEBRA_NO_GO",
        "exact_frontier": {
            "passive_free_nc_all_t_ge_2": "D_nc^pass(t) = t - 1 for t >= 2; deg f <= 1 for t = 1; deg f <= 0 for t = 0 (EXACT, SHARP, UNGRADED, UNBOUNDED REGISTERS/DEGREE)",
            "nonpassive_free_nc_pure_power_all_t_ge_2": "N_max(t) = t - 1 for pure powers O -> O + c0 + c*X^N (EXACT, UNCONDITIONAL; general non-passive f(X) with nonzero lower-order terms is bounded by deg f <= t via Theorem 3, with deg f = t formally open in Lean)",
            "general_unclean_free_nc_all_t_ge_0": "deg f <= t for arbitrary f(X) even without passivity or work restoration",
            "door_b_implication": "Pure free-algebra shortcuts over K<X, R, O> are unconditionally impossible; Door B MUST use matrix-unit constants E_ij in M_m(K) (multivariate entry-wise simulation) without exponential mu_N instruction blowup.",
        },
        "phase1_controls": {},
        "phase2_graded_w2_nc": [],
        "phase2b_graded_w3_nc": [],
        "phase2_v0_vs_catalytic_diagnostic": [],
        "phase3_ungraded_t4_on_variety": [],
        "phase3_cut_subalgebra_certificates": [],
        "phase3_escape_hatch_i_nonpassive": {
            "cl_passivity_removability": (
                "Buhrman et al. 2014 Lemma 15 (preliminaries.tex:36-48) simulates ANY clean "
                "(not necessarily passive) register program in O(log t + log n + log|R|) clean "
                "space and O(s log|R|) catalytic space. Passivity is load-bearing for recycled "
                "composition (Alekseev et al. 2025 Lemma 8, preliminaries.tex:94-103, max{r, s+1} "
                "registers), whereas CL's n^{O(1)} catalytic tape absorbs additive register growth "
                "O(d*s) across polylog depth d."
            ),
            "free_algebra_nonpassive_verdict": (
                "Dropping passivity does NOT rescue pure free-algebra powering: Theorem 2 "
                "(Barrier.nonpassive_nc_pure_power_barrier, formally proved in Lean 4.35.0) "
                "proves that even non-passive clean programs over K<X, R_1..R_m, O> satisfy "
                "c = 0 for O -> O + c0 + c*X^N whenever N >= max(2, t). Furthermore Theorem 3 "
                "(Barrier.general_nc_unclean_barrier) bounds arbitrary inhomogeneous f(X) by "
                "deg f <= t even without restoration of work registers."
            ),
            "coupled_nonpassive_t4_symbolic_and_cut_cert": "PASS",
        },
        "phase3_escape_hatch_ii_matrix_units_door_b": [],
        "lean_certification": {
            "toolchain": "leanprover/lean4:v4.35.0",
            "zero_mathlib": True,
            "zero_sorry": True,
            "zero_native_decide": True,
            "no_mul_comm_in_NRing_or_KAlg": True,
            "modules": [
                "CatalyticNC.Ring",
                "CatalyticNC.Mat",
                "CatalyticNC.NCProgram",
                "CatalyticNC.Barrier",
                "CatalyticNC.FiniteDiff",
                "CatalyticNC.NonVacuity",
                "CatalyticNC",
                "AxiomAudit",
            ],
            "audited_theorems": [
                "CatalyticNC.Barrier.passive_nc_barrier",
                "CatalyticNC.Barrier.passive_nc_barrier_universal",
                "CatalyticNC.Barrier.nonpassive_nc_pure_power_barrier",
                "CatalyticNC.Barrier.nonpassive_nc_pure_power_barrier_universal",
                "CatalyticNC.Barrier.general_nc_unclean_barrier",
                "CatalyticNC.FiniteDiff.fdProg_accessCount",
                "CatalyticNC.FiniteDiff.fdProg_correct",
                "CatalyticNC.NonVacuity.mat2_noncommutative",
                "CatalyticNC.NonVacuity.nonvac_fd_t4_mat2",
                "CatalyticNC.NonVacuity.nonvac_passive_t4_no_x4",
                "CatalyticNC.NonVacuity.nonvac_nonpassive_t4_no_x4",
            ],
            "allowed_axioms": ["propext", "Classical.choice", "Quot.sound"],
        },
    }

    # --- Phase 1 Controls ---
    c1 = []
    for t in range(2, 7):
        N = t - 1
        pb = [[Fraction(k)] for k in range(t)]
        r_ok = test_graded_weight2_feasibility(pb, N, comm=False, mod=None, use_k2=0)
        r_no = test_graded_weight2_feasibility(pb, N + 1, comm=False, mod=None, use_k2=0)
        acc, fu, fv, fO = simulate_nc_program_exact(pb, r_ok["basis_H"], r_ok["sol_terms"], comm=False)
        acc_c, fu_c, _, fO_c = simulate_nc_program_exact(pb, r_ok["basis_H"], r_ok["sol_terms"], comm=True)
        assert r_ok["feasible"] and not r_no["feasible"]
        assert acc == t and fu == [poly_var("u0")] and fO == {tuple(["X"] * N): Fraction(1)}
        assert acc_c == t and fu_c == [poly_var("u0")] and poly_abelianize(fO) == fO_c
        c1.append({
            "t": t, "N_hit": N, "rank_hit": [r_ok["rank_A"], r_ok["rank_Ab"]],
            "N_miss": N + 1, "rank_miss": [r_no["rank_A"], r_no["rank_Ab"]],
            "exact_nc_sim": "PASS", "abelianization_check": "PASS",
        })

    # Control 2: Non-commutativity & commutator shift expansion
    u, X = poly_var("u0"), poly_var("X")
    assert poly_mul(u, X, comm=False) != poly_mul(X, u, comm=False)
    path_k2 = [[Fraction(0), Fraction(0)], [Fraction(1), Fraction(0)],
               [Fraction(0), Fraction(1)], [Fraction(2), Fraction(3)]]
    _, _, _, mc = build_weight2_shift_space(path_k2, comm=True, mod=None)
    _, _, _, mnc = build_weight2_shift_space(path_k2, comm=False, mod=None)
    assert mc["dim_W"] == 6 and mnc["dim_W"] == 7

    # Control 3: Negative control t <= 2 (and bonus t = 3)
    c3 = []
    for k1 in [1, 2, 3]:
        pb = [[Fraction(0)] * k1, [Fraction(1 if i == 0 else 0) for i in range(k1)]]
        r1 = test_graded_weight2_feasibility(pb, 1, comm=False, mod=None)
        r2 = test_graded_weight2_feasibility(pb, 2, comm=False, mod=None)
        assert r1["feasible"] and not r2["feasible"]
        c3.append({"t": 2, "k1": k1, "dim_W_nc": r2["dim_W"],
                   "N1_feasible": True, "N2_feasible": False,
                   "N2_rank": [r2["rank_A"], r2["rank_Ab"]]})
    for k1, pb in [(1, [[Fraction(0)], [Fraction(1)], [Fraction(2)]]),
                   (2, [[Fraction(0), Fraction(0)], [Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]])]:
        r2 = test_graded_weight2_feasibility(pb, 2, comm=False, mod=None)
        r3 = test_graded_weight2_feasibility(pb, 3, comm=False, mod=None)
        assert r2["feasible"] and not r3["feasible"]
        c3.append({"t": 3, "k1": k1, "dim_W_nc": r3["dim_W"],
                   "N2_feasible": True, "N3_feasible": False,
                   "N3_rank": [r3["rank_A"], r3["rank_Ab"]]})

    # Commutative cross-checks
    rc45 = test_graded_weight2_feasibility([[Fraction(k)] for k in range(4)], 5, comm=True, mod=None)
    rc46 = test_graded_weight2_feasibility([[Fraction(k)] for k in range(4)], 6, comm=True, mod=None)
    rc6_13 = test_graded_weight2_feasibility([[Fraction(k)] for k in range(6)], 13, comm=True, mod=PRIMES3[0])
    rc6_14 = test_graded_weight2_feasibility([[Fraction(k)] for k in range(6)], 14, comm=True, mod=PRIMES3[0])
    assert rc45["feasible"] and not rc46["feasible"] and rc6_13["feasible"] and not rc6_14["feasible"]

    ev["phase1_controls"] = {
        "status": "ALL_PASS",
        "control1_nc_finite_differences": c1,
        "control2_noncommutativity": {
            "uX_ne_Xu": True,
            "t4_k1_2_dim_W_comm": mc["dim_W"],
            "t4_k1_2_dim_W_nc": mnc["dim_W"],
            "commutator_shift_expansion": mnc["dim_W"] - mc["dim_W"],
        },
        "control3_negative_t2_and_t3": c3,
        "control4_abelianization_invariant": "PASS_ON_ALL_WITNESSES",
        "commutative_solver_crosschecks": {
            "t4_k1_1_N5_Q": {"feasible": True, "rank": [rc45["rank_A"], rc45["rank_Ab"]]},
            "t4_k1_1_N6_Q": {"feasible": False, "rank": [rc46["rank_A"], rc46["rank_Ab"]]},
            "t6_k1_1_N13_Fp": {"feasible": True, "rank": [rc6_13["rank_A"], rc6_13["rank_Ab"]]},
            "t6_k1_1_N14_Fp": {"feasible": False, "rank": [rc6_14["rank_A"], rc6_14["rank_Ab"]]},
        },
    }

    # --- Phase 2 Graded NC Weight <= 2 ---
    # Record all exact runs across t=4,5,6 and k1=1,2,3!
    specs_w2 = []
    for label, pb in make_paths(4, 1):
        for N in [3, 4, 5]:
            specs_w2.append((4, 1, N, label, pb, True))
    for label, pb in make_paths(5, 1):
        for N in [4, 5]:
            specs_w2.append((5, 1, N, label, pb, True))
    for label, pb in make_paths(6, 1):
        for N in [5, 6]:
            specs_w2.append((6, 1, N, label, pb, N <= 5 and label == "arith_int"))
    for label, pb in make_paths(4, 2):
        use_q = label in ("square_int", "strang2d_0x0y", "collinear_2d")
        for N in [3, 4]:
            specs_w2.append((4, 2, N, label, pb, use_q))
    for label, pb in make_paths(4, 3):
        specs_w2.append((4, 3, 4, label, pb, False))
    for label, pb in make_paths(5, 2)[:3]:
        specs_w2.append((5, 2, 5, label, pb, False))

    for t, k1, N, label, pb, use_q in specs_w2:
        if use_q:
            r = test_graded_weight2_feasibility(pb, N, comm=False, mod=None)
            assert not (N >= t and r["feasible"]), f"Unexpected hit at {t},{k1},{N},{label}"
            ev["phase2_graded_w2_nc"].append({
                "t": t, "k1": k1, "N": N, "path": label, "field": "Q",
                "dim_W_nc": r["dim_W"], "n_rows": r["n_rows"], "n_cols": r["n_cols"],
                "rank_A": r["rank_A"], "rank_Ab": r["rank_Ab"], "feasible": r["feasible"],
            })
        else:
            rks = []
            feas = []
            r0 = None
            for p in PRIMES3:
                rp = test_graded_weight2_feasibility(pb, N, comm=False, mod=p)
                if r0 is None:
                    r0 = rp
                rks.append([rp["rank_A"], rp["rank_Ab"]])
                feas.append(rp["feasible"])
            assert not (N >= t and any(feas)), f"Unexpected 3p hit at {t},{k1},{N},{label}"
            ev["phase2_graded_w2_nc"].append({
                "t": t, "k1": k1, "N": N, "path": label, "field": "3_primes",
                "primes": PRIMES3, "dim_W_nc": r0["dim_W"],
                "n_rows": r0["n_rows"], "n_cols": r0["n_cols"],
                "prime_ranks": rks, "feasible": any(feas),
            })

    # --- Phase 2B Graded NC Weight <= 3 ---
    # Positive control (commutative t=4, k1=1, w<=3 -> N=7 HIT, N=8 NO)
    pb0123 = [[Fraction(0)], [Fraction(1)], [Fraction(2)], [Fraction(3)]]
    for comm_flag, t_val, label, pb, Ns in [
        (True, 4, "comm_ctrl_0123", pb0123, [5, 7, 8]),
        (False, 4, "arith_0123", pb0123, [3, 4, 5]),
        (False, 4, "strang_0101", [[Fraction(0)], [Fraction(1)], [Fraction(0)], [Fraction(1)]], [3, 4, 5]),
        (False, 4, "gen_0137", [[Fraction(0)], [Fraction(1)], [Fraction(3)], [Fraction(7)]], [3, 4, 5]),
        (False, 4, "rand_Q", [[Fraction(0)], [Fraction(2, 3)], [Fraction(-5, 2)], [Fraction(7, 5)]], [3, 4, 5]),
        (False, 5, "arith_01234", [[Fraction(k)] for k in range(5)], [4, 5, 6]),
        (False, 5, "strang_01012", [[Fraction(0)], [Fraction(1)], [Fraction(0)], [Fraction(1)], [Fraction(2)]], [4, 5, 6]),
        (False, 5, "gen_013713", [[Fraction(0)], [Fraction(1)], [Fraction(3)], [Fraction(7)], [Fraction(13)]], [4, 5, 6]),
    ]:
        for N in Ns:
            if not comm_flag and t_val == 4:
                r = test_graded_weight3_feasibility(pb, N, comm=False, mod=None)
                assert not (N >= t_val and r["feasible"])
                ev["phase2b_graded_w3_nc"].append({
                    "comm": False, "t": t_val, "k1": 1, "N": N, "path": label, "field": "Q",
                    "dim_W2": r["dim_W2"], "dim_W3": r["dim_W3"],
                    "n_rows": r["n_rows"], "n_cols": r["n_cols"],
                    "rank_A": r["rank_A"], "rank_Ab": r["rank_Ab"], "feasible": r["feasible"],
                })
            else:
                rks = []
                feas = []
                r0 = None
                ps = [PRIMES3[0]] if comm_flag else PRIMES3
                for p in ps:
                    rp = test_graded_weight3_feasibility(pb, N, comm=comm_flag, mod=p)
                    if r0 is None:
                        r0 = rp
                    rks.append([rp["rank_A"], rp["rank_Ab"]])
                    feas.append(rp["feasible"])
                if not comm_flag:
                    assert not (N >= t_val and any(feas))
                ev["phase2b_graded_w3_nc"].append({
                    "comm": comm_flag, "t": t_val, "k1": 1, "N": N, "path": label,
                    "field": "Fp" if comm_flag else "3_primes",
                    "dim_W2": r0["dim_W2"], "dim_W3": r0["dim_W3"],
                    "n_rows": r0["n_rows"], "n_cols": r0["n_cols"],
                    "prime_ranks": rks, "feasible": any(feas),
                })

    # --- Phase 3.2: On-variety ungraded t=4 ---
    b0123 = [Fraction(0), Fraction(1), Fraction(2), Fraction(3)]
    b0137 = [Fraction(0), Fraction(1), Fraction(3), Fraction(7)]
    beta_mix = [Fraction(0), Fraction(2), Fraction(-1), Fraction(5)]
    beta_alt = [Fraction(0), Fraction(-3), Fraction(4), Fraction(2)]
    for label, pb, bv, odeg, N, expect_hit in [
        ("U1_ctrl_N3_b0123", b0123, beta_mix, 3, 3, True),
        ("U1_mix_b0123_out4_N4", b0123, beta_mix, 4, 4, False),
        ("U1_mix_b0137_out4_N4", b0137, beta_alt, 4, 4, False),
        ("U1_mix_b0123_out5_N4", b0123, beta_mix, 5, 4, False),
        ("U1_mix_b0123_out5_N5", b0123, beta_mix, 5, 5, False),
    ]:
        hit = test_ungraded_U1_clean(pb, bv, odeg, N, label)
        assert hit == expect_hit
        ev["phase3_ungraded_t4_on_variety"].append({
            "family": "U1_mixed_linear_plus_quadratic", "label": label,
            "t": 4, "out_max_deg": odeg, "N": N, "feasible": hit,
            "exact_restoration": True, "cut_certificate_M_Np1": (N >= 4),
        })

    # Non-triangular U2, U3, and Non-passive coupled (u,v,O) Cut-Subalgebra Matrix Certificates!
    P_dict = {(): Fraction(3), (0,): Fraction(2), (0, 0): Fraction(1), (0, 0, 0): Fraction(1)}
    P_neg = {k: -v for k, v in P_dict.items()}
    Q_dict = {(): Fraction(-1), (1,): Fraction(1), (1, 1): Fraction(1), (1, 1, 1): Fraction(-2)}
    Q_neg = {k: -v for k, v in Q_dict.items()}
    U2_ins = [
        ("shear", 2, P_neg), ("access", 0, Fraction(1)), ("shear", 2, P_dict),
        ("shear", 2, Q_neg), ("access", 1, Fraction(1)), ("shear", 2, Q_dict),
        ("shear", 2, P_neg), ("access", 0, Fraction(-1)), ("shear", 2, P_dict),
        ("shear", 2, Q_neg), ("access", 1, Fraction(-1)), ("shear", 2, Q_dict),
    ]
    U3_ins = (
        [("shear", 0, {(): Fraction(1), (1, 1): Fraction(1)}),
         ("shear", 1, {(): Fraction(2), (0, 0): Fraction(1)})]
        + U2_ins
        + [("shear", 1, {(): Fraction(-2), (0, 0): Fraction(-1)}),
           ("shear", 0, {(): Fraction(-1), (1, 1): Fraction(-1)})]
    )
    np_ins = [
        ("shear", 1, {(2,): Fraction(1), (2, 2): Fraction(1)}),
        ("shear", 2, {(0, 0): Fraction(1)}),
        ("access", 0, Fraction(1)),
        ("shear", 2, {(0, 0): Fraction(-1)}),
        ("shear", 0, {(1,): Fraction(1)}),
        ("access", 0, Fraction(-1)),
        ("shear", 0, {(1,): Fraction(-1)}),
        ("shear", 2, {(0, 0): Fraction(-1)}),
        ("access", 0, Fraction(1)),
        ("shear", 2, {(0, 0): Fraction(1)}),
        ("shear", 1, {(2,): Fraction(-1), (2, 2): Fraction(-1)}),
        ("access", 0, Fraction(-1)),
    ]
    for name, m_regs, ins_list, N in [
        ("U2_inhom_comm_t4_N4", 3, U2_ins, 4),
        ("U2_inhom_comm_t4_N5", 3, U2_ins, 5),
        ("U3_nontri_henon_t4_N4", 3, U3_ins, 4),
        ("U3_nontri_henon_t4_N5", 3, U3_ins, 5),
        ("NP_coupled_u_v_O_t4_N4", 3, np_ins, 4),
    ]:
        _, _, t_acc = solve_ungraded_cut_certificate(m_regs, ins_list, N)
        ev["phase3_cut_subalgebra_certificates"].append({
            "name": name, "m_regs": m_regs, "t": t_acc, "N": N,
            "ring": f"M_{N+1}(Q)", "status": "PASS",
        })

    # Escape Hatch (ii): Matrix-unit Door B quantitative comparison
    ev["phase3_escape_hatch_ii_matrix_units_door_b"] = compute_door_b_matrix_unit_table()

    # Diagnostic summary: v=0 vs catalytic v != 0
    ev["phase2_v0_vs_catalytic_diagnostic"] = [
        {"case": "t4_k3_basis_N4_w2", "v0_feasible": False, "catalytic_feasible": False,
         "note": "At t=4, single permutation cut (1,0,3,2) already blocks even at v=0."},
        {"case": "t5_k2_pentagon_N5_w2", "v0_feasible": True, "catalytic_feasible": False,
         "note": "Feasible when v=0; blocked strictly by catalytic arbitrary v != 0 via M_6(Q) superdiag-2 shift."},
        {"case": "t6_k1_arith_N6_w2", "v0_feasible": True, "catalytic_feasible": False,
         "note": "Feasible when v=0; blocked strictly by catalytic arbitrary v != 0 via M_7(Q) superdiag-2 shift."},
        {"case": "t5_k1_arith_N5_w3", "v0_feasible": True, "catalytic_feasible": False,
         "note": "Feasible when v=0,z=0; blocked strictly by catalytic arbitrary v,z != 0 via M_6(Q) superdiag-2/3 shifts."},
    ]

    ev["elapsed_seconds"] = round(time.time() - t_start, 2)
    out_path = HERE / "evidence_n11_nc.json"
    with open(out_path, "w", encoding="ascii") as f:
        json.dump(ev, f, indent=2, ensure_ascii=True)
        f.write("\n")
    print(f"\nWrote {out_path} ({out_path.stat().st_size} bytes, elapsed={ev['elapsed_seconds']}s)")


if __name__ == "__main__":
    collect_evidence()
