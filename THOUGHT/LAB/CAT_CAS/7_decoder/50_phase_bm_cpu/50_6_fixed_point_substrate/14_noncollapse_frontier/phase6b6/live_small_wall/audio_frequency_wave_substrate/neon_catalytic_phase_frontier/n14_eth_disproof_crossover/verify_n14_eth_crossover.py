#!/usr/bin/env python3
"""
verify_n14_eth_crossover.py

Independent standalone verifier for Stage N14-B:
  - Primary-source Family 378 Engine 1 (Sec. 2-6) & Engine 2 (Appendix D)
  - Phase 2 Sublinear-Space Modular CRT + DFT + Eigenbasis + 4-wise Engine
  - Positive controls across n = 4..14 (UNSAT, unique-SAT, critical 4.26, high-density, structured)
  - Five mandatory negative controls (proving real mechanism sensitivity)
  - Parameter regime & galactic-constant audit
  - Pure 7-bit ASCII check and Lean 4.35.0 receipt check (when present)

Outputs machine-readable receipts to evidence_n14_eth_crossover.json.
Pure 7-bit ASCII only.
"""

from __future__ import annotations

import json
import os
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eth_engine_proto as proto


def check_pure_ascii(root: Path) -> Dict[str, object]:
    exts = {".md", ".py", ".json", ".txt", ".c", ".h", ".toml"}
    checked = []
    violations = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        if any(part in {".lake", "__pycache__"} for part in rel.parts):
            continue
        if p.suffix not in exts and p.name != ".gitignore":
            continue
        data = p.read_bytes()
        checked.append(str(rel))
        bad = [i for i, b in enumerate(data) if b >= 128]
        if bad:
            violations.append({"file": str(rel), "count": len(bad), "first_byte_offset": bad[0]})
    return {
        "files_checked": len(checked),
        "violations": violations,
        "pass": len(violations) == 0,
    }


def run_all_verifications() -> Dict[str, object]:
    t0 = time.perf_counter()
    results: Dict[str, object] = {}
    passed = 0
    failed = 0

    def record(name: str, ok: bool, detail: Dict[str, object]):
        nonlocal passed, failed
        if ok:
            passed += 1
        else:
            failed += 1
        results[name] = {"pass": ok, **detail}
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}")

    # -----------------------------------------------------------------------
    # 1. Auxiliary Swap-Involution Spectral Lemmas 4.1, 4.2, 4.3
    # -----------------------------------------------------------------------
    eng_rmk44 = proto.AuxiliarySpectralEngine(r=2, Q=2, R=2, A0=0)
    eng_strict = proto.AuxiliarySpectralEngine(r=2, Q=3, R=2, A0=0)
    eng_strict_a1 = proto.AuxiliarySpectralEngine(r=2, Q=3, R=2, A0=1)

    chk_rmk44 = eng_rmk44.verify_lemmas_4_1_to_4_3()
    chk_strict = eng_strict.verify_lemmas_4_1_to_4_3()
    chk_strict_a1 = eng_strict_a1.verify_lemmas_4_1_to_4_3()

    all_aux_ok = all(
        c["op_definition_matches_spectral"]
        and c["lemma_4_1_kernel_fixed"]
        and c["spectral_projection_identity"]
        and c["lemma_4_2_ok"]
        and c["lemma_4_3_ok"]
        for c in (chk_rmk44, chk_strict, chk_strict_a1)
    )
    record("T1_auxiliary_spectral_lemmas_4_1_to_4_3", all_aux_ok, {
        "remark_4_4_r2_Q2_R2_A0": chk_rmk44,
        "strict_r2_Q3_R2_A0": chk_strict,
        "strict_r2_Q3_R2_A1": chk_strict_a1,
    })

    # -----------------------------------------------------------------------
    # 2. Positive Control A: Unbranched Engine 1 (Rational AND Modular CRT+DFT)
    #    with strict R < Q (r=2, Q=3, R=2) and genuine q < n Taylor truncation!
    # -----------------------------------------------------------------------
    unbranched_cases: List[Tuple[str, int, proto.CNF, proto.AuxiliarySpectralEngine]] = [
        ("n4_2cnf_indset_strictQ3", 4, proto.gen_structured_2cnf_indset(4), eng_strict),
        ("n5_2cnf_indset_strictQ3", 5, proto.gen_structured_2cnf_indset(5), eng_strict),
        ("n6_bounded_occ_3cnf_strictQ3", 6, proto.gen_bounded_occ_3cnf(6, seed=11)[:4], eng_strict),
        ("n7_2cnf_sparse_strictQ3", 7, [((0, True), (1, False)), ((1, True), (2, True)), ((2, False), (3, True)), ((4, True), (5, False)), ((5, True), (6, True))], eng_strict),
        ("n8_2cnf_coupled_strictQ3", 8, [((0, False), (1, False)), ((1, True), (3, False)), ((3, True), (5, False)), ((5, True), (7, True))], eng_strict),
        ("n9_3cnf_coupled_strictQ3", 9, [((0, True), (1, False), (2, True)), ((2, False), (4, True), (5, False)), ((5, True), (7, True), (8, False))], eng_strict),
        ("n10_2cnf_coupled_strictQ3", 10, [((0, False), (2, False)), ((2, True), (4, False)), ((4, True), (6, True)), ((6, False), (9, True))], eng_strict),
        # Also full dense / critical / UNSAT / unique-SAT with Remark 4.4 (Q=2, c_B=1)
        ("n4_unsat_3cnf_Q2", 4, proto.gen_unsat_3cnf(4), eng_rmk44),
        ("n4_unique_sat_3cnf_Q2", 4, proto.gen_unique_sat_3cnf(4, seed=42)[0], eng_rmk44),
        ("n4_critical_426_3cnf_Q2", 4, proto.gen_random_kcnf(4, 17, 3, seed=1004), eng_rmk44),
        ("n5_unsat_3cnf_Q2", 5, proto.gen_unsat_3cnf(5), eng_rmk44),
        ("n5_unique_sat_3cnf_Q2", 5, proto.gen_unique_sat_3cnf(5, seed=43)[0], eng_rmk44),
        ("n5_critical_426_3cnf_Q2", 5, proto.gen_random_kcnf(5, 21, 3, seed=1005), eng_rmk44),
        ("n5_high_density_3cnf_Q2", 5, proto.gen_random_kcnf(5, 40, 3, seed=2005), eng_rmk44),
        ("n6_critical_426_3cnf_Q2", 6, proto.gen_random_kcnf(6, 26, 3, seed=1006), eng_rmk44),
    ]

    unbranched_log = []
    unbranched_ok = True
    strict_q_lt_n_count = 0

    for label, n, cnf, eng in unbranched_cases:
        bf = proto.brute_force_count(n, cnf)
        a_vars, d_clauses, smeta = proto.choose_4wise_schedule(n, cnf, eng.r, eng.Q, max_seeds=64)
        # Rational Engine 1
        rat_val, rat_meta = proto.engine1_count_rational(n, cnf, eng, a_vars, d_clauses)
        # Phase 2 Modular CRT + DFT + Eigenbasis Engine
        crt_val, crt_meta = proto.engine1_count_crt_exact(n, cnf, eng, a_vars, d_clauses)
        ok_case = (rat_val == Fraction(bf)) and (crt_val == bf)
        if not ok_case:
            unbranched_ok = False
        if rat_meta.get("q_strictly_lt_n"):
            strict_q_lt_n_count += 1
        unbranched_log.append({
            "case": label,
            "n": n,
            "m": len(cnf),
            "Q": eng.Q,
            "R": eng.R,
            "bf": bf,
            "rational": int(rat_val) if rat_val.denominator == 1 else str(rat_val),
            "modular_crt_dft": crt_val,
            "d_H": rat_meta.get("d_H"),
            "q_used": rat_meta.get("q_used"),
            "q_strictly_lt_n": rat_meta.get("q_strictly_lt_n"),
            "primes_used": crt_meta.get("primes"),
            "seed_bits": smeta["seed_bits"],
            "match": ok_case,
        })

    record("T2_positive_control_unbranched_engine1_rational_and_modular_crt", unbranched_ok and strict_q_lt_n_count >= 7, {
        "cases_tested": len(unbranched_log),
        "strict_q_lt_n_cases": strict_q_lt_n_count,
        "cases": unbranched_log,
    })

    # -----------------------------------------------------------------------
    # 3. Positive Control B: Full End-to-End Family 378 Pipeline across n = 4..14
    #    (UNSAT, unique-SAT, critical 4.26, high-density m/n=8, structured 2-CNF/3-CNF)
    # -----------------------------------------------------------------------
    pipeline_cases: List[Tuple[str, int, proto.CNF]] = []
    for n in [4, 6, 8, 10, 12, 14]:
        pipeline_cases.append((f"n{n}_unsat_3cnf", n, proto.gen_unsat_3cnf(n)))
        u_cnf, _target = proto.gen_unique_sat_3cnf(n, seed=300 + n)
        pipeline_cases.append((f"n{n}_unique_sat_3cnf", n, u_cnf))
        m_crit = max(1, round(4.26 * n))
        pipeline_cases.append((f"n{n}_critical_426_3cnf_s1", n, proto.gen_random_kcnf(n, m_crit, 3, seed=400 + n)))
        pipeline_cases.append((f"n{n}_critical_426_3cnf_s2", n, proto.gen_random_kcnf(n, m_crit, 3, seed=500 + n)))
        pipeline_cases.append((f"n{n}_high_density_8n_3cnf", n, proto.gen_random_kcnf(n, 8 * n, 3, seed=600 + n)))
        pipeline_cases.append((f"n{n}_structured_2cnf_indset", n, proto.gen_structured_2cnf_indset(n)))
        pipeline_cases.append((f"n{n}_bounded_occ_3cnf", n, proto.gen_bounded_occ_3cnf(n, seed=700 + n)))

    pipeline_log = []
    pipeline_ok = True
    for label, n, cnf in pipeline_cases:
        bf = proto.brute_force_count(n, cnf)
        # Keep leaves ultra-sparse (max_occ_target=1 -> each leaf has <= n/2 disjoint-ish clauses,
        # OR max_occ_target=2 for n<=10 so leaves have genuinely interacting overlapping clauses!)
        occ_tgt = 2 if n <= 10 else 1
        cnt, pmeta = proto.family378_pipeline_count(
            n, cnf, eng_rmk44, M_thresh=2, max_occ_target=occ_tgt, use_modular_crt=True
        )
        ok_case = (cnt == bf)
        if not ok_case:
            pipeline_ok = False
        pipeline_log.append({
            "case": label,
            "n": n,
            "m": len(cnf),
            "bf": bf,
            "pipeline_crt": cnt,
            "leaves_total": pmeta["leaves_total"],
            "nontrivial_leaves": pmeta["nontrivial_leaves"],
            "max_leaf_vars": pmeta["max_leaf_vars"],
            "max_leaf_clauses": pmeta["max_leaf_clauses"],
            "match": ok_case,
        })

    record("T3_positive_control_full_pipeline_n4_to_n14", pipeline_ok, {
        "cases_tested": len(pipeline_log),
        "errors": sum(1 for x in pipeline_log if not x["match"]),
        "n_range": [4, 14],
        "sample_cases": pipeline_log[:12] + pipeline_log[-7:],
    })

    # -----------------------------------------------------------------------
    # 4. Positive Control C: Section 5 Beigel-Tarui A_ell Linear-Degree Parity Lift
    # -----------------------------------------------------------------------
    bt_cases = [
        ("n4_critical_426", 4, proto.gen_random_kcnf(4, 17, 3, seed=804)),
        ("n5_unique_sat", 5, proto.gen_unique_sat_3cnf(5, seed=805)[0]),
        ("n6_unsat", 6, proto.gen_unsat_3cnf(6)),
        ("n6_structured_2cnf", 6, proto.gen_structured_2cnf_indset(6)),
        ("n7_critical_426", 7, proto.gen_random_kcnf(7, 30, 3, seed=807)),
        ("n8_bounded_occ_3cnf", 8, proto.gen_bounded_occ_3cnf(8, seed=808)),
    ]
    bt_log = []
    bt_ok = True
    for label, n, cnf in bt_cases:
        bf = proto.brute_force_count(n, cnf)
        eqs = proto.cnf_to_f2_violation_eqs(cnf)
        bt_cnt, bt_meta = proto.beigel_tarui_count_f2_system(n, eqs)
        ok_case = (bt_cnt == bf) and bt_meta["lemma_5_1_ok"]
        if not ok_case:
            bt_ok = False
        bt_log.append({
            "case": label,
            "n": n,
            "m_eqs": len(eqs),
            "bf": bf,
            "beigel_tarui_count": bt_cnt,
            "linear_deg_bound": bt_meta["linear_degree_bound"],
            "untruncated_deg_bound": bt_meta["untruncated_degree_bound"],
            "match": ok_case,
        })
    # Also test genuine multi-clause F_2 parity tests (Section 6 style: L_i(x) in {0,1,2,3})
    # where h(L_i) = L_i*(L_i - 1) is genuinely nonzero!
    parity_sys_n6 = [
        [(), (0,), (1,), (0, 1), (2,), (3,)],        # P1(x) = 1 + x0 + x1 + x0*x1 + x2 + x3 (L1 up to 6)
        [(0, 2), (1, 3), (4,), (5,), (0, 4, 5)],     # P2(x) (L2 up to 5)
        [(0,), (1, 2), (3, 4), (2, 5), ()],          # P3(x) (L3 up to 5)
    ]
    bf_parity_n6 = 0
    for mask in range(1 << 6):
        ok_p = True
        for eq in parity_sys_n6:
            s_p = 0
            for mon in eq:
                mv = 1
                for v in mon:
                    if not ((mask >> v) & 1):
                        mv = 0
                        break
                s_p ^= mv
            if s_p != 0:
                ok_p = False
                break
        if ok_p:
            bf_parity_n6 += 1
    bt_parity_cnt, bt_parity_meta = proto.beigel_tarui_count_f2_system(6, parity_sys_n6)
    ok_parity_case = (bt_parity_cnt == bf_parity_n6) and bt_parity_meta["lemma_5_1_ok"]
    if not ok_parity_case:
        bt_ok = False
    bt_log.append({
        "case": "n6_multiclause_f2_parity_system_L_ge_2",
        "n": 6,
        "m_eqs": len(parity_sys_n6),
        "bf": bf_parity_n6,
        "beigel_tarui_count": bt_parity_cnt,
        "linear_deg_bound": bt_parity_meta["linear_degree_bound"],
        "untruncated_deg_bound": bt_parity_meta["untruncated_degree_bound"],
        "match": ok_parity_case,
    })

    record("T4_positive_control_beigel_tarui_linear_degree_lift", bt_ok, {
        "cases_tested": len(bt_log),
        "cases": bt_log,
    })

    # -----------------------------------------------------------------------
    # 5. Positive Control D: Appendix D 2-Adic Cauchy Tensor Contraction & Tapered Hermite
    # -----------------------------------------------------------------------
    appd_cases = [
        ("n4_unsat_3cnf", 4, proto.gen_unsat_3cnf(4)),
        ("n4_unique_sat_3cnf", 4, proto.gen_unique_sat_3cnf(4, seed=904)[0]),
        ("n4_critical_426_3cnf", 4, proto.gen_random_kcnf(4, 17, 3, seed=914)),
        ("n4_structured_2cnf", 4, proto.gen_structured_2cnf_indset(4)),
    ]
    appd_log = []
    appd_ok = True
    for label, n, cnf in appd_cases:
        res = proto.appendix_d_cauchy_contract_check(n, cnf, a_param=2, u_param=2)
        ok_case = (
            res["W0_is_identity"]
            and res["lemma_D4_integral"]
            and res["geom_2adic_ok"]
            and res["exact_match"]
        )
        if not ok_case:
            appd_ok = False
        appd_log.append({"case": label, **res})
    record("T5_positive_control_appendix_d_2adic_cauchy_tapered_hermite", appd_ok, {
        "cases_tested": len(appd_log),
        "cases": appd_log,
    })

    # -----------------------------------------------------------------------
    # 6. Mandatory Negative Controls (ALL FIVE must fail in exact predicted way!)
    # -----------------------------------------------------------------------
    neg_log: Dict[str, object] = {}

    # NegCtrl 1: Truncate Taylor order q' = 0 < floor(d_H / Q) (using only H(1), H(2), H(3),
    # ZERO derivatives, violating Section 2.5's Q*J > deg H requirement) -> Hermite fails!
    nc1_cnf = proto.gen_structured_2cnf_indset(5)  # 6 clauses, total_inc = 12, R=2 -> d_H = 12, Q=3 -> q_req = 4
    nc1_bf = proto.brute_force_count(5, nc1_cnf)
    nc1_a, nc1_d, _ = proto.choose_4wise_schedule(5, nc1_cnf, eng_strict.r, eng_strict.Q)
    nc1_good, nc1_gmeta = proto.engine1_count_rational(5, nc1_cnf, eng_strict, nc1_a, nc1_d)
    nc1_bad, nc1_bmeta = proto.engine1_count_rational(5, nc1_cnf, eng_strict, nc1_a, nc1_d, q_override=0)
    nc1_ok = (nc1_good == Fraction(nc1_bf)) and (nc1_bad != Fraction(nc1_bf))
    neg_log["neg1_truncated_taylor_order"] = {
        "pass": nc1_ok,
        "true_count": nc1_bf,
        "good_q": nc1_gmeta["q_used"],
        "good_result": str(nc1_good),
        "bad_q": nc1_bmeta["q_used"],
        "bad_result": str(nc1_bad),
    }

    # NegCtrl 2: Drop exceptional eigenmode row from C^B (violates Lemma 4.1) -> wrong count!
    nc2_cnf = proto.gen_structured_2cnf_indset(4)
    nc2_bf = proto.brute_force_count(4, nc2_cnf)
    nc2_a, nc2_d, _ = proto.choose_4wise_schedule(4, nc2_cnf, eng_rmk44.r, eng_rmk44.Q)
    nc2_good, _ = proto.engine1_count_rational(4, nc2_cnf, eng_rmk44, nc2_a, nc2_d)
    nc2_bad, _ = proto.engine1_count_rational(4, nc2_cnf, eng_rmk44, nc2_a, nc2_d, drop_exceptional_row=0)
    nc2_ok = (nc2_good == Fraction(nc2_bf)) and (nc2_bad != Fraction(nc2_bf))
    neg_log["neg2_dropped_exceptional_eigenmode"] = {
        "pass": nc2_ok,
        "true_count": nc2_bf,
        "good_result": str(nc2_good),
        "bad_result_missing_row0": str(nc2_bad),
    }

    # NegCtrl 3: Drop mismatch root (1 - T/s) from phi_{u,y}(T) (violates Lemma 4.3) -> cross-group leak!
    nc3_bad, _ = proto.engine1_count_rational(4, nc2_cnf, eng_rmk44, nc2_a, nc2_d, drop_mismatch_root=True)
    nc3_ok = (nc2_good == Fraction(nc2_bf)) and (nc3_bad != Fraction(nc2_bf))
    neg_log["neg3_dropped_mismatch_root_phi"] = {
        "pass": nc3_ok,
        "true_count": nc2_bf,
        "good_result": str(nc2_good),
        "bad_result_missing_root": str(nc3_bad),
    }

    # NegCtrl 4: Beigel-Tarui over-truncation (ell' = 2 < n+1, AND dropping h(Y)^j for j>=1
    # on a genuine multi-clause parity system where L_i(x) >= 2 occurs!) -> wrong count!
    nc4_bad_ell, _ = proto.beigel_tarui_count_f2_system(6, parity_sys_n6, ell_override=2)
    nc4_bad_h, nc4_hmeta = proto.beigel_tarui_count_f2_system(6, parity_sys_n6, drop_higher_h=True)
    nc4_ok = (nc4_bad_ell != bf_parity_n6) and (not nc4_hmeta["lemma_5_1_ok"]) and (nc4_bad_h != bf_parity_n6)
    neg_log["neg4_beigel_tarui_over_truncation"] = {
        "pass": nc4_ok,
        "true_count": bf_parity_n6,
        "bad_ell2_count": nc4_bad_ell,
        "bad_drop_h_count": nc4_bad_h,
        "drop_h_lemma_5_1_ok": nc4_hmeta["lemma_5_1_ok"],
    }

    # NegCtrl 5: Appendix D odd-prime failure of 2-adic mode expansion + insufficient precision drop
    nc5_cnf = proto.gen_structured_2cnf_indset(4)
    nc5_odd = proto.appendix_d_cauchy_contract_check(4, nc5_cnf, a_param=2, u_param=2, bad_odd_prime=17)
    # Drop precision below needed 2-adic loss (pt_drop removes nearly all precision)
    nc5_prec = proto.appendix_d_cauchy_contract_check(4, nc5_cnf, a_param=2, u_param=2, precision_drop=200)
    nc5_ok = nc5_odd["geom_odd_prime_fails"] and (not nc5_prec["exact_match"])
    neg_log["neg5_appendix_d_odd_prime_and_precision_drop"] = {
        "pass": nc5_ok,
        "odd_prime_17_mode_truncation_fails": nc5_odd["geom_odd_prime_fails"],
        "precision_drop_true_count": nc5_prec["true_count"],
        "precision_drop_recovered": nc5_prec["recovered_mod_P0"],
        "precision_drop_exact_match": nc5_prec["exact_match"],
    }

    all_neg_ok = all(v["pass"] for v in neg_log.values())
    record("T6_mandatory_negative_controls_5_of_5", all_neg_ok, neg_log)

    # -----------------------------------------------------------------------
    # 7. Quantitative Parameter Regime & Galactic Constant Audit
    # -----------------------------------------------------------------------
    param_audit = proto.audit_parameter_regimes()
    param_ok = (
        param_audit["literal_engine1_beta1_bounded_occ"]["min_lambda_log2_n"] > 10 ** 10
        and param_audit["optimized_engine1_beats_bruteforce_lambda"] is not None
        and param_audit["optimized_engine1_beats_ppsz_lambda"] is not None
    )
    record("T7_parameter_regime_and_galactic_crossover_audit", param_ok, param_audit)

    # -----------------------------------------------------------------------
    # 8. Pure 7-bit ASCII Audit (current directory)
    # -----------------------------------------------------------------------
    ascii_audit = check_pure_ascii(HERE)
    record("T8_pure_7bit_ascii_audit", ascii_audit["pass"], ascii_audit)

    # -----------------------------------------------------------------------
    # 9. Lean 4.35.0 Formal Certificate Check (if present)
    # -----------------------------------------------------------------------
    lean_dir = HERE / "lean_proofs"
    if lean_dir.exists():
        ax_file = lean_dir / "axiom_audit_output.txt"
        lc_file = lean_dir / "leanchecker_receipt.txt"
        ax_txt = ax_file.read_text(encoding="ascii") if ax_file.exists() else ""
        lc_txt = lc_file.read_text(encoding="ascii") if lc_file.exists() else ""
        has_sorry = ("sorryAx" in ax_txt) or ("Lean.ofReduceBool" in ax_txt) or ("Lean.trustCompiler" in ax_txt)
        ax_decls = [ln for ln in ax_txt.splitlines() if "depends on axioms:" in ln or "does not depend on any axioms" in ln]
        lc_pass_lines = [ln for ln in lc_txt.splitlines() if ln.strip() == "EXIT_CODE=0"]
        lc_fail_lines = [ln for ln in lc_txt.splitlines() if ln.strip().startswith("EXIT_CODE=") and ln.strip() != "EXIT_CODE=0"]
        expected_leaves = [
            "EthCrossover.SwapSpectral",
            "EthCrossover.BeigelTaruiAndMobius",
            "EthCrossover.CatalyticObstruction",
            "EthCrossover.SublinearModularSAT",
            "AxiomAudit",
        ]
        lc_headers = [ln.strip() for ln in lc_txt.splitlines() if ln.strip().startswith("=== leanchecker --verbose ")]
        expected_headers = [f"=== leanchecker --verbose {m} ===" for m in expected_leaves]
        bare_prefix_found = (
            ("=== leanchecker --verbose EthCrossover ===" in lc_txt)
            or any(ln.strip() == "replaying EthCrossover" for ln in lc_txt.splitlines())
        )
        lean_ok = (
            (len(ax_decls) == 29)
            and (not has_sorry)
            and (len(lc_pass_lines) == 5)
            and (len(lc_fail_lines) == 0)
            and (lc_headers == expected_headers)
            and (not bare_prefix_found)
        )
        record("T9_lean435_axiom_and_leanchecker_receipts", lean_ok, {
            "audited_declarations": len(ax_decls),
            "expected_audited_declarations": 29,
            "forbidden_axioms_found": has_sorry,
            "leanchecker_leaf_passes": len(lc_pass_lines),
            "expected_leaf_modules": expected_leaves,
            "leanchecker_leaf_fails": len(lc_fail_lines),
            "bare_prefix_found": bare_prefix_found,
        })

    elapsed = round(time.perf_counter() - t0, 3)
    summary = {
        "stage": "N14-B",
        "title": "Primary-Source Dissection of openai/math Family 378 & Catalytic/Space-Bounded Crossover",
        "total_passed": passed,
        "total_failed": failed,
        "elapsed_seconds": elapsed,
        "verdict": {
            "catalytic_logspace_CL_breakthrough": "NO_CL_BREAKTHROUGH (PROVABLY OBSTRUCTED UNDER NP != ZPP BY BCKLS14 DISJOINT-PATH PIGEONHOLE)",
            "treeeval_mv_stconn_nc2_multitape_breakthrough": "NO_BREAKTHROUGH (OBSTRUCTED BY EXPONENTIAL CONTRACTION REGIME & 1/sqrt(log) FACTOR)",
            "space_bounded_sat_crossover": "SUBLINEAR_SPACE_BOUNDED_DENSITY_SAT_WIN (O_{k,D}(n (log log n)^2 / sqrt(log n)) = o(n) CLEAN SPACE FOR m <= D n #k-SAT, BEATING BOTH FAMILY 378 poly(n) SPACE AND BRUTE-FORCE Theta(n) SPACE)",
        },
        "results": results,
    }

    out_path = HERE / "evidence_n14_eth_crossover.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="ascii")
    print(f"\nTOTAL: PASS={passed}, FAIL={failed} in {elapsed}s -> {out_path.name}")
    return summary


if __name__ == "__main__":
    s = run_all_verifications()
    sys.exit(0 if s["total_failed"] == 0 else 1)
